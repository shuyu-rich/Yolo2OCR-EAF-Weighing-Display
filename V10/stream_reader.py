"""
@file: stream_reader.py
@time: 2026/08/24
@desc: 视频流持续读取模块（参考 deploy/runtime_common.py 的 ContinuousLatestFrameReader）

作用：
    后台线程持续从 RTSP / 摄像头 / HTTP 流读取"最新帧"，主线程按需取帧；
    read() 失败或断流时自动释放并重连，瞬时解码错误不再导致主流程退出。

用法（由 runtime_moniter_read.py 调用）：
    reader = ContinuousLatestFrameReader(open_capture=..., reconnect_enabled=..., ...)
    reader.start()
    snap = reader.wait_latest(min_seq=last_seq, timeout_s=...)  # None = 暂无新帧
    reader.stop()
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

import numpy as np

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None


@dataclass
class LatestFrameSnapshot:
    """一帧最新帧快照（副本，主线程可安全使用）"""
    seq: int
    frame_bgr: np.ndarray
    capture_wall_time: float
    source_fps: float
    total_frames: int


class ContinuousLatestFrameReader:
    """后台线程持续读取最新帧；断线自动重连，主线程通过 wait_latest() 取新帧。"""

    def __init__(
        self,
        open_capture: Callable[[], Any],
        reconnect_enabled: bool,
        reconnect_interval_s: float,
        reconnect_max_attempts: int,
    ) -> None:
        self.open_capture = open_capture
        self.reconnect_enabled = bool(reconnect_enabled)
        self.reconnect_interval_s = float(max(0.0, reconnect_interval_s))
        self.reconnect_max_attempts = int(reconnect_max_attempts)
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.thread: Optional[threading.Thread] = None
        self.cap: Any = None
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_seq = 0
        self.latest_wall_time = 0.0
        self.source_fps = 0.0
        self.total_frames = -1
        self.read_attempts = 0
        self.read_success = 0
        self.read_failures = 0
        self.reconnects = 0
        self.last_error = ""
        self.last_success_perf = 0.0
        self.max_gap_s = 0.0

    # ------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------
    def start(self) -> None:
        if self.thread is not None:
            return
        self.thread = threading.Thread(target=self._run, name="continuous-latest-reader", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=5.0)
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

    # ------------------------------------------------------------
    # 主线程接口
    # ------------------------------------------------------------
    def wait_latest(self, min_seq: int, timeout_s: float) -> Optional[LatestFrameSnapshot]:
        """等待并返回 seq > min_seq 的最新帧；超时返回 None（断流/重连中，不报错）。"""
        deadline = time.perf_counter() + max(0.0, float(timeout_s))
        while not self.stop_event.is_set():
            snap = self.snapshot(min_seq=min_seq)
            if snap is not None:
                return snap
            if time.perf_counter() >= deadline:
                return None
            time.sleep(0.01)
        return None

    def snapshot(self, min_seq: int = -1) -> Optional[LatestFrameSnapshot]:
        with self.lock:
            if self.latest_frame is None or self.latest_seq <= int(min_seq):
                return None
            return LatestFrameSnapshot(
                seq=int(self.latest_seq),
                frame_bgr=self.latest_frame.copy(),
                capture_wall_time=float(self.latest_wall_time),
                source_fps=float(self.source_fps),
                total_frames=int(self.total_frames),
            )

    def stats(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "read_attempts": int(self.read_attempts),
                "read_success": int(self.read_success),
                "read_failures": int(self.read_failures),
                "reconnects": int(self.reconnects),
                "latest_seq": int(self.latest_seq),
                "source_fps": float(self.source_fps),
                "total_frames": int(self.total_frames),
                "max_gap_s": float(self.max_gap_s),
                "last_error": str(self.last_error),
            }

    # ------------------------------------------------------------
    # 后台线程
    # ------------------------------------------------------------
    def _set_error(self, message: str) -> None:
        with self.lock:
            self.last_error = message

    def _log(self, message: str) -> None:
        print(f"[STREAM] {message}")

    def _run(self) -> None:
        consecutive_failures = 0
        while not self.stop_event.is_set():
            cap = self.open_capture()
            if cap is None:
                consecutive_failures += 1
                with self.lock:
                    self.reconnects += 1
                    self.last_error = "open_capture_failed"
                if not self.reconnect_enabled:
                    self._log("打开视频流失败，未启用重连，读取线程退出")
                    return
                if self.reconnect_max_attempts > 0 and consecutive_failures > self.reconnect_max_attempts:
                    self._log(f"打开视频流重连次数超过上限({self.reconnect_max_attempts})，读取线程退出")
                    return
                self._log(f"打开视频流失败，{self.reconnect_interval_s:.1f}s 后重连(第{consecutive_failures}次)...")
                time.sleep(self.reconnect_interval_s)
                continue

            self.cap = cap
            try:
                src_fps = float(cap.get(cv2.CAP_PROP_FPS)) if cv2 is not None else 0.0
                try:
                    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                except Exception:
                    total = -1
                with self.lock:
                    self.source_fps = src_fps
                    self.total_frames = total
                    self.last_error = ""
                consecutive_failures = 0

                while not self.stop_event.is_set():
                    with self.lock:
                        self.read_attempts += 1
                    ok, frame = cap.read()
                    now_perf = time.perf_counter()
                    now_wall = time.time()
                    if not ok or frame is None:
                        consecutive_failures += 1
                        with self.lock:
                            self.read_failures += 1
                            self.reconnects += 1
                            self.last_error = "read_frame_failed"
                        try:
                            cap.release()
                        except Exception:
                            pass
                        self.cap = None
                        if not self.reconnect_enabled:
                            self._log("读取视频帧失败，未启用重连，读取线程退出")
                            return
                        if self.reconnect_max_attempts > 0 and consecutive_failures > self.reconnect_max_attempts:
                            self._log(f"读取视频帧重连次数超过上限({self.reconnect_max_attempts})，读取线程退出")
                            return
                        self._log(f"读取视频帧失败(可能瞬时解码错误)，{self.reconnect_interval_s:.1f}s 后重连(第{consecutive_failures}次)...")
                        time.sleep(self.reconnect_interval_s)
                        break

                    with self.lock:
                        if self.last_success_perf > 0.0:
                            gap = now_perf - self.last_success_perf
                            if gap > self.max_gap_s:
                                self.max_gap_s = gap
                        self.last_success_perf = now_perf
                        self.read_success += 1
                        self.latest_seq += 1
                        self.latest_frame = frame
                        self.latest_wall_time = now_wall
                        self.last_error = ""
                    consecutive_failures = 0
            except Exception as exc:
                consecutive_failures += 1
                self._set_error(str(exc))
                with self.lock:
                    self.reconnects += 1
                try:
                    cap.release()
                except Exception:
                    pass
                self.cap = None
                if not self.reconnect_enabled:
                    self._log(f"读取视频流异常: {exc}，未启用重连，读取线程退出")
                    return
                if self.reconnect_max_attempts > 0 and consecutive_failures > self.reconnect_max_attempts:
                    self._log(f"读取视频流异常重连次数超过上限({self.reconnect_max_attempts})，读取线程退出")
                    return
                self._log(f"读取视频流异常: {exc}，{self.reconnect_interval_s:.1f}s 后重连(第{consecutive_failures}次)...")
                time.sleep(self.reconnect_interval_s)


# ============================================================
# 辅助函数
# ============================================================
def is_stream_source(source_token: Any) -> bool:
    """摄像头 / rtsp / rtmp / http(s) 视为"持续流"（断线需重连）"""
    if isinstance(source_token, int):
        return True
    src = str(source_token or "").strip().lower()
    return src.startswith(("rtsp://", "rtmp://", "http://", "https://"))


def is_rtsp_source(source_token: Any) -> bool:
    src = str(source_token or "").strip().lower()
    return src.startswith("rtsp://")


def prepare_rtsp_ffmpeg_options(source_token: Any, rtsp_transport: str) -> None:
    """RTSP 源设置传输协议（tcp/udp），必须在 VideoCapture 创建之前调用"""
    if not is_rtsp_source(source_token):
        return
    transport = str(rtsp_transport or "").strip().lower()
    if transport in {"tcp", "udp"}:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"rtsp_transport;{transport}"


def apply_ffmpeg_log_level(raw_level: Any) -> None:
    """设置 OPENCV_FFMPEG_LOGLEVEL，压制 ffmpeg 解码器的刷屏告警（如 HEVC POC 报错）"""
    text = str(raw_level if raw_level is not None else "").strip().lower()
    if not text:
        return
    level_map = {
        "quiet": "-8",
        "off": "-8",
        "panic": "0",
        "fatal": "8",
        "error": "16",
        "warning": "24",
        "warn": "24",
        "info": "32",
        "verbose": "40",
        "debug": "48",
        "trace": "56",
    }
    level = level_map.get(text, text)
    try:
        int(level)
    except Exception:
        return
    os.environ["OPENCV_FFMPEG_LOGLEVEL"] = str(level)
