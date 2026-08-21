"""
@file: mes_sender.py
@time: 2026/08/15
@desc: EAF称重显示OCR识别结果发送模块

设计说明：
1. 配置文件为 code/config/ocr_config.yaml，发送参数全部从该文件读取：
   - mes / mes.rabbitmq：状态事件发送地址
   - output.event_frames / output.event_frames.rabbitmq：事件帧图片包发送地址
2. 复用同目录 mes_publisher.py 的 MESPublisher 发送逻辑（HTTP / RabbitMQ）
3. 将 code/V4/send_rule.py 中 OCRResultController.update() 产生的事件发送出去
4. 调用关系：
   - mes.publish_payload(payload) 发送状态事件
   - event_frames_mes.publish_payload(payload) 发送事件帧图片包（可选）

用法示例：
    from send_rule import OCRResultController
    from mes_sender import MESEventSender

    controller = OCRResultController(CONFIG_PATH)
    sender = MESEventSender()

    result = controller.update(value, frame_idx)
    event = result.get("event")
    if event is not None:
        sender.send_event(event, result=result)
    sender.close()
"""

from __future__ import annotations

import base64
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

import yaml

FILE_DIR = Path(__file__).resolve().parent
REPO_DIR = FILE_DIR.parent.parent
from mes_publisher import MESConfig, MESPublisher

DEFAULT_CONFIG_PATH = REPO_DIR / "code" / "config" / "ocr_config.yaml"


# ============================================================
# 配置加载
# ============================================================

def load_config(config_path):
    """加载 YAML 配置文件"""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# ============================================================
# MES 配置构建（与 runtime_ladle_inout._build_mes_config 一致）
# ============================================================

def build_mes_config(mes_cfg_raw: Dict[str, Any], rabbit_cfg: Dict[str, Any]) -> MESConfig:
    """根据 mes 配置节点构建 MESConfig"""
    return MESConfig(
        enabled=bool(mes_cfg_raw.get("enabled", False)),
        mode=str(mes_cfg_raw.get("mode", "rabbitmq")),
        camera_id=str(mes_cfg_raw.get("camera_id", "")),
        endpoint=str(mes_cfg_raw.get("endpoint", "")),
        timeout_s=float(mes_cfg_raw.get("timeout_s", 2.0)),
        retry_count=int(mes_cfg_raw.get("retry_count", 1)),
        retry_interval_s=float(mes_cfg_raw.get("retry_interval_s", 0.2)),
        auth_token=str(mes_cfg_raw.get("auth_token", "")),
        verify_ssl=bool(mes_cfg_raw.get("verify_ssl", True)),
        headers=dict(mes_cfg_raw.get("headers", {}) or {}),
        amqp_url=str(rabbit_cfg.get("amqp_url", "")),
        exchange=str(rabbit_cfg.get("exchange", "")),
        exchange_type=str(rabbit_cfg.get("exchange_type", "direct")),
        routing_key=str(rabbit_cfg.get("routing_key", "ladle.events")),
        queue=str(rabbit_cfg.get("queue", "")),
        durable=bool(rabbit_cfg.get("durable", True)),
        persistent=bool(rabbit_cfg.get("persistent", True)),
        heartbeat=int(rabbit_cfg.get("heartbeat", 30)),
        blocked_connection_timeout=float(rabbit_cfg.get("blocked_connection_timeout", 5.0)),
    )


# ============================================================
# 事件载荷构建
# ============================================================

def _format_event_time(event: Dict[str, Any]) -> str:
    """格式化事件时间，保留毫秒（3 位）"""
    time_val = event.get("time")
    if isinstance(time_val, datetime):
        return time_val.strftime("%Y-%m-%d %H:%M:%S.%f")[:23]
    return str(time_val or datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:23])


def event_to_payload(
    event: Dict[str, Any],
    source: str = "ocr_v4",
    result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    将 send_rule.py 的业务事件转为 MES 发送载荷

    send_rule.py 事件字段：
        type, device, weight, frame_idx, time
    """
    try:
        weight = round(float(event.get("weight", 0.0)), 2)
    except (TypeError, ValueError):
        weight = 0.0

    payload = {
        "type": "state_event",
        "event": str(event.get("type", "")),
        "device": str(event.get("device", "")),
        "weight": weight,
        "frame_idx": int(event.get("frame_idx", 0)),
        "time": _format_event_time(event),
        "timestamp": time.time(),
        "local_time_unix": time.time(),
        "local_time_iso": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": str(source),
    }

    if result:
        for key in ("state", "trend", "reason", "valid", "stable_value"):
            if key in result and result.get(key) is not None:
                payload[key] = result[key]
    return payload


def encode_jpeg_b64(image_bgr: Any, quality: int = 40) -> str:
    """将 BGR 图像编码为 JPEG base64 字符串"""
    if cv2 is None or image_bgr is None:
        return ""
    ok, encoded = cv2.imencode(
        ".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(max(1, min(100, quality)))]
    )
    if not ok:
        return ""
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def event_frames_to_payload(
    event: Dict[str, Any],
    frames: Iterable[Dict[str, Any]],
    include_image_b64: bool = True,
    jpeg_quality: int = 40,
    local_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    将事件前后帧打包为事件帧载荷（参考 _event_window_to_payload）

    frames 元素格式：
        {
            "frame_idx": int,
            "timestamp": float,
            "local_time_iso": str,
            "image": BGR ndarray,
        }
    """
    try:
        weight = round(float(event.get("weight", 0.0)), 2)
    except (TypeError, ValueError):
        weight = 0.0
    out_frames: List[Dict[str, Any]] = []
    for i, item in enumerate(frames):
        frame_idx = int(item.get("frame_idx", i))
        entry = {
            "index": i, # 图像数量编号
            # "phase": "event", # 图像阶段
            # "frame_idx": frame_idx, # 相对帧索引
            # "frame_idx_global": frame_idx, # 全局帧索引
            # "timestamp": float(item.get("timestamp", 0.0)),
            # "local_time_iso": str(item.get("local_time_iso", "")),
            "local_time_iso": datetime.now().astimezone().isoformat(timespec="seconds"),
            "file": "{0:04d}_event_f{1:06d}.jpg".format(i, frame_idx),
        }
        if include_image_b64:
            entry["image_jpeg_b64"] = "base64图像"
            # entry["image_jpeg_b64"] = encode_jpeg_b64(item.get("image"), jpeg_quality)
        out_frames.append(entry)

    payload = {
        "type": "event_frames",
        "event": str(event.get("type", "")),
        "device": str(event.get("device", "")),
        "weight": weight,
        "frame_idx": int(event.get("frame_idx", 0)),
        "time": _format_event_time(event),
        # "timestamp": time.time(),
        # "frame_idx_trigger": int(event.get("frame_idx", 0)),
        # "frame_idx_global_trigger": int(event.get("frame_idx", 0)),
        # "local_time_iso": _format_event_time(event),
        "frame_count": len(out_frames),
        "frames": out_frames,
    }
    if local_dir is not None:
        payload["local_dir"] = str(local_dir)
    return payload


# ============================================================
# 发送器
# ============================================================

class MESEventSender:
    """
    EAF 称重显示 OCR 事件发送器

    职责：
    1. 读取 code/config/ocr_config.yaml 中的发送参数
       （mes / output.event_frames 段）
    2. 复用 MESPublisher 发送状态事件 / 事件帧图片包
    3. 提供 send_event / send_event_frames / close 接口
    """

    def __init__(
        self,
        config_path: Optional[str] = None,
        source: str = "ocr_v4",
    ):
        self.config_path = str(config_path or DEFAULT_CONFIG_PATH)
        self.config = load_config(config_path or DEFAULT_CONFIG_PATH)
        self.source = str(source)

        mes_cfg_raw = dict(self.config.get("mes", {}) or {})
        rabbit_cfg = dict(mes_cfg_raw.get("rabbitmq", {}) or {})

        output_cfg = dict(self.config.get("output", {}) or {})
        event_frames_cfg = dict(output_cfg.get("event_frames", {}) or {})
        self.event_frames_enabled = bool(event_frames_cfg.get("enabled", False))
        self.event_frames_send_rabbitmq = bool(event_frames_cfg.get("send_rabbitmq", True))
        self.event_frames_include_b64 = bool(event_frames_cfg.get("include_image_b64", True))
        self.event_frames_jpeg_quality = int(event_frames_cfg.get("jpeg_quality", 40))

        self.mes = MESPublisher(build_mes_config(mes_cfg_raw, rabbit_cfg))

        self.event_frames_mes = self.mes
        event_frames_rabbit_raw = dict(event_frames_cfg.get("rabbitmq", {}) or {})
        if bool(event_frames_rabbit_raw.get("enabled", False)):
            frame_mes_cfg_raw = dict(mes_cfg_raw)
            frame_mes_cfg_raw["enabled"] = True
            frame_mes_cfg_raw["mode"] = "rabbitmq"
            if str(event_frames_rabbit_raw.get("camera_id", "")).strip():
                frame_mes_cfg_raw["camera_id"] = str(event_frames_rabbit_raw.get("camera_id", ""))
            frame_rabbit_cfg = dict(rabbit_cfg)
            for key, val in event_frames_rabbit_raw.items():
                if key not in {"enabled", "camera_id"}:
                    frame_rabbit_cfg[key] = val
            self.event_frames_mes = MESPublisher(build_mes_config(frame_mes_cfg_raw, frame_rabbit_cfg))

    def send_event(
        self,
        event: Dict[str, Any],  # 事件数据字典，包含事件相关信息
        result: Optional[Dict[str, Any]] = None,  # 可选的结果数据字典，用于存储事件处理结果
    ) -> Tuple[bool, str]:  # 返回一个元组，包含布尔值表示是否成功和字符串表示错误信息
        """发送单个业务事件，返回 (是否成功, 错误信息)"""
        if not self.mes.is_enabled:
            return False, "MES disabled or no endpoint configured"
        payload = event_to_payload(event, source=self.source, result=result)
        ok = self.mes.publish_payload(payload)
        return ok, ("" if ok else "publish_payload returned false")

    def send_event_frames(
        self,
        event: Dict[str, Any],
        frames: Iterable[Dict[str, Any]],
        local_dir: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """发送事件帧图片包（仅 RabbitMQ），返回 (是否成功, 错误信息)"""
        if not self.event_frames_enabled:
            return False, "event_frames_disabled"
        if not self.event_frames_send_rabbitmq:
            return False, "event_frames_send_rabbitmq_false"
        if not (self.event_frames_mes.is_enabled and str(self.event_frames_mes.cfg.mode).lower() == "rabbitmq"):
            return False, "event_frames_publisher_disabled_or_not_rabbitmq"

        payload = event_frames_to_payload(
            event,
            frames=frames,
            include_image_b64=self.event_frames_include_b64,
            jpeg_quality=self.event_frames_jpeg_quality,
            local_dir=local_dir,
        )
        ok = self.event_frames_mes.publish_payload(payload)
        return ok, ("" if ok else "publish_payload returned false")

    def close(self) -> None:
        """关闭底层连接"""
        try:
            self.mes.close()
        except Exception:
            pass
        if self.event_frames_mes is not self.mes:
            try:
                self.event_frames_mes.close()
            except Exception:
                pass

    def info(self) -> Dict[str, Any]:
        """返回发送器配置摘要"""
        return {
            "config_path": str(self.config_path),
            "mes": {
                "enabled": self.mes.is_enabled,
                "mode": self.mes.cfg.mode,
                "exchange": self.mes.cfg.exchange,
                "exchange_type": self.mes.cfg.exchange_type,
                "routing_key": self.mes.cfg.routing_key,
                "queue": self.mes.cfg.queue,
                "camera_id": self.mes.cfg.camera_id,
            },
            "event_frames": {
                "enabled": self.event_frames_enabled,
                "send_rabbitmq": self.event_frames_send_rabbitmq,
                "mode": self.event_frames_mes.cfg.mode,
                "exchange": self.event_frames_mes.cfg.exchange,
                "routing_key": self.event_frames_mes.cfg.routing_key,
                "queue": self.event_frames_mes.cfg.queue,
                "camera_id": self.event_frames_mes.cfg.camera_id,
            },
        }


def main() -> None:
    """演示：打印发送配置摘要"""
    sender = MESEventSender()
    print(json.dumps(sender.info(), ensure_ascii=False, indent=2))
    sender.close()


if __name__ == "__main__":
    main()