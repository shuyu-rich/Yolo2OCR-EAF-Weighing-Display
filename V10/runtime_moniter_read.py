"""
@file: runtime_moniter_read.py
@time: 2026/08/17
@desc: EAF称重显示OCR完整流程运行时（视频/视频流输入）

流程：
    视频/视频流 -> to_ocr(OCRProcessor) -> send_rule(OCRResultController) -> mes_sender(MESEventSender)

参数来源：
    默认读取 code/config/ocr_config.yaml，其中 runtime 段配置：
        source:             视频文件路径 / RTSP流(rtsp://...) / 摄像头(cam:0 或 0)，留空回退 image_dir
        image_dir:          待识别图片目录（source 为空时使用）
        fps:                视频处理帧率上限（<=0 不限制）
        max_frames:         最大处理帧数（0 不限制）
        save_event_images:  是否保存事件前后帧图片（依赖 image_save.event_enabled）
        send_event_frames:  是否发送事件帧图片包（依赖 output.event_frames.enabled / send_rabbitmq）
        show:               是否显示图像窗口（--show 参数，原图 + 右上角目标截图 + 识别数字）
        rtsp_transport:     RTSP 传输协议（tcp/udp/auto，默认 tcp）
        ffmpeg_log_level:   ffmpeg 日志级别（如 fatal，可压制 HEVC 解码刷屏告警）
        video_pull_strategy: 视频流拉取策略：continuous_latest（后台持续读取+断线重连）/ direct
        continuous_latest:   持续读取配置（warmup_timeout_s / read_timeout_s / stats_log_interval_s）
        reconnect:           断线重连配置（enabled / interval_s / max_attempts）

用法：
    python runtime_moniter_read.py
    python runtime_moniter_read.py --cfg ../config/ocr_config.yaml --source video.mp4
    python runtime_moniter_read.py --source video.mp4 --show
    python runtime_moniter_read.py --source "rtsp://user:pass@192.168.1.10:554/stream"
    python runtime_moniter_read.py --source cam:0
"""

import argparse
import os
import sys
import time

import cv2

from stream_reader import (
    ContinuousLatestFrameReader,
    apply_ffmpeg_log_level,
    is_stream_source,
    prepare_rtsp_ffmpeg_options,
)
from to_ocr import OCRProcessor
from send_rule import OCRResultController, EventImageSaver
from mes_sender import MESEventSender
from to_yolo import YOLOProcessor

DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", "ocr_config.yaml")
# 默认 RTSP 走 TCP（可在 runtime.rtsp_transport 覆盖，创建 VideoCapture 前生效）
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

def normalize_source(source):
    """将输入源归一化为 cv2.VideoCapture 可接受的参数"""
    raw = str(source or "").strip()
    if not raw:
        return None
    if raw.isdigit():
        return int(raw)
    if raw.lower().startswith("cam:"):
        try:
            return int(raw.split(":", 1)[1].strip())
        except ValueError:
            return 0
    return raw


def open_capture(source_token, rtsp_transport="tcp"):
    """打开视频/流，返回已打开的 VideoCapture；失败返回 None"""
    prepare_rtsp_ffmpeg_options(source_token, rtsp_transport)
    cap = cv2.VideoCapture(source_token, cv2.CAP_FFMPEG)
    if cap is None or not cap.isOpened():
        if cap is not None:
            cap.release()
        return None
    return cap



def build_show_image(image, det_info, ocr_result, frame_idx, show_width=1280):
    """构造展示图像：原图（按 show_width 降采样）+ 右上角目标截图 + 识别数字

    先对原图降采样再绘制/显示，避免 4K 大图每帧 copy + 超大窗口渲染造成的卡顿；
    检测框坐标同步换算到降采样后的图像空间。
    """
    h, w = image.shape[:2]
    scale = min(1.0, show_width / float(w))  # 仅当宽度超过 show_width 时降采样
    if scale < 1.0:
        display = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        display = image.copy()
    dh, dw = display.shape[:2]

    # 绘制 YOLO 检测框
    det = det_info.get("det") or {}
    box = det_info.get("box")
    if box:
        x1, y1, x2, y2 = [int(v * scale) for v in box]
        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 255), 2)
        label = f"{det.get('class_name', '')} {det.get('confidence', 0):.2f}".strip()
        if label:
            cv2.putText(display, label, (x1, max(0, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

    # 右上角显示目标截图（放大 3 倍）
    crop = display[y1:y2, x1:x2] if box else None
    if crop is not None and crop.size > 0:
        ch, cw = crop.shape[:2]
        zoom_scale = 3.0 if min(ch, cw) > 0 else 1.0
        zoom = cv2.resize(crop, (int(cw * zoom_scale), int(ch * zoom_scale)), interpolation=cv2.INTER_NEAREST)
        zh, zw = zoom.shape[:2]
        margin = 10
        tx = max(margin, dw // 2 - zw - margin)
        ty = margin + 50
        display[ty:ty + zh, tx:tx + zw] = zoom  # 贴在右上角
        cv2.rectangle(display, (tx, ty), (tx + zw, ty + zh), (0, 255, 0), 2)

    # 识别数字
    value = ocr_result.get("value") if ocr_result else None
    cv2.putText(display, f"frame={frame_idx} value={value}", (dw // 3, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 255), 3, cv2.LINE_AA)
    return display


def main():
    parser = argparse.ArgumentParser(description="EAF称重显示OCR完整流程运行时（视频/视频流输入）")
    parser.add_argument("--cfg", default=DEFAULT_CONFIG_PATH, help="配置文件路径（默认 code/config/ocr_config.yaml）")
    parser.add_argument("--source", default=None, help="覆盖 runtime.source：视频文件 / RTSP / 摄像头(cam:N)")
    parser.add_argument("--dir", default=None, help="覆盖 runtime.image_dir 的图片目录")
    parser.add_argument("--no-send", action="store_true", help="跳过 MES 发送（仅本地测试）")
    parser.add_argument("--max-frames", type=int, default=None, help="覆盖 runtime.max_frames（0 表示不限）")
    parser.add_argument("--fps", type=float, default=None, help="覆盖 runtime.fps（0 表示不限制帧率）")
    parser.add_argument("--show", action="store_true", help="显示图像窗口（原图 + 右上角目标截图 + 识别数字）")
    parser.add_argument("--show-width", type=int, default=None, help="--show 展示窗口宽度上限（默认 runtime.show_width / 1280）")
    parser.add_argument("--adaptive-off", action="store_true", help="关闭自适应检测（数值稳定时也按正常帧率处理）")
    parser.add_argument("--rtsp-transport", type=str, default=None, choices=["auto", "tcp", "udp"],
                        help="RTSP 传输协议（默认 runtime.rtsp_transport / tcp）")
    args = parser.parse_args()

    # ========================================================
    # 1. 加载配置
    # ========================================================
    from send_rule import load_config
    config = load_config(args.cfg)
    runtime_cfg = config.get("runtime", {}) or {}
    source = args.source if args.source is not None else runtime_cfg.get("source", "")
    image_dir = args.dir or runtime_cfg.get("image_dir", "")
    process_fps = float(args.fps) if args.fps is not None else float(runtime_cfg.get("fps", 0.0) or 0.0)
    max_frames = int(args.max_frames) if args.max_frames is not None else int(runtime_cfg.get("max_frames", 0) or 0)
    save_event_images = bool(runtime_cfg.get("save_event_images", True))
    send_event_frames = bool(runtime_cfg.get("send_event_frames", True))
    show_width = int(args.show_width) if args.show_width is not None else int(runtime_cfg.get("show_width", 1280) or 1280)
    fps_report_interval = float(runtime_cfg.get("fps_report_interval", 60) or 0)  # FPS 统计窗口（秒），周期归零

    # ---- 视频流读取（持续读取 + 断线重连，参考 deploy/runtime_common.py）----
    rtsp_transport = str(args.rtsp_transport or runtime_cfg.get("rtsp_transport", "tcp") or "tcp").strip().lower()
    if rtsp_transport not in {"auto", "tcp", "udp"}:
        rtsp_transport = "tcp"
    apply_ffmpeg_log_level(runtime_cfg.get("ffmpeg_log_level", "fatal"))  # 压制 ffmpeg 解码刷屏告警
    video_pull_strategy = str(runtime_cfg.get("video_pull_strategy", "continuous_latest") or "continuous_latest").strip().lower()
    continuous_cfg = runtime_cfg.get("continuous_latest", {}) or {}
    continuous_warmup_timeout_s = float(continuous_cfg.get("warmup_timeout_s", 10.0) or 10.0)
    continuous_read_timeout_s = float(continuous_cfg.get("read_timeout_s", 5.0) or 5.0)
    stream_stats_log_interval_s = float(continuous_cfg.get("stats_log_interval_s", 60.0) or 0.0)
    reconnect_cfg = runtime_cfg.get("reconnect", {}) or {}
    reconnect_enabled = bool(reconnect_cfg.get("enabled", True))
    reconnect_interval_s = float(reconnect_cfg.get("interval_s", 2.0) or 2.0)
    reconnect_max_attempts = int(reconnect_cfg.get("max_attempts", 0) or 0)

    # ---- 自适应检测（数值不变低帧率巡检，数值变化全功率检测）----
    adaptive_cfg = config.get("adaptive", {}) or {}
    adaptive_enabled = bool(adaptive_cfg.get("enabled", False)) and not args.adaptive_off  # 默认关闭：实时逐帧处理
    idle_fps = float(adaptive_cfg.get("idle_fps", 1.0) or 1.0)  # 数值稳定时的巡检帧率
    full_fps = float(adaptive_cfg.get("full_fps", 0.0) or 0.0)  # 数值变化后的检测帧率（0=不限制）
    change_threshold = float(adaptive_cfg.get("change_threshold", 0.05) or 0.05)  # 变化判定阈值
    stable_frames_switch = int(adaptive_cfg.get("stable_frames", 5) or 5)  # 连续稳定多少帧回巡检

    # ========================================================
    # 2. 初始化各模块
    # ========================================================
    print("=" * 60)
    print("初始化 OCR / 时序控制器 / 图片保存 / MES 发送")
    print("=" * 60)

    ocr = OCRProcessor(args.cfg)
    controller = OCRResultController(args.cfg)
    saver = EventImageSaver(config)
    sender = None if args.no_send else MESEventSender(args.cfg)

    yolo = None
    try:
        yolo = YOLOProcessor(args.cfg)
        print("YOLO:", "enabled" if yolo.enabled else "disabled", "model=", yolo.model_path)
    except Exception as exc:
        print(f"[WARN] YOLO 初始化失败，将使用整帧 OCR：{exc}")

    if sender is not None:
        print("MES:", json_summary(sender.info()))
    print("=" * 60)

    # ========================================================
    # 3. 打开输入源
    # ========================================================
    cap = None
    stream_reader = None
    image_files = []
    source_token = None
    source_desc = ""
    stream_source = False
    last_stream_seq = -1
    if source:
        source_token = normalize_source(source)
        source_desc = str(source)
        stream_source = is_stream_source(source_token)
        use_continuous_latest = bool(stream_source and video_pull_strategy == "continuous_latest")

        if use_continuous_latest:
            # 持续流：后台线程读取最新帧 + 断线自动重连
            print(f"输入源: {source_desc}（持续流模式，断线自动重连）")

            def _open_capture_retry():
                return open_capture(source_token, rtsp_transport)

            stream_reader = ContinuousLatestFrameReader(
                open_capture=_open_capture_retry,
                reconnect_enabled=reconnect_enabled,
                reconnect_interval_s=reconnect_interval_s,
                reconnect_max_attempts=reconnect_max_attempts,
            )
            stream_reader.start()
            initial_snap = stream_reader.wait_latest(min_seq=-1, timeout_s=continuous_warmup_timeout_s)
            if initial_snap is None:
                stats = stream_reader.stats()
                stream_reader.stop()
                print(f"[ERROR] {continuous_warmup_timeout_s:.0f}s 内未收到视频流首帧: {source_desc}")
                print(f"[ERROR] 读取器统计: {stats}")
                return
            print(f"视频流已就绪: 源FPS={initial_snap.source_fps:.1f} 首帧seq={initial_snap.seq}")
            source_mode = "video"
        else:
            cap = open_capture(source_token, rtsp_transport)
            if cap is None:
                print(f"[ERROR] 无法打开视频/视频流: {source_desc}")
                return
            print(f"输入源: {source_desc}")
            source_mode = "video"
    else:
        if not image_dir or not os.path.isdir(image_dir):
            print(f"[ERROR] runtime.source 为空且图片目录不存在: {image_dir}")
            print("请在 code/config/ocr_config.yaml 的 runtime.source / runtime.image_dir 中配置，或使用 --source / --dir 参数")
            return
        extensions = tuple(config.get("ocr", {}).get("valid_extensions", [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]))
        image_files = sorted(f for f in os.listdir(image_dir) if f.lower().endswith(extensions))
        if not image_files:
            print(f"[ERROR] 图片目录中未找到图片: {image_dir}")
            return
        print(f"图片目录: {image_dir}")
        print(f"测试图片数量: {len(image_files)}")
        source_mode = "image"

    # 图片目录模式不启用自适应（每张图片即一次采样）
    if source_mode != "video":
        adaptive_enabled = False
        idle_mode = False

    # 帧率限制
    frame_interval = 1.0 / process_fps if process_fps > 0 else 0.0

    if adaptive_enabled:
        full_txt = "不限" if full_fps <= 0 else f"{full_fps}fps"
        print(f"自适应检测: 稳定{idle_fps}fps / 变化{full_txt} / 阈值{change_threshold} / 稳定{stable_frames_switch}帧回巡检")
    elif process_fps > 0:
        print(f"帧率限制: {process_fps:.1f}fps")
    elif source_mode == "video":
        print("处理模式: 实时逐帧（fps=0 不限制）")
    print("=" * 60)

    # ========================================================
    # 统计
    # ========================================================
    success_count = 0
    fail_count = 0
    abnormal_count = 0
    event_count = 0
    pending_count = 0
    send_ok_count = 0
    send_fail_count = 0
    total_time = 0.0
    processed = 0
    stop_reason = ""
    reconnect_attempts = 0
    stream_stats_last = time.perf_counter()
    # 流状态/重连跟踪：仅在发生重连时打印一次，不周期刷屏；重连后 seq 清零
    prev_reconnects = 0
    seq_base = 0  # 重连时重置为当前 latest_seq，使后续显示 seq 从 0 重新计数
    if stream_reader is not None:
        try:
            prev_reconnects = int(stream_reader.stats().get("reconnects", 0))
        except Exception:
            prev_reconnects = 0
    first_ok_frame = None
    yolo_det_count = 0
    yolo_miss_count = 0

    # ---- 自适应检测状态 ----
    idle_mode = adaptive_enabled  # 初始为巡检模式（数值稳定）
    last_value = None  # 上一次识别数值
    stable_count = 0  # 连续稳定帧数
    last_sample_time = 0.0  # 上一次采样时刻

    # ---- FPS 统计窗口（每 fps_report_interval 秒打印一次并归零）----
    window_frames = 0
    window_start = time.perf_counter()

    # ========================================================
    # 4. 逐帧处理：to_ocr -> send_rule -> mes_sender
    # ========================================================
    try:
        while True:
            # ---- 自适应巡检：数值稳定时按 idle_fps 采样，未到采样时刻则跳过本帧 ----
            if adaptive_enabled and idle_mode:
                now = time.perf_counter()
                idle_interval = 1.0 / idle_fps if idle_fps > 0 else 0.0
                if idle_interval > 0 and last_sample_time > 0:
                    wait = idle_interval - (now - last_sample_time)
                    if wait > 0:
                        time.sleep(min(wait, 0.2))  # 分片等待，便于响应中断/退出
                        continue
            # ---- 获取一帧 ----
            if source_mode == "video":
                if stream_reader is not None:
                    snap = stream_reader.wait_latest(min_seq=last_stream_seq, timeout_s=continuous_read_timeout_s)
                    if snap is None:
                        # 瞬时解码失败 / 断流重连中：跳过本帧继续等待，不退出
                        if reconnect_max_attempts > 0 and stream_reader.thread is not None and not stream_reader.thread.is_alive():
                            stop_reason = "reconnect_limit_reached"
                            break
                        continue
                    image = snap.frame_bgr
                    last_stream_seq = snap.seq
                else:
                    ret, image = cap.read()
                    if not ret:
                        if stream_source and reconnect_enabled:
                            reconnect_attempts += 1
                            if reconnect_max_attempts > 0 and reconnect_attempts > reconnect_max_attempts:
                                stop_reason = "reconnect_limit_reached"
                                break
                            time.sleep(reconnect_interval_s)
                            cap = open_capture(source_token, rtsp_transport)
                            continue
                        stop_reason = "video_end"
                        break
            else:
                if processed >= len(image_files):
                    stop_reason = "image_done"
                    break
                image = cv2.imread(os.path.join(image_dir, image_files[processed]))
                if image is None:
                    print(f"[{processed + 1}/{len(image_files)}] 图片读取失败: {image_files[processed]}")
                    fail_count += 1
                    processed += 1
                    continue

            frame_idx = processed

            # ---- yolo：目标检测，添加yolo检测，把检测的目标截图传给OCR ----
            crop_image = image
            det_info = {"found": False, "det": None}
            if yolo is not None and yolo.enabled:
                crop_image, det_info = yolo.find_target(image)
                if not det_info["found"]:
                    crop_image = None

            # ---- to_ocr：OCR 识别（有目标截图时识别截图）----
            start = time.perf_counter()
            if crop_image is not None:
                if det_info.get("found"):
                    ocr_result = ocr.predict_crop(crop_image)
                else:
                    ocr_result = ocr.predict(crop_image)
            else:
                ocr_result = {
                    "raw": "",
                    "value": None,
                    "success": False,
                    "reason": "NO_TARGET",
                }
            if det_info.get("found"):
                ocr_result["det"] = det_info.get("det")
            elapsed = (time.perf_counter() - start) * 1000
            total_time += elapsed

            # ---- 检测统计 ----
            if det_info.get("found"):
                yolo_det_count += 1
            elif yolo is not None and yolo.enabled:
                yolo_miss_count += 1
            # ---- 图像展示（--show）----
            if args.show:
                disp = build_show_image(image, det_info, ocr_result, frame_idx, show_width=show_width)
                cv2.imshow("V9 YOLO+OCR", disp)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    stop_reason = "user_quit"
                    break

            # ---- 自适应状态：数值变化→全功率；连续稳定→回巡检 ----
            if adaptive_enabled:
                try:
                    cur_value = float(ocr_result["value"]) if ocr_result.get("success") else None
                except (TypeError, ValueError):
                    cur_value = None
                if cur_value is not None:
                    if last_value is not None and abs(cur_value - last_value) >= change_threshold:
                        if idle_mode:
                            idle_mode = False  # 发现变化：切换全功率检测
                        stable_count = 0
                    else:
                        stable_count += 1
                        if not idle_mode and stable_count >= stable_frames_switch:
                            idle_mode = True  # 连续稳定：回到巡检模式
                    last_value = cur_value
                last_sample_time = time.perf_counter()  # 记录本帧采样时刻

            # ---- send_rule：时序判断 ----
            if not ocr_result["success"]:
                fail_count += 1
                temporal_result = {
                    "valid": False,
                    "value": None,
                    "trend": "OCR_FAIL",
                    "event": None,
                    "send": False,
                    "frame_idx": frame_idx,
                    "reason": "OCR_FAIL",
                }
            else:
                success_count += 1
                temporal_result = controller.update(ocr_result["value"], frame_idx)

            # ---- 事件图片缓存（可选） ----
            if save_event_images:
                saver.add_frame(frame_idx, image, ocr_result, det=ocr_result.get("det"))

            # ---- 统计 ----
            trend = temporal_result.get("trend")
            if trend == "OCR_ABNORMAL":
                abnormal_count += 1
            reason = temporal_result.get("reason")
            if reason in ("WAIT_FUTURE_CONTEXT", "WAIT_CONTEXT"):
                pending_count += 1

            # ---- mes_sender：事件发送 ----
            event = temporal_result.get("event")
            # print(f"\nevent :{event}\n")
            # event: {'type': 'LADLE_PLACED', 'device': '出钢工位out_moniter', 'weight': 9.84, 'frame_idx': 2096,'time': datetime.datetime(2026, 8, 20, 8, 51, 9, 657713)}
            if event is not None:
                event_count += 1
                saver.register_event(event)

                if sender is None:
                    print(f"[SEND SKIP] {controller.event_to_json(event)}")
                else:
                    ok, err = sender.send_event(event, result=temporal_result)
                    if ok:
                        send_ok_count += 1
                    else:
                        send_fail_count += 1
                    # 打印发送状态 + event + 重量 + 时间
                    ev_type = event.get("type") if isinstance(event, dict) else getattr(event, "type", None)
                    weight = event.get("weight") if isinstance(event, dict) else getattr(event, "weight", None)
                    ev_time = event.get("time") if isinstance(event, dict) else getattr(event, "time", None)
                    ev_time_str = ev_time.strftime("%Y-%m-%d %H:%M:%S") if hasattr(ev_time, "strftime") else str(ev_time)
                    status = "OK" if ok else "FAIL({0})".format(err)
                    print(f"[SEND {status}] event={ev_type} weight={weight} time={ev_time_str}")

                # 可选：发送事件帧图片包
                if send_event_frames and save_event_images and sender is not None:
                    frames = [
                        {
                            "frame_idx": item["frame_idx"],
                            "image": item["image"],
                            "timestamp": time.time(),
                            "local_time_iso": "",
                        }
                        for item in saver.frame_buffer
                    ]
                    fok, ferr = sender.send_event_frames(event, frames=frames)
                    if not fok:
                        print(f"[FRAME SEND SKIP] {ferr}")

            # ---- 日志：仅打印程序运行成功的第一帧信息 ----
            if first_ok_frame is None and ocr_result.get("success"):
                first_ok_frame = frame_idx
                print(f"[{frame_idx:06d}] raw={ocr_result.get('raw')} "
                      f"value={ocr_result.get('value')} "
                      f"state={temporal_result.get('state')} "
                      f"trend={trend} "
                      f"time={elapsed:.1f}ms")

            processed += 1

            # ---- 流状态/重连检测：仅在发生重连时打印一次，并重连后 seq 清零 ----
            if stream_reader is not None:
                s = stream_reader.stats()
                cur_reconnects = int(s.get("reconnects", 0))
                if cur_reconnects != prev_reconnects:
                    prev_reconnects = cur_reconnects
                    seq_base = int(s.get("latest_seq", 0))  # 重连后 seq 从该基准重新开始计数
                    print(f"[RECONNECT] 第{cur_reconnects}次重连完成，seq已清零 "
                          f"(read_success={s['read_success']} read_fail={s['read_failures']} "
                          f"最大断流={s['max_gap_s']:.2f}s 最后错误={s['last_error'] or '-'})")

            # ---- 帧率控制（自适应：全功率用 full_fps，巡检由采样逻辑控制）----
            if adaptive_enabled:
                fps_limit = idle_fps if idle_mode else (full_fps if full_fps > 0 else process_fps)
            else:
                fps_limit = process_fps
            if fps_limit > 0 and not (adaptive_enabled and idle_mode):
                time.sleep(1.0 / fps_limit)

            # ---- FPS 统计窗口（每 fps_report_interval 秒打印一次并归零）----
            # window_frames += 1
            # if fps_report_interval > 0:
            #     now = time.perf_counter()
            #     if now - window_start >= fps_report_interval:
            #         fps = window_frames / max(now - window_start, 1e-6)
            #         print(f"[FPS] 最近 {fps_report_interval:.0f}s: {fps:.1f} fps，处理 {window_frames} 帧")
            #         window_frames = 0
            #         window_start = now

            # ---- 最大帧数 ----
            if max_frames > 0 and processed >= max_frames:
                stop_reason = "max_frames"
                break

    except KeyboardInterrupt:
        stop_reason = "keyboard_interrupt"
    finally:
        if saver is not None:
            saver.wait()  # 等待后台线程把事件图片全部保存完成，避免程序退出丢图
        if stream_reader is not None:
            stream_reader.stop()  # 停止后台读取线程并释放 VideoCapture
        if cap is not None:
            cap.release()
        if sender is not None:
            sender.close()
        if args.show:
            cv2.destroyAllWindows()

    # ========================================================
    # 5. 统计与收尾
    # ========================================================
    avg_time = total_time / processed if processed > 0 else 0
    print()
    print("=" * 60)
    print("流程结束")
    print("=" * 60)
    print(f"停止原因: {stop_reason}")
    if stream_reader is not None:
        s = stream_reader.stats()
        print(f"流读取器: 成功读取={s['read_success']} 读取失败={s['read_failures']} 重连={s['reconnects']} "
              f"最大断流={s['max_gap_s']:.2f}s 最后错误={s['last_error'] or '-'}")
    # print(f"处理帧数: {processed}")
    # print(f"OCR成功: {success_count}")
    # print(f"OCR失败: {fail_count}")
    # print(f"OCR异常: {abnormal_count}")
    # print(f"Pending等待: {pending_count}")
    # print(f"业务事件: {event_count}")
    # print(f"事件发送成功: {send_ok_count}")
    # print(f"事件发送失败: {send_fail_count}")
    # print(f"平均OCR耗时: {avg_time:.2f} ms")
    # print(f"YOLO检出目标: {yolo_det_count}")
    # print(f"YOLO未检出: {yolo_miss_count}")
    #
    # print()
    # print("事件历史:")
    # for event in controller.get_event_history():
    #     print(controller.event_to_json(event))
    #
    # print()
    # print("流程结束")


def json_summary(info):
    """将发送器配置摘要压缩为一行"""
    mes = info.get("mes", {})
    return (f"enabled={mes.get('enabled')} mode={mes.get('mode')} "
            f"exchange={mes.get('exchange')} routing_key={mes.get('routing_key')} "
            f"camera_id={mes.get('camera_id')}")


if __name__ == "__main__":
    main()

    '''
    D:/App/Minconda/envs/ocr/python.exe code/V9/runtime_moniter_read.py --source D:/Program/Yolo2OCR-EAF-Weighing-Display/Video/0-10.mp4 --fps 0 --no-send --show
    runtime_moniter_read.py --source rtsp://admin:ddgyy%40123@172.16.1.9/media/video1 --fps 0 --no-send --show
    '''