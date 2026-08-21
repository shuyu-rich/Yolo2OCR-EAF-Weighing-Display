"""
@file: runtime_moniter_read.py
@time: 2026/08/15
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
        debug_print:        是否逐帧打印调试信息

用法：
    python runtime_moniter_read.py
    python runtime_moniter_read.py --cfg ../config/ocr_config.yaml --source video.mp4
    python runtime_moniter_read.py --source "rtsp://user:pass@192.168.1.10:554/stream"
    python runtime_moniter_read.py --source cam:0
"""

import argparse
import os
import sys
import time

import cv2

from to_ocr import OCRProcessor
from send_rule import OCRResultController, EventImageSaver
from mes_sender import MESEventSender
from to_yolo import YOLOProcessor

DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", "ocr_config.yaml")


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


def open_capture(source):
    """打开视频/流，返回 (cap, source_desc)；失败返回 (None, desc)"""
    cap = cv2.VideoCapture(normalize_source(source))
    if cap is None or not cap.isOpened():
        return None, str(source)
    return cap, str(source)


def main():
    parser = argparse.ArgumentParser(description="EAF称重显示OCR完整流程运行时（视频/视频流输入）")
    parser.add_argument("--cfg", default=DEFAULT_CONFIG_PATH, help="配置文件路径（默认 code/config/ocr_config.yaml）")
    parser.add_argument("--source", default=None, help="覆盖 runtime.source：视频文件 / RTSP / 摄像头(cam:N)")
    parser.add_argument("--dir", default=None, help="覆盖 runtime.image_dir 的图片目录")
    parser.add_argument("--no-send", action="store_true", help="跳过 MES 发送（仅本地测试）")
    parser.add_argument("--max-frames", type=int, default=None, help="覆盖 runtime.max_frames（0 表示不限）")
    parser.add_argument("--fps", type=float, default=None, help="覆盖 runtime.fps（0 表示不限制帧率）")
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
    debug_print = bool(runtime_cfg.get("debug_print", True))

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
    image_files = []
    if source:
        cap, desc = open_capture(source)
        if cap is None:
            print(f"[ERROR] 无法打开视频/视频流: {desc}")
            return
        print(f"输入源: {desc}")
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

    # 帧率限制
    frame_interval = 1.0 / process_fps if process_fps > 0 else 0.0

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
    yolo_det_count = 0
    yolo_miss_count = 0

    # ========================================================
    # 4. 逐帧处理：to_ocr -> send_rule -> mes_sender
    # ========================================================
    try:
        while True:
            # ---- 获取一帧 ----
            if source_mode == "video":
                ret, image = cap.read()
                if not ret:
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
            if event is not None:
                event_count += 1
                saver.register_event(event)

                if sender is None:
                    print(f"[SEND SKIP] {controller.event_to_json(event)}")
                else:
                    ok, err = sender.send_event(event, result=temporal_result)
                    if ok:
                        send_ok_count += 1
                        print(f"[SEND OK] {controller.event_to_json(event)}")
                    else:
                        send_fail_count += 1
                        print(f"[SEND FAIL] {controller.event_to_json(event)} error={err}")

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

            # ---- 调试输出 ----
            if debug_print:
                status = ""
                if not temporal_result.get("valid"):
                    status = f" [PENDING:{reason}]"
                print(f"[{frame_idx:06d}] raw={ocr_result.get('raw')} "
                      f"value={ocr_result.get('value')} "
                      f"state={temporal_result.get('state')} "
                      f"trend={trend} "
                      f"time={elapsed:.1f}ms{status}")

            processed += 1

            # ---- 帧率控制 ----
            if frame_interval > 0:
                time.sleep(frame_interval)

            # ---- 最大帧数 ----
            if max_frames > 0 and processed >= max_frames:
                stop_reason = "max_frames"
                break

    except KeyboardInterrupt:
        stop_reason = "keyboard_interrupt"
    finally:
        if cap is not None:
            cap.release()
        if sender is not None:
            sender.close()

    # ========================================================
    # 5. 统计与收尾
    # ========================================================
    avg_time = total_time / processed if processed > 0 else 0
    print()
    print("=" * 60)
    print("流程结束")
    print("=" * 60)
    print(f"停止原因: {stop_reason}")
    print(f"处理帧数: {processed}")
    print(f"OCR成功: {success_count}")
    print(f"OCR失败: {fail_count}")
    print(f"OCR异常: {abnormal_count}")
    print(f"Pending等待: {pending_count}")
    print(f"业务事件: {event_count}")
    print(f"事件发送成功: {send_ok_count}")
    print(f"事件发送失败: {send_fail_count}")
    print(f"平均OCR耗时: {avg_time:.2f} ms")
    print(f"YOLO检出目标: {yolo_det_count}")
    print(f"YOLO未检出: {yolo_miss_count}")

    print()
    print("事件历史:")
    for event in controller.get_event_history():
        print(controller.event_to_json(event))

    print()
    print("流程结束")


def json_summary(info):
    """将发送器配置摘要压缩为一行"""
    mes = info.get("mes", {})
    return (f"enabled={mes.get('enabled')} mode={mes.get('mode')} "
            f"exchange={mes.get('exchange')} routing_key={mes.get('routing_key')} "
            f"camera_id={mes.get('camera_id')}")


if __name__ == "__main__":
    main()