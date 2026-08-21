import os
import re
import cv2
import time
import yaml
import json
import onnxruntime as ort
from datetime import datetime
from collections import deque
from rapidocr_onnxruntime import RapidOCR

CONFIG_PATH = "../config/ocr_config.yaml"


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config or {}


class OCRProcessor:
    def __init__(self, config_path):
        self.config = load_config(config_path)
        ocr_cfg = self.config.get("ocr", {})
        self.rec_model_path = ocr_cfg.get("rec_model_path")
        self.use_det = ocr_cfg.get("use_det", False)
        self.use_cls = ocr_cfg.get("use_cls", False)
        self.decimal_places = ocr_cfg.get("decimal_places", 2)
        self.max_digits = ocr_cfg.get("max_digits", 4)
        correction_cfg = self.config.get("ocr_correction", {})
        self.replace_map = correction_cfg.get("replace", {})
        self.allow_long_decimal = correction_cfg.get("allow_long_decimal", True)
        self.engine = RapidOCR(use_det=self.use_det, use_cls=self.use_cls, rec_model_path=self.rec_model_path)

    @staticmethod
    def extract_text(result):
        if result is None:
            return ""
        try:
            if len(result) == 0:
                return ""
            first = result[0]
            if isinstance(first, (list, tuple)):
                if len(first) > 0:
                    return str(first[0]).strip()
            elif isinstance(first, str):
                return first.strip()
        except Exception:
            return ""
        return ""

    def check(self, result):
        if result is None:
            return None
        result = str(result).strip()
        if not result:
            return None
        result = result.replace(" ", "").replace("　", "")
        for old, new in self.replace_map.items():
            result = result.replace(old, new)
        result = re.sub(r"[^0-9.\-]", "", result)
        if not result:
            return None
        if result.count("-") > 1:
            return None
        if "-" in result and not result.startswith("-"):
            return None
        if result.count(".") > 1:
            return None
        digits = result.replace(".", "").replace("-", "")
        if not digits:
            return None
        if len(digits) > self.max_digits:
            return None
        if "." in result:
            negative = result.startswith("-")
            number = result[1:] if negative else result
            integer_part, decimal_part = number.split(".")
            if integer_part == "":
                integer_part = "0"
            if len(decimal_part) > self.decimal_places:
                if not self.allow_long_decimal:
                    return None
                return result
            if len(decimal_part) < self.decimal_places:
                decimal_part += "0" * (self.decimal_places - len(decimal_part))
            result = integer_part + "." + decimal_part
            if negative:
                result = "-" + result
        else:
            negative = result.startswith("-")
            number = result[1:] if negative else result
            if len(number) == 1:
                number = "00" + number
            elif len(number) == 2:
                number = "0" + number
            number = number[:-2] + "." + number[-2:]
            result = "-" + number if negative else number
        try:
            value = float(result)
        except ValueError:
            return None
        return f"{value:.{self.decimal_places}f}"

    def predict(self, image):
        if image is None:
            return {"raw": "", "value": None, "success": False}
        start_time = time.perf_counter()
        try:
            result, _ = self.engine(image)
        except Exception as e:
            return {"raw": "", "value": None, "success": False, "error": str(e)}
        raw_text = self.extract_text(result)
        checked_value = self.check(raw_text)
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        return {"raw": raw_text, "value": checked_value, "success": checked_value is not None, "elapsed_ms": elapsed_ms}


class OCRResultController:
    EMPTY = "EMPTY"
    LADLE_PLACED = "LADLE_PLACED"
    POURING = "POURING"

    def __init__(self, config):
        self.config = config
        temporal = config.get("temporal", {})
        self.history_size = temporal.get("history_size", 10)
        self.trend_points = temporal.get("trend_points", 3)
        self.stable_frames = temporal.get("stable_frames", 3)
        self.stable_tolerance = temporal.get("stable_tolerance", 0.15)
        self.max_jump = temporal.get("max_jump", 3.0)
        self.abnormal_check = temporal.get("abnormal_check", True)
        value_cfg = config.get("value", {})
        self.min_value = value_cfg.get("min", -10.0)
        self.max_value = value_cfg.get("max", 30.0)
        rules = config.get("rules", {})
        ladle_cfg = rules.get("ladle_placed", {})
        self.ladle_enabled = ladle_cfg.get("enabled", True)
        self.ladle_target = ladle_cfg.get("target", 9.88)
        self.ladle_tolerance = ladle_cfg.get("tolerance", 1.0)
        pouring_cfg = rules.get("pouring", {})
        self.pouring_enabled = pouring_cfg.get("enabled", True)
        self.pouring_target = pouring_cfg.get("target", 15.78)
        self.pouring_tolerance = pouring_cfg.get("tolerance", 1.0)
        removed_cfg = rules.get("removed", {})
        self.removed_enabled = removed_cfg.get("enabled", True)
        self.empty_threshold = removed_cfg.get("empty_threshold", 0.0)
        self.reset()

    def reset(self):
        self.history = deque(maxlen=self.history_size)
        self.state = self.EMPTY
        self.last_value = None
        self.candidate_state = None
        self.candidate_count = 0
        self.last_event_type = None
        self.last_event_time = 0

    def is_stable(self):
        if len(self.history) < self.trend_points:
            return False
        values = list(self.history)[-self.trend_points:]
        return max(values) - min(values) <= self.stable_tolerance

    def is_increasing(self):
        if len(self.history) < self.trend_points:
            return False
        values = list(self.history)[-self.trend_points:]
        return all(values[i] >= values[i - 1] for i in range(1, len(values)))

    def is_decreasing(self):
        if len(self.history) < self.trend_points:
            return False
        values = list(self.history)[-self.trend_points:]
        return all(values[i] <= values[i - 1] for i in range(1, len(values)))

    def is_abnormal(self, value):
        if not self.abnormal_check or self.last_value is None:
            return False
        return abs(value - self.last_value) > self.max_jump

    def detect_state(self, value):
        if self.removed_enabled and value <= self.empty_threshold:
            return self.EMPTY
        if self.ladle_enabled and abs(value - self.ladle_target) <= self.ladle_tolerance:
            return self.LADLE_PLACED
        if self.pouring_enabled and abs(value - self.pouring_target) <= self.pouring_tolerance:
            return self.POURING
        return None

    def confirm_state(self, candidate):
        if candidate is None:
            self.candidate_state = None
            self.candidate_count = 0
            return False
        if candidate == self.state:
            self.candidate_state = None
            self.candidate_count = 0
            return False
        if candidate == self.candidate_state:
            self.candidate_count += 1
        else:
            self.candidate_state = candidate
            self.candidate_count = 1
        if self.candidate_count >= self.stable_frames:
            old_state = self.state
            self.state = candidate
            self.candidate_state = None
            self.candidate_count = 0
            return old_state
        return False

    @staticmethod
    def get_event_type(old_state, new_state):
        if old_state == "EMPTY" and new_state == "LADLE_PLACED":
            return "LADLE_PLACED"
        if old_state == "LADLE_PLACED" and new_state == "POURING":
            return "POURING"
        if old_state == "POURING" and new_state == "EMPTY":
            return "REMOVED"
        if old_state == "LADLE_PLACED" and new_state == "EMPTY":
            return "REMOVED"
        return None

    def update(self, value, frame_idx):
        try:
            value = float(value)
        except (ValueError, TypeError):
            return {"valid": False, "event": None, "trend": "OCR_FAIL"}
        if value < self.min_value or value > self.max_value:
            return {"valid": False, "event": None, "trend": "OUT_OF_RANGE"}
        if self.is_abnormal(value):
            return {"valid": False, "event": None, "trend": "OCR_ABNORMAL", "value": value, "frame_idx": frame_idx}
        self.history.append(value)
        if self.is_stable():
            trend = "STABLE"
        elif self.is_increasing():
            trend = "INCREASE"
        elif self.is_decreasing():
            trend = "DECREASE"
        else:
            trend = "NORMAL"
        candidate = self.detect_state(value)
        old_state = self.confirm_state(candidate)
        event = None
        if old_state is not False:
            event_type = self.get_event_type(old_state, self.state)
            if event_type is not None:
                event = {"type": event_type, "weight": round(value, 2), "frame_idx": frame_idx, "time": datetime.now()}
        self.last_value = value
        return {"valid": True, "value": value, "trend": trend, "state": self.state, "event": event, "frame_idx": frame_idx}


class EventImageSaver:
    def __init__(self, config):
        image_cfg = config.get("image_save", {})
        self.normal_enabled = image_cfg.get("enabled", False)
        self.event_enabled = image_cfg.get("event_enabled", True)
        self.output_dir = image_cfg.get("output_dir", "./result/ocr")
        self.event_dir = image_cfg.get("event_dir", "./result/events")
        self.before_frames = image_cfg.get("before_frames", 2)
        self.after_frames = image_cfg.get("after_frames", 2)
        self.draw_result = image_cfg.get("draw_result", True)
        self.resize_scale = image_cfg.get("resize_scale", 5.0)
        self.frame_buffer = deque(maxlen=self.before_frames + 1)
        self.pending_events = []
        if self.normal_enabled:
            os.makedirs(self.output_dir, exist_ok=True)
        if self.event_enabled:
            os.makedirs(self.event_dir, exist_ok=True)

    def add_frame(self, frame_idx, image, ocr_result=None):
        if image is None:
            return
        self.frame_buffer.append({"frame_idx": frame_idx, "image": image.copy(), "ocr": ocr_result})
        self._check_pending_events()

    def register_event(self, event):
        if not self.event_enabled or event is None:
            return
        self.pending_events.append({"event": event, "event_frame": event["frame_idx"]})
        self._check_pending_events()

    def _check_pending_events(self):
        if not self.pending_events:
            return
        current_frame = self.frame_buffer[-1]["frame_idx"] if self.frame_buffer else -1
        finished = []
        for pending in self.pending_events:
            event_frame = pending["event_frame"]
            if current_frame < event_frame + self.after_frames:
                continue
            self._save_event(pending["event"])
            finished.append(pending)
        for item in finished:
            self.pending_events.remove(item)

    def _save_event(self, event):
        event_frame = event["frame_idx"]
        event_type = event["type"]
        event_dir = os.path.join(self.event_dir, f"{event_frame:08d}_{event_type}")
        os.makedirs(event_dir, exist_ok=True)
        start_frame = event_frame - self.before_frames
        end_frame = event_frame + self.after_frames
        selected = [item for item in self.frame_buffer if start_frame <= item["frame_idx"] <= end_frame]
        for item in selected:
            frame_idx = item["frame_idx"]
            image = item["image"].copy()
            w, h = image.shape[:2]
            image = cv2.resize(image, (h * 10, w * 10))
            ocr = item.get("ocr")
            if self.draw_result and ocr:
                text = ocr.get("value") or ocr.get("raw") or ""
                cv2.putText(image, str(text), (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
            path = os.path.join(event_dir, f"{frame_idx:08d}.jpg")
            cv2.imwrite(path, image)
        print(f"[EVENT IMAGE] {event_type} frame={event_frame} saved={len(selected)}/5")


def save_normal_image(image, image_file, ocr_result, saver):
    display = image.copy()
    w, h = display.shape[:2]
    display = cv2.resize(display, (h * 10, w * 10))
    text = ocr_result.get("value") or ocr_result.get("raw") or "None"
    if saver.draw_result:
        cv2.putText(display, str(text), (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
    if saver.resize_scale != 1:
        h, w = display.shape[:2]
        display = cv2.resize(display, (int(w * saver.resize_scale), int(h * saver.resize_scale)), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(os.path.join(saver.output_dir, image_file), display)


def create_json(event, config):
    device_name = config["device"]["name"]
    send_cfg = config["send"]
    fields = send_cfg["fields"]
    time_format = send_cfg.get("time_format", "%Y-%m-%d %H:%M:%S.%f")
    time_digits = send_cfg.get("time_digits", 3)
    decimal_places = send_cfg.get("decimal_places", 2)
    timestamp = datetime.now().strftime(time_format)
    if "." in timestamp:
        timestamp = timestamp.split(".")[0] + "." + timestamp.split(".")[1][:time_digits]
    data = {
        fields["device"]: device_name,
        fields["weight"]: round(float(event["weight"]), decimal_places),
        fields["time"]: timestamp
    }
    return json.dumps(data, ensure_ascii=False)


def ocr_images(imgs_path, config_path=CONFIG_PATH):
    config = load_config(config_path)
    ocr = OCRProcessor(config_path)
    controller = OCRResultController(config)
    saver = EventImageSaver(config)

    image_files = sorted([f for f in os.listdir(imgs_path) if f.lower().endswith(tuple(config["ocr"]["valid_extensions"]))])
    total = len(image_files)
    if total == 0:
        print("没有找到图片")
        return

    print(f"OCR开始，共 {total} 张")
    providers = ort.get_available_providers()
    print(f"ONNX: {'CUDA' if 'CUDAExecutionProvider' in providers else 'CPU'}")

    success = 0
    failed = 0
    abnormal = 0
    events = 0
    total_time = 0

    for index, image_file in enumerate(image_files):
        frame_idx = index
        image_path = os.path.join(imgs_path, image_file)
        image = cv2.imread(image_path)
        if image is None:
            failed += 1
            continue

        start = time.perf_counter()
        ocr_result = ocr.predict(image)
        elapsed = (time.perf_counter() - start) * 1000
        total_time += elapsed

        if ocr_result["success"]:
            success += 1
            temporal_result = controller.update(ocr_result["value"], frame_idx)
        else:
            failed += 1
            temporal_result = {"valid": False, "event": None, "trend": "OCR_FAIL"}

        saver.add_frame(frame_idx, image, ocr_result)

        if temporal_result["trend"] == "OCR_ABNORMAL":
            abnormal += 1

        event = temporal_result.get("event")
        if event is not None:
            events += 1
            saver.register_event(event)
            send_json = create_json(event, config)
            print(f"[SEND] {send_json}")

        if saver.normal_enabled:
            save_normal_image(image, image_file, ocr_result, saver)

        if config.get("debug", {}).get("print_ocr", False):
            print(f"[{index + 1}/{total}] {ocr_result.get('value')} {elapsed:.1f}ms")

    avg_time = total_time / total if total > 0 else 0
    print(f"OCR完成 | 总数={total} 成功={success} 失败={failed} 异常={abnormal} 事件={events} 平均={avg_time:.1f}ms")


if __name__ == "__main__":
    ocr_images("../../datasets/ocr_images", CONFIG_PATH)




# """
# @file: to_ocr.py 使用版本
# @time: 2026/08/11
# @desc: OCR识别 + 后处理
# """
# import os
# import re
# import cv2
# import time
# import onnxruntime as ort
# from rapidocr_onnxruntime import RapidOCR
#
# # ============================================================
# # 配置
# # ============================================================
# REC_MODEL_PATH = (r"D:/App/Minconda/envs/ocr/Lib/site-packages/rapidocr_onnxruntime/models/ch_PP-OCRv4_rec_infer.onnx")
# VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
#
#
# # ============================================================
# # 1. 单帧 OCR 后处理
# # ============================================================
# def check(result):
#     """
#     OCR 单帧结果处理，主要处理：Q->0, S->5, ·->., 删除中文字符
#     数字格式：1578->15.78, 1400->14.00, 5->0.05, 1.128->暂时保留给时序模块
#     """
#     if result is None:
#         return None
#     result = str(result).strip()
#     if not result:
#         return None
#     # 删除空格
#     result = result.replace(" ", "").replace("　", "")
#     # OCR 常见字符纠错
#     result = result.replace("Q", "0").replace("q", "0")
#     result = result.replace("S", "5").replace("s", "5")
#     result = result.replace("·", ".").replace("．", ".").replace(",", ".")
#     result = result.replace("－", "-").replace("—", "-").replace("−", "-")
#     # 删除中文和其它非法字符（皖12.22 -> 12.22）
#     result = re.sub(r"[^0-9.\-]", "", result)
#     if not result:
#         return None
#     # 负号检查
#     if result.count("-") > 1:
#         return None
#     if "-" in result and not result.startswith("-"):
#         return None
#     # 小数点检查
#     if result.count(".") > 1:
#         return None
#     # 数字数量
#     digits = result.replace(".", "").replace("-", "")
#     if not digits:
#         return None
#     # 超过4位数字直接认为异常（91400, 41444 -> None）
#     if len(digits) > 4:
#         return None
#     # 已经有小数点
#     if "." in result:
#         negative = result.startswith("-")
#         number = result[1:] if negative else result
#         integer_part, decimal_part = number.split(".")
#         if integer_part == "":
#             integer_part = "0"
#         # 1.128 暂时保留，交给时序模块判断
#         if len(decimal_part) > 2:
#             return result
#         if len(decimal_part) == 1:
#             decimal_part += "0"
#         result = integer_part + "." + decimal_part
#         if negative:
#             result = "-" + result
#     # 没有小数点（1578->15.78, 1400->14.00, 5->0.05）
#     else:
#         negative = result.startswith("-")
#         number = result[1:] if negative else result
#         if len(number) == 1:
#             number = "00" + number
#         elif len(number) == 2:
#             number = "0" + number
#         number = number[:-2] + "." + number[-2:]
#         result = "-" + number if negative else number
#     # 最终转换
#     try:
#         value = float(result)
#     except ValueError:
#         return None
#     return f"{value:.2f}"
#
#
# # ============================================================
# # 2. 提取 RapidOCR 原始文字
# # ============================================================
# def extract_text(result):
#     if result is None:
#         return ""
#     try:
#         if len(result) == 0:
#             return ""
#         first = result[0]
#         if isinstance(first, (list, tuple)):
#             if len(first) > 0:
#                 return str(first[0]).strip()
#         elif isinstance(first, str):
#             return first.strip()
#     except Exception as e:
#         print(f"OCR结果解析失败: {e}")
#     return ""
#
#
# # ============================================================
# # 3. 单张图片 OCR
# # ============================================================
# def ocr_image(engine, image):
#     if image is None:
#         return "", None
#     try:
#         result, _ = engine(image)
#     except Exception as e:
#         print(f"OCR推理失败: {e}")
#         return "", None
#     raw_text = extract_text(result)
#     checked_value = check(raw_text)
#     return raw_text, checked_value
#
#
# # ============================================================
# # 4. 批量测试图片
# # ============================================================
# def ocr_images(imgs_path, save_path):
#     # 创建输出目录
#     os.makedirs(save_path, exist_ok=True)
#     # 检查 ONNX Runtime
#     print("=" * 70)
#     print("ONNX Runtime Provider")
#     print("=" * 70)
#     providers = ort.get_available_providers()
#     print("可用提供者:", providers)
#     if "CUDAExecutionProvider" in providers:
#         print("✓ CUDAExecutionProvider 可用")
#     else:
#         print("⚠ 未检测到 CUDAExecutionProvider")
#     print()
#     # 初始化 OCR
#     print("=" * 70)
#     print("加载 OCR 模型")
#     print("=" * 70)
#     engine = RapidOCR(use_det=False, use_cls=False, rec_model_path=REC_MODEL_PATH)
#     print("OCR 模型加载完成")
#     # 获取图片
#     image_files = sorted([f for f in os.listdir(imgs_path) if f.lower().endswith(VALID_EXTENSIONS)])
#     total = len(image_files)
#     print()
#     print(f"共找到 {total} 张图片")
#     if total == 0:
#         print("没有找到图片")
#         return
#     # 统计
#     success_count = 0
#     fail_count = 0
#     total_time = 0
#     # 开始识别
#     print()
#     print("=" * 70)
#     print("开始 OCR")
#     print("=" * 70)
#     for index, image_file in enumerate(image_files):
#         image_path = os.path.join(imgs_path, image_file)
#         image = cv2.imread(image_path)
#         if image is None:
#             print(f"[{index + 1}/{total}] 读取失败：{image_file}")
#             fail_count += 1
#             continue
#         start_time = time.time()
#         raw_text, checked_value = ocr_image(engine, image)
#         elapsed = time.time() - start_time
#         total_time += elapsed
#         if checked_value is not None:
#             success_count += 1
#         else:
#             fail_count += 1
#         raw_display = raw_text if raw_text else "None"
#         checked_display = checked_value if checked_value is not None else "None"
#         print(f"[{index + 1:03d}/{total}] {image_file:<25} RAW={raw_display:<10} CHECK={checked_display:<10} time={elapsed * 1000:.1f}ms")
#         # 在图片上绘制结果
#         display_image = image.copy()
#         h, w = display_image.shape[:2]
#         display_image = cv2.resize(display_image, (h * 10, w * 10))
#         cv2.putText(display_image, f"{raw_display}", (0, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2, cv2.LINE_AA)
#         cv2.putText(display_image, f"{checked_display}", (0, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
#         # 保存
#         output_path = os.path.join(save_path, image_file)
#         if not cv2.imwrite(output_path, display_image):
#             print(f"⚠ 保存失败：{output_path}")
#         # 显示
#         h, w = display_image.shape[:2]
#         scale = min(1000 / w, 800 / h, 1.0)
#         if scale < 1:
#             display_image = cv2.resize(display_image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
#         cv2.imshow("OCR Test", display_image)
#         if (cv2.waitKey(1) & 0xFF) == ord("q"):
#             print("\n用户退出测试")
#             break
#     cv2.destroyAllWindows()
#     # 统计
#     processed = success_count + fail_count
#     avg_time = total_time / processed if processed > 0 else 0
#     print()
#     print("=" * 70)
#     print("OCR测试完成")
#     print("=" * 70)
#     print(f"总图片数：{total}")
#     print(f"成功识别：{success_count}")
#     print(f"识别失败：{fail_count}")
#     print(f"平均耗时：{avg_time * 1000:.2f} ms")
#     print(f"结果目录：{os.path.abspath(save_path)}")
#     print("=" * 70)
#
#
#
# # ============================================================
# # main
# # ============================================================
# if __name__ == "__main__":
#     im_path = "../datasets/ocr_images"
#     out_path = "./post-processing_result"
#     ocr_images(im_path, out_path)