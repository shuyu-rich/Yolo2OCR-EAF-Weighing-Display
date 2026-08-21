"""
@file: send_rule.py
@time: 2026/08/11
@desc:
OCR时序判断 + 业务状态机 + 发送规则 + 事件图片保存
"""

import os
import json
import time
import cv2
import yaml
from datetime import datetime
from collections import deque


# ============================================================
# 配置加载
# ============================================================

def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# ============================================================
# OCRResultController
# ============================================================

class OCRResultController:
    """
    OCR结果控制器

    功能：
    1. OCR结果有效性判断
    2. 前后文时序判断（新增pending机制）
    3. OCR孤立异常值过滤
    4. 跳帧容忍
    5. 稳定值判断
    6. 业务状态判断
    7. 事件发送
    8. event_history保存

    重要：
    当前帧出现异常值时，不立即判定。
    先进入 pending，等待后续有效OCR结果，
    使用"前文 + 当前 + 后文"进行判断。
    """

    # =========================================================
    # 状态
    # =========================================================
    EMPTY = "EMPTY"
    LADLE_PLACED = "LADLE_PLACED"
    POURING = "POURING"

    # =========================================================
    # 趋势
    # =========================================================
    NORMAL_INCREASE = "NORMAL_INCREASE"
    NORMAL_STABLE = "NORMAL_STABLE"
    NORMAL_DECREASE = "NORMAL_DECREASE"
    OCR_ABNORMAL = "OCR_ABNORMAL"
    EMPTY_VALUE = "EMPTY_VALUE"
    UNKNOWN = "UNKNOWN"

    def __init__(self, config_path):
        self.config = load_config(config_path)
        self._load_config()
        self.reset()

    # =========================================================
    # 配置加载
    # =========================================================

    def _load_config(self):
        # ---- device ----
        device_cfg = self.config.get("device", {})
        self.device_name = device_cfg.get("name", "出钢工位秤")

        # ---- OCR / 数值 ----
        ocr_cfg = self.config.get("ocr", {})
        self.decimal_places = ocr_cfg.get("decimal_places", 2)
        self.min_weight = ocr_cfg.get("min_weight", -10.0)
        self.max_weight = ocr_cfg.get("max_weight", 30.0)

        # ---- temporal ----
        temporal_cfg = self.config.get("temporal", {})
        self.history_size = temporal_cfg.get("history_size", 10)
        self.trend_points = temporal_cfg.get("trend_points", 3)
        self.stable_frames = temporal_cfg.get("stable_frames", 3)
        self.stable_tolerance = temporal_cfg.get("stable_tolerance", 0.15)
        self.max_jump = temporal_cfg.get("max_jump", 3.0)

        # ---- temporal_context (新增) ----
        context_cfg = self.config.get("temporal_context", {})
        self.context_enabled = context_cfg.get("enabled", True)
        self.pending_max_frames = context_cfg.get("pending_max_frames", 3)
        self.context_before_points = context_cfg.get("before_points", 3)
        self.context_after_points = context_cfg.get("after_points", 2)
        self.context_tolerance = context_cfg.get("tolerance", 0.30)
        self.context_max_deviation = context_cfg.get("max_deviation", 3.0)

        # ---- rules ----
        rules_cfg = self.config.get("rules", {})
        ladle_cfg = rules_cfg.get("ladle_placed", {})
        self.ladle_enabled = ladle_cfg.get("enabled", True)
        self.ladle_target = ladle_cfg.get("target", 9.88)
        self.ladle_tolerance = ladle_cfg.get("tolerance", 1.0)

        pouring_cfg = rules_cfg.get("pouring", {})
        self.pouring_enabled = pouring_cfg.get("enabled", True)
        self.pouring_target = pouring_cfg.get("target", 15.78)
        self.pouring_tolerance = pouring_cfg.get("tolerance", 1.0)

        removed_cfg = rules_cfg.get("removed", {})
        self.removed_enabled = removed_cfg.get("enabled", True)
        self.empty_threshold = removed_cfg.get("empty_threshold", 0.0)

        # ---- send ----
        send_cfg = self.config.get("send", {})
        self.send_enabled = send_cfg.get("enabled", True)
        self.allow_duplicate = send_cfg.get("allow_duplicate", False)
        self.min_send_interval = send_cfg.get("min_interval", 1.0)

        # ---- json ----
        json_cfg = self.config.get("json", {})
        self.time_format = json_cfg.get("time_format", "%Y-%m-%d %H:%M:%S.%f")
        self.time_digits = json_cfg.get("time_digits", 3)
        self.ensure_ascii = json_cfg.get("ensure_ascii", False)

        # ---- history ----
        history_cfg = self.config.get("history", {})
        self.event_history_size = history_cfg.get("event_history_size", 1000)
        self.error_history_size = history_cfg.get("error_history_size", 1000)

        # ---- debug ----
        debug_cfg = self.config.get("debug", {})
        self.debug_enabled = debug_cfg.get("enabled", True)
        self.print_ocr = debug_cfg.get("print_ocr", False)
        self.print_event = debug_cfg.get("print_event", True)

    # =========================================================
    # Reset
    # =========================================================

    def reset(self):
        self.history = deque(maxlen=self.history_size)
        self.state = self.EMPTY
        self.last_value = None
        self.last_value_time = None
        self.candidate_state = None
        self.candidate_count = 0
        self.last_event_type = None
        self.last_event_time = 0
        self.stable_value = None
        self.event_history = []
        self.error_history = []

        # =====================================================
        # 新增：pending等待确认的异常值
        # =====================================================
        self.pending_value = None
        self.pending_frame_idx = None
        self.pending_count = 0

    # =========================================================
    # 基础判断
    # =========================================================

    def is_empty(self, value):
        return value <= self.empty_threshold

    def is_ladle_weight(self, value):
        if not self.ladle_enabled:
            return False
        return abs(value - self.ladle_target) <= self.ladle_tolerance

    def is_pouring_weight(self, value):
        if not self.pouring_enabled:
            return False
        return abs(value - self.pouring_target) <= self.pouring_tolerance

    # =========================================================
    # 趋势判断
    # =========================================================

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

    def get_trend(self):
        if self.is_stable():
            return self.NORMAL_STABLE
        if self.is_increasing():
            return self.NORMAL_INCREASE
        if self.is_decreasing():
            return self.NORMAL_DECREASE
        return self.UNKNOWN

    # =========================================================
    # 前文趋势（新增）
    # =========================================================

    def get_before_trend(self):
        if len(self.history) < self.context_before_points:
            return self.UNKNOWN

        values = list(self.history)[-self.context_before_points:]
        increasing = all(values[i] >= values[i - 1] for i in range(1, len(values)))
        decreasing = all(values[i] <= values[i - 1] for i in range(1, len(values)))
        stable = max(values) - min(values) <= self.context_tolerance

        if stable:
            return self.NORMAL_STABLE
        if increasing:
            return self.NORMAL_INCREASE
        if decreasing:
            return self.NORMAL_DECREASE
        return self.UNKNOWN

    # =========================================================
    # 上下文异常判断（新增核心方法）
    # =========================================================

    def is_context_abnormal(self, candidate, after_values):
        """
        判断 candidate 是否是孤立异常值

        前文趋势 -> candidate -> 后文趋势
        如果 candidate 偏离前后文趋势，则为异常
        """
        if not self.context_enabled:
            return False
        if len(self.history) < self.context_before_points:
            return False
        if len(after_values) < self.context_after_points:
            return False

        before_values = list(self.history)[-self.context_before_points:]
        before_trend = self.get_before_trend()

        # ---- 前文递增 ----
        if before_trend == self.NORMAL_INCREASE:
            after_normal = all(after_values[i] >= after_values[i - 1] for i in range(1, len(after_values)))
            if not after_normal:
                return False
            last_before = before_values[-1]
            if candidate < last_before:
                return True
            first_after = after_values[0]
            if candidate - first_after > self.context_max_deviation:
                return True

        # ---- 前文递减 ----
        elif before_trend == self.NORMAL_DECREASE:
            after_normal = all(after_values[i] <= after_values[i - 1] for i in range(1, len(after_values)))
            if not after_normal:
                return False
            last_before = before_values[-1]
            if candidate > last_before:
                return True
            first_after = after_values[0]
            if first_after - candidate > self.context_max_deviation:
                return True

        # ---- 前文稳定 ----
        elif before_trend == self.NORMAL_STABLE:
            center = sum(before_values) / len(before_values)
            after_center = sum(after_values) / len(after_values)
            if abs(center - after_center) <= self.context_tolerance:
                if abs(candidate - center) > self.context_max_deviation:
                    return True

        return False

    # =========================================================
    # 分类趋势
    # =========================================================

    def classify_trend(self, value):
        if self.is_empty(value):
            return self.EMPTY_VALUE
        if self.is_stable():
            return self.NORMAL_STABLE
        if self.is_increasing():
            return self.NORMAL_INCREASE
        if self.is_decreasing():
            return self.NORMAL_DECREASE
        return self.UNKNOWN

    # =========================================================
    # 状态检测
    # =========================================================

    def detect_state(self, value):
        if self.removed_enabled and self.is_empty(value):
            return self.EMPTY
        if self.is_ladle_weight(value):
            return self.LADLE_PLACED
        if self.is_pouring_weight(value):
            return self.POURING
        return None

    # =========================================================
    # 连续帧状态确认
    # =========================================================

    def confirm_state(self, candidate):
        if candidate is None:
            self.candidate_state = None
            self.candidate_count = 0
            return None

        if candidate == self.state:
            self.candidate_state = None
            self.candidate_count = 0
            return None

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

        return None

    # =========================================================
    # 事件类型
    # =========================================================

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

    # =========================================================
    # 创建事件
    # =========================================================

    def create_event(self, event_type, value, frame_idx):
        return {
            "type": event_type,
            "device": self.device_name,
            "weight": round(float(value), self.decimal_places),
            "frame_idx": frame_idx,
            "time": datetime.now()
        }

    # =========================================================
    # 保存事件历史
    # =========================================================

    def save_event_history(self, event):
        self.event_history.append(event)
        if len(self.event_history) > self.event_history_size:
            self.event_history.pop(0)

    # =========================================================
    # 保存OCR异常
    # =========================================================

    def save_error(self, value, reason, frame_idx):
        self.error_history.append({
            "value": value,
            "last_value": self.last_value,
            "reason": reason,
            "frame_idx": frame_idx,
            "time": datetime.now()
        })
        if len(self.error_history) > self.error_history_size:
            self.error_history.pop(0)

    # =========================================================
    # 是否允许发送
    # =========================================================

    def can_send(self, event):
        if not self.send_enabled:
            return False
        now = time.time()
        if now - self.last_event_time < self.min_send_interval:
            return False
        if not self.allow_duplicate and self.last_event_type == event["type"]:
            return False
        return True

    # =========================================================
    # 真正接受值（新增）
    # =========================================================

    def _accept_value(self, value, frame_idx):
        """将值加入正常时序历史"""
        self.history.append(value)
        trend = self.classify_trend(value)
        if trend == self.NORMAL_STABLE:
            self.stable_value = value

        self.last_value = value
        self.last_value_time = time.time()

        # 状态判断
        candidate = self.detect_state(value)
        old_state = self.confirm_state(candidate)
        event = None

        if old_state is not None:
            event_type = self.get_event_type(old_state, self.state)
            if event_type:
                event = self.create_event(event_type, value, frame_idx)
                if self.can_send(event):
                    self.last_event_type = event_type
                    self.last_event_time = time.time()
                    self.save_event_history(event)

        return trend, event

    # =========================================================
    # 构建返回结果（新增）
    # =========================================================

    def _build_result(self, valid, value, trend, event, reason, frame_idx):
        return {
            "valid": valid,
            "value": value,
            "stable_value": self.stable_value,
            "state": self.state,
            "trend": trend,
            "event": event,
            "send": event is not None,
            "reason": reason,
            "frame_idx": frame_idx
        }

    # =========================================================
    # 核心 update（重写）
    # =========================================================

    def update(self, value, frame_idx):
        # ---- 转换 ----
        try:
            current = float(value)
        except (ValueError, TypeError):
            return self._build_result(False, None, "OCR_FAIL", None, "OCR_FAIL", frame_idx)

        current = round(current, self.decimal_places)

        # ---- 范围检查 ----
        if current < self.min_weight or current > self.max_weight:
            self.save_error(current, "OUT_OF_RANGE", frame_idx)
            return self._build_result(False, current, self.OCR_ABNORMAL, None, "OUT_OF_RANGE", frame_idx)

        # ---- 第一个有效值 ----
        if self.last_value is None:
            trend, event = self._accept_value(current, frame_idx)
            return self._build_result(True, current, trend, event, "FIRST_VALUE", frame_idx)

        # ---- 没有启用上下文判断（兼容旧模式） ----
        if not self.context_enabled:
            trend, event = self._accept_value(current, frame_idx)
            return self._build_result(True, current, trend, event, "NORMAL", frame_idx)

        # =====================================================
        # 有 pending 等待中的值
        # =====================================================
        if self.pending_value is not None:
            self.pending_count += 1
            after_values = [current]

            if self.pending_count >= self.context_after_points:
                abnormal = self.is_context_abnormal(self.pending_value, after_values)

                if abnormal:
                    self.save_error(self.pending_value, "CONTEXT_ABNORMAL", self.pending_frame_idx)
                    self.pending_value = None
                    self.pending_frame_idx = None
                    self.pending_count = 0

                    trend, event = self._accept_value(current, frame_idx)
                    return self._build_result(True, current, trend, event, "PREVIOUS_OCR_ABNORMAL", frame_idx)

                else:
                    # pending 被确认为正常
                    pending_value = self.pending_value
                    pending_frame = self.pending_frame_idx

                    self.pending_value = None
                    self.pending_frame_idx = None
                    self.pending_count = 0

                    self._accept_value(pending_value, pending_frame)
                    trend, event = self._accept_value(current, frame_idx)
                    return self._build_result(True, current, trend, event, "CONTEXT_CONFIRMED", frame_idx)

            # 后文还不够
            return self._build_result(False, current, self.UNKNOWN, None, "WAIT_CONTEXT", frame_idx)

        # =====================================================
        # 当前值与前文进行初步判断
        # =====================================================
        before_trend = self.get_before_trend()
        suspicious = False

        if before_trend == self.NORMAL_INCREASE:
            if current < self.last_value:
                suspicious = True

        elif before_trend == self.NORMAL_DECREASE:
            if current > self.last_value:
                suspicious = True

        elif before_trend == self.NORMAL_STABLE:
            if abs(current - self.last_value) > self.context_max_deviation:
                suspicious = True

        # ---- 可疑值 -> 暂存到pending ----
        if suspicious:
            self.pending_value = current
            self.pending_frame_idx = frame_idx
            self.pending_count = 0
            return self._build_result(False, current, self.OCR_ABNORMAL, None, "WAIT_FUTURE_CONTEXT", frame_idx)

        # ---- 正常值 ----
        trend, event = self._accept_value(current, frame_idx)
        return self._build_result(True, current, trend, event, "NORMAL", frame_idx)

    # =========================================================
    # JSON
    # =========================================================

    def event_to_json(self, event):
        if event is None:
            return None

        timestamp = event["time"].strftime(self.time_format)
        if "." in timestamp:
            timestamp = timestamp.split(".")[0] + "." + timestamp.split(".")[1][:self.time_digits]

        data = {
            "device": self.device_name,
            "weight": round(float(event["weight"]), self.decimal_places),
            "time": timestamp
        }
        return json.dumps(data, ensure_ascii=self.ensure_ascii)

    # =========================================================
    # 历史查询
    # =========================================================

    def get_event_history(self):
        return list(self.event_history)

    def get_error_history(self):
        return list(self.error_history)

    def get_value_history(self):
        return list(self.history)


# ============================================================
# EventImageSaver
# ============================================================

class EventImageSaver:
    """事件图片保存器 - 保存事件前后5帧"""

    def __init__(self, config):
        image_cfg = config.get("image_save", {})

        self.normal_enabled = image_cfg.get("enabled", False)
        self.event_enabled = image_cfg.get("event_enabled", True)
        self.output_dir = image_cfg.get("output_dir", "./result/ocr")
        self.event_dir = image_cfg.get("event_dir", "./result/events")
        self.before_frames = image_cfg.get("before_frames", 2)
        self.after_frames = image_cfg.get("after_frames", 2)
        self.draw_result = image_cfg.get("draw_result", True)
        self.resize_scale = image_cfg.get("resize_scale", 1.0)

        # 缓冲区大小 = before + 1 + after
        self.frame_buffer = deque(maxlen=self.before_frames + 1 + self.after_frames)
        self.pending_events = []

        if self.normal_enabled:
            os.makedirs(self.output_dir, exist_ok=True)
        if self.event_enabled:
            os.makedirs(self.event_dir, exist_ok=True)

    def add_frame(self, frame_idx, image, ocr_result=None):
        if image is None:
            return
        self.frame_buffer.append({
            "frame_idx": frame_idx,
            "image": image.copy(),
            "ocr": ocr_result
        })
        self._check_pending_events()

    def register_event(self, event):
        if not self.event_enabled or event is None:
            return
        self.pending_events.append({
            "event": event,
            "event_frame": event["frame_idx"]
        })
        self._check_pending_events()

    def _check_pending_events(self):
        if not self.pending_events or not self.frame_buffer:
            return

        current_frame = self.frame_buffer[-1]["frame_idx"]
        finished = []

        for pending in self.pending_events:
            event_frame = pending["event_frame"]
            if current_frame >= event_frame + self.after_frames:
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

        saved_count = 0
        for item in selected:
            frame_idx = item["frame_idx"]
            image = item["image"].copy()

            if self.resize_scale != 1.0:
                h, w = image.shape[:2]
                image = cv2.resize(image, (int(w * self.resize_scale), int(h * self.resize_scale)), interpolation=cv2.INTER_CUBIC)

            ocr = item.get("ocr")
            if self.draw_result and ocr:
                text = ocr.get("value") or ocr.get("raw") or ""
                cv2.putText(image, str(text), (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)

            path = os.path.join(event_dir, f"{frame_idx:08d}.jpg")
            if cv2.imwrite(path, image):
                saved_count += 1

        print(f"[EVENT IMAGE] {event_type} frame={event_frame} saved={saved_count}/5")

    def save_normal_image(self, image, image_file, ocr_result):
        if not self.normal_enabled:
            return

        display = image.copy()

        if self.resize_scale != 1.0:
            h, w = display.shape[:2]
            display = cv2.resize(display, (int(w * self.resize_scale), int(h * self.resize_scale)), interpolation=cv2.INTER_CUBIC)

        if self.draw_result:
            text = ocr_result.get("value") or ocr_result.get("raw") or "None"
            cv2.putText(display, str(text), (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)

        path = os.path.join(self.output_dir, image_file)
        cv2.imwrite(path, display)