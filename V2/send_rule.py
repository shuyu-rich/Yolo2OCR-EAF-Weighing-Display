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
# 配置
# ============================================================

def load_config(config_path):

    with open(
        config_path,
        "r",
        encoding="utf-8"
    ) as f:

        return yaml.safe_load(f) or {}


# ============================================================
# OCRResultController
# ============================================================

class OCRResultController:
    """
    OCR结果控制器

    负责：

    1. OCR数值有效性
    2. 时序判断
    3. OCR异常跳变
    4. 正常递增
    5. 正常稳定
    6. 状态机
    7. 事件历史
    8. 重复发送控制
    """

    EMPTY = "EMPTY"

    LADLE_PLACED = "LADLE_PLACED"

    POURING = "POURING"

    NORMAL_INCREASE = "NORMAL_INCREASE"

    NORMAL_STABLE = "NORMAL_STABLE"

    NORMAL_DECREASE = "NORMAL_DECREASE"

    OCR_ABNORMAL = "OCR_ABNORMAL"

    EMPTY_VALUE = "EMPTY_VALUE"

    UNKNOWN = "UNKNOWN"

    def __init__(self, config):

        self.config = config

        self._load_config()

        self.reset()

    # ========================================================
    # 配置
    # ========================================================

    def _load_config(self):

        device_cfg = self.config.get(
            "device",
            {}
        )

        self.device_name = device_cfg.get(
            "name",
            "出钢工位秤"
        )

        # ----------------------------------------------------
        # OCR / 数值
        # ----------------------------------------------------

        ocr_cfg = self.config.get(
            "ocr",
            {}
        )

        self.decimal_places = ocr_cfg.get(
            "decimal_places",
            2
        )

        value_cfg = self.config.get(
            "value",
            {}
        )

        self.min_value = value_cfg.get(
            "min",
            -10.0
        )

        self.max_value = value_cfg.get(
            "max",
            30.0
        )

        # ----------------------------------------------------
        # 时序
        # ----------------------------------------------------

        temporal_cfg = self.config.get(
            "temporal",
            {}
        )

        self.history_size = temporal_cfg.get(
            "history_size",
            10
        )

        self.trend_points = temporal_cfg.get(
            "trend_points",
            3
        )

        self.stable_frames = temporal_cfg.get(
            "stable_frames",
            3
        )

        self.stable_tolerance = temporal_cfg.get(
            "stable_tolerance",
            0.15
        )

        # ----------------------------------------------------
        # OCR异常
        # ----------------------------------------------------

        abnormal_cfg = self.config.get(
            "ocr_abnormal",
            {}
        )

        self.max_jump = abnormal_cfg.get(
            "max_jump",
            3.0
        )

        self.abnormal_check = abnormal_cfg.get(
            "enabled",
            True
        )

        # ----------------------------------------------------
        # 钢包放入
        # ----------------------------------------------------

        rules_cfg = self.config.get(
            "rules",
            {}
        )

        ladle_cfg = rules_cfg.get(
            "ladle_placed",
            {}
        )

        self.ladle_enabled = ladle_cfg.get(
            "enabled",
            True
        )

        self.ladle_target = ladle_cfg.get(
            "target",
            9.88
        )

        self.ladle_tolerance = ladle_cfg.get(
            "tolerance",
            1.0
        )

        # ----------------------------------------------------
        # 浇筑
        # ----------------------------------------------------

        pouring_cfg = rules_cfg.get(
            "pouring",
            {}
        )

        self.pouring_enabled = pouring_cfg.get(
            "enabled",
            True
        )

        self.pouring_target = pouring_cfg.get(
            "target",
            15.78
        )

        self.pouring_tolerance = pouring_cfg.get(
            "tolerance",
            1.0
        )

        # ----------------------------------------------------
        # 拿走钢包
        # ----------------------------------------------------

        removed_cfg = rules_cfg.get(
            "removed",
            {}
        )

        self.removed_enabled = removed_cfg.get(
            "enabled",
            True
        )

        self.empty_threshold = removed_cfg.get(
            "empty_threshold",
            0.0
        )

        # ----------------------------------------------------
        # 发送
        # ----------------------------------------------------

        send_cfg = self.config.get(
            "send",
            {}
        )

        self.send_enabled = send_cfg.get(
            "enabled",
            True
        )

        self.allow_duplicate = send_cfg.get(
            "allow_duplicate",
            False
        )

        self.min_send_interval = send_cfg.get(
            "min_interval",
            1.0
        )

        # ----------------------------------------------------
        # JSON
        # ----------------------------------------------------

        json_cfg = self.config.get(
            "json",
            {}
        )

        self.time_format = json_cfg.get(
            "time_format",
            "%Y-%m-%d %H:%M:%S.%f"
        )

        self.time_digits = json_cfg.get(
            "time_digits",
            3
        )

        self.ensure_ascii = json_cfg.get(
            "ensure_ascii",
            False
        )

        # ----------------------------------------------------
        # 历史
        # ----------------------------------------------------

        history_cfg = self.config.get(
            "history",
            {}
        )

        self.event_history_size = history_cfg.get(
            "event_history_size",
            1000
        )

        self.error_history_size = history_cfg.get(
            "error_history_size",
            1000
        )

        # ----------------------------------------------------
        # DEBUG
        # ----------------------------------------------------

        debug_cfg = self.config.get(
            "debug",
            {}
        )

        self.debug_enabled = debug_cfg.get(
            "enabled",
            True
        )

        self.print_ocr = debug_cfg.get(
            "print_ocr",
            False
        )

        self.print_event = debug_cfg.get(
            "print_event",
            True
        )

    # ========================================================
    # Reset
    # ========================================================

    def reset(self):

        self.history = deque(
            maxlen=self.history_size
        )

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

    # ========================================================
    # 基础判断
    # ========================================================

    def is_empty(self, value):

        return value <= self.empty_threshold

    def is_ladle_weight(self, value):

        if not self.ladle_enabled:
            return False

        return abs(
            value - self.ladle_target
        ) <= self.ladle_tolerance

    def is_pouring_weight(self, value):

        if not self.pouring_enabled:
            return False

        return abs(
            value - self.pouring_target
        ) <= self.pouring_tolerance

    # ========================================================
    # 稳定
    # ========================================================

    def is_stable(self):

        if len(self.history) < self.trend_points:
            return False

        values = list(
            self.history
        )[-self.trend_points:]

        return (
            max(values) -
            min(values)
        ) <= self.stable_tolerance

    # ========================================================
    # 递增
    # ========================================================

    def is_increasing(self):

        if len(self.history) < self.trend_points:
            return False

        values = list(
            self.history
        )[-self.trend_points:]

        return all(
            values[i] >= values[i - 1]
            for i in range(1, len(values))
        )

    # ========================================================
    # 递减
    # ========================================================

    def is_decreasing(self):

        if len(self.history) < self.trend_points:
            return False

        values = list(
            self.history
        )[-self.trend_points:]

        return all(
            values[i] <= values[i - 1]
            for i in range(1, len(values))
        )

    # ========================================================
    # OCR异常
    # ========================================================

    def is_abnormal(self, value):

        if not self.abnormal_check:
            return False

        if self.last_value is None:
            return False

        # 最大允许跳变
        if abs(
            value - self.last_value
        ) <= self.max_jump:

            return False

        # ----------------------------------------------------
        # 如果是连续正常递增
        # 当前值继续增大
        # 则允许
        # ----------------------------------------------------

        if len(self.history) >= self.trend_points:

            values = list(
                self.history
            )[-self.trend_points:]

            if all(
                values[i] >= values[i - 1]
                for i in range(1, len(values))
            ):

                if value >= values[-1]:
                    return False

            # ------------------------------------------------
            # 连续递减
            # ------------------------------------------------

            if all(
                values[i] <= values[i - 1]
                for i in range(1, len(values))
            ):

                if value <= values[-1]:
                    return False

        return True

    # ========================================================
    # 趋势
    # ========================================================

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

    # ========================================================
    # 状态检测
    # ========================================================

    def detect_state(self, value):

        if (
            self.removed_enabled
            and self.is_empty(value)
        ):
            return self.EMPTY

        if self.is_ladle_weight(value):
            return self.LADLE_PLACED

        if self.is_pouring_weight(value):
            return self.POURING

        return None

    # ========================================================
    # 连续帧状态确认
    # ========================================================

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

        if (
            self.candidate_count >=
            self.stable_frames
        ):

            old_state = self.state

            self.state = candidate

            self.candidate_state = None

            self.candidate_count = 0

            return old_state

        return None

    # ========================================================
    # 事件类型
    # ========================================================

    @staticmethod
    def get_event_type(
        old_state,
        new_state
    ):

        if (
            old_state == "EMPTY"
            and new_state == "LADLE_PLACED"
        ):
            return "LADLE_PLACED"

        if (
            old_state == "LADLE_PLACED"
            and new_state == "POURING"
        ):
            return "POURING"

        if (
            old_state == "POURING"
            and new_state == "EMPTY"
        ):
            return "REMOVED"

        if (
            old_state == "LADLE_PLACED"
            and new_state == "EMPTY"
        ):
            return "REMOVED"

        return None

    # ========================================================
    # 创建事件
    # ========================================================

    def create_event(
        self,
        event_type,
        value,
        frame_idx
    ):

        return {

            "type": event_type,

            "device": self.device_name,

            "weight": round(
                float(value),
                self.decimal_places
            ),

            "frame_idx": frame_idx,

            "time": datetime.now()
        }

    # ========================================================
    # 保存事件历史
    # ========================================================

    def save_event_history(self, event):

        self.event_history.append(event)

        if (
            len(self.event_history)
            > self.event_history_size
        ):

            self.event_history.pop(0)

    # ========================================================
    # 保存OCR异常
    # ========================================================

    def save_error(
        self,
        value,
        reason,
        frame_idx
    ):

        self.error_history.append({

            "value": value,

            "last_value": self.last_value,

            "reason": reason,

            "frame_idx": frame_idx,

            "time": datetime.now()
        })

        if (
            len(self.error_history)
            > self.error_history_size
        ):

            self.error_history.pop(0)

    # ========================================================
    # 是否允许发送
    # ========================================================

    def can_send(self, event):

        if not self.send_enabled:
            return False

        now = time.time()

        # 时间间隔
        if (
            now -
            self.last_event_time
            < self.min_send_interval
        ):

            return False

        # 重复事件
        if (
            not self.allow_duplicate
            and self.last_event_type
            == event["type"]
        ):

            return False

        return True

    # ========================================================
    # JSON
    # ========================================================

    def event_to_json(self, event):

        if event is None:
            return None

        timestamp = (
            event["time"]
            .strftime(self.time_format)
        )

        if "." in timestamp:

            timestamp = (
                timestamp.split(".")[0]
                + "."
                + timestamp.split(".")[1][
                    :self.time_digits
                ]
            )

        data = {

            "device": self.device_name,

            "weight": round(
                float(event["weight"]),
                self.decimal_places
            ),

            "time": timestamp
        }

        return json.dumps(
            data,
            ensure_ascii=self.ensure_ascii
        )

    # ========================================================
    # 核心 update
    # ========================================================

    def update(
        self,
        value,
        frame_idx
    ):

        # ----------------------------------------------------
        # OCR失败
        # ----------------------------------------------------

        try:

            current = float(value)

        except (
            ValueError,
            TypeError
        ):

            return {
                "valid": False,
                "value": None,
                "state": self.state,
                "trend": "OCR_FAIL",
                "event": None,
                "send": False,
                "frame_idx": frame_idx
            }

        current = round(
            current,
            self.decimal_places
        )

        # ----------------------------------------------------
        # 范围检查
        # ----------------------------------------------------

        if (
            current < self.min_value
            or current > self.max_value
        ):

            self.save_error(
                current,
                "OUT_OF_RANGE",
                frame_idx
            )

            return {
                "valid": False,
                "value": current,
                "state": self.state,
                "trend": self.OCR_ABNORMAL,
                "event": None,
                "send": False,
                "reason": "OUT_OF_RANGE",
                "frame_idx": frame_idx
            }

        # ----------------------------------------------------
        # OCR跳变
        # ----------------------------------------------------

        if self.is_abnormal(current):

            self.save_error(
                current,
                "ABNORMAL_JUMP",
                frame_idx
            )

            if self.debug_enabled:

                print(
                    f"[OCR异常] "
                    f"{self.last_value:.2f}"
                    f" -> "
                    f"{current:.2f}"
                )

            return {
                "valid": False,
                "value": current,
                "state": self.state,
                "trend": self.OCR_ABNORMAL,
                "event": None,
                "send": False,
                "reason": "OCR_ABNORMAL",
                "frame_idx": frame_idx
            }

        # ----------------------------------------------------
        # 保存正常值
        # ----------------------------------------------------

        self.history.append(current)

        # ----------------------------------------------------
        # 趋势
        # ----------------------------------------------------

        trend = self.classify_trend(
            current
        )

        if trend == self.NORMAL_STABLE:

            self.stable_value = current

        # ----------------------------------------------------
        # 状态
        # ----------------------------------------------------

        candidate = self.detect_state(
            current
        )

        old_state = self.confirm_state(
            candidate
        )

        event = None
        should_send = False

        # ----------------------------------------------------
        # 状态发生变化
        # ----------------------------------------------------

        if old_state is not None:

            event_type = self.get_event_type(
                old_state,
                self.state
            )

            if event_type:

                event = self.create_event(
                    event_type,
                    current,
                    frame_idx
                )

                if self.can_send(event):

                    should_send = True

                    self.last_event_type = (
                        event_type
                    )

                    self.last_event_time = (
                        time.time()
                    )

                    self.save_event_history(
                        event
                    )

        # ----------------------------------------------------
        # 更新最后值
        # ----------------------------------------------------

        self.last_value = current

        self.last_value_time = time.time()

        # ----------------------------------------------------
        # 输出
        # ----------------------------------------------------

        if (
            self.debug_enabled
            and self.print_ocr
        ):

            print(
                f"[OCR] "
                f"{current:.2f} "
                f"state={self.state} "
                f"trend={trend}"
            )

        if (
            should_send
            and self.print_event
        ):

            print(
                f"[SEND] "
                f"{self.event_to_json(event)}"
            )

        return {

            "valid": True,

            "value": current,

            "stable_value":
                self.stable_value,

            "state": self.state,

            "trend": trend,

            "event": event,

            "send": should_send,

            "frame_idx": frame_idx
        }

    # ========================================================
    # 历史
    # ========================================================

    def get_event_history(self):

        return list(
            self.event_history
        )

    def get_error_history(self):

        return list(
            self.error_history
        )

    def get_value_history(self):

        return list(
            self.history
        )


# ============================================================
# EventImageSaver
# ============================================================

class EventImageSaver:

    def __init__(self, config):

        image_cfg = config.get(
            "image_save",
            {}
        )

        self.normal_enabled = image_cfg.get(
            "enabled",
            False
        )

        self.event_enabled = image_cfg.get(
            "event_enabled",
            True
        )

        self.output_dir = image_cfg.get(
            "output_dir",
            "./result/ocr"
        )

        self.event_dir = image_cfg.get(
            "event_dir",
            "./result/events"
        )

        self.before_frames = image_cfg.get(
            "before_frames",
            2
        )

        self.after_frames = image_cfg.get(
            "after_frames",
            2
        )

        self.draw_result = image_cfg.get(
            "draw_result",
            True
        )

        self.resize_scale = image_cfg.get(
            "resize_scale",
            1.0
        )

        # ====================================================
        # 关键修改
        #
        # 必须至少保存：
        #
        # 前2 + 当前1 + 后2
        #
        # = 5帧
        # ====================================================

        self.frame_buffer = deque(
            maxlen=(
                self.before_frames
                + 1
                + self.after_frames
            )
        )

        self.pending_events = []

        if self.normal_enabled:

            os.makedirs(
                self.output_dir,
                exist_ok=True
            )

        if self.event_enabled:

            os.makedirs(
                self.event_dir,
                exist_ok=True
            )

    # ========================================================
    # 添加帧
    # ========================================================

    def add_frame(
        self,
        frame_idx,
        image,
        ocr_result=None
    ):

        if image is None:
            return

        self.frame_buffer.append({

            "frame_idx": frame_idx,

            "image": image.copy(),

            "ocr": ocr_result
        })

        self._check_pending_events()

    # ========================================================
    # 注册事件
    # ========================================================

    def register_event(self, event):

        if (
            not self.event_enabled
            or event is None
        ):
            return

        self.pending_events.append({

            "event": event,

            "event_frame":
                event["frame_idx"]
        })

        self._check_pending_events()

    # ========================================================
    # 检查是否已经收集够后2帧
    # ========================================================

    def _check_pending_events(self):

        if not self.pending_events:
            return

        if not self.frame_buffer:
            return

        current_frame = (
            self.frame_buffer[-1]["frame_idx"]
        )

        finished = []

        for pending in self.pending_events:

            event = pending["event"]

            event_frame = pending[
                "event_frame"
            ]

            if (
                current_frame
                < event_frame
                + self.after_frames
            ):
                continue

            self._save_event(event)

            finished.append(
                pending
            )

        for item in finished:

            self.pending_events.remove(
                item
            )

    # ========================================================
    # 保存事件
    # ========================================================

    def _save_event(self, event):

        event_frame = event[
            "frame_idx"
        ]

        event_type = event[
            "type"
        ]

        event_dir = os.path.join(
            self.event_dir,
            f"{event_frame:08d}_{event_type}"
        )

        os.makedirs(
            event_dir,
            exist_ok=True
        )

        start_frame = (
            event_frame -
            self.before_frames
        )

        end_frame = (
            event_frame +
            self.after_frames
        )

        selected = [

            item

            for item in self.frame_buffer

            if (
                start_frame
                <= item["frame_idx"]
                <= end_frame
            )
        ]

        saved_count = 0

        for item in selected:

            frame_idx = item[
                "frame_idx"
            ]

            image = item[
                "image"
            ].copy()

            # ----------------------------------------------
            # 正确 resize
            #
            # image.shape[:2] = h,w
            # ----------------------------------------------

            if self.resize_scale != 1.0:

                h, w = image.shape[:2]

                image = cv2.resize(
                    image,
                    (
                        int(
                            w *
                            self.resize_scale
                        ),
                        int(
                            h *
                            self.resize_scale
                        )
                    ),
                    interpolation=cv2.INTER_CUBIC
                )

            ocr = item.get(
                "ocr"
            )

            if (
                self.draw_result
                and ocr
            ):

                text = (
                    ocr.get("value")
                    or ocr.get("raw")
                    or ""
                )

                cv2.putText(
                    image,
                    str(text),
                    (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA
                )

            filename = (
                f"{frame_idx:08d}.jpg"
            )

            path = os.path.join(
                event_dir,
                filename
            )

            if cv2.imwrite(
                path,
                image
            ):

                saved_count += 1

        print(
            f"[EVENT IMAGE] "
            f"{event_type} "
            f"frame={event_frame} "
            f"saved={saved_count}/5"
        )

    # ========================================================
    # 普通图片保存
    # ========================================================

    def save_normal_image(
        self,
        image,
        image_file,
        ocr_result
    ):

        if not self.normal_enabled:
            return

        display = image.copy()

        if self.resize_scale != 1.0:

            h, w = display.shape[:2]

            display = cv2.resize(
                display,
                (
                    int(
                        w *
                        self.resize_scale
                    ),
                    int(
                        h *
                        self.resize_scale
                    )
                ),
                interpolation=cv2.INTER_CUBIC
            )

        if self.draw_result:

            text = (
                ocr_result.get("value")
                or ocr_result.get("raw")
                or "None"
            )

            cv2.putText(
                display,
                str(text),
                (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )

        path = os.path.join(
            self.output_dir,
            image_file
        )

        cv2.imwrite(
            path,
            display
        )