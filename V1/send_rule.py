import json
import time
import yaml
from datetime import datetime
from collections import deque


class OCRResultController:
    """OCR结果控制器，集成了时序纠错、业务状态管理和发送规则"""

    # 业务状态
    EMPTY = "EMPTY"
    LADLE_PLACED = "LADLE_PLACED"
    POURING = "POURING"

    # 趋势类型
    NORMAL_INCREASE = "NORMAL_INCREASE"
    NORMAL_STABLE = "NORMAL_STABLE"
    NORMAL_DECREASE = "NORMAL_DECREASE"
    OCR_ABNORMAL = "OCR_ABNORMAL"
    EMPTY_VALUE = "EMPTY_VALUE"
    UNKNOWN = "UNKNOWN"

    def __init__(self, config_path):
        """从YAML配置文件初始化"""
        self.config = self.load_config(config_path)
        self._load_config()
        self.reset()

    def _load_config(self):
        """加载所有配置项"""
        # 设备配置
        device_cfg = self.config.get("device", {})
        self.device_name = device_cfg.get("name", "出钢工位秤")

        # OCR配置
        ocr_cfg = self.config.get("ocr", {})
        self.decimal_places = ocr_cfg.get("decimal_places", 2)
        self.min_weight = ocr_cfg.get("min_weight", -10.0)
        self.max_weight = ocr_cfg.get("max_weight", 30.0)

        # 时序配置
        temporal_cfg = self.config.get("temporal", {})
        self.history_size = temporal_cfg.get("history_size", 10)
        self.trend_points = temporal_cfg.get("trend_points", 3)
        self.stable_frames = temporal_cfg.get("stable_frames", 3)
        self.stable_tolerance = temporal_cfg.get("stable_tolerance", 0.15)

        # OCR异常配置
        abnormal_cfg = self.config.get("ocr_abnormal", {})
        self.max_jump = abnormal_cfg.get("max_jump", 3.0)
        self.trend_check = abnormal_cfg.get("trend_check", True)
        self.save_error = abnormal_cfg.get("save_error", True)
        self.error_history_size = abnormal_cfg.get("error_history_size", 1000)

        # 钢包放入配置
        ladle_cfg = self.config.get("ladle_placed", {})
        self.ladle_enabled = ladle_cfg.get("enabled", True)
        self.ladle_target = ladle_cfg.get("target_weight", 9.88)
        self.ladle_tolerance = ladle_cfg.get("tolerance", 1.0)
        self.ladle_require_stable = ladle_cfg.get("require_stable", True)

        # 浇筑配置
        pouring_cfg = self.config.get("pouring", {})
        self.pouring_enabled = pouring_cfg.get("enabled", True)
        self.pouring_target = pouring_cfg.get("target_weight", 15.78)
        self.pouring_tolerance = pouring_cfg.get("tolerance", 1.0)
        self.pouring_require_stable = pouring_cfg.get("require_stable", True)

        # 拿走钢包配置
        removed_cfg = self.config.get("removed", {})
        self.removed_enabled = removed_cfg.get("enabled", True)
        self.empty_threshold = removed_cfg.get("empty_threshold", 0.0)
        self.removed_require_stable = removed_cfg.get("require_stable", True)

        # 发送配置
        send_cfg = self.config.get("send", {})
        self.send_enabled = send_cfg.get("enabled", True)
        self.allow_duplicate = send_cfg.get("allow_duplicate", False)
        self.min_send_interval = send_cfg.get("min_interval", 1.0)
        self.save_send_history = send_cfg.get("save_history", True)
        self.send_history_size = send_cfg.get("history_size", 1000)

        # JSON配置
        json_cfg = self.config.get("json", {})
        self.json_device_field = json_cfg.get("device_field", "device")
        self.json_weight_field = json_cfg.get("weight_field", "weight")
        self.json_time_field = json_cfg.get("time_field", "time")
        self.time_format = json_cfg.get("time_format", "%Y-%m-%d %H:%M:%S.%f")
        self.json_decimal_places = json_cfg.get("decimal_places", 2)
        self.ensure_ascii = json_cfg.get("ensure_ascii", False)

        # DEBUG配置
        debug_cfg = self.config.get("debug", {})
        self.debug_enabled = debug_cfg.get("enabled", True)
        self.print_ocr = debug_cfg.get("print_ocr", True)
        self.print_state = debug_cfg.get("print_state", True)
        self.print_error = debug_cfg.get("print_error", True)
        self.print_send = debug_cfg.get("print_send", True)

    @staticmethod
    def load_config(config_path):
        """加载YAML配置文件"""
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        return config if config is not None else {}

    def get_time(self):
        """获取当前时间字符串"""
        return datetime.now().strftime(self.time_format)[:-3]

    @staticmethod
    def to_float(value):
        """安全转换为float"""
        try:
            return float(value)
        except (ValueError, TypeError):
            return None

    def is_empty(self, value):
        """判断是否为空秤"""
        return value <= self.empty_threshold

    def is_ladle_weight(self, value):
        """判断是否为钢包放入重量"""
        if not self.ladle_enabled:
            return False
        return abs(value - self.ladle_target) <= self.ladle_tolerance

    def is_pouring_weight(self, value):
        """判断是否为稳定浇筑重量"""
        if not self.pouring_enabled:
            return False
        return abs(value - self.pouring_target) <= self.pouring_tolerance

    def is_stable(self):
        """最近N帧是否稳定"""
        if len(self.value_history) < self.trend_points:
            return False
        values = list(self.value_history)[-self.trend_points:]
        return max(values) - min(values) <= self.stable_tolerance

    def is_increasing(self):
        """最近N帧是否递增"""
        if len(self.value_history) < self.trend_points:
            return False
        values = list(self.value_history)[-self.trend_points:]
        return all(values[i] >= values[i - 1] for i in range(1, len(values)))

    def is_decreasing(self):
        """最近N帧是否递减"""
        if len(self.value_history) < self.trend_points:
            return False
        values = list(self.value_history)[-self.trend_points:]
        return all(values[i] <= values[i - 1] for i in range(1, len(values)))

    def check_ocr_abnormal(self, value):
        """检测OCR异常跳变"""
        if not self.trend_check or self.last_value is None:
            return False
        if abs(value - self.last_value) <= self.max_jump:
            return False
        if len(self.value_history) < self.trend_points:
            return False

        values = list(self.value_history)[-self.trend_points:]

        # 正常递增趋势下继续增大 -> 正常
        if all(values[i] >= values[i - 1] for i in range(1, len(values))):
            if value >= values[-1]:
                return False

        # 正常递减趋势下继续减小 -> 正常
        if all(values[i] <= values[i - 1] for i in range(1, len(values))):
            if value <= values[-1]:
                return False

        return True

    def classify_value(self, value):
        """分类当前值的趋势"""
        if self.is_empty(value):
            return self.EMPTY_VALUE
        if self.is_stable():
            return self.NORMAL_STABLE
        if self.is_increasing():
            return self.NORMAL_INCREASE
        if self.is_decreasing():
            return self.NORMAL_DECREASE
        return self.UNKNOWN

    def recognize_state(self, value):
        """识别当前业务状态"""
        if self.removed_enabled and self.is_empty(value):
            return self.EMPTY
        if self.is_ladle_weight(value):
            return self.LADLE_PLACED
        if self.is_pouring_weight(value):
            return self.POURING
        return None

    def confirm_state(self, new_state):
        """连续帧状态确认"""
        if new_state is None:
            self.candidate_state = None
            self.candidate_count = 0
            return False, self.state, self.state

        if new_state == self.state:
            self.candidate_state = None
            self.candidate_count = 0
            return False, self.state, self.state

        if self.candidate_state == new_state:
            self.candidate_count += 1
        else:
            self.candidate_state = new_state
            self.candidate_count = 1

        if self.candidate_count >= self.stable_frames:
            old_state = self.state
            self.state = new_state
            self.candidate_state = None
            self.candidate_count = 0
            return True, old_state, new_state

        return False, self.state, self.state

    def create_event(self, event_type, weight):
        """创建业务事件"""
        return {
            "type": event_type,
            self.json_device_field: self.device_name,
            self.json_weight_field: round(float(weight), self.json_decimal_places),
            self.json_time_field: self.get_time()
        }

    def save_event(self, event):
        """保存业务事件"""
        if not self.save_send_history:
            return
        self.event_history.append(event)
        if len(self.event_history) > self.send_history_size:
            self.event_history.pop(0)
        self.last_sent_event = event

    def save_error(self, value, reason):
        """保存OCR错误记录"""
        if not self.save_error:
            return
        self.error_history.append({
            "value": value,
            "last_value": self.last_value,
            "reason": reason,
            "time": self.get_time()
        })
        if len(self.error_history) > self.error_history_size:
            self.error_history.pop(0)

    def handle_state_change(self, old_state, new_state, value):
        """处理业务状态变化"""
        event = None

        # EMPTY -> LADLE_PLACED（放入钢包）
        if old_state == self.EMPTY and new_state == self.LADLE_PLACED:
            event = self.create_event("LADLE_PLACED", value)
        # LADLE_PLACED -> POURING（稳定浇筑）
        elif old_state == self.LADLE_PLACED and new_state == self.POURING:
            event = self.create_event("POURING", value)
        # POURING -> EMPTY（拿走钢包）
        elif old_state == self.POURING and new_state == self.EMPTY:
            event = self.create_event("REMOVED", value)
        # LADLE_PLACED -> EMPTY（提前拿走钢包）
        elif old_state == self.LADLE_PLACED and new_state == self.EMPTY:
            event = self.create_event("REMOVED", value)

        if event is None:
            return False, None

        # 发送开关
        if not self.send_enabled:
            return False, event

        # 重复发送检查
        if not self.allow_duplicate and self.last_sent_event is not None:
            last_type = self.last_sent_event["type"]
            last_weight = self.last_sent_event[self.json_weight_field]
            current_weight = event[self.json_weight_field]
            if last_type == event["type"] and abs(last_weight - current_weight) < 0.001:
                return False, event

        self.save_event(event)
        return True, event

    def update(self, value):
        """
        每帧调用一次，处理OCR结果

        返回：
        {
            "valid": bool,
            "value": float,
            "stable_value": float,
            "state": str,
            "trend": str,
            "send": bool,
            "event": dict,
            "reason": str
        }
        """
        current = self.to_float(value)

        # OCR失败
        if current is None:
            return {
                "valid": False,
                "value": None,
                "state": self.state,
                "trend": self.UNKNOWN,
                "send": False,
                "event": None,
                "reason": "OCR_FAIL"
            }

        current = round(current, self.decimal_places)

        # 数值范围检查
        if current < self.min_weight or current > self.max_weight:
            self.save_error(current, "OUT_OF_RANGE")
            return {
                "valid": False,
                "value": current,
                "state": self.state,
                "trend": self.OCR_ABNORMAL,
                "send": False,
                "event": None,
                "reason": "OUT_OF_RANGE"
            }

        # OCR异常检测
        if self.check_ocr_abnormal(current):
            self.save_error(current, "ABNORMAL_JUMP")
            if self.print_error:
                print(f"[OCR异常] {self.last_value} -> {current}")
            return {
                "valid": False,
                "value": current,
                "state": self.state,
                "trend": self.OCR_ABNORMAL,
                "send": False,
                "event": None,
                "reason": "OCR_ABNORMAL"
            }

        # 保存历史
        self.value_history.append(current)

        # 趋势分类
        trend = self.classify_value(current)

        # 状态识别
        new_state = self.recognize_state(current)
        state_changed = False
        event = None
        should_send = False

        # 状态确认
        if new_state is not None:
            state_changed, old_state, confirmed_state = self.confirm_state(new_state)
            if state_changed:
                should_send, event = self.handle_state_change(old_state, confirmed_state, current)
                if self.print_state and self.debug_enabled:
                    print(f"[状态变化] {old_state} -> {confirmed_state}")

        # 更新稳定值
        if trend == self.NORMAL_STABLE:
            self.stable_value = current

        # 更新最后有效值
        self.last_value = current
        self.last_value_time = time.time()

        # 调试打印
        if self.debug_enabled and self.print_ocr:
            print(f"[OCR] value={current:.2f} state={self.state} trend={trend}")

        if should_send and self.print_send:
            print("[SEND]")
            print(self.event_to_json(event))

        return {
            "valid": True,
            "value": current,
            "stable_value": self.stable_value,
            "state": self.state,
            "trend": trend,
            "send": should_send,
            "event": event,
            "reason": "STATE_CHANGED" if state_changed else "NORMAL"
        }

    def event_to_json(self, event):
        """将事件转换为JSON字符串"""
        if event is None:
            return None
        return json.dumps(event, ensure_ascii=self.ensure_ascii)

    def get_value_history(self):
        """获取值历史"""
        return list(self.value_history)

    def get_event_history(self):
        """获取事件历史"""
        return list(self.event_history)

    def get_error_history(self):
        """获取错误历史"""
        return list(self.error_history)

    def reset(self):
        """重置所有状态"""
        self.state = self.EMPTY
        self.value_history = deque(maxlen=self.history_size)
        self.stable_value = None
        self.candidate_state = None
        self.candidate_count = 0
        self.last_value = None
        self.last_value_time = None
        self.last_sent_event = None
        self.event_history = []
        self.error_history = []



if __name__ == '__main__':
    from send_rule import OCRResultController

    controller = OCRResultController(
        "../config/ocr_config.yaml"
    )

    # 每一帧OCR完成以后
    result = controller.update(
        checked_value
    )

    # 判断是否需要发送
    if result["send"]:
        json_data = controller.event_to_json(
            result["event"]
        )

        print(json_data)

        # TODO:
        # send_to_server(json_data)