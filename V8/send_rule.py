"""
@file: send_rule.py
@time: 2026/08/12
@desc: EAF称重显示OCR时序判断 + 上下文异常过滤 + 业务状态机 + JSON发送 + 事件图片保存

核心设计：
1. OCR值首先进行基础范围判断
2. 不再单纯依赖max_jump判断异常，使用前后文综合判断
3. 可疑值进入pending，等待后续OCR值确认
4. 使用"前文 + 当前值 + 后文"综合判断当前值是否异常
5. 允许YOLO遮挡导致的跳帧
6. 状态机支持：EMPTY -> LADLE_PLACED, EMPTY -> POURING, LADLE_PLACED -> POURING,
   LADLE_PLACED -> EMPTY, POURING -> EMPTY
7. 状态连续稳定stable_frames次后才确认
"""

import os  # 文件路径操作
import json  # JSON序列化
import time  # 时间相关
import threading  # 后台线程（事件图片保存）
import queue  # 队列（事件图片异步保存，避免阻塞主循环）
import shutil  # 清理旧事件图片目录
import cv2  # OpenCV图像处理
import yaml  # YAML配置文件解析
from datetime import datetime  # 时间戳生成
from collections import deque  # 双端队列，用于历史数据缓存


# ============================================================
# 配置加载
# ============================================================

def load_config(config_path):
    """加载YAML配置文件"""
    with open(config_path, "r", encoding="utf-8") as f:  # 以只读方式打开配置文件
        return yaml.safe_load(f) or {}  # 解析YAML，失败返回空字典


# ============================================================
# OCRResultController
# ============================================================

class OCRResultController:
    """
    OCR结果控制器

    核心功能：
    1. OCR结果有效性判断（范围检查、类型转换）
    2. 前后文时序判断（前文 + 当前 + 后文）
    3. OCR孤立异常值过滤（pending机制）
    4. 跳帧容忍（帧索引不连续）
    5. 稳定值判断
    6. 业务状态判断（EMPTY / LADLE_PLACED / POURING）
    7. 事件发送（LADLE_PLACED / POURING / REMOVED）
    8. event_history保存
    """

    # =========================================================
    # 状态常量
    # =========================================================

    EMPTY = "EMPTY"  # 空秤状态
    LADLE_PLACED = "LADLE_PLACED"  # 钢包已放入
    POURING = "POURING"  # 浇筑中

    NORMAL_INCREASE = "NORMAL_INCREASE"  # 正常递增趋势
    NORMAL_STABLE = "NORMAL_STABLE"  # 正常稳定趋势
    NORMAL_DECREASE = "NORMAL_DECREASE"  # 正常递减趋势
    OCR_ABNORMAL = "OCR_ABNORMAL"  # OCR异常
    EMPTY_VALUE = "EMPTY_VALUE"  # 空秤值
    UNKNOWN = "UNKNOWN"  # 未知趋势

    # =========================================================
    # 初始化
    # =========================================================

    def __init__(self, config_path):
        """初始化控制器，加载配置并重置状态"""
        self.config = load_config(config_path)  # 加载配置文件
        self._load_config()  # 解析配置参数
        self.reset()  # 重置运行时状态

    # =========================================================
    # 配置加载
    # =========================================================

    def _load_config(self):
        """从配置文件加载所有参数"""
        # ---- 设备配置 ----
        device_cfg = self.config.get("device", {})  # 获取设备配置节
        self.device_name = device_cfg.get("name", "出钢工位秤")  # 设备名称，默认"出钢工位秤"

        # ---- OCR配置 ----
        ocr_cfg = self.config.get("ocr", {})  # 获取OCR配置节
        self.decimal_places = ocr_cfg.get("decimal_places", 2)  # 保留小数位数，默认2位
        self.min_weight = ocr_cfg.get("min_weight", -10.0)  # 最小有效重量，默认-10.0
        self.max_weight = ocr_cfg.get("max_weight", 30.0)  # 最大有效重量，默认30.0

        # ---- 时序配置 ----
        temporal_cfg = self.config.get("temporal", {})  # 获取时序配置节
        self.history_size = temporal_cfg.get("history_size", 20)  # 历史记录长度，默认20
        self.trend_points = temporal_cfg.get("trend_points", 8)  # 判断趋势所需点数，默认8
        self.stable_frames = temporal_cfg.get("stable_frames", 15)  # 稳定确认所需帧数，默认15
        self.stable_tolerance = temporal_cfg.get("stable_tolerance", 0.15)  # 稳定容差，默认0.15
        self.max_jump = temporal_cfg.get("max_jump", 3.0)  # 保留兼容，不作为核心判断
        self.abnormal_check = temporal_cfg.get("abnormal_check", True)  # 异常检测开关

        # ---- 前后文判断配置 ----
        context_cfg = self.config.get("temporal_context", {})  # 获取前后文配置节
        self.context_enabled = context_cfg.get("enabled", True)  # 是否启用前后文判断
        self.pending_max_frames = context_cfg.get("pending_max_frames", 3)  # pending最大等待帧数
        self.context_before_points = context_cfg.get("before_points", 3)  # 前文所需点数
        self.context_after_points = context_cfg.get("after_points", 2)  # 后文所需点数
        self.context_tolerance = context_cfg.get("tolerance", 0.30)  # 前后文容差
        self.context_max_deviation = context_cfg.get("max_deviation", 3.0)  # 最大偏差

        # ---- 业务规则 ----
        rules_cfg = self.config.get("rules", {})  # 获取业务规则配置节

        # LADLE_PLACED（钢包放入）
        ladle_cfg = rules_cfg.get("ladle_placed", {})  # 获取钢包放入配置
        self.ladle_enabled = ladle_cfg.get("enabled", True)  # 是否启用钢包放入检测
        self.ladle_target = ladle_cfg.get("target", 9.88)  # 钢包放入目标重量
        self.ladle_tolerance = ladle_cfg.get("tolerance", 0.5)  # 钢包放入容差
        self.ladle_require_stable = ladle_cfg.get("require_stable", True)  # 是否需要稳定确认

        # POURING（浇筑）
        pouring_cfg = rules_cfg.get("pouring", {})  # 获取浇筑配置
        self.pouring_enabled = pouring_cfg.get("enabled", True)  # 是否启用浇筑检测
        self.pouring_target = pouring_cfg.get("target", 16.55)  # 浇筑目标重量
        self.pouring_tolerance = pouring_cfg.get("tolerance", 1.0)  # 浇筑容差
        self.pouring_require_stable = pouring_cfg.get("require_stable", True)  # 是否需要稳定确认

        # REMOVED（拿走钢包）
        removed_cfg = rules_cfg.get("removed", {})  # 获取拿走钢包配置
        self.removed_enabled = removed_cfg.get("enabled", True)  # 是否启用拿走检测
        self.empty_threshold = removed_cfg.get("empty_threshold", 0.0)  # 空秤阈值
        self.removed_require_stable = removed_cfg.get("require_stable", True)  # 是否需要稳定确认

        # ---- 发送配置 ----
        send_cfg = self.config.get("send", {})  # 获取发送配置节
        self.send_enabled = send_cfg.get("enabled", True)  # 是否启用发送
        self.allow_duplicate = send_cfg.get("allow_duplicate", False)  # 是否允许重复事件
        self.min_send_interval = send_cfg.get("min_interval", 1.0)  # 最小发送间隔（秒）

        # ---- JSON配置 ----
        json_cfg = self.config.get("json", {})  # 获取JSON配置节
        self.time_format = json_cfg.get("time_format", "%Y-%m-%d %H:%M:%S.%f")  # 时间格式
        self.time_digits = json_cfg.get("time_digits", 3)  # 毫秒位数
        self.ensure_ascii = json_cfg.get("ensure_ascii", False)  # JSON是否转义中文

        # ---- 历史配置 ----
        history_cfg = self.config.get("history", {})  # 获取历史配置节
        self.event_history_size = history_cfg.get("event_history_size", 1000)  # 事件历史最大长度
        self.error_history_size = history_cfg.get("error_history_size", 1000)  # 错误历史最大长度

        # ---- 调试配置 ----
        debug_cfg = self.config.get("debug", {})  # 获取调试配置节
        self.debug_enabled = debug_cfg.get("enabled", True)  # 是否启用调试输出
        self.print_ocr = debug_cfg.get("print_ocr", False)  # 是否打印OCR结果
        self.print_event = debug_cfg.get("print_event", True)  # 是否打印事件
        self.print_error = debug_cfg.get("print_error", True)  # 是否打印错误
        self.print_image_save = debug_cfg.get("print_image_save", False)  # 是否打印事件图片保存

    # =========================================================
    # 重置状态
    # =========================================================

    def reset(self):
        """重置所有运行时状态（开始新的称重流程时调用）"""
        self.history = deque(maxlen=self.history_size)  # 初始化值历史队列，自动限制长度
        self.state = self.EMPTY  # 初始状态为空秤
        self.candidate_state = None  # 候选状态（用于连续帧确认）
        self.candidate_count = 0  # 候选状态连续出现次数
        self.last_value = None  # 上一个有效值
        self.last_value_time = None  # 上一个有效值的时间
        self.stable_value = None  # 稳定值

        # pending机制相关（等待确认的可疑值）
        self.pending_value = None  # 暂存的可疑值
        self.pending_frame_idx = None  # 可疑值对应的帧索引
        self.pending_after_values = []  # 可疑值后面的值（用于上下文判断）
        self.pending_count = 0  # pending已收集的后文数量

        # 事件相关
        self.last_event_type = None  # 上一次发送的事件类型
        self.last_event_time = 0  # 上一次发送事件的时间
        self.event_history = []  # 事件历史列表
        self.error_history = []  # 错误历史列表

    # =========================================================
    # 基础判断
    # =========================================================

    def is_empty(self, value):
        """判断是否为空秤（值小于等于空秤阈值）"""
        return value <= self.empty_threshold

    def is_ladle_weight(self, value):
        """判断是否为钢包放入重量（在目标值±容差范围内）"""
        if not self.ladle_enabled:  # 如果未启用钢包放入检测，直接返回False
            return False
        return abs(value - self.ladle_target) <= self.ladle_tolerance  # 判断是否在目标范围内

    def is_pouring_weight(self, value):
        """判断是否为浇筑重量（在目标值±容差范围内）"""
        if not self.pouring_enabled:  # 如果未启用浇筑检测，直接返回False
            return False
        return abs(value - self.pouring_target) <= self.pouring_tolerance  # 判断是否在目标范围内

    # =========================================================
    # 趋势判断
    # =========================================================

    def is_stable(self):
        """判断最近N帧是否稳定（最大值-最小值 <= 稳定容差）"""
        if len(self.history) < self.trend_points:  # 历史数据不足，无法判断
            return False
        values = list(self.history)[-self.trend_points:]  # 取最近trend_points个值
        return max(values) - min(values) <= self.stable_tolerance  # 判断波动范围是否在容差内

    def is_increasing(self):
        """判断最近N帧是否递增（每一帧都 >= 前一帧）"""
        if len(self.history) < self.trend_points:  # 历史数据不足
            return False
        values = list(self.history)[-self.trend_points:]  # 取最近trend_points个值
        return all(values[i] >= values[i - 1] for i in range(1, len(values)))  # 检查是否每个值都 >= 前一个值

    def is_decreasing(self):
        """判断最近N帧是否递减（每一帧都 <= 前一帧）"""
        if len(self.history) < self.trend_points:  # 历史数据不足
            return False
        values = list(self.history)[-self.trend_points:]  # 取最近trend_points个值
        return all(values[i] <= values[i - 1] for i in range(1, len(values)))  # 检查是否每个值都 <= 前一个值

    def get_trend(self):
        """获取当前趋势类型"""
        if self.is_stable():  # 稳定优先判断
            return self.NORMAL_STABLE
        if self.is_increasing():  # 其次判断递增
            return self.NORMAL_INCREASE
        if self.is_decreasing():  # 再判断递减
            return self.NORMAL_DECREASE
        return self.UNKNOWN  # 无法判断

    # =========================================================
    # 前文趋势
    # =========================================================

    def get_before_trend(self):
        """获取前文趋势（用于上下文判断）"""
        if len(self.history) < self.context_before_points:  # 前文数据不足
            return self.UNKNOWN

        values = list(self.history)[-self.context_before_points:]  # 取前文数据

        # 判断是否稳定
        if max(values) - min(values) <= self.context_tolerance:
            return self.NORMAL_STABLE

        # 判断是否递增
        if all(values[i] >= values[i - 1] for i in range(1, len(values))):
            return self.NORMAL_INCREASE

        # 判断是否递减
        if all(values[i] <= values[i - 1] for i in range(1, len(values))):
            return self.NORMAL_DECREASE

        return self.UNKNOWN  # 无法判断

    # =========================================================
    # 获取任意值序列趋势
    # =========================================================

    def _get_values_trend(self, values):
        """获取任意值序列的趋势"""
        if len(values) < 2:  # 至少需要2个值才能判断趋势
            return self.UNKNOWN

        # 判断是否稳定
        if max(values) - min(values) <= self.context_tolerance:
            return self.NORMAL_STABLE

        # 判断是否递增
        if all(values[i] >= values[i - 1] for i in range(1, len(values))):
            return self.NORMAL_INCREASE

        # 判断是否递减
        if all(values[i] <= values[i - 1] for i in range(1, len(values))):
            return self.NORMAL_DECREASE

        return self.UNKNOWN  # 无法判断

    # =========================================================
    # 上下文异常判断（核心）
    # =========================================================

    def is_context_abnormal(self, candidate, after_values):
        """
        前文 + 当前 + 后文 判断 candidate 是否为孤立异常值
        核心思想：观察前文趋势 → 候选值 → 后文趋势是否一致
        参数：
            candidate: 待判断的候选值
            after_values: 后文值列表
        返回：
            True: 候选值是孤立异常
            False: 候选值正常
        """
        # 检查前置条件
        if not self.context_enabled:  # 未启用上下文判断
            return False
        if len(self.history) < self.context_before_points:  # 前文数据不足
            return False
        if len(after_values) < self.context_after_points:  # 后文数据不足
            return False

        before_values = list(self.history)[-self.context_before_points:]  # 获取前文数据
        before_trend = self.get_before_trend()  # 获取前文趋势

        # ---- 前文递增 ----
        if before_trend == self.NORMAL_INCREASE:
            # 检查后文是否继续递增（如果后文不是递增，则不判断为异常，因为可能是真实变化）
            after_normal = all(after_values[i] >= after_values[i - 1] for i in range(1, len(after_values)))
            if not after_normal:  # 后文不是递增，不判断为异常
                return False

            before_last = before_values[-1]  # 前文最后一个值
            after_first = after_values[0]  # 后文第一个值

            # 候选值反向下降 → 异常
            if candidate < before_last:
                return True

            # 候选值远高于后文 → 异常
            if candidate - after_first > self.context_max_deviation:
                return True

            return False  # 正常

        # ---- 前文递减 ----
        elif before_trend == self.NORMAL_DECREASE:
            # 检查后文是否继续递减
            after_normal = all(after_values[i] <= after_values[i - 1] for i in range(1, len(after_values)))
            if not after_normal:  # 后文不是递减，不判断为异常
                return False

            last_before = before_values[-1]  # 前文最后一个值
            first_after = after_values[0]  # 后文第一个值

            # 候选值反向上升 → 异常
            if candidate > last_before:
                return True

            # 候选值远低于后文 → 异常
            if first_after - candidate > self.context_max_deviation:
                return True

        # ---- 前文稳定 ----
        elif before_trend == self.NORMAL_STABLE:
            center = sum(before_values) / len(before_values)  # 前文中心值
            after_center = sum(after_values) / len(after_values)  # 后文中心值

            # 前后都稳定且中心接近
            if abs(center - after_center) <= self.context_tolerance:
                # 候选值偏离中心太远 → 异常
                if abs(candidate - center) > self.context_max_deviation:
                    return True

        return False  # 默认正常

    # =========================================================
    # 状态检测与确认
    # =========================================================

    def detect_state(self, value):
        """检测当前值对应的业务状态"""
        if self.removed_enabled and self.is_empty(value):  # 如果启用了拿走检测且值为空
            return self.EMPTY  # 返回空秤状态
        if self.is_ladle_weight(value):  # 如果是钢包放入重量
            return self.LADLE_PLACED  # 返回钢包已放入状态
        if self.is_pouring_weight(value):  # 如果是浇筑重量
            return self.POURING  # 返回浇筑状态
        return None  # 无法识别状态

    def confirm_state(self, candidate):
        """
        连续帧状态确认

        只有当候选状态连续出现 stable_frames 次后，才确认状态变化
        这样可以避免短暂波动导致的状态频繁切换
        """
        if candidate is None:  # 没有候选状态
            self.candidate_state = None  # 重置候选
            self.candidate_count = 0
            return None

        # 候选状态与当前状态相同，重置候选（状态没有变化）
        if candidate == self.state:
            self.candidate_state = None
            self.candidate_count = 0
            return None

        # 候选状态与之前的候选状态相同，累加计数
        if candidate == self.candidate_state:
            self.candidate_count += 1
        else:  # 新的候选状态，重置计数
            self.candidate_state = candidate
            self.candidate_count = 1

        # 达到稳定帧数，确认状态变化
        if self.candidate_count >= self.stable_frames:
            old_state = self.state  # 保存旧状态
            self.state = candidate  # 更新为新状态
            self.candidate_state = None  # 重置候选
            self.candidate_count = 0

            if self.debug_enabled:  # 调试模式下打印状态变化
                print(f"[STATE] {old_state} -> {candidate}")
            return old_state  # 返回旧状态（用于触发事件）

        return None  # 尚未确认

    # =========================================================
    # 事件类型映射
    # =========================================================

    @staticmethod
    def get_event_type(old_state, new_state):
        """状态变化 → 事件类型映射"""
        # EMPTY -> LADLE_PLACED（放钢包）
        if old_state == "EMPTY" and new_state == "LADLE_PLACED":
            return "LADLE_PLACED"

        # EMPTY -> POURING（直接进入浇筑，支持程序启动时已处于浇筑状态）
        if old_state == "EMPTY" and new_state == "POURING":
            return "POURING"

        # LADLE_PLACED -> POURING（放钢包后浇筑）
        if old_state == "LADLE_PLACED" and new_state == "POURING":
            return "POURING"

        # POURING -> EMPTY（拿走钢包）
        if old_state == "POURING" and new_state == "EMPTY":
            return "FULLREMOVED"

        # LADLE_PLACED -> EMPTY（提前拿走）
        if old_state == "LADLE_PLACED" and new_state == "EMPTY":
            return "EMPTYREMOVED"

        return None  # 无法映射

    # =========================================================
    # 事件创建与保存
    # =========================================================

    def create_event(self, event_type, value, frame_idx):
        """创建业务事件对象"""
        return {
            "type": event_type,  # 事件类型
            "device": self.device_name,  # 设备名称
            "weight": round(float(value), self.decimal_places),  # 重量值
            "frame_idx": frame_idx,  # 帧索引
            "time": datetime.now()  # 当前时间
        }

    def save_event_history(self, event):
        """保存事件到历史列表"""
        self.event_history.append(event)  # 追加到历史
        if len(self.event_history) > self.event_history_size:  # 超过最大长度
            self.event_history.pop(0)  # 移除最早的事件

    def save_error(self, value, reason, frame_idx):
        """保存OCR错误到历史列表"""
        self.error_history.append({  # 创建错误记录
            "value": value,  # 错误值
            "last_value": self.last_value,  # 上一个有效值
            "reason": reason,  # 错误原因
            "frame_idx": frame_idx,  # 帧索引
            "time": datetime.now()  # 当前时间
        })
        if len(self.error_history) > self.error_history_size:  # 超过最大长度
            self.error_history.pop(0)  # 移除最早的错误

        if self.debug_enabled and self.print_error:  # 调试模式下打印错误
            print(f"[OCR ERROR] frame={frame_idx} value={value} reason={reason}")

    # =========================================================
    # 发送控制
    # =========================================================

    def can_send(self, event):
        """
        判断是否允许发送事件

        限制条件：
        1. 发送开关必须启用
        2. 必须满足最小发送间隔
        3. 不允许重复事件（除非配置允许）
        """
        if not self.send_enabled:  # 发送开关未启用
            return False

        now = time.time()  # 当前时间

        # 检查发送间隔
        if now - self.last_event_time < self.min_send_interval:
            return False

        # 检查重复事件
        if not self.allow_duplicate and self.last_event_type == event["type"]:
            return False

        return True  # 允许发送

    # =========================================================
    # 接受正常值（核心方法）
    # =========================================================

    def _accept_value(self, value, frame_idx):
        """
        将值加入正常时序历史，并触发状态判断

        流程：
        1. 加入历史
        2. 更新趋势和稳定值
        3. 检测业务状态
        4. 状态确认
        5. 如果状态变化，创建并发送事件
        """
        self.history.append(value)  # 将值加入历史队列

        trend = self.classify_trend(value)  # 分类当前值的趋势
        if trend == self.NORMAL_STABLE:  # 如果是稳定趋势
            self.stable_value = value  # 更新稳定值

        self.last_value = value  # 更新上一个有效值
        self.last_value_time = time.time()  # 更新时间

        # 状态检测与确认
        candidate = self.detect_state(value)  # 检测当前值对应的业务状态
        old_state = self.confirm_state(candidate)  # 连续帧确认状态变化
        event = None  # 初始化事件

        # 状态变化 → 创建事件
        if old_state is not None:
            event_type = self.get_event_type(old_state, self.state)  # 获取事件类型
            if event_type:  # 有效的事件类型
                event = self.create_event(event_type, value, frame_idx)  # 创建事件

                if self.can_send(event):  # 检查是否允许发送
                    self.last_event_type = event_type  # 记录事件类型
                    self.last_event_time = time.time()  # 记录发送时间
                    self.save_event_history(event)  # 保存事件历史

                    if self.debug_enabled and self.print_event:  # 调试模式下打印事件
                        print(f"[EVENT] {event_type} value={value} frame={frame_idx}")
                else:
                    event = None  # 发送被限制，不返回事件

        return trend, event  # 返回趋势和事件

    # =========================================================
    # Pending管理
    # =========================================================

    def _create_pending(self, value, frame_idx):
        """创建pending（可疑值暂存）"""
        self.pending_value = value  # 暂存可疑值
        self.pending_frame_idx = frame_idx  # 记录帧索引
        self.pending_after_values = []  # 清空后文列表
        self.pending_count = 0  # 重置计数

    def _clear_pending(self):
        """清除pending状态"""
        self.pending_value = None
        self.pending_frame_idx = None
        self.pending_after_values = []
        self.pending_count = 0

    def _is_current_suspicious(self, current):
        """
        判断当前值是否可疑（需要进入pending）

        规则：
        1. 前文稳定：大幅跳变 → 可疑
        2. 前文递增：反向下降超过容差 → 可疑
        3. 前文递减：反向上升超过容差 → 可疑
        """
        if len(self.history) < self.context_before_points:  # 前文数据不足，无法判断
            return False

        before_values = list(self.history)[-self.context_before_points:]  # 获取前文数据
        before_trend = self.get_before_trend()  # 获取前文趋势
        last_value = before_values[-1]  # 前文最后一个值

        # 前文稳定：大幅跳变
        if before_trend == self.NORMAL_STABLE:
            return abs(current - last_value) > self.context_max_deviation

        # 前文递增：反向下降超过容差
        if before_trend == self.NORMAL_INCREASE:
            if current < last_value:  # 当前值小于前文最后一个值
                return last_value - current > self.context_tolerance  # 下降幅度超过容差

        # 前文递减：反向上升超过容差
        if before_trend == self.NORMAL_DECREASE:
            if current > last_value:  # 当前值大于前文最后一个值
                return current - last_value > self.context_tolerance  # 上升幅度超过容差

        return False  # 不怀疑

    def _process_pending(self, current, frame_idx):
        """
        处理pending状态

        流程：
        1. 收集后文值
        2. 后文足够时，用上下文判断pending是否为异常
        3. 如果是异常：丢弃pending，接受当前值
        4. 如果正常：先接受pending，再接受当前值
        """
        self.pending_after_values.append(current)  # 将当前值加入后文列表
        self.pending_count += 1  # 计数加1

        # 后文还不够（需要收集足够多的后文才能判断）
        if len(self.pending_after_values) < self.context_after_points:
            return self._build_result(False, current, self.UNKNOWN, None, "WAIT_CONTEXT", frame_idx)

        # 上下文判断：使用前文、pending值、后文综合判断
        abnormal = self.is_context_abnormal(self.pending_value, self.pending_after_values)

        if abnormal:  # pending被判定为异常
            pending_value = self.pending_value  # 保存可疑值用于错误记录
            pending_frame = self.pending_frame_idx
            self.save_error(pending_value, "CONTEXT_ABNORMAL", pending_frame)  # 记录错误
            self._clear_pending()  # 清除pending

            # 当前值作为正常值处理
            trend, event = self._accept_value(current, frame_idx)
            return self._build_result(True, current, trend, event, "PREVIOUS_OCR_ABNORMAL", frame_idx)

        # pending被判定为正常
        pending_value = self.pending_value  # 保存pending值
        pending_frame = self.pending_frame_idx
        self._clear_pending()  # 清除pending

        # 先接受pending值，再接受当前值
        self._accept_value(pending_value, pending_frame)  # 将pending加入历史
        trend, event = self._accept_value(current, frame_idx)  # 将当前值加入历史

        return self._build_result(True, current, trend, event, "CONTEXT_CONFIRMED", frame_idx)

    # =========================================================
    # 构建返回结果
    # =========================================================

    def _build_result(self, valid, value, trend, event, reason, frame_idx):
        """统一构建返回结果字典"""
        return {
            "valid": valid,  # 是否有效
            "value": value,  # 当前值
            "stable_value": self.stable_value,  # 稳定值
            "state": self.state,  # 当前业务状态
            "trend": trend,  # 趋势
            "event": event,  # 事件（如果有）
            "send": event is not None,  # 是否发送
            "reason": reason,  # 处理原因
            "frame_idx": frame_idx  # 帧索引
        }

    # =========================================================
    # 分类趋势
    # =========================================================

    def classify_trend(self, value):
        """分类当前值的趋势"""
        if self.is_empty(value):  # 空秤值
            return self.EMPTY_VALUE
        if self.is_stable():  # 稳定
            return self.NORMAL_STABLE
        if self.is_increasing():  # 递增
            return self.NORMAL_INCREASE
        if self.is_decreasing():  # 递减
            return self.NORMAL_DECREASE
        return self.UNKNOWN  # 无法分类

    # =========================================================
    # 核心更新方法
    # =========================================================

    def update(self, value, frame_idx):
        """
        每帧调用一次，处理OCR结果

        参数：
            value: OCR识别值（字符串或数字）
            frame_idx: 帧索引（可以不连续）

        返回：
            dict: 包含处理结果的字典
        """
        # ---- 1. OCR转换 ----
        try:
            current = float(value)  # 尝试转换为浮点数
        except (ValueError, TypeError):  # 转换失败
            return self._build_result(False, None, "OCR_FAIL", None, "OCR_FAIL", frame_idx)
        current = round(current, self.decimal_places)  # 四舍五入保留指定小数位

        # ---- 2. 范围检查 ----
        if current < self.min_weight or current > self.max_weight:  # 超出有效范围
            self.save_error(current, "OUT_OF_RANGE", frame_idx)  # 记录错误
            return self._build_result(False, current, self.OCR_ABNORMAL, None, "OUT_OF_RANGE", frame_idx)

        # ---- 3. 第一个有效值 ----
        if self.last_value is None:  # 还没有任何有效值
            trend, event = self._accept_value(current, frame_idx)  # 接受该值
            return self._build_result(True, current, trend, event, "FIRST_VALUE", frame_idx)

        # ---- 4. 处理pending状态 ----
        if self.pending_value is not None:  # 有pending值等待处理
            return self._process_pending(current, frame_idx)

        # ---- 5. 不启用上下文（直接接受） ----
        if not self.context_enabled:  # 未启用上下文判断
            trend, event = self._accept_value(current, frame_idx)  # 直接接受
            return self._build_result(True, current, trend, event, "NORMAL", frame_idx)

        # ---- 6. 判断当前值是否可疑 ----
        if self._is_current_suspicious(current):  # 当前值可疑
            self._create_pending(current, frame_idx)  # 进入pending等待确认
            return self._build_result(False, current, self.OCR_ABNORMAL, None, "WAIT_FUTURE_CONTEXT", frame_idx)

        # ---- 7. 正常值 ----
        trend, event = self._accept_value(current, frame_idx)  # 正常接受
        return self._build_result(True, current, trend, event, "NORMAL", frame_idx)

    # =========================================================
    # JSON输出
    # =========================================================

    def event_to_json(self, event):
        """将事件转换为JSON字符串"""
        if event is None:  # 事件为空
            return None

        timestamp = event["time"].strftime(self.time_format)  # 格式化时间
        if "." in timestamp:  # 处理毫秒
            timestamp = timestamp.split(".")[0] + "." + timestamp.split(".")[1][:self.time_digits]

        # 构建JSON数据
        data = {
            "device": self.device_name,  # 设备名称
            "weight": round(float(event["weight"]), self.decimal_places),  # 重量
            "time": timestamp  # 时间
        }
        return json.dumps(data, ensure_ascii=self.ensure_ascii)  # 序列化为JSON

    # =========================================================
    # 查询接口
    # =========================================================

    def get_event_history(self):
        """获取事件历史列表"""
        return list(self.event_history)

    def get_error_history(self):
        """获取错误历史列表"""
        return list(self.error_history)

    def get_value_history(self):
        """获取值历史列表"""
        return list(self.history)


# ============================================================
# EventImageSaver
# ============================================================

class EventImageSaver:
    """
    事件图片保存器

    功能：
    1. 缓存最近N帧（before_frames + 1 + after_frames）
    2. 事件发生时注册事件
    3. 等待后 after_frames 帧到达后保存
    4. 保存前后共 before_frames + 1 + after_frames 帧

    保存格式：
        events/{frame_idx}_{event_type}/
            {frame_idx-2}.jpg
            {frame_idx-1}.jpg
            {frame_idx}.jpg
            {frame_idx+1}.jpg
            {frame_idx+2}.jpg
    """

    def __init__(self, config):
        """初始化事件图片保存器"""
        image_cfg = config.get("image_save", {})  # 获取图片保存配置

        # ---- 配置参数 ----
        self.normal_enabled = image_cfg.get("enabled", False)  # 是否保存普通图片
        self.event_enabled = image_cfg.get("event_enabled", True)  # 是否保存事件图片

        self.output_dir = image_cfg.get("output_dir", "./result/ocr")  # 普通图片输出目录
        self.event_dir = image_cfg.get("event_dir", "./result/events")  # 事件图片输出目录

        self.before_frames = image_cfg.get("before_frames", 2)  # 事件前保存帧数
        self.after_frames = image_cfg.get("after_frames", 2)  # 事件后保存帧数

        self.draw_result = image_cfg.get("draw_result", True)  # 是否在图片上绘制OCR结果
        self.resize_scale = image_cfg.get("resize_scale", 1.0)  # 图片缩放比例
        self.max_save_side = int(image_cfg.get("max_save_side", 3840))  # 事件图片最大边长（防止放大成超大图）
        self.jpg_quality = int(image_cfg.get("jpg_quality", 92))  # 事件图片 JPEG 质量
        self.max_event_dirs = int(image_cfg.get("max_event_dirs", 50) or 0)  # 事件目录最多保留个数（0=不清理）
        self.event_retention_days = float(image_cfg.get("event_retention_days", 7) or 0)  # 事件图片保留天数（0=不按天数清理）

        # ---- 调试打印开关 ----
        debug_cfg = config.get("debug", {}) or {}
        self.debug_enabled = debug_cfg.get("enabled", False)  # 是否启用调试输出
        self.print_image_save = debug_cfg.get("print_image_save", False)  # 是否打印事件图片保存

        # ---- 运行时状态 ----
        # 帧缓存：保存 before_frames + 1 + after_frames 帧
        self.frame_buffer = deque(maxlen=self.before_frames + 1 + self.after_frames)
        self.pending_events = []  # 等待保存的事件列表

        # ---- 后台保存队列 ----
        # 事件图片保存全部放入队列，由单一后台线程处理；主循环只做轻量入队，不参与
        # 任何 resize / 绘制 / 写盘，彻底避免事件发生时画面卡顿
        self.event_queue = queue.Queue(maxsize=16)  # 队列满则丢弃新事件，防止内存无限增长
        self._worker_thread = threading.Thread(
            target=self._save_worker_loop,
            daemon=True,
            name="event-image-saver",
        )
        self._worker_thread.start()

        # ---- 创建目录 ----
        if self.normal_enabled:  # 如果启用普通图片保存
            os.makedirs(self.output_dir, exist_ok=True)  # 创建输出目录
        if self.event_enabled:  # 如果启用事件图片保存
            os.makedirs(self.event_dir, exist_ok=True)  # 创建事件目录

    # =========================================================
    # 添加帧
    # =========================================================

    def add_frame(self, frame_idx, image, ocr_result=None, det=None):
        """
        添加一帧到缓存

        参数：
            frame_idx: 帧索引
            image: OpenCV图像
            ocr_result: OCR结果（可选）
        """
        if image is None:  # 图像为空
            return

        # 将帧添加到缓存（自动淘汰最早的帧）
        self.frame_buffer.append({
            "frame_idx": frame_idx,  # 帧索引
            "image": image.copy(),  # 复制图像
            "ocr": ocr_result,     # OCR结果
            "det": det             # YOLO检测信息
        })

        # 检查是否有事件可以保存
        self._check_pending_events()

    # =========================================================
    # 注册事件
    # =========================================================

    def register_event(self, event):
        """注册事件，等待后几帧到达后保存"""
        if not self.event_enabled or event is None:  # 未启用事件保存或事件为空
            return

        # 将事件加入等待队列
        self.pending_events.append({
            "event": event,  # 事件对象
            "event_frame": event["frame_idx"]  # 事件帧索引
        })

        # 检查是否有事件可以保存
        self._check_pending_events()

    # =========================================================
    # 检查等待事件
    # =========================================================

    def _check_pending_events(self):
        """检查是否有事件可以完成保存"""
        if not self.pending_events or not self.frame_buffer:  # 没有等待事件或缓存为空
            return

        current_frame = self.frame_buffer[-1]["frame_idx"]  # 当前最新帧索引
        finished = []  # 已完成的事件列表

        for pending in self.pending_events:  # 遍历所有等待事件
            event_frame = pending["event_frame"]  # 事件帧索引
            # 判断后几帧是否已到达
            if current_frame >= event_frame + self.after_frames:
                self._save_event(pending["event"])  # 保存事件图片
                finished.append(pending)  # 标记为已完成

        # 移除已完成的事件
        for item in finished:
            if item in self.pending_events:
                self.pending_events.remove(item)

    # =========================================================
    # 保存事件图片
    # =========================================================

    def _save_event(self, event):
        """保存事件前后共 N 帧图片（仅入队，实际保存由后台线程完成，不阻塞主循环）"""
        event_frame = event["frame_idx"]  # 事件帧索引
        event_type = event["type"]  # 事件类型

        # 选择前后帧范围；此处只传递图像引用（不拷贝像素），由后台线程负责拷贝，
        # 主循环在事件帧的开销仅为构建轻量列表 + 入队，约为 1ms 以内
        start_frame = event_frame - self.before_frames  # 起始帧
        end_frame = event_frame + self.after_frames  # 结束帧
        selected = [
            {
                "frame_idx": item["frame_idx"],  # 帧索引
                "image": item["image"],  # 图像引用（后台线程会 copy，主循环不再拷贝像素）
                "ocr": item.get("ocr"),  # OCR结果
                "det": item.get("det"),  # YOLO检测信息
                "w0": item["image"].shape[1],  # 原始宽度
                "h0": item["image"].shape[0],  # 原始高度
            }
            for item in self.frame_buffer
            if start_frame <= item["frame_idx"] <= end_frame
        ]
        if not selected:  # 缓存中缺少所需帧，跳过
            return

        # 入队由后台线程异步保存；队列满时丢弃该事件，避免拖慢主循环
        try:
            self.event_queue.put_nowait((event, selected))
        except queue.Full:
            if self.debug_enabled and self.print_image_save:
                print(f"[EVENT IMAGE] 保存队列已满，丢弃事件 {event_type} frame={event_frame}")

    def _save_worker_loop(self):
        """后台保存线程主循环：不断从队列取出事件并保存图片"""
        while True:
            try:
                payload = self.event_queue.get(timeout=0.5)  # 定时超时，便于响应程序退出
            except queue.Empty:
                continue
            try:
                event, selected = payload
                self._save_event_worker(event, selected)
            except Exception:
                pass  # 单个事件保存失败不影响后续事件
            finally:
                self.event_queue.task_done()

    def wait(self, timeout=None):
        """等待队列中所有事件图片保存完成（程序退出前调用，避免丢图）"""
        try:
            self.event_queue.join()
        except Exception:
            pass

    def _save_event_worker(self, event, selected):
        """后台线程：缩放 + 绘制 + 保存事件图片"""
        event_frame = event["frame_idx"]  # 事件帧索引
        event_type = event["type"]  # 事件类型
        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")  # 时间戳，防止重跑/长跑覆盖旧图
        event_dir = os.path.join(self.event_dir, f"{ts_str}_{event_frame:08d}_{event_type}")

        try:
            os.makedirs(event_dir, exist_ok=True)  # 创建目录
        except Exception:
            pass

        saved_count = 0  # 实际保存数量

        for item in selected:  # 遍历选中的帧
            frame_idx = item["frame_idx"]  # 帧索引
            image = item["image"].copy()  # 复制图像
            w0 = item["w0"]  # 原始宽度
            h0 = item["h0"]  # 原始高度

            # 缩放图像（限制最大边长，避免放大成超大图导致写盘缓慢）
            if self.resize_scale != 1.0:
                nw = int(w0 * self.resize_scale)
                nh = int(h0 * self.resize_scale)
                if max(nw, nh) > self.max_save_side:
                    ratio = self.max_save_side / float(max(nw, nh))
                    nw = max(1, int(nw * ratio))
                    nh = max(1, int(nh * ratio))
                image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_CUBIC)

            # 绘制 YOLO 检测框（坐标按缩放比例换算）
            det = item.get("det")  # 获取YOLO检测信息
            if det and det.get("box"):
                bx1, by1, bx2, by2 = det["box"]
                sx = image.shape[1] / float(w0)
                sy = image.shape[0] / float(h0)
                bx1, by1, bx2, by2 = (int(bx1 * sx), int(by1 * sy), int(bx2 * sx), int(by2 * sy))
                cv2.rectangle(image, (bx1, by1), (bx2, by2), (0, 255, 255), 2)
                label = f"{det.get('class_name', '')} {det.get('confidence', 0):.2f}".strip()
                if label:
                    cv2.putText(image, label, (bx1, max(0, by1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

            # 绘制OCR结果
            ocr = item.get("ocr")  # 获取OCR结果
            if self.draw_result and ocr:  # 如果启用绘制且有OCR结果
                text = ocr.get("value") or ocr.get("raw") or ""  # 获取文本
                cv2.putText(
                    image,
                    str(text),
                    (10, 35),  # 位置
                    cv2.FONT_HERSHEY_SIMPLEX,  # 字体
                    1.0,  # 字号
                    (0, 255, 0),  # 绿色
                    2,  # 粗细
                    cv2.LINE_AA  # 抗锯齿
                )

            # 保存图片（文件名带时间戳，防止覆盖）
            path = os.path.join(event_dir, f"{frame_idx:08d}_{ts_str}.jpg")
            try:
                if cv2.imwrite(path, image, [cv2.IMWRITE_JPEG_QUALITY, self.jpg_quality]):  # 保存成功
                    saved_count += 1
            except Exception:
                pass

        # 打印保存结果
        total = self.before_frames + 1 + self.after_frames
        if self.debug_enabled and self.print_image_save:
            print(f"[EVENT IMAGE] {event_type} frame={event_frame} saved={saved_count}/{total}")

        # 保存完成后清理缓存与磁盘（适合长时间不间断运行）
        self._cleanup_after_save()

    def _cleanup_after_save(self):
        """保存完成后清理：清空帧缓存（无待处理事件时）+ 按天数/数量删除旧事件目录"""
        # 1) 内存：无待处理事件时清空帧缓存，释放图像副本
        if not self.pending_events:
            self.frame_buffer.clear()

        # 2) 磁盘：清理超期/超量的事件图片目录
        if not os.path.isdir(self.event_dir):
            return
        try:
            # 按保留天数删除超龄目录
            if self.event_retention_days > 0:
                cutoff = time.time() - self.event_retention_days * 86400
                for name in os.listdir(self.event_dir):
                    p = os.path.join(self.event_dir, name)
                    if os.path.isdir(p) and os.path.getmtime(p) < cutoff:
                        shutil.rmtree(p, ignore_errors=True)
            # 按保留数量删除最旧目录
            if self.max_event_dirs > 0:
                entries = []
                for name in os.listdir(self.event_dir):
                    p = os.path.join(self.event_dir, name)
                    if os.path.isdir(p):
                        entries.append((p, os.path.getmtime(p)))
                entries.sort(key=lambda x: x[1])  # 最旧在前
                for p, _ in entries[:-self.max_event_dirs]:
                    shutil.rmtree(p, ignore_errors=True)
        except Exception:
            pass  # 清理失败不影响主流程

    def save_normal_image(self, image, image_file, ocr_result):
        """保存普通OCR结果图"""
        if not self.normal_enabled:  # 未启用普通图片保存
            return

        display = image.copy()  # 复制图像

        # 缩放图像
        if self.resize_scale != 1.0:
            h, w = display.shape[:2]
            display = cv2.resize(
                display,
                (int(w * self.resize_scale), int(h * self.resize_scale)),
                interpolation=cv2.INTER_CUBIC
            )

        # 绘制OCR结果
        if self.draw_result:
            text = ocr_result.get("value") or ocr_result.get("raw") or "None"
            cv2.putText(display, str(text), (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)

        # 保存图片（文件名带时间戳，防止覆盖）
        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(self.output_dir, f"{ts_str}_{image_file}")
        cv2.imwrite(path, display)