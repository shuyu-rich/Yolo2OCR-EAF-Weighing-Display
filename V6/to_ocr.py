"""
@file: to_ocr.py
@time: 2026/08/11
@desc: OCR识别 + OCR结果后处理

功能说明：
1. 加载YAML配置，初始化RapidOCR引擎
2. 执行OCR识别，提取原始文字
3. OCR后处理：字符纠错、数字格式化、非法字符过滤
"""

import re
import time
import yaml
from rapidocr_onnxruntime import RapidOCR


# ============================================================
# 配置加载
# ============================================================

def load_config(config_path):
    """加载YAML配置文件"""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# ============================================================
# OCR处理器
# ============================================================

class OCRProcessor:
    """
    OCR处理器

    功能：
    1. 初始化RapidOCR引擎
    2. 执行OCR识别
    3. 单帧OCR后处理

    后处理流程：
        原始文字 → 字符纠错 → 非法字符过滤 → 数字格式化 → 输出
    """

    def __init__(self, config_path):
        """初始化OCR处理器"""
        self.config = load_config(config_path)

        # ---- OCR配置 ----
        ocr_cfg = self.config.get("ocr", {})
        self.rec_model_path = ocr_cfg.get("rec_model_path")      # 识别模型路径
        self.use_det = ocr_cfg.get("use_det", False)              # 是否启用检测
        self.use_cls = ocr_cfg.get("use_cls", False)              # 是否启用分类
        self.decimal_places = ocr_cfg.get("decimal_places", 2)    # 保留小数位数
        self.max_digits = ocr_cfg.get("max_digits", 4)            # 最大数字位数

        # ---- 字符纠错配置 ----
        correction_cfg = self.config.get("ocr_correction", {})
        self.replace_map = correction_cfg.get("replace", {})      # 字符替换映射
        self.allow_long_decimal = correction_cfg.get("allow_long_decimal", True)  # 允许三位小数

        # ---- 初始化OCR引擎 ----
        self.engine = RapidOCR(
            use_cuda=True,
            use_det=self.use_det,
            use_cls=self.use_cls,
            rec_model_path=self.rec_model_path
        )

        # ---- Det-enabled OCR engine (lazy), for YOLO-cropped target region ----
        self.engine_det = None
        self.det_limit_side_len = int(ocr_cfg.get("det_limit_side_len", 128))

    # 提取OCR原始文字
    @staticmethod
    def extract_text(result):
        """
        从RapidOCR返回结果中提取原始文字
        RapidOCR返回格式：
            [[[坐标], 文本, 置信度], ...]
        参数：
            result: RapidOCR返回的结果
        返回：
            str: 提取的文本，失败返回空字符串
        """
        if result is None:
            return ""

        try:
            if len(result) == 0:
                return ""

            first = result[0]
            if isinstance(first, (list, tuple)):
                if len(first) == 0:
                    return ""
                # det mode: [[box], text, score] -> text at index 1
                if isinstance(first[0], (list, tuple)):
                    if len(first) > 1:
                        return str(first[1]).strip()
                    return ""
                # rec mode: [text, score] -> text at index 0
                return str(first[0]).strip()
            elif isinstance(first, str):
                return first.strip()

        except Exception:
            return ""

        return ""

    # =========================================================
    # OCR后处理（核心）
    # =========================================================

    def check(self, result):
        """
        单帧OCR后处理

        处理流程：
            1. 删除空格
            2. 字符纠错（Q→0, S→5, ·→. 等）
            3. 删除非法字符（中文、特殊符号）
            4. 负号检查
            5. 小数点检查
            6. 数字位数检查
            7. 数字格式化

        格式化规则：
            - 已有小数点：补齐小数位（1.2→1.20）
            - 三位小数（1.128）：保留，交给时序模块处理
            - 无小数点：按规则插入小数点
              - 1578 → 15.78
              - 1400 → 14.00
              - 5   → 0.05

        参数：
            result: OCR原始文字

        返回：
            str: 格式化后的数字，失败返回None
        """
        if result is None:
            return None

        result = str(result).strip()
        if not result:
            return None

        # ---- 1. 删除空格 ----
        result = result.replace(" ", "").replace("　", "")

        # ---- 2. OCR字符纠错 ----
        # 从配置文件读取替换映射，如：Q→0, S→5, ·→.
        for old, new in self.replace_map.items():
            result = result.replace(old, new)

        # ---- 3. 删除非法字符 ----
        # 只保留数字、小数点、负号
        result = re.sub(r"[^0-9.\-]", "", result)
        if not result:
            return None

        # ---- 4. 负号检查 ----
        if result.count("-") > 1:                    # 只能有一个负号
            return None
        if "-" in result and not result.startswith("-"):  # 负号必须在开头
            return None

        # ---- 5. 小数点检查 ----
        if result.count(".") > 1:                    # 只能有一个小数点
            return None

        # ---- 6. 数字位数检查 ----
        digits = result.replace(".", "").replace("-", "")
        if not digits:
            return None
        if len(digits) > self.max_digits:            # 超过最大位数则过滤
            return None

        # ---- 7. 已有小数点 ----
        if "." in result:
            negative = result.startswith("-")
            number = result[1:] if negative else result
            integer_part, decimal_part = number.split(".")

            if integer_part == "":
                integer_part = "0"

            # 三位小数（如1.128）：保留，交给时序模块处理
            if len(decimal_part) > self.decimal_places:
                if not self.allow_long_decimal:
                    return None
                return result

            # 补齐小数位（1.2 → 1.20）
            if len(decimal_part) < self.decimal_places:
                decimal_part += "0" * (self.decimal_places - len(decimal_part))

            result = integer_part + "." + decimal_part
            if negative:
                result = "-" + result

        # ---- 8. 无小数点 ----
        # 按规则插入小数点：
        #   1578 → 15.78（后两位为小数）
        #   1400 → 14.00
        #   5   → 0.05（补足四位：0005 → 00.05 → 0.05）
        else:
            negative = result.startswith("-")
            number = result[1:] if negative else result

            # 补足位数
            if len(number) == 1:
                number = "00" + number      # 5 → 005 → 00.05 → 0.05
            elif len(number) == 2:
                number = "0" + number       # 15 → 015 → 0.15

            # 插入小数点（后两位为小数）
            number = number[:-2] + "." + number[-2:]
            result = "-" + number if negative else number

        # ---- 9. 最终验证 ----
        try:
            value = float(result)
        except ValueError:
            return None

        return f"{value:.{self.decimal_places}f}"

    # =========================================================
    # 单帧OCR
    # =========================================================

    def predict(self, image):
        """
        执行单张图片OCR识别

        流程：
            1. 执行OCR推理
            2. 提取原始文字
            3. 后处理格式化
            4. 统计耗时

        参数：
            image: OpenCV图像（BGR格式）

        返回：
            dict: {
                "raw": str,          # OCR原始文字
                "value": str,        # 后处理后的值
                "success": bool,     # 是否识别成功
                "elapsed_ms": float, # 耗时（毫秒）
                "error": str         # 错误信息（仅失败时存在）
            }
        """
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

        return {
            "raw": raw_text,
            "value": checked_value,
            "success": checked_value is not None,
            "elapsed_ms": elapsed_ms
        }


    # =========================================================
    # YOLO crop OCR (det-enabled)
    # =========================================================

    def _get_det_engine(self):
        """Lazily create the detection-enabled RapidOCR engine."""
        if self.engine_det is None:
            self.engine_det = RapidOCR(
                use_cuda=True,
                use_det=self.use_det,
                use_cls=self.use_cls,
                rec_model_path=self.rec_model_path,
                det_limit_side_len=self.det_limit_side_len,
            )
        return self.engine_det

    def predict_crop(self, image):
        """
        OCR on a YOLO-cropped target region (e.g. 7-seg display).
        Uses detection + recognition so the display digits are segmented
        correctly before reading. Returns the same dict shape as predict().
        """
        if image is None:
            return {"raw": "", "value": None, "success": False}

        start_time = time.perf_counter()

        try:
            engine = self._get_det_engine()
            result, _ = engine(image)
        except Exception as e:
            return {"raw": "", "value": None, "success": False, "error": str(e)}

        raw_text = self.extract_text(result)
        checked_value = self.check(raw_text)
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        return {
            "raw": raw_text,
            "value": checked_value,
            "success": checked_value is not None,
            "elapsed_ms": elapsed_ms
        }

"""
import onnxruntime as ort
providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
session = ort.InferenceSession('./models/ch_PP-OCRv4_rec_infer.onnx', providers=providers)
print(session.get_providers())  # 应该显示 ['CUDAExecutionProvider', 'CPUExecutionProvider']

import onnxruntime as ort
providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
session = ort.InferenceSession('D:/App/Minconda/envs/ocr/Lib/site-packages/rapidocr_onnxruntime/models/ch_PP-OCRv4_rec_infer.onnx', providers=providers)
print(session.get_providers())  # 应该显示 ['CUDAExecutionProvider', 'CPUExecutionProvider']
"""