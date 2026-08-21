"""
@file: to_ocr.py
@time: 2026/08/11
@desc: OCR识别 + OCR结果后处理
"""

import re
import time
import yaml
from rapidocr_onnxruntime import RapidOCR


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class OCRProcessor:

    def __init__(self, config_path):

        self.config = load_config(config_path)

        ocr_cfg = self.config.get("ocr", {})

        self.rec_model_path = ocr_cfg.get("rec_model_path")
        self.use_det = ocr_cfg.get("use_det", False)
        self.use_cls = ocr_cfg.get("use_cls", False)

        self.decimal_places = ocr_cfg.get("decimal_places", 2)
        self.max_digits = ocr_cfg.get("max_digits", 4)

        correction_cfg = self.config.get(
            "ocr_correction",
            {}
        )

        self.replace_map = correction_cfg.get(
            "replace",
            {}
        )

        self.allow_long_decimal = correction_cfg.get(
            "allow_long_decimal",
            True
        )

        self.engine = RapidOCR(
            use_det=self.use_det,
            use_cls=self.use_cls,
            rec_model_path=self.rec_model_path
        )

    # ========================================================
    # 提取OCR原始文字
    # ========================================================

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

    # ========================================================
    # OCR后处理
    # ========================================================

    def check(self, result):

        if result is None:
            return None

        result = str(result).strip()

        if not result:
            return None

        # 删除空格
        result = result.replace(" ", "")
        result = result.replace("　", "")

        # OCR字符纠错
        for old, new in self.replace_map.items():
            result = result.replace(old, new)

        # 删除中文和其它非法字符
        result = re.sub(
            r"[^0-9.\-]",
            "",
            result
        )

        if not result:
            return None

        # -------------------------------
        # 负号检查
        # -------------------------------

        if result.count("-") > 1:
            return None

        if "-" in result and not result.startswith("-"):
            return None

        # -------------------------------
        # 小数点检查
        # -------------------------------

        if result.count(".") > 1:
            return None

        # -------------------------------
        # 数字数量
        # -------------------------------

        digits = (
            result
            .replace(".", "")
            .replace("-", "")
        )

        if not digits:
            return None

        if len(digits) > self.max_digits:
            return None

        # ====================================================
        # 已经包含小数点
        # ====================================================

        if "." in result:

            negative = result.startswith("-")

            number = (
                result[1:]
                if negative
                else result
            )

            integer_part, decimal_part = number.split(".")

            if integer_part == "":
                integer_part = "0"

            # 例如：
            # 1.128
            # 交给时序模块进一步判断
            if len(decimal_part) > self.decimal_places:

                if not self.allow_long_decimal:
                    return None

                return result

            # 1.2 -> 1.20
            if len(decimal_part) < self.decimal_places:

                decimal_part += (
                    "0" *
                    (
                        self.decimal_places -
                        len(decimal_part)
                    )
                )

            result = (
                integer_part +
                "." +
                decimal_part
            )

            if negative:
                result = "-" + result

        # ====================================================
        # 没有小数点
        #
        # 1578 -> 15.78
        # 1400 -> 14.00
        # 5    -> 0.05
        # ====================================================

        else:

            negative = result.startswith("-")

            number = (
                result[1:]
                if negative
                else result
            )

            if len(number) == 1:
                number = "00" + number

            elif len(number) == 2:
                number = "0" + number

            number = (
                number[:-2]
                + "."
                + number[-2:]
            )

            result = (
                "-" + number
                if negative
                else number
            )

        # ====================================================
        # 最终转换
        # ====================================================

        try:

            value = float(result)

        except ValueError:

            return None

        return f"{value:.{self.decimal_places}f}"

    # ========================================================
    # 单帧OCR
    # ========================================================

    def predict(self, image):

        if image is None:

            return {
                "raw": "",
                "value": None,
                "success": False
            }

        start_time = time.perf_counter()

        try:

            result, _ = self.engine(image)

        except Exception as e:

            return {
                "raw": "",
                "value": None,
                "success": False,
                "error": str(e)
            }

        raw_text = self.extract_text(result)

        checked_value = self.check(raw_text)

        elapsed_ms = (
            time.perf_counter() -
            start_time
        ) * 1000

        return {

            "raw": raw_text,

            "value": checked_value,

            "success": checked_value is not None,

            "elapsed_ms": elapsed_ms
        }