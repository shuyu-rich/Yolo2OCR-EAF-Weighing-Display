"""
@file: seven_segment_ocr.py
@time: 2026/08/11
@desc:
    基于 OpenCV 的七段数码管专用识别器

    输入:
        YOLO 裁剪后的屏幕 ROI image

    输出:
        {
            "raw": "1578",
            "value": "15.78",
            "success": True,
            "elapsed_ms": 2.35
        }

    支持:
        0 ~ 9
        .
        -
"""

import cv2
import numpy as np
import time


class SevenSegmentOCR:

    # ============================================================
    # 七段数码管编码
    #
    #       ---- a ----
    #      |           |
    #      f           b
    #      |           |
    #       ---- g ----
    #      |           |
    #      e           c
    #      |           |
    #       ---- d ----
    #
    # 1 = segment 点亮
    # ============================================================

    DIGIT_SEGMENTS = {
        "0": "abcedf",
        "1": "bc",
        "2": "abdeg",
        "3": "abcdg",
        "4": "bcfg",
        "5": "acdfg",
        "6": "acdefg",
        "7": "abc",
        "8": "abcdefg",
        "9": "abcdfg",
    }

    # 修正 0 的顺序，仅用于内部统一
    DIGIT_SEGMENTS = {
        "0": set("abcdef"),
        "1": set("bc"),
        "2": set("abdeg"),
        "3": set("abcdg"),
        "4": set("bcfg"),
        "5": set("acdfg"),
        "6": set("acdefg"),
        "7": set("abc"),
        "8": set("abcdefg"),
        "9": set("abcdfg"),
    }

    def __init__(self, config=None):

        config = config or {}

        # --------------------------------------------------------
        # 图像预处理
        # --------------------------------------------------------
        self.scale = config.get("scale", 4)

        self.blur_kernel = config.get("blur_kernel", 3)

        self.threshold_method = config.get(
            "threshold_method",
            "otsu"
        )

        self.invert = config.get(
            "invert",
            "auto"
        )

        # --------------------------------------------------------
        # 字符区域过滤
        # --------------------------------------------------------
        self.min_char_height_ratio = config.get(
            "min_char_height_ratio",
            0.35
        )

        self.min_char_width_ratio = config.get(
            "min_char_width_ratio",
            0.015
        )

        self.max_char_width_ratio = config.get(
            "max_char_width_ratio",
            0.30
        )

        # --------------------------------------------------------
        # segment 判断
        # --------------------------------------------------------
        self.segment_threshold = config.get(
            "segment_threshold",
            0.35
        )

        self.segment_margin = config.get(
            "segment_margin",
            0.18
        )

        # --------------------------------------------------------
        # 字符间距
        # --------------------------------------------------------
        self.merge_gap_ratio = config.get(
            "merge_gap_ratio",
            0.08
        )

        # --------------------------------------------------------
        # 数字格式
        # --------------------------------------------------------
        self.decimal_places = config.get(
            "decimal_places",
            2
        )

        self.max_digits = config.get(
            "max_digits",
            6
        )

        self.allow_negative = config.get(
            "allow_negative",
            True
        )

        self.allow_decimal = config.get(
            "allow_decimal",
            True
        )

    # ============================================================
    # 图像预处理
    # ============================================================

    def preprocess(self, image):
        """
        返回两种二值图:
            binary
            inverted

        用于自动判断七段数码管是亮字还是暗字。
        """

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        if self.blur_kernel > 1:
            k = self.blur_kernel

            if k % 2 == 0:
                k += 1

            gray = cv2.GaussianBlur(
                gray,
                (k, k),
                0
            )

        # OTSU
        _, binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        inverted = cv2.bitwise_not(binary)

        return gray, binary, inverted

    # ============================================================
    # 找候选数字区域
    # ============================================================

    def find_text_region(self, binary):
        """
        从 YOLO 屏幕 ROI 中寻找七段数字整体区域。

        不直接使用 OCR 检测。
        """

        h, w = binary.shape[:2]

        # 横向膨胀：
        # 将一个数字内部的七段尽可能连接起来
        kernel_w = max(
            3,
            int(w * 0.01)
        )

        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (kernel_w, 3)
        )

        morph = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=1
        )

        contours, _ = cv2.findContours(
            morph,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        candidates = []

        min_h = h * self.min_char_height_ratio

        for contour in contours:

            x, y, cw, ch = cv2.boundingRect(contour)

            if ch < min_h:
                continue

            if cw < w * 0.05:
                continue

            # 太宽可能是整个屏幕
            if cw > w * 0.95:
                continue

            candidates.append(
                (x, y, cw, ch)
            )

        if not candidates:
            return None

        # 选择面积最大的区域
        candidates.sort(
            key=lambda box: box[2] * box[3],
            reverse=True
        )

        x, y, cw, ch = candidates[0]

        # 增加少量 padding
        pad_x = max(
            2,
            int(cw * 0.03)
        )

        pad_y = max(
            2,
            int(ch * 0.08)
        )

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)

        x2 = min(w, x + cw + pad_x)
        y2 = min(h, y + ch + pad_y)

        return (
            x1,
            y1,
            x2,
            y2
        )

    # ============================================================
    # 查找字符区域
    # ============================================================

    def find_characters(self, binary):

        h, w = binary.shape[:2]

        contours, _ = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        boxes = []

        min_h = h * self.min_char_height_ratio
        min_w = w * self.min_char_width_ratio
        max_w = w * self.max_char_width_ratio

        for contour in contours:

            x, y, cw, ch = cv2.boundingRect(contour)

            if ch < min_h:
                continue

            if cw < min_w:
                continue

            if cw > max_w:
                continue

            boxes.append(
                (x, y, cw, ch)
            )

        boxes.sort(
            key=lambda b: b[0]
        )

        return boxes

    # ============================================================
    # Segment 采样区域
    # ============================================================

    @staticmethod
    def get_segment_regions(w, h):
        """
        返回七个 segment 的采样矩形。

        不是直接取整个 segment，
        而是取 segment 中间区域。
        """

        mx = int(w * 0.22)
        my = int(h * 0.10)

        x1 = mx
        x2 = w - mx

        y1 = my
        y2 = h - my

        mid_y = h // 2

        # 每个 segment 的采样框
        regions = {

            # 上
            "a": (
                x1,
                int(h * 0.08),
                x2,
                int(h * 0.23)
            ),

            # 右上
            "b": (
                int(w * 0.68),
                y1,
                int(w * 0.90),
                mid_y - int(h * 0.05)
            ),

            # 右下
            "c": (
                int(w * 0.68),
                mid_y + int(h * 0.05),
                int(w * 0.90),
                y2
            ),

            # 下
            "d": (
                x1,
                int(h * 0.77),
                x2,
                int(h * 0.92)
            ),

            # 左下
            "e": (
                int(w * 0.10),
                mid_y + int(h * 0.05),
                int(w * 0.32),
                y2
            ),

            # 左上
            "f": (
                int(w * 0.10),
                y1,
                int(w * 0.32),
                mid_y - int(h * 0.05)
            ),

            # 中
            "g": (
                x1,
                int(h * 0.43),
                x2,
                int(h * 0.57)
            ),
        }

        return regions

    # ============================================================
    # 判断 segment 是否点亮
    # ============================================================

    def segment_score(
        self,
        binary,
        region
    ):

        h, w = binary.shape[:2]

        x1, y1, x2, y2 = region

        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w, x2))

        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h, y2))

        if x2 <= x1 or y2 <= y1:
            return 0.0

        roi = binary[
            y1:y2,
            x1:x2
        ]

        if roi.size == 0:
            return 0.0

        return float(
            np.count_nonzero(roi) /
            roi.size
        )

    # ============================================================
    # 判断一个字符
    # ============================================================

    def recognize_digit(self, char_img):

        if char_img is None:
            return None, 0.0

        if len(char_img.shape) == 3:
            gray = cv2.cvtColor(
                char_img,
                cv2.COLOR_BGR2GRAY
            )
        else:
            gray = char_img

        # 统一尺寸
        target_w = 100
        target_h = 180

        gray = cv2.resize(
            gray,
            (target_w, target_h),
            interpolation=cv2.INTER_AREA
        )

        _, binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        regions = self.get_segment_regions(
            target_w,
            target_h
        )

        segment_values = {}

        for name, region in regions.items():

            score = self.segment_score(
                binary,
                region
            )

            segment_values[name] = score

        # --------------------------------------------------------
        # 计算与每个数字模板的距离
        # --------------------------------------------------------

        best_digit = None
        best_error = float("inf")

        for digit, expected in self.DIGIT_SEGMENTS.items():

            error = 0.0

            for segment in "abcdefg":

                score = segment_values[segment]

                if segment in expected:

                    # 应该亮
                    error += max(
                        0.0,
                        self.segment_threshold - score
                    )

                else:

                    # 应该灭
                    error += max(
                        0.0,
                        score - self.segment_threshold
                    )

            if error < best_error:

                best_error = error
                best_digit = digit

        # --------------------------------------------------------
        # 判断置信度
        # --------------------------------------------------------

        max_error = 7 * self.segment_threshold

        confidence = max(
            0.0,
            1.0 - best_error / max_error
        )

        if confidence < 0.25:
            return None, confidence

        return best_digit, confidence

    # ============================================================
    # 检测负号
    # ============================================================

    def recognize_minus(self, char_img):

        if not self.allow_negative:
            return False

        if char_img is None:
            return False

        gray = cv2.cvtColor(
            char_img,
            cv2.COLOR_BGR2GRAY
        )

        h, w = gray.shape

        gray = cv2.resize(
            gray,
            (100, 180),
            interpolation=cv2.INTER_AREA
        )

        _, binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # 中间横线
        roi = binary[
            int(180 * 0.40):
            int(180 * 0.60),
            int(100 * 0.15):
            int(100 * 0.85)
        ]

        score = np.count_nonzero(
            roi
        ) / roi.size

        return score > 0.25

    # ============================================================
    # 小数点检测
    # ============================================================

    def detect_decimal_point(
        self,
        binary
    ):
        """
        当前字符是否可能是小数点。
        """

        h, w = binary.shape[:2]

        # 小数点一般位于右下区域
        roi = binary[
            int(h * 0.70):h,
            int(w * 0.65):w
        ]

        if roi.size == 0:
            return False

        # 找轮廓
        contours, _ = cv2.findContours(
            roi,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:

            x, y, cw, ch = cv2.boundingRect(
                contour
            )

            area = cv2.contourArea(
                contour
            )

            if area < 2:
                continue

            if cw < w * 0.30 and ch < h * 0.30:
                return True

        return False

    # ============================================================
    # 单字符识别
    # ============================================================

    def recognize_character(
        self,
        char_img
    ):

        digit, confidence = self.recognize_digit(
            char_img
        )

        if digit is not None:
            return digit, confidence

        if self.recognize_minus(char_img):
            return "-", 0.8

        return None, confidence

    # ============================================================
    # 格式化结果
    # ============================================================

    def format_value(self, raw):

        if not raw:
            return None

        raw = raw.strip()

        # --------------------------------------------------------
        # 只保留允许字符
        # --------------------------------------------------------

        cleaned = ""

        for c in raw:

            if c.isdigit():
                cleaned += c

            elif c == "." and self.allow_decimal:
                cleaned += c

            elif c == "-" and self.allow_negative:
                cleaned += c

        if not cleaned:
            return None

        # --------------------------------------------------------
        # 负号只能在最前面
        # --------------------------------------------------------

        if "-" in cleaned:

            if not cleaned.startswith("-"):
                return None

            if cleaned.count("-") > 1:
                return None

        # --------------------------------------------------------
        # 小数点最多一个
        # --------------------------------------------------------

        if cleaned.count(".") > 1:
            return None

        # --------------------------------------------------------
        # 数字数量
        # --------------------------------------------------------

        digits = (
            cleaned
            .replace("-", "")
            .replace(".", "")
        )

        if len(digits) == 0:
            return None

        if len(digits) > self.max_digits:
            return None

        # --------------------------------------------------------
        # 如果没有小数点
        #
        # 1578 -> 15.78
        # 1400 -> 14.00
        # 5    -> 0.05
        # --------------------------------------------------------

        negative = cleaned.startswith("-")

        number = (
            cleaned[1:]
            if negative
            else cleaned
        )

        if "." not in number:

            if len(number) == 1:
                number = "00" + number

            elif len(number) == 2:
                number = "0" + number

            number = (
                number[:-2]
                + "."
                + number[-2:]
            )

        else:

            integer_part, decimal_part = number.split(
                "."
            )

            if integer_part == "":
                integer_part = "0"

            decimal_part = (
                decimal_part
                + "0" * (
                    self.decimal_places
                    - len(decimal_part)
                )
            )

            decimal_part = decimal_part[
                :self.decimal_places
            ]

            number = (
                integer_part
                + "."
                + decimal_part
            )

        if negative:
            number = "-" + number

        try:
            value = float(number)
        except ValueError:
            return None

        return f"{value:.{self.decimal_places}f}"

    # ============================================================
    # 核心预测接口
    # ============================================================

    def predict(self, image):

        start_time = time.perf_counter()

        if image is None:

            return {
                "raw": "",
                "value": None,
                "success": False,
                "elapsed_ms": 0.0
            }

        try:

            # ----------------------------------------------------
            # 放大
            # ----------------------------------------------------

            if self.scale != 1:

                image = cv2.resize(
                    image,
                    None,
                    fx=self.scale,
                    fy=self.scale,
                    interpolation=cv2.INTER_CUBIC
                )

            # ----------------------------------------------------
            # 预处理
            # ----------------------------------------------------

            gray, binary, inverted = self.preprocess(
                image
            )

            # ----------------------------------------------------
            # 自动尝试正反两种二值图
            # ----------------------------------------------------

            results = []

            for binary_img in [
                binary,
                inverted
            ]:

                text_region = self.find_text_region(
                    binary_img
                )

                if text_region is None:
                    continue

                x1, y1, x2, y2 = text_region

                roi = image[
                    y1:y2,
                    x1:x2
                ]

                if roi.size == 0:
                    continue

                # ------------------------------------------------
                # 找字符
                # ------------------------------------------------

                roi_gray = cv2.cvtColor(
                    roi,
                    cv2.COLOR_BGR2GRAY
                )

                _, roi_binary = cv2.threshold(
                    roi_gray,
                    0,
                    255,
                    cv2.THRESH_BINARY + cv2.THRESH_OTSU
                )

                # 如果当前版本反色
                if np.mean(roi_binary) > 127:
                    roi_binary = cv2.bitwise_not(
                        roi_binary
                    )

                char_boxes = self.find_characters(
                    roi_binary
                )

                # ------------------------------------------------
                # 如果找不到字符，尝试整个 ROI
                # ------------------------------------------------

                if not char_boxes:

                    digit, confidence = self.recognize_digit(
                        roi
                    )

                    if digit is not None:

                        raw = digit

                        value = self.format_value(
                            raw
                        )

                        if value is not None:

                            results.append(
                                (
                                    confidence,
                                    raw,
                                    value
                                )
                            )

                    continue

                # ------------------------------------------------
                # 逐字符识别
                # ------------------------------------------------

                raw_chars = []
                confidence_list = []

                for x, y, w, h in char_boxes:

                    char_img = roi[
                        y:y+h,
                        x:x+w
                    ]

                    char, confidence = (
                        self.recognize_character(
                            char_img
                        )
                    )

                    if char is None:
                        continue

                    raw_chars.append(char)
                    confidence_list.append(
                        confidence
                    )

                if not raw_chars:
                    continue

                raw = "".join(raw_chars)

                value = self.format_value(
                    raw
                )

                if value is None:
                    continue

                confidence = (
                    float(
                        np.mean(
                            confidence_list
                        )
                    )
                    if confidence_list
                    else 0.0
                )

                results.append(
                    (
                        confidence,
                        raw,
                        value
                    )
                )

            # ----------------------------------------------------
            # 选择最佳结果
            # ----------------------------------------------------

            if not results:

                elapsed_ms = (
                    time.perf_counter()
                    - start_time
                ) * 1000

                return {
                    "raw": "",
                    "value": None,
                    "success": False,
                    "elapsed_ms": elapsed_ms
                }

            results.sort(
                key=lambda x: x[0],
                reverse=True
            )

            confidence, raw, value = results[0]

            elapsed_ms = (
                time.perf_counter()
                - start_time
            ) * 1000

            return {
                "raw": raw,
                "value": value,
                "success": True,
                "confidence": round(
                    confidence,
                    4
                ),
                "elapsed_ms": round(
                    elapsed_ms,
                    3
                )
            }

        except Exception as e:

            elapsed_ms = (
                time.perf_counter()
                - start_time
            ) * 1000

            return {
                "raw": "",
                "value": None,
                "success": False,
                "elapsed_ms": round(
                    elapsed_ms,
                    3
                ),
                "error": str(e)
            }

if __name__ == '__main__':
    ocr = SevenSegmentOCR({
        "scale": 4,
        "decimal_places": 2,
        "allow_decimal": True,
        "allow_negative": True,
    })

    image = cv2.imread(
        "D:\Program\Yolo2OCR-EAF-Weighing-Display\datasets\ocr_images\putin\whiteday.mp4_000001.jpg"
    )

    result = ocr.predict(image)

    print(result)