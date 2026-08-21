
import os
import re
import cv2
import time
import onnxruntime as ort

from rapidocr_onnxruntime import RapidOCR


# ============================================================
# 配置
# ============================================================

REC_MODEL_PATH = (
    r"D:/App/Minconda/envs/ocr/Lib/site-packages/rapidocr_onnxruntime/models/ch_PP-OCRv4_rec_infer.onnx")

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


# ============================================================
# 1. 单帧 OCR 后处理
# ============================================================

def check(result):
    """
    OCR 单帧结果处理。
    目前主要处理：
        Q -> 0
        S -> 5
        · -> .
        中文/其它字符删除
    数字格式：
        1578  -> 15.78
        1400  -> 14.00
        5     -> 0.05
        1.128 -> 暂时保留，后续交给时序模块
    """

    if result is None:
        return None

    result = str(result).strip()

    if not result:
        return None

    # --------------------------------------------------------
    # 删除空格
    # --------------------------------------------------------

    result = result.replace(" ", "")
    result = result.replace("　", "")

    # --------------------------------------------------------
    # OCR 常见字符纠错
    # --------------------------------------------------------

    # 0 -> Q
    result = result.replace("Q", "0")
    result = result.replace("q", "0")

    # 5 -> S
    result = result.replace("S", "5")
    result = result.replace("s", "5")

    # 小数点
    result = result.replace("·", ".")
    result = result.replace("．", ".")
    result = result.replace(",", ".")

    # 负号
    result = result.replace("－", "-")
    result = result.replace("—", "-")
    result = result.replace("−", "-")

    # --------------------------------------------------------
    # 删除中文和其它非法字符
    #
    # 例如：
    #
    # 皖12.22 -> 12.22
    # 皖1S78  -> 1S78
    # --------------------------------------------------------

    result = re.sub(
        r"[^0-9.\-]",
        "",
        result
    )

    if not result:
        return None

    # --------------------------------------------------------
    # 负号检查
    # --------------------------------------------------------

    if result.count("-") > 1:
        return None

    if "-" in result and not result.startswith("-"):
        return None

    # --------------------------------------------------------
    # 小数点检查
    # --------------------------------------------------------

    if result.count(".") > 1:
        return None

    # --------------------------------------------------------
    # 数字数量
    # --------------------------------------------------------

    digits = result.replace(".", "")
    digits = digits.replace("-", "")

    if not digits:
        return None

    # 超过4位数字直接认为异常
    #
    # 例如：
    #
    # 91400
    # 41444
    #

    if len(digits) > 4:
        return None

    # ========================================================
    # 已经有小数点
    # ========================================================

    if "." in result:

        negative = result.startswith("-")

        if negative:
            number = result[1:]
        else:
            number = result

        integer_part, decimal_part = number.split(".")

        # .76 -> 0.76
        if integer_part == "":
            integer_part = "0"

        # ----------------------------------------------------
        # 1.128
        #
        # 暂时保留
        # 后面交给时序模块判断
        # ----------------------------------------------------

        if len(decimal_part) > 2:
            return result

        # 15.7 -> 15.70
        if len(decimal_part) == 1:
            decimal_part += "0"

        result = (
            integer_part
            + "."
            + decimal_part
        )

        if negative:
            result = "-" + result

    # ========================================================
    # 没有小数点
    #
    # 1578 -> 15.78
    # 1400 -> 14.00
    # ========================================================

    else:

        negative = result.startswith("-")

        if negative:
            number = result[1:]
        else:
            number = result

        # 一位
        #
        # 5 -> 0.05
        #

        if len(number) == 1:
            number = "00" + number

        # 两位
        #
        # 15 -> 0.15
        #

        elif len(number) == 2:
            number = "0" + number

        # 最后两位作为小数
        #

        number = (
            number[:-2]
            + "."
            + number[-2:]
        )

        if negative:
            result = "-" + number
        else:
            result = number

    # ========================================================
    # 最终转换
    # ========================================================

    try:

        value = float(result)

    except ValueError:

        return None

    return f"{value:.2f}"


# ============================================================
# 2. 提取 RapidOCR 原始文字
# ============================================================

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

    except Exception as e:

        print(
            f"OCR结果解析失败: {e}"
        )

    return ""


# ============================================================
# 3. 单张图片 OCR
# ============================================================

def ocr_image(
        engine,
        image):

    if image is None:

        return "", None

    try:

        # ----------------------------------------------------
        # 因为现在使用的是纯识别模型
        #
        # 所以直接把 image 传进去
        # ----------------------------------------------------

        result, _ = engine(image)

    except Exception as e:

        print(
            f"OCR推理失败: {e}"
        )

        return "", None

    # --------------------------------------------------------
    # OCR原始结果
    # --------------------------------------------------------

    raw_text = extract_text(
        result
    )

    # --------------------------------------------------------
    # 单帧纠错
    # --------------------------------------------------------

    checked_value = check(
        raw_text
    )

    return (
        raw_text,
        checked_value
    )


# ============================================================
# 4. 批量测试图片
# ============================================================

def ocr_images(
        imgs_path,
        save_path):

    # ========================================================
    # 创建输出目录
    # ========================================================

    os.makedirs(
        save_path,
        exist_ok=True
    )

    # ========================================================
    # 检查 ONNX Runtime
    # ========================================================

    print("=" * 70)
    print("ONNX Runtime Provider")
    print("=" * 70)

    providers = (
        ort.get_available_providers()
    )

    print(
        "可用提供者:",
        providers
    )

    if "CUDAExecutionProvider" in providers:

        print(
            "✓ CUDAExecutionProvider 可用"
        )

    else:

        print(
            "⚠ 未检测到 CUDAExecutionProvider"
        )

    print()

    # ========================================================
    # 初始化 OCR
    # ========================================================

    print("=" * 70)
    print("加载 OCR 模型")
    print("=" * 70)

    engine = RapidOCR(
        use_det=False,
        use_cls=False,
        rec_model_path=REC_MODEL_PATH
    )

    print(
        "OCR 模型加载完成"
    )

    # ========================================================
    # 获取图片
    # ========================================================

    image_files = sorted(
        [
            f
            for f in os.listdir(imgs_path)
            if f.lower().endswith(
                VALID_EXTENSIONS
            )
        ]
    )

    total = len(image_files)

    print()
    print(
        f"共找到 {total} 张图片"
    )

    if total == 0:

        print(
            "没有找到图片"
        )

        return

    # ========================================================
    # 统计
    # ========================================================

    success_count = 0
    fail_count = 0

    total_time = 0

    # ========================================================
    # 开始识别
    # ========================================================

    print()
    print("=" * 70)
    print("开始 OCR")
    print("=" * 70)

    for index, image_file in enumerate(
        image_files
    ):

        image_path = os.path.join(
            imgs_path,
            image_file
        )

        # ----------------------------------------------------
        # 读取图片
        # ----------------------------------------------------

        image = cv2.imread(
            image_path
        )

        if image is None:

            print(
                f"[{index + 1}/{total}] "
                f"读取失败："
                f"{image_file}"
            )

            fail_count += 1

            continue

        # ----------------------------------------------------
        # OCR计时
        # ----------------------------------------------------

        start_time = time.time()

        raw_text, checked_value = (
            ocr_image(
                engine,
                image
            )
        )

        elapsed = (
            time.time()
            -
            start_time
        )

        total_time += elapsed

        # ----------------------------------------------------
        # 判断
        # ----------------------------------------------------

        if checked_value is not None:

            success_count += 1

        else:

            fail_count += 1

        # ====================================================
        # 打印
        # ====================================================

        raw_display = (
            raw_text
            if raw_text
            else "None"
        )

        checked_display = (
            checked_value
            if checked_value is not None
            else "None"
        )

        print(
            f"[{index + 1:03d}/{total}] "
            f"{image_file:<25} "
            f"RAW={raw_display:<10} "
            f"CHECK={checked_display:<10} "
            f"time={elapsed * 1000:.1f}ms"
        )

        # ====================================================
        # 在图片上绘制结果
        # ====================================================

        display_image = image.copy()
        w, h = display_image.shape[:2]
        display_image = cv2.resize(display_image, (h*10, w*10))

        # 原始OCR
        cv2.putText(
            display_image,
            f"{raw_display}",
            (0, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 0),
            2,
            cv2.LINE_AA
        )

        # 处理结果
        cv2.putText(
            display_image,
            f"{checked_display}",
            (0, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

        # ====================================================
        # 保存
        # ====================================================

        output_path = os.path.join(
            save_path,
            image_file
        )
        success = cv2.imwrite(
            output_path,
            display_image
        )

        if not success:

            print(
                f"⚠ 保存失败："
                f"{output_path}"
            )

        # ====================================================
        # 显示
        # ====================================================

        h, w = display_image.shape[:2]

        # 防止图片太大
        max_width = 1000
        max_height = 800

        scale = min(
            max_width / w,
            max_height / h,
            1.0
        )

        if scale < 1:

            display_image = cv2.resize(
                display_image,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_AREA
            )

        cv2.imshow(
            "OCR Test",
            display_image
        )

        # ----------------------------------------------------
        # 按 q 退出
        # ----------------------------------------------------

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):

            print(
                "\n用户退出测试"
            )

            break

    # ========================================================
    # 关闭窗口
    # ========================================================

    cv2.destroyAllWindows()

    # ========================================================
    # 统计
    # ========================================================

    processed = (
        success_count
        +
        fail_count
    )

    if processed > 0:

        avg_time = (
            total_time
            /
            processed
        )

    else:

        avg_time = 0

    print()
    print("=" * 70)
    print("OCR测试完成")
    print("=" * 70)

    print(
        f"总图片数：{total}"
    )

    print(
        f"成功识别：{success_count}"
    )

    print(
        f"识别失败：{fail_count}"
    )

    print(
        f"平均耗时："
        f"{avg_time * 1000:.2f} ms"
    )

    print(
        f"结果目录："
        f"{os.path.abspath(save_path)}"
    )

    print("=" * 70)


# ============================================================
# main
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # 测试图片目录
    # --------------------------------------------------------

    image_path = (
        "../datasets/ocr_images"
    )

    # --------------------------------------------------------
    # 输出目录
    # --------------------------------------------------------

    output_path = (
        "../result"
    )

    ocr_images(
        image_path,
        output_path
    )










#
# import os
# import re
# import cv2
# import time
#
# from rapidocr_onnxruntime import RapidOCR
#
#
# # ============================================================
# # 配置
# # ============================================================
#
# REC_MODEL_PATH = (
#     r"D:/App/Minconda/envs/ocr/"
#     r"Lib/site-packages/"
#     r"rapidocr_onnxruntime/models/"
#     r"ch_PP-OCRv4_rec_infer.onnx"
# )
#
# VALID_EXTENSIONS = (
#     ".jpg",
#     ".jpeg",
#     ".png",
#     ".bmp",
#     ".tif",
#     ".tiff"
# )
#
#
# # ============================================================
# # 1. 创建 OCR
# # ============================================================
#
# def create_ocr_engine():
#
#     engine = RapidOCR(
#         use_det=False,
#         use_cls=False,
#         rec_model_path=REC_MODEL_PATH
#     )
#
#     return engine
#
#
# # ============================================================
# # 2. 提取 RapidOCR 原始文本
# # ============================================================
#
# def extract_text(result):
#
#     if result is None:
#         return ""
#
#     try:
#
#         if len(result) == 0:
#             return ""
#
#         first = result[0]
#
#         if isinstance(first, (list, tuple)):
#
#             if len(first) > 0:
#                 return str(first[0]).strip()
#
#         elif isinstance(first, str):
#
#             return first.strip()
#
#     except Exception as e:
#
#         print(f"解析 OCR 结果失败: {e}")
#
#     return ""
#
#
# # ============================================================
# # 3. 单帧 OCR 后处理
# # ============================================================
#
# def check(result):
#     """
#     单帧 OCR 后处理。
#
#     主要处理：
#
#         Q      -> 0
#         S      -> 5
#         ·      -> .
#         皖12.22 -> 12.22
#         1578   -> 15.78
#         1400   -> 14.00
#         91400  -> 无效
#
#     注意：
#
#         1.128 这种三位小数不在这里强制修改。
#         留给时序模块处理。
#     """
#
#     if result is None:
#         return None
#
#     result = str(result).strip()
#
#     if not result:
#         return None
#
#     # --------------------------------------------------------
#     # 1. 删除空格
#     # --------------------------------------------------------
#
#     result = result.replace(" ", "")
#     result = result.replace("　", "")
#
#     # --------------------------------------------------------
#     # 2. OCR 常见字符纠错
#     # --------------------------------------------------------
#
#     # Q -> 0
#     result = result.replace("Q", "0")
#     result = result.replace("q", "0")
#
#     # S -> 5
#     result = result.replace("S", "5")
#     result = result.replace("s", "5")
#
#     # 小数点
#     result = result.replace("·", ".")
#     result = result.replace("．", ".")
#     result = result.replace(",", ".")
#
#     # 负号
#     result = result.replace("－", "-")
#     result = result.replace("—", "-")
#     result = result.replace("−", "-")
#
#     # --------------------------------------------------------
#     # 3. 删除中文和其它非法字符
#     #
#     # 皖12.22 -> 12.22
#     # 皖1S78 -> 1S78
#     # --------------------------------------------------------
#
#     result = re.sub(
#         r"[^0-9.\-]",
#         "",
#         result
#     )
#
#     if not result:
#         return None
#
#     # --------------------------------------------------------
#     # 4. 负号检查
#     # --------------------------------------------------------
#
#     if result.count("-") > 1:
#         return None
#
#     if "-" in result and not result.startswith("-"):
#         return None
#
#     # --------------------------------------------------------
#     # 5. 小数点检查
#     # --------------------------------------------------------
#
#     if result.count(".") > 1:
#         return None
#
#     # --------------------------------------------------------
#     # 6. 数字数量
#     # --------------------------------------------------------
#
#     digits = result.replace(".", "")
#     digits = digits.replace("-", "")
#
#     if not digits:
#         return None
#
#     # --------------------------------------------------------
#     # 7. 超过4位数字直接认为错误
#     #
#     # 91400 -> None
#     # 41444 -> None
#     # --------------------------------------------------------
#
#     if len(digits) > 4:
#         return None
#
#     # --------------------------------------------------------
#     # 8. 已经有小数点
#     # --------------------------------------------------------
#
#     if "." in result:
#
#         negative = result.startswith("-")
#
#         if negative:
#             number = result[1:]
#         else:
#             number = result
#
#         integer_part, decimal_part = number.split(".")
#
#         # ----------------------------------------------
#         # .76 -> 0.76
#         # ----------------------------------------------
#
#         if integer_part == "":
#             integer_part = "0"
#
#         # ----------------------------------------------
#         # 1.128
#         #
#         # 保留，不在这里强制修改
#         # ----------------------------------------------
#
#         if len(decimal_part) > 2:
#
#             return result
#
#         # ----------------------------------------------
#         # 15.7 -> 15.70
#         # ----------------------------------------------
#
#         if len(decimal_part) == 1:
#             decimal_part += "0"
#
#         result = (
#             integer_part
#             + "."
#             + decimal_part
#         )
#
#         if negative:
#             result = "-" + result
#
#     # --------------------------------------------------------
#     # 9. 没有小数点
#     #
#     # 1578 -> 15.78
#     # 1400 -> 14.00
#     # 5    -> 0.05
#     # --------------------------------------------------------
#
#     else:
#
#         negative = result.startswith("-")
#
#         if negative:
#             number = result[1:]
#         else:
#             number = result
#
#         # ----------------------------------------------------
#         # 一位数字
#         # ----------------------------------------------------
#
#         if len(number) == 1:
#
#             number = (
#                 "0"
#                 + "0"
#                 + number
#             )
#
#         # ----------------------------------------------------
#         # 两位数字
#         # ----------------------------------------------------
#
#         elif len(number) == 2:
#
#             number = (
#                 "0"
#                 + number
#             )
#
#         # ----------------------------------------------------
#         # 三位、四位数字
#         # ----------------------------------------------------
#
#         number = (
#             number[:-2]
#             + "."
#             + number[-2:]
#         )
#
#         if negative:
#             result = "-" + number
#         else:
#             result = number
#
#     # --------------------------------------------------------
#     # 10. 最终转换
#     # --------------------------------------------------------
#
#     try:
#
#         value = float(result)
#
#     except ValueError:
#
#         return None
#
#     return f"{value:.2f}"
#
#
# # ============================================================
# # 4. 生成时序候选值
# # ============================================================
#
# def generate_temporal_candidates(value):
#     """
#     针对 OCR 的异常小数位生成候选。
#
#     例如：
#
#         1.128
#         1.158
#         1.182
#         1.196
#
#     可能对应：
#
#         11.28
#         11.58
#         11.82
#         11.96
#     """
#
#     candidates = []
#
#     if value is None:
#         return candidates
#
#     value = str(value)
#
#     # --------------------------------------------------------
#     # 原始值
#     # --------------------------------------------------------
#
#     try:
#
#         original = f"{float(value):.2f}"
#
#         candidates.append(original)
#
#     except Exception:
#         pass
#
#     # --------------------------------------------------------
#     # 三位小数
#     #
#     # 1.128 -> 11.28
#     # 1.158 -> 11.58
#     # 1.182 -> 11.82
#     # 1.196 -> 11.96
#     # --------------------------------------------------------
#
#     if "." in value:
#
#         integer_part, decimal_part = value.split(".")
#
#         if len(decimal_part) == 3:
#
#             candidate = (
#                 integer_part
#                 + decimal_part[0]
#                 + "."
#                 + decimal_part[1:]
#             )
#
#             try:
#
#                 candidate = (
#                     f"{float(candidate):.2f}"
#                 )
#
#                 if candidate not in candidates:
#                     candidates.append(candidate)
#
#             except Exception:
#                 pass
#
#     return candidates
#
#
# # ============================================================
# # 5. 时序纠错
# # ============================================================
#
# def check_temporal(
#         current_value,
#         previous_value=None,
#         next_value=None,
#         max_diff=8.0):
#     """
#     使用：
#
#         上一帧
#         当前帧
#         下一帧
#
#     对当前 OCR 结果进行判断。
#     """
#
#     if current_value is None:
#
#         return None
#
#     # --------------------------------------------------------
#     # 当前值转换
#     # --------------------------------------------------------
#
#     try:
#
#         current_float = float(
#             current_value
#         )
#
#     except Exception:
#
#         return None
#
#     # --------------------------------------------------------
#     # 上一帧
#     # --------------------------------------------------------
#
#     previous_float = None
#
#     if previous_value is not None:
#
#         try:
#
#             previous_float = float(
#                 previous_value
#             )
#
#         except Exception:
#             pass
#
#     # --------------------------------------------------------
#     # 下一帧
#     # --------------------------------------------------------
#
#     next_float = None
#
#     if next_value is not None:
#
#         try:
#
#             next_float = float(
#                 next_value
#             )
#
#         except Exception:
#             pass
#
#     # ========================================================
#     # 情况1：
#     # 前后帧相同
#     #
#     # 11.28
#     # 1.128
#     # 11.28
#     #
#     # 当前帧直接使用前后帧
#     # ========================================================
#
#     if (
#         previous_float is not None
#         and
#         next_float is not None
#     ):
#
#         if abs(
#             previous_float
#             -
#             next_float
#         ) < 0.001:
#
#             if abs(
#                 current_float
#                 -
#                 previous_float
#             ) > 0.001:
#
#                 return (
#                     f"{previous_float:.2f}"
#                 )
#
#     # ========================================================
#     # 情况2：
#     # 当前值与上一帧差距过大
#     # ========================================================
#
#     if previous_float is not None:
#
#         diff_previous = abs(
#             current_float
#             -
#             previous_float
#         )
#
#         if diff_previous > max_diff:
#
#             # 如果下一帧和上一帧接近
#             # 说明当前帧大概率错误
#
#             if next_float is not None:
#
#                 diff_next_previous = abs(
#                     next_float
#                     -
#                     previous_float
#                 )
#
#                 if diff_next_previous <= max_diff:
#
#                     return (
#                         f"{previous_float:.2f}"
#                     )
#
#             return None
#
#     # ========================================================
#     # 情况3：
#     # 当前值与下一帧差距过大
#     # ========================================================
#
#     if next_float is not None:
#
#         diff_next = abs(
#             current_float
#             -
#             next_float
#         )
#
#         if diff_next > max_diff:
#
#             if previous_float is not None:
#
#                 diff_previous_next = abs(
#                     previous_float
#                     -
#                     next_float
#                 )
#
#                 if diff_previous_next <= max_diff:
#
#                     return (
#                         f"{next_float:.2f}"
#                     )
#
#             return None
#
#     # ========================================================
#     # 情况4：
#     # 正常值
#     # ========================================================
#
#     return f"{current_float:.2f}"
#
#
# # ============================================================
# # 6. OCR 单张图片
# # ============================================================
#
# def ocr_single_image(
#         engine,
#         image):
#
#     if image is None:
#
#         return "", None
#
#     try:
#
#         result, _ = engine(image)
#
#     except Exception as e:
#
#         print(
#             f"OCR推理失败: {e}"
#         )
#
#         return "", None
#
#     raw_text = extract_text(
#         result
#     )
#
#     checked_value = check(
#         raw_text
#     )
#
#     return (
#         raw_text,
#         checked_value
#     )
#
#
# # ============================================================
# # 7. 批量 OCR
# # ============================================================
#
# def ocr_images(
#         imgs_path,
#         save_path):
#
#     # ========================================================
#     # 目录检查
#     # ========================================================
#
#     if not os.path.exists(imgs_path):
#
#         print(
#             f"输入目录不存在: {imgs_path}"
#         )
#
#         return
#
#     os.makedirs(
#         save_path,
#         exist_ok=True
#     )
#
#     # ========================================================
#     # 创建 OCR
#     # ========================================================
#
#     print("正在加载 OCR 模型...")
#
#     engine = create_ocr_engine()
#
#     print("OCR 模型加载完成")
#
#     # ========================================================
#     # 获取图片
#     # ========================================================
#
#     image_files = sorted(
#         [
#             f
#             for f in os.listdir(imgs_path)
#             if f.lower().endswith(
#                 VALID_EXTENSIONS
#             )
#         ]
#     )
#
#     total = len(image_files)
#
#     print(
#         f"共找到 {total} 张图片"
#     )
#
#     if total == 0:
#
#         print("没有找到图片")
#
#         return
#
#     # ========================================================
#     # 第一阶段
#     #
#     # 只负责：
#     #
#     # 读取图片
#     # OCR
#     # 保存 OCR 原始结果
#     #
#     # 不显示
#     # 不保存处理图片
#     # ========================================================
#
#     ocr_results = []
#
#     print()
#     print("=" * 70)
#     print("第一阶段：OCR识别")
#     print("=" * 70)
#
#     start_time = time.time()
#
#     for index, image_file in enumerate(
#         image_files
#     ):
#
#         image_path = os.path.join(
#             imgs_path,
#             image_file
#         )
#
#         image = cv2.imread(
#             image_path
#         )
#
#         if image is None:
#
#             print(
#                 f"[{index + 1}/{total}] "
#                 f"读取失败: {image_file}"
#             )
#
#             ocr_results.append(
#                 {
#                     "file": image_file,
#                     "raw": "",
#                     "value": None
#                 }
#             )
#
#             continue
#
#         raw_text, checked_value = (
#             ocr_single_image(
#                 engine,
#                 image
#             )
#         )
#
#         ocr_results.append(
#             {
#                 "file": image_file,
#                 "raw": raw_text,
#                 "value": checked_value
#             }
#         )
#
#         print(
#             f"[{index + 1:03d}/{total}] "
#             f"{image_file:<25} "
#             f"OCR={raw_text:<10} "
#             f"CHECK={checked_value}"
#         )
#
#     ocr_time = (
#         time.time()
#         -
#         start_time
#     )
#
#     print(
#         f"\nOCR完成，耗时："
#         f"{ocr_time:.3f}s"
#     )
#
#     # ========================================================
#     # 第二阶段
#     #
#     # 时序纠错
#     #
#     # 注意：
#     # 这一阶段不读图片
#     # 不显示图片
#     # 不保存图片
#     # ========================================================
#
#
#     print()
#     print("=" * 70)
#     print("第二阶段：时序纠错")
#     print("=" * 70)
#
#     final_results = []
#
#     for i in range(total):
#
#         current = ocr_results[i]
#
#         previous_value = None
#         next_value = None
#
#         # 上一帧
#         if i > 0:
#             previous_value = ocr_results[i - 1]["value"]
#
#         # 下一帧
#         if i < total - 1:
#             next_value = ocr_results[i + 1]["value"]
#
#         # ----------------------------------------------------
#         # 时序判断
#         # ----------------------------------------------------
#
#         final_value = check_temporal(
#             current_value=current["value"],
#             previous_value=previous_value,
#             next_value=next_value,
#             max_diff=8.0
#         )
#
#         # ----------------------------------------------------
#         # 保存结果
#         # ----------------------------------------------------
#
#         final_results.append({
#             "file": current["file"],
#             "raw": current["raw"],
#             "check": current["value"],
#             "final": final_value
#         })
#
#         # ----------------------------------------------------
#         # 日志显示
#         #
#         # None 统一转换成字符串
#         # ----------------------------------------------------
#
#         file_name = str(current["file"])
#
#         raw_text = (
#             str(current["raw"])
#             if current["raw"] is not None
#             else "None"
#         )
#
#         check_value = (
#             str(current["value"])
#             if current["value"] is not None
#             else "None"
#         )
#
#         final_text = (
#             str(final_value)
#             if final_value is not None
#             else "None"
#         )
#
#         print(
#             f"[{i + 1:03d}/{total}] "
#             f"{file_name:<25} "
#             f"OCR={raw_text:<10} "
#             f"CHECK={check_value:<10} "
#             f"FINAL={final_text:<10}"
#         )
#
#     # ========================================================
#     # 第三阶段
#     #
#     # 保存 + 显示
#     #
#     # 这部分和 OCR 完全分开
#     # ========================================================
#
#     print()
#     print("=" * 70)
#     print("第三阶段：保存识别结果")
#     print("=" * 70)
#
#     save_count = 0
#
#     for index, item in enumerate(
#         final_results
#     ):
#
#         image_file = item["file"]
#
#         image_path = os.path.join(
#             imgs_path,
#             image_file
#         )
#
#         # ----------------------------------------------------
#         # 重新读取原图
#         #
#         # 注意：
#         # 这里不再使用第一阶段的 image 变量
#         # ----------------------------------------------------
#
#         image = cv2.imread(
#             image_path
#         )
#
#         if image is None:
#
#             print(
#                 f"读取失败: {image_file}"
#             )
#
#             continue
#
#         # ----------------------------------------------------
#         # 最终显示文本
#         # ----------------------------------------------------
#
#         final_value = item["final"]
#
#         if final_value is None:
#
#             display_text = (
#                 f"OCR: {item['raw']} "
#                 f"INVALID"
#             )
#
#         else:
#
#             display_text = (
#                 f"{final_value}"
#             )
#
#         # ----------------------------------------------------
#         # 绘制最终结果
#         # ----------------------------------------------------
#
#         cv2.putText(
#             image,
#             display_text,
#             (0, 12),
#             cv2.FONT_HERSHEY_SIMPLEX,
#             0.5,
#             (255, 255, 0),
#             2,
#             cv2.LINE_AA
#         )
#
#         # ----------------------------------------------------
#         # 保存
#         #
#         # 先保存！
#         # ----------------------------------------------------
#
#         output_path = os.path.join(
#             save_path,
#             image_file
#         )
#
#         success = cv2.imwrite(
#             output_path,
#             image
#         )
#
#         if success:
#
#             save_count += 1
#
#             print(
#                 f"[{index + 1:03d}/{total}] "
#                 f"保存成功: "
#                 f"{output_path}"
#             )
#
#         else:
#
#             print(
#                 f"[{index + 1:03d}/{total}] "
#                 f"保存失败: "
#                 f"{output_path}"
#             )
#
#         # ====================================================
#         # 显示
#         #
#         # 保存完成后才显示
#         # ====================================================
#
#         display_image = cv2.resize(
#             image,
#             None,
#             fx=5,
#             fy=5,
#             interpolation=cv2.INTER_NEAREST
#         )
#
#         cv2.imshow(
#             "OCR Result",
#             display_image
#         )
#
#         # ----------------------------------------------------
#         # 每张图片停留500ms
#         #
#         # q：立即退出显示
#         #
#         # 但是注意：
#         # 即使退出显示，前面已经保存的图片不会丢失。
#         # ----------------------------------------------------
#
#         key = cv2.waitKey(500) & 0xFF
#
#         if key == ord("q"):
#
#             print(
#                 "用户退出图像显示"
#             )
#
#             break
#
#     # ========================================================
#     # 关闭窗口
#     # ========================================================
#
#     cv2.destroyAllWindows()
#
#     # ========================================================
#     # 最终统计
#     # ========================================================
#
#     valid_count = sum(
#         1
#         for item in final_results
#         if item["final"] is not None
#     )
#
#     invalid_count = (
#         total
#         -
#         valid_count
#     )
#
#     print()
#     print("=" * 70)
#     print("处理完成")
#     print("=" * 70)
#
#     print(
#         f"图片总数：{total}"
#     )
#
#     print(
#         f"有效结果：{valid_count}"
#     )
#
#     print(
#         f"无效结果：{invalid_count}"
#     )
#
#     print(
#         f"成功保存：{save_count}"
#     )
#
#     print(
#         f"保存目录：{os.path.abspath(save_path)}"
#     )
#
#     print("=" * 70)
#
#
# # ============================================================
# # main
# # ============================================================
#
# if __name__ == "__main__":
#
#     im_path = "../datasets/ocr_images"
#
#     out_path = "./post-processing_result"
#
#     ocr_images(
#         im_path,
#         out_path
#     )
#
