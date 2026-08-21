"""
@file: test_ocr_pipeline.py
@time: 2026/08/11
@desc:
    OCR + OCRResultController + JSON + 事件图片
    完整流程测试

    输入：
        已经裁剪好的OCR图片

    流程：
        image
          ↓
        OCRProcessor
          ↓
        OCRResultController
          ↓
        时序判断
          ↓
        业务事件
          ↓
        create_json()
          ↓
        EventImageSaver
          ↓
        保存事件前2 + 当前 + 后2
"""

import os
import cv2
import time

from to_ocr import (
    OCRProcessor,
    OCRResultController,
    EventImageSaver,
    create_json,
    load_config
)


# ============================================================
# 配置
# ============================================================

CONFIG_PATH = "../config/ocr_config.yaml"

IMAGE_DIR = "../../datasets/ocr_images/putin"


# ============================================================
# 主测试
# ============================================================

def test_pipeline():

    print()
    print("=" * 80)
    print("EAF OCR 完整流程测试")
    print("=" * 80)

    # ========================================================
    # 1. 加载配置
    # ========================================================

    config = load_config(
        CONFIG_PATH
    )

    print(
        f"[CONFIG] {CONFIG_PATH}"
    )

    # ========================================================
    # 2. 初始化 OCR
    # ========================================================

    print(
        "[INIT] OCRProcessor..."
    )

    ocr = OCRProcessor(
        CONFIG_PATH
    )

    print(
        "[INIT] OCRProcessor OK"
    )

    # ========================================================
    # 3. 初始化 OCRResultController
    # ========================================================

    print(
        "[INIT] OCRResultController..."
    )

    controller = OCRResultController(
        config
    )

    print(
        "[INIT] OCRResultController OK"
    )

    # ========================================================
    # 4. 初始化事件图片保存器
    # ========================================================

    print(
        "[INIT] EventImageSaver..."
    )

    saver = EventImageSaver(
        config
    )

    print(
        "[INIT] EventImageSaver OK"
    )

    # ========================================================
    # 5. 获取图片
    # ========================================================

    valid_extensions = tuple(
        config[
            "ocr"
        ][
            "valid_extensions"
        ]
    )

    image_files = sorted(
        [
            f
            for f in os.listdir(
                IMAGE_DIR
            )
            if f.lower().endswith(
                valid_extensions
            )
        ]
    )

    total = len(
        image_files
    )

    print(
        f"[TEST] 图片数量: {total}"
    )

    if total == 0:

        print(
            "[ERROR] 没有找到图片"
        )

        return

    print("=" * 80)

    # ========================================================
    # 6. 统计
    # ========================================================

    success_count = 0

    fail_count = 0

    abnormal_count = 0

    event_count = 0

    total_ocr_time = 0.0

    event_history = []

    # ========================================================
    # 7. 模拟视频流逐帧处理
    # ========================================================

    for index, image_file in enumerate(
        image_files
    ):

        # ----------------------------------------------------
        # 当前帧号
        # ----------------------------------------------------

        frame_idx = index

        # ----------------------------------------------------
        # 图片路径
        # ----------------------------------------------------

        image_path = os.path.join(
            IMAGE_DIR,
            image_file
        )

        # ----------------------------------------------------
        # 读取图片
        # ----------------------------------------------------

        image = cv2.imread(
            image_path
        )

        if image is None:

            fail_count += 1

            print(
                f"[IMAGE ERROR] "
                f"{image_file}"
            )

            continue

        # ====================================================
        # OCR
        # ====================================================

        start_time = time.perf_counter()

        ocr_result = ocr.predict(
            image
        )

        elapsed_ms = (
            time.perf_counter()
            -
            start_time
        ) * 1000

        total_ocr_time += elapsed_ms

        raw = ocr_result.get(
            "raw"
        )

        value = ocr_result.get(
            "value"
        )

        success = ocr_result.get(
            "success",
            False
        )

        if success:

            success_count += 1

        else:

            fail_count += 1

        # ====================================================
        # OCRResultController
        # ====================================================

        if value is not None:

            controller_result = (
                controller.update(
                    value=value,
                    frame_idx=frame_idx
                )
            )

        else:

            controller_result = {

                "valid": False,

                "value": None,

                "trend": "OCR_FAIL",

                "state": controller.state,

                "event": None,

                "frame_idx": frame_idx
            }

        # ====================================================
        # 当前帧进入缓存
        #
        # EventImageSaver内部保存最近：
        #
        # 前2帧 + 当前帧
        #
        # 等后2帧出现以后，
        # 才会真正保存5帧。
        # ====================================================

        saver.add_frame(
            frame_idx=frame_idx,
            image=image,
            ocr_result=ocr_result
        )

        # ====================================================
        # 获取结果
        # ====================================================

        trend = controller_result.get(
            "trend",
            "UNKNOWN"
        )

        state = controller_result.get(
            "state",
            controller.state
        )

        event = controller_result.get(
            "event"
        )

        # ====================================================
        # OCR异常
        # ====================================================

        if trend == "OCR_ABNORMAL":

            abnormal_count += 1

            print(
                f"[OCR异常] "
                f"frame={frame_idx} "
                f"value={value} "
                f"last={controller.last_value}"
            )

        # ====================================================
        # 业务事件
        # ====================================================

        if event is not None:

            event_count += 1

            # -----------------------------------------------
            # 保存event_history
            # -----------------------------------------------

            event_history.append(
                event
            )

            # -----------------------------------------------
            # 注册事件图片
            #
            # 当前只有前2+当前
            #
            # EventImageSaver会自动等待后2帧。
            # -----------------------------------------------

            saver.register_event(
                event
            )

            # -----------------------------------------------
            # 创建JSON
            # -----------------------------------------------

            json_data = create_json(
                event,
                config
            )

            # -----------------------------------------------
            # 输出事件
            # -----------------------------------------------

            print()
            print(
                "=" * 80
            )

            print(
                "[BUSINESS EVENT]"
            )

            print(
                f"类型       : "
                f"{event['type']}"
            )

            print(
                f"帧号       : "
                f"{event['frame_idx']}"
            )

            print(
                f"重量       : "
                f"{event['weight']:.2f}"
            )

            print(
                f"时间       : "
                f"{event['time']}"
            )

            print(
                f"JSON       : "
                f"{json_data}"
            )

            print(
                "=" * 80
            )

        # ====================================================
        # 普通测试输出
        #
        # 为了避免输出太多，只显示：
        #
        # 1. OCR成功
        # 2. OCR异常
        # 3. 状态变化
        # ====================================================

        if success:

            print(
                f"[{index + 1:03d}/{total:03d}] "
                f"frame={frame_idx:04d} "
                f"raw={str(raw):<8} "
                f"value={str(value):<8} "
                f"trend={str(trend):<14} "
                f"state={str(state):<14} "
                f"{elapsed_ms:6.1f}ms"
            )

        else:

            print(
                f"[{index + 1:03d}/{total:03d}] "
                f"frame={frame_idx:04d} "
                f"OCR_FAIL"
            )

    # ========================================================
    # 8. 打印 event_history
    # ========================================================

    print()
    print("=" * 80)
    print("EVENT HISTORY")
    print("=" * 80)

    if not event_history:

        print(
            "没有检测到任何业务事件"
        )

    else:

        for index, event in enumerate(
            event_history,
            start=1
        ):

            print(
                f"{index:03d}. "
                f"type={event['type']:<15} "
                f"frame={event['frame_idx']:<6} "
                f"weight={event['weight']:.2f} "
                f"time={event['time']}"
            )

    # ========================================================
    # 9. 最终状态
    # ========================================================

    print()
    print("=" * 80)
    print("FINAL STATE")
    print("=" * 80)

    print(
        f"当前状态: {controller.state}"
    )

    print(
        f"历史值数量: {len(controller.history)}"
    )

    if controller.history:

        print(
            "最近OCR值:"
        )

        for value in controller.history:

            print(
                f"  {value:.2f}"
            )

    # ========================================================
    # 10. 测试统计
    # ========================================================

    avg_time = (
        total_ocr_time / total
        if total > 0
        else 0
    )

    print()
    print("=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)

    print(
        f"总图片数       : {total}"
    )

    print(
        f"OCR成功        : {success_count}"
    )

    print(
        f"OCR失败        : {fail_count}"
    )

    print(
        f"OCR时序异常    : {abnormal_count}"
    )

    print(
        f"业务事件       : {event_count}"
    )

    print(
        f"平均OCR耗时    : {avg_time:.2f} ms"
    )

    print(
        f"最终业务状态   : {controller.state}"
    )

    print("=" * 80)

    print(
        "测试结束"
    )


# ============================================================
# main
# ============================================================

if __name__ == "__main__":

    test_pipeline()

