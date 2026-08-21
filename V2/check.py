"""
完整OCR流程测试

图片
 ↓
OCR
 ↓
OCRResultController
 ↓
事件判断
 ↓
JSON
 ↓
事件前2 + 当前 + 后2图片
"""

import os
import time
import cv2
import onnxruntime as ort

from to_ocr import OCRProcessor, load_config
from send_rule import (
    OCRResultController,
    EventImageSaver
)


CONFIG_PATH = "../config/ocr_config.yaml"

IMAGE_DIR = r"D:\Program\Yolo2OCR-EAF-Weighing-Display\datasets/ocr_images/putin"


def main():

    # ========================================================
    # 1. 加载配置
    # ========================================================

    config = load_config(
        CONFIG_PATH
    )

    # ========================================================
    # 2. 初始化
    # ========================================================

    print("=" * 60)

    print("初始化 OCR")

    print("=" * 60)

    ocr = OCRProcessor(
        CONFIG_PATH
    )

    controller = OCRResultController(
        config
    )

    saver = EventImageSaver(
        config
    )

    # ========================================================
    # 3. ONNX Runtime
    # ========================================================

    providers = (
        ort.get_available_providers()
    )

    print(
        "ONNX Provider:",
        providers
    )

    if (
        "CUDAExecutionProvider"
        in providers
    ):

        print(
            "推理设备: CUDA"
        )

    else:

        print(
            "推理设备: CPU"
        )

    # ========================================================
    # 4. 获取图片
    # ========================================================

    extensions = tuple(
        config["ocr"][
            "valid_extensions"
        ]
    )

    image_files = sorted([

        f

        for f in os.listdir(
            IMAGE_DIR
        )

        if f.lower().endswith(
            extensions
        )

    ])

    total = len(
        image_files
    )

    if total == 0:

        print(
            "没有找到图片"
        )

        return

    print(
        f"测试图片数量: {total}"
    )

    print("=" * 60)

    # ========================================================
    # 统计
    # ========================================================

    success_count = 0

    fail_count = 0

    abnormal_count = 0

    event_count = 0

    total_time = 0

    # ========================================================
    # 逐帧处理
    # ========================================================

    for index, image_file in enumerate(
        image_files
    ):

        frame_idx = index

        image_path = os.path.join(
            IMAGE_DIR,
            image_file
        )

        image = cv2.imread(
            image_path
        )

        if image is None:

            print(
                f"[{index + 1}/{total}] "
                f"图片读取失败: "
                f"{image_file}"
            )

            fail_count += 1

            continue

        # ====================================================
        # OCR
        # ====================================================

        start = time.perf_counter()

        ocr_result = ocr.predict(
            image
        )

        elapsed = (
            time.perf_counter()
            - start
        ) * 1000

        total_time += elapsed

        # ====================================================
        # OCR失败
        # ====================================================

        if not ocr_result["success"]:

            fail_count += 1

            temporal_result = {
                "valid": False,
                "value": None,
                "trend": "OCR_FAIL",
                "event": None,
                "send": False,
                "frame_idx": frame_idx
            }

        else:

            success_count += 1

            # ================================================
            # 时序控制器
            # ================================================

            temporal_result = controller.update(

                ocr_result["value"],

                frame_idx
            )

        # ====================================================
        # 无论OCR是否成功，都必须保存到buffer
        #
        # 这样事件发生时才能找到前后帧
        # ====================================================

        saver.add_frame(

            frame_idx,

            image,

            ocr_result
        )

        # ====================================================
        # OCR异常
        # ====================================================

        if (
            temporal_result.get(
                "trend"
            )
            == "OCR_ABNORMAL"
        ):

            abnormal_count += 1

        # ====================================================
        # 事件
        # ====================================================

        event = temporal_result.get(
            "event"
        )

        if event is not None:

            event_count += 1

            # 注册事件
            #
            # 注意：
            # 这里不会立即保存图片
            #
            # 必须等后2帧到达
            # 才真正保存
            # ================================================

            saver.register_event(
                event
            )

            # ================================================
            # JSON
            # ================================================

            json_data = (
                controller.event_to_json(
                    event
                )
            )

            print(
                f"\n[SEND] "
                f"{json_data}"
            )

            # ================================================
            # 真正项目中：
            #
            # send_to_server(json_data)
            # ================================================

        # ====================================================
        # 普通图片保存
        # ====================================================

        saver.save_normal_image(

            image,

            image_file,

            ocr_result
        )

        # ====================================================
        # 调试输出
        # ====================================================

        if config.get(
            "debug",
            {}
        ).get(
            "print_ocr",
            False
        ):

            print(

                f"[{index + 1:03d}/{total}] "

                f"frame={frame_idx} "

                f"raw={ocr_result.get('raw')} "

                f"value={ocr_result.get('value')} "

                f"state={temporal_result.get('state')} "

                f"trend={temporal_result.get('trend')} "

                f"time={elapsed:.1f}ms"

            )

    # ========================================================
    # 统计
    # ========================================================

    avg_time = (

        total_time / total

        if total > 0

        else 0

    )

    print()

    print("=" * 60)

    print("测试完成")

    print("=" * 60)

    print(
        f"总图片: {total}"
    )

    print(
        f"OCR成功: {success_count}"
    )

    print(
        f"OCR失败: {fail_count}"
    )

    print(
        f"OCR异常: {abnormal_count}"
    )

    print(
        f"业务事件: {event_count}"
    )

    print(
        f"平均OCR耗时: "
        f"{avg_time:.2f} ms"
    )

    # ========================================================
    # 打印事件历史
    # ========================================================

    print()

    print(
        "事件历史:"
    )

    for event in controller.get_event_history():

        print(
            controller.event_to_json(
                event
            )
        )

    print()

    print(
        "测试结束"
    )


if __name__ == "__main__":

    main()