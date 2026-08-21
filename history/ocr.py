# # 验证安装是否成功
# import paddleocr
# print(f"PaddleOCR版本: {paddleocr.__version__}")
#
# # 若使用本地推理引擎 paddle_static，可继续验证 PaddlePaddle 与 GPU 是否可用
# import paddle
# print(f"Paddle版本: {paddle.__version__}")
# print(f"GPU可用: {paddle.is_compiled_with_cuda()}")
# print(f"GPU数量: {paddle.device.cuda.device_count()}")
#
#
#
# import aiohttp
#
# print(aiohttp.__version__)


# import yaml
#
# with open(
#     r"../models/PP-OCRv5_mobile_rec_infer/inference.yml",
#     "r",
#     encoding="utf-8"
# ) as f:
#     cfg = yaml.safe_load(f)
#
# print(cfg)





# from paddleocr import TextRecognition
#
# def main():
#     # 初始化识别模型
#     model = TextRecognition(
#         model_dir=r"PP-OCRv5_mobile_rec",
#         device="cpu",          # 如果以后 Paddle GPU 可用改成 gpu:0
#     )
#
#     # 开始识别
#     results = model.predict(
#         input=r"./test_ocr.png",
#         batch_size=1,
#     )
#
#     # 输出结果
#     for res in results:
#         res.print()


import onnxruntime as ort
from rapidocr_onnxruntime import RapidOCR
import time
import os
import cv2


def main():
    print("loading model...")
    time1 = time.time()
    engine = RapidOCR(use_cuda=True, )
    # print(engine.text_det.__dict__)
    # print("=" * 80)
    # print(engine.text_cls.__dict__)
    # print("=" * 80)
    # print(engine.text_rec.__dict__)
    # 初始化RapidOCR，只使用识别模型，关闭检测和分类
    engine2 = RapidOCR(
        use_cuda=True,
        use_det=False,  # 关闭文本检测
        use_cls=False,  # 关闭方向分类（如果您的文本方向正确）
        # 可以指定识别模型路径
        rec_model_path="D:/App/Minconda/envs/ocr/Lib/site-packages/rapidocr_onnxruntime/models/ch_PP-OCRv4_rec_infer.onnx"
    )
    print(f"loading done, Use_time: {time.time() - time1}")
    print("=" * 80)


    print("=" * 80)
    print(f"start_ocr...")
    time2 = time.time()
    result, _ = engine("test_ocr.png")
    result2, _ = engine2("test_ocr.png")
    print(f"475*283imageocr done, Use_time: {time.time() - time2}")
    print(f"截取包含屏幕外围")
    print(f"全套流程,{result}")
    print(f"初始化RapidOCR，只使用识别模型，关闭检测和分类:{result2}")


    print("=" * 80)
    time3 = time.time()
    only_988_result, _ = engine("only_988.png")
    only_988_result2, _ = engine2("only_988.png")
    print(f"316*139image ocr done, Use_time: {time.time() - time3}")
    print(f"截取仅屏幕")
    print(f"全套流程,{only_988_result}")
    print(f"初始化RapidOCR，只使用识别模型，关闭检测和分类:{only_988_result2}")


def ocr_image():
    # 1. 检查onnxruntime是否检测到GPU
    print("可用提供者:", ort.get_available_providers())
    # 如果输出中包含 'CUDAExecutionProvider'，则说明GPU可用

    # 2. 初始化并预热
    engine = RapidOCR(
        use_det=False,  # 关闭文本检测
        use_cls=False,  # 关闭方向分类（如果您的文本方向正确）
        rec_model_path="D:/App/Minconda/envs/ocr/Lib/site-packages/rapidocr_onnxruntime/models/ch_PP-OCRv4_rec_infer.onnx"
        ) # 可以尝试传入 use_cuda=True 参数，具体视版本而定
    # 运行一次空图片或小图片进行预热
    _ = engine("test_ocr.png")

    # 3. 性能测试
    start = time.time()
    result, _ = engine("./only_988.png")
    # result, _ = engine(image)
    elapsed = time.time() - start
    print(f"识别结果: {result}")
    # print(f"{result[0][0]}")
    print(f"耗时: {elapsed:.3f}s")


def ocr_images(imgs_path, save_path):
    # 确保输出目录存在
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    # 1. 检查onnxruntime是否检测到GPU
    print("可用提供者:", ort.get_available_providers())
    # 如果输出中包含 'CUDAExecutionProvider'，则说明GPU可用

    # 2. 初始化并预热
    engine = RapidOCR(
        use_det=False,  # 关闭文本检测
        use_cls=False,  # 关闭方向分类（如果您的文本方向正确）
        rec_model_path="D:/App/Minconda/envs/ocr/Lib/site-packages/rapidocr_onnxruntime/models/ch_PP-OCRv4_rec_infer.onnx"
        ) # 可以尝试传入 use_cuda=True 参数，具体视版本而定
    # 运行一次空图片或小图片进行预热
    _ = engine("test_ocr.png")
    # 定义支持的图像后缀
    valid_extensions = ('.jpg', '.png', '.jpeg', '.bmp', '.tif', '.tiff')
    # 获取以....结尾的文件名称
    image_files = [f for f in os.listdir(imgs_path) if f.lower().endswith(valid_extensions)]

    # Iterate over each image file
    # 遍历获取文件名称列表
    for image_file in image_files:
        # 拼接完整的文件路径
        full_path = os.path.join(imgs_path, image_file)
        # 读取图像
        image = cv2.imread(full_path)
        # # 3. 性能测试
        # start = time.time()
        result, _ = engine(image)
        # result, _ = engine(image)
        # 右上角绘制结果
        h, w = image.shape[:2]
        text = result[0][0]
        print(text)
        # 右上角区域
        cv2.putText(image,text,(0, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0),2, cv2.LINE_AA)
        # 图像放大2倍
        image = cv2.resize(image, (w * 10, h * 10))
        cv2.imshow("Image", image)
        if cv2.waitKey(0)& 0xFF == ord('q'):
            continue

    cv2.destroyWindow("Image")


        # # 保存图像
        # # 构建输出文件路径
        # output_filename = os.path.join(save_path, image_file)
        #
        # # 保存截取后的图像
        # success = cv2.imwrite(output_filename, image)
        # if success:
        #     print(f"已保存: {output_filename}")
        # else:
        #     print(f"错误: 保存失败 {output_filename}")



    # elapsed = time.time() - start
        # print(f"识别结果: {result}")
        # print(f"耗时: {elapsed:.3f}s")


def check(result):
    # 如果没有小数点,则在后两位之前添加小数点1576→15.76
    if "." not in result:
        result = result[:-2] + "." + result[-2:]

    # 错把0.或0识别为Q
    if "Q" in result:
        Q = 0
    # 错把5识别成S
    if "S" in result:
        S = 5
    # 不算小数点,数字总数大于四个数字,跳过
    if len(result) > 4:
        pass
    if result: # 有中文或其他英文
        pass
    # 与上一帧相比数值差8
    if result:
        pass



if __name__ == '__main__':
    # ocr_image()

    im_path = "../../datasets/ocr_images"
    out_path = "../result/"
    ocr_images(im_path, out_path)





"""
问题：0.→ Q，5 → S，一个1未识别到 一个1识别为7，- 识别为·
0不发
放钢包有变化发送
铰纲水变化发
最大钢水发一个
拿走发一个"""