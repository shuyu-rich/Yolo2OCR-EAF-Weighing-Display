import yaml
from ultralytics import YOLO


def load_config(config_path):
    """加载YAML配置文件"""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class YOLOProcessor:
    """
    OCR处理器

    功能：
    1. 初始化yolo目标检测模型
    2. 执行目标检测
    """

    def __init__(self, config_path):
        """初始化YOLO处理器"""
        self.config = load_config(config_path)

        # ---- YOLO配置 ----
        ocr_cfg = self.config.get("ocr", {})
        self.rec_model_path = ocr_cfg.get("rec_model_path")      # 识别模型路径



        # ---- 初始化yolo模型 ----
        self.model = YOLO(self.rec_model_path)

    # 提取OCR原始文字
    @staticmethod
    def extract_text(self, image):
        """
        经过YOLO目标检测，目标类别为1时，返回截取目标结果图像
        参数：
            image: 图像
        返回：
            result_img: 返回截取目标的图像结果，失败返回空
        """
        if image is None:
            return ""

        try:
            if len(image) == 1:
                self.model(image)



        except Exception:
            return ""

        return ""