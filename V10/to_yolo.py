"""
@file: to_yolo.py
@time: 2026/08/17
@desc: YOLO 目标检测：检测称重显示器（moniter），把检测的目标截图传给 OCR

功能说明：
1. 加载 YAML 配置（code/config/ocr_config.yaml 的 yolo 段）
2. 初始化 Ultralytics YOLO 检测模型（默认 datasets/runs/detect/train-2/weights/best.pt）
3. detect()：对整帧执行目标检测，返回按置信度降序的检测列表
4. find_target()：取目标类别（moniter）最高置信度框，裁剪出目标区域返回

配置示例（ocr_config.yaml 的 yolo 段）：
    yolo:
      enabled: true
      model_path: "datasets/runs/detect/train-2/weights/best.pt"
      imgsz: 640
      conf: 0.25
      iou: 0.45
      device: ""
      max_det: 10
      target_classes: ["moniter"]
      crop_padding: 6
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

try:
    from ultralytics import YOLO  # type: ignore
except Exception:  # pragma: no cover
    YOLO = None


# ============================================================
# 配置加载
# ============================================================

def load_config(config_path):
    """加载 YAML 配置文件"""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _resolve_path(path, base_dir):
    """相对路径基于仓库根目录解析为绝对路径"""
    p = Path(str(path or "")).expanduser()
    if not p.is_absolute():
        p = Path(base_dir) / p
    return str(p)


# ============================================================
# YOLO 处理器
# ============================================================

class YOLOProcessor:
    """
    YOLO 目标检测处理器

    功能：
    1. 初始化 YOLO 目标检测模型
    2. 执行目标检测
    3. 裁剪目标类别区域，供 OCR 识别
    """

    def __init__(self, config_path):
        """初始化 YOLO 处理器"""
        if YOLO is None:
            raise RuntimeError("ultralytics 未安装，请先安装依赖：pip install ultralytics")

        self.config = load_config(config_path)

        # ---- YOLO 配置 ----
        yolo_cfg = self.config.get("yolo", {}) or {}
        self.enabled = bool(yolo_cfg.get("enabled", True))
        base_dir = Path(config_path).resolve().parent.parent.parent  # code/config -> 仓库根目录
        self.model_path = _resolve_path(
            yolo_cfg.get("model_path", "datasets/runs/detect/train-2/weights/best.pt"),
            base_dir,
        )
        self.imgsz = int(yolo_cfg.get("imgsz", 640))
        self.conf = float(yolo_cfg.get("conf", 0.25))
        self.iou = float(yolo_cfg.get("iou", 0.45))
        self.device = str(yolo_cfg.get("device", "") or "")
        self.max_det = int(yolo_cfg.get("max_det", 10))
        self.target_classes = list(yolo_cfg.get("target_classes") or ["moniter"])
        self.crop_padding = int(yolo_cfg.get("crop_padding", 6))

        # ---- 初始化 YOLO 模型 ----
        self.model = YOLO(self.model_path)

    # =========================================================
    # 目标检测
    # =========================================================

    def detect(self, image) -> List[Dict[str, Any]]:
        """
        对整帧执行目标检测

        参数：
            image: OpenCV 图像（BGR 格式）

        返回：
            list: 按置信度降序的检测结果，每项为：
                {
                    "class_id": int,
                    "class_name": str,
                    "confidence": float,
                    "box": (x1, y1, x2, y2)
                }
        """
        if image is None:
            return []

        results = self.model.predict(
            image,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device or None,
            max_det=self.max_det,
            verbose=False,
        )

        dets = []
        for res in results:
            names = res.names
            for box in res.boxes:
                cls_id = int(box.cls[0].item())
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                dets.append({
                    "class_id": cls_id,
                    "class_name": str(names.get(cls_id, str(cls_id))),
                    "confidence": float(box.conf[0].item()),
                    "box": (int(x1), int(y1), int(x2), int(y2)),
                })

        dets.sort(key=lambda d: d["confidence"], reverse=True)
        # print(dets)
        return dets

    # =========================================================
    # 检测 + 裁剪目标区域
    # =========================================================

    def find_target(self, image) -> Tuple[Optional[Any], Dict[str, Any]]:
        """
        检测目标类别（如 moniter）并裁剪目标区域

        参数：
            image: OpenCV 图像（BGR 格式）

        返回：
            (crop, info)：
                crop: 裁剪出的目标区域图像；未检测到目标时返回 None
                info: {
                    "found": bool,               # 是否检测到目标
                    "det": dict | None,          # 命中的检测结果
                    "box": (x1, y1, x2, y2) | None,  # 裁剪框（已含 padding）
                }
        """
        dets = self.detect(image)

        target = None
        for det in dets:
            if det["class_name"] in self.target_classes:
                target = det
                break

        if target is None:
            return None, {"found": False, "det": None, "box": None}

        x1, y1, x2, y2 = target["box"]
        pad = max(0, int(self.crop_padding))
        h, w = image.shape[:2]
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)

        crop = image[cy1+6:cy2-6, cx1+6:cx2-6]
        info = {
            "found": True,
            "det": target,
            "box": (cx1+6, cy1+6, cx2-6, cy2-6),
        }
        return crop, info
