# V6 - EAF 称重显示 YOLO + OCR 识别与事件发送

V6 在 V5（YOLO 目标检测 + 裁剪后 OCR）的基础上做精简：

- 日志精简：运行过程中不再逐帧刷屏，只打印**程序运行成功的第一帧信息**和**事件发送信息**；
- 新增 \`--show\` 参数：实时显示图像窗口（原图 + 右上角目标截图 + 识别数字），不加参数则不显示。

## 处理流程

```
视频 / RTSP / 摄像头
   → to_yolo.py     YOLO 检测称重显示器（moniter），裁剪目标区域
   → to_ocr.py      RapidOCR 对裁剪区域识别数字（检测 + 识别）
   → send_rule.py   时序判断、异常过滤、业务状态机（EMPTY / LADLE_PLACED / POURING）
   → mes_sender.py  HTTP / RabbitMQ 发送状态事件与事件帧图片包
```

## 目录结构

```
code/V6/
├── runtime_moniter_read.py   # 主程序（视频/RTSP/摄像头入口）
├── to_yolo.py                # YOLO 目标检测与裁剪
├── to_ocr.py                 # RapidOCR 识别（含裁剪区域检测模式）
├── send_rule.py              # 时序判断 + 事件机 + 事件图片保存
├── mes_sender.py             # 事件发送（HTTP / RabbitMQ）
├── mes_publisher.py          # 发送底层实现（V6 自包含，不依赖 deploy）
├── rabbitmq_publisher.py     # RabbitMQ 发布器（参考/独立使用）
├── check.py                  # 自检脚本
└── README.md
```

配置文件为仓库共享的 \`code/config/ocr_config.yaml\`。

## 环境要求

推荐使用项目自带 conda 环境：

```
D:/App/Minconda/envs/ocr/python.exe
```

所需依赖（该环境已安装）：\`ultralytics\`、\`rapidocr_onnxruntime\`、\`pyyaml\`、\`opencv-python\`、\`pika\`（RabbitMQ）、\`requests\`（可选，HTTP）。

如需在其他环境运行：

```
pip install ultralytics rapidocr_onnxruntime pyyaml opencv-python pika requests
```

## 配置说明（code/config/ocr_config.yaml）

| 配置段 | 说明 |
| --- | --- |
| \`ocr\` | OCR 模型路径、小数位、最大位数、\`det_limit_side_len\`（裁剪区域识别用，7 段数码管建议 128） |
| \`yolo\` | YOLO 模型路径、\`imgsz\`、\`conf\`、\`iou\`、\`target_classes\`（默认 \`["moniter"]\`）、\`crop_padding\` |
| \`mes\` | 事件发送开关、模式（http / rabbitmq）、HTTP 端点、RabbitMQ 地址/交换机/路由键 |
| \`output.event_frames\` | 事件帧图片包发送配置 |
| \`runtime\` | 输入源 \`source\` / \`image_dir\`、帧率 \`fps\`、\`max_frames\`、事件图片/发送开关 |

默认 YOLO 模型：\`datasets/runs/detect/train-2/weights/best.pt\`（由 \`datasets/moniter.yaml\` 训练，类别 \`hide\` / \`moniter\`）。
当模型判为 \`hide\`（显示器被遮挡）时该帧标记为未检出，不送入 OCR。

## 使用方法

进入 V6 目录后运行（示例使用仓库内视频 \`Video/0-10.mp4\`）：

```powershell
# 1. 本地测试：不发送 MES 事件
python runtime_moniter_read.py --source D:\Program\Yolo2OCR-EAF-Weighing-Display\Video\0-10.mp4 --fps 0 --no-send

# 2. 实时显示图像窗口（原图 + 右上角目标截图 + 识别数字）
python runtime_moniter_read.py --source D:\Program\Yolo2OCR-EAF-Weighing-Display\Video\0-10.mp4 --fps 0 --no-send --show

# 3. 正式运行：按配置发送事件（需配置好 mes / RabbitMQ）
python runtime_moniter_read.py --source D:\Program\Yolo2OCR-EAF-Weighing-Display\Video\0-10.mp4 --fps 0

# 4. RTSP / 摄像头
python runtime_moniter_read.py --source "rtsp://user:pass@192.168.1.10:554/stream" --show
python runtime_moniter_read.py --source cam:0 --show

# 5. 仅处理前 300 帧
python runtime_moniter_read.py --source video.mp4 --max-frames 300
```

### 参数说明

| 参数 | 说明 |
| --- | --- |
| \`--cfg\` | 配置文件路径，默认 \`code/config/ocr_config.yaml\` |
| \`--source\` | 覆盖 \`runtime.source\`：视频文件 / RTSP / 摄像头 \`cam:N\` |
| \`--dir\` | 覆盖 \`runtime.image_dir\`：图片目录 |
| \`--no-send\` | 跳过 MES 事件发送（本地测试） |
| \`--max-frames\` | 覆盖 \`runtime.max_frames\`，最大处理帧数（0 不限） |
| \`--fps\` | 覆盖 \`runtime.fps\`，帧率上限（0 不限制） |
| \`--show\` | 显示图像窗口（原图 + 右上角目标截图 + 识别数字） |

## 日志输出说明

运行过程中不再逐帧打印，只输出：

1. **初始化信息**（OCR / YOLO / 输入源）；
2. **程序运行成功的第一帧信息**（表示流水线已跑通）；
3. **事件发送信息**（\`[SEND OK]\` / \`[SEND SKIP]\` / \`[SEND FAIL]\` / \`[FRAME SEND SKIP]\`）；
4. 结束后的简要统计。

示例（\`--no-send\`）：

```
============================================================
初始化 OCR / 时序控制器 / 图片保存 / MES 发送
============================================================
YOLO: enabled model= D:\Program\Yolo2OCR-EAF-Weighing-Display\datasets\runs\detect\train-2\weights\best.pt
============================================================
输入源: D:\Program\Yolo2OCR-EAF-Weighing-Display\Video\0-10.mp4
============================================================
[000000] raw=164 value=1.64 state=EMPTY trend=UNKNOWN time=540.6ms

============================================================
流程结束
============================================================
停止原因: video_end
处理帧数: 2940
OCR成功: 2543
OCR失败: 397
OCR异常: 25
Pending等待: 48
业务事件: 1
事件发送成功: 0
事件发送失败: 0
平均OCR耗时: 84.07 ms
YOLO检出目标: 2635
YOLO未检出: 305
```

## --show 图像展示

添加 \`--show\` 后弹出窗口（窗口标题 \`V6 YOLO+OCR\`）：

- **原图**：叠加 YOLO 检测框（黄色框 + 类别/置信度）；
- **右上角**：目标区域截图放大 3 倍（绿色框），即送入 OCR 的内容；
- **左上角**：当前帧号与识别数字（\`frame=xxx value=xxx\`）。

按 \`q\` 或 \`Esc\` 提前退出。

> 注意：\`--show\` 需要图形环境（本机桌面）。在无显示器的服务器上不要加该参数。

## 结果说明

- 事件图片保存在 \`./result/events/{frame_idx}_{EVENT_TYPE}/\`（依赖配置 \`image_save.event_enabled\`）；
- 事件帧图片包发送依赖 \`output.event_frames.enabled / send_rabbitmq\`；
- 未检出目标（\`hide\` 遮挡）的帧会计入 \`YOLO未检出\`，不参与 OCR。

## 常见问题

| 问题 | 处理 |
| --- | --- |
| \`ModuleNotFoundError: No module named 'yaml'\` | 使用 \`D:/App/Minconda/envs/ocr/python.exe\` 运行，或 \`pip install pyyaml\` |
| \`No module named 'ultralytics'\` | \`pip install ultralytics\` |
| \`YOLO 初始化失败 ... No such file\` | 检查 \`yolo.model_path\`（相对路径基于仓库根目录解析），确认 \`datasets/runs/detect/train-2/weights/best.pt\` 存在 |
| 事件没有发送 | 检查 \`mes.enabled\`、\`mes.mode\`（http/rabbitmq）及 RabbitMQ 地址/交换机/路由键；测试可先用 \`--no-send\` |
| \`--show\` 窗口不弹出 | 确认在桌面环境运行；无显示器环境请去掉 \`--show\` |
