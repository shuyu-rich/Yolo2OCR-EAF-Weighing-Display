# V7 - EAF 称重显示 YOLO + OCR 识别与事件发送（修复事件卡顿）

V7 在 V6 基础上修复了**事件发生时视频画面卡顿约 3 秒**的问题，并优化了 `--show` 图像展示：

- **事件图片保存完全后台化**：不再由主循环同步执行（缩放 + 绘制 + 写盘），改为「队列 + 单后台线程」异步保存。事件触发时主循环只做轻量入队（约 1ms 以内），画面不再卡顿；
- **`--show` 展示降采样**：窗口宽度默认上限 `1280`（原为 4K 降 2 倍、窗口仍达 1920 宽），先降采样再绘制/显示，减少每帧拷贝与窗口渲染开销；
- **新增配置项**：`image_save.max_save_side`（防止 `resize_scale: 5.0` 放大成 19200×5400 的巨图）、`image_save.jpg_quality`、`runtime.show_width`。

> 说明：卡顿根因是事件帧（`LADLE_PLACED` 等）触发后要保存前后 5 帧事件图，旧版本在主循环内同步把 3840×1080 原图放大 5 倍（≈1.04 亿像素）再写盘，耗时约 6~7 秒，期间画面明显卡住。V7 把这项工作移到后台线程，主循环不再参与。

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
code/V7/
├── runtime_moniter_read.py   # 主程序（视频/RTSP/摄像头入口）
├── to_yolo.py                # YOLO 目标检测与裁剪
├── to_ocr.py                 # RapidOCR 识别（含裁剪区域检测模式）
├── send_rule.py              # 时序判断 + 事件机 + 事件图片异步保存
├── mes_sender.py             # 事件发送（HTTP / RabbitMQ）
├── mes_publisher.py          # 发送底层实现（V7 自包含，不依赖 deploy）
├── rabbitmq_publisher.py     # RabbitMQ 发布器（参考/独立使用）
├── check.py                  # 自检脚本
└── README.md
```

配置文件为仓库共享的 `code/config/ocr_config.yaml`。

## 环境要求

推荐使用项目自带 conda 环境：

```
D:/App/Minconda/envs/ocr/python.exe
```

所需依赖（该环境已安装）：`ultralytics`、`rapidocr_onnxruntime`、`pyyaml`、`opencv-python`、`pika`（RabbitMQ）、`requests`（可选，HTTP）。

## 使用方法

进入 V7 目录后运行（示例使用仓库内视频 `Video/0-10.mp4`）：

```powershell
# 1. 本地测试：不发送 MES 事件
python runtime_moniter_read.py --source D:\Program\Yolo2OCR-EAF-Weighing-Display\Video\0-10.mp4 --fps 0 --no-send

# 2. 实时显示图像窗口（原图 + 右上角目标截图 + 识别数字，窗口宽默认 1280）
python runtime_moniter_read.py --source D:\Program\Yolo2OCR-EAF-Weighing-Display\Video\0-10.mp4 --fps 0 --no-send --show

# 3. 指定展示窗口宽度（越小越流畅）
python runtime_moniter_read.py --source D:\Program\Yolo2OCR-EAF-Weighing-Display\Video\0-10.mp4 --fps 0 --no-send --show --show-width 960

# 4. 正式运行：按配置发送事件（需配置好 mes / RabbitMQ）
python runtime_moniter_read.py --source D:\Program\Yolo2OCR-EAF-Weighing-Display\Video\0-10.mp4 --fps 0

# 5. RTSP / 摄像头
python runtime_moniter_read.py --source "rtsp://user:pass@192.168.1.10:554/stream" --show
python runtime_moniter_read.py --source cam:0 --show

# 6. 仅处理前 300 帧
python runtime_moniter_read.py --source video.mp4 --max-frames 300
```

### 参数说明

| 参数 | 说明 |
| --- | --- |
| `--cfg` | 配置文件路径，默认 `code/config/ocr_config.yaml` |
| `--source` | 覆盖 `runtime.source`：视频文件 / RTSP / 摄像头 `cam:N` |
| `--dir` | 覆盖 `runtime.image_dir`：图片目录 |
| `--no-send` | 跳过 MES 事件发送（本地测试） |
| `--max-frames` | 覆盖 `runtime.max_frames`，最大处理帧数（0 不限） |
| `--fps` | 覆盖 `runtime.fps`，帧率上限（0 不限制） |
| `--show` | 显示图像窗口（原图 + 右上角目标截图 + 识别数字） |
| `--show-width` | 覆盖展示窗口宽度上限，默认取 `runtime.show_width`（1280） |

## 配置说明（code/config/ocr_config.yaml）

| 配置段 | 说明 |
| --- | --- |
| `ocr` | OCR 模型路径、小数位、最大位数、`det_limit_side_len`（裁剪区域识别用，7 段数码管建议 128） |
| `yolo` | YOLO 模型路径、`imgsz`、`conf`、`iou`、`target_classes`（默认 `["moniter"]`）、`crop_padding` |
| `image_save.max_save_side` | 事件图片最大边长（默认 3840）。`resize_scale: 5.0` 时先放大再按该值封顶，避免生成 19200×5400 巨图拖慢写盘 |
| `image_save.jpg_quality` | 事件图片 JPEG 质量（默认 92） |
| `runtime.show_width` | `--show` 展示窗口宽度上限（默认 1280） |
| `mes` | 事件发送开关、模式（http / rabbitmq）、HTTP 端点、RabbitMQ 地址/交换机/路由键 |
| `output.event_frames` | 事件帧图片包发送配置 |
| `runtime` | 输入源 `source` / `image_dir`、帧率 `fps`、`max_frames`、事件图片/发送开关 |

默认 YOLO 模型：`datasets/runs/detect/train-4/weights/best.pt`（由 `datasets/moniter.yaml` 训练，类别 `hide` / `moniter`）。当模型判为 `hide`（显示器被遮挡）时该帧标记为未检出，不送入 OCR。

## 日志输出说明

运行过程中不再逐帧打印，只输出：

1. **初始化信息**（OCR / YOLO / 输入源）；
2. **程序运行成功的第一帧信息**（表示流水线已跑通）；
3. **事件发送信息**（`[SEND OK]` / `[SEND SKIP]` / `[SEND FAIL]` / `[FRAME SEND SKIP]`）；
4. 结束后的简要统计。

示例（`--no-send`）：

```
============================================================
初始化 OCR / 时序控制器 / 图片保存 / MES 发送
============================================================
YOLO: enabled model= D:\Program\Yolo2OCR-EAF-Weighing-Display\datasets\runs\detect\train-4\weights\best.pt
============================================================
输入源: D:\Program\Yolo2OCR-EAF-Weighing-Display\Video\0-10.mp4
============================================================
[000000] raw=164 value=1.64 state=EMPTY trend=UNKNOWN time=389.2ms
[SEND SKIP] {"device": "出钢工位秤", "weight": 9.84, "time": "2026-08-18 11:23:12.536"}

============================================================
流程结束
============================================================
停止原因: video_end
处理帧数: 2940
OCR成功: 2325
OCR失败: 615
OCR异常: 16
Pending等待: 26
业务事件: 1
事件发送成功: 0
事件发送失败: 0
平均OCR耗时: 9.15 ms
YOLO检出目标: 2325
YOLO未检出: 615
```

## --show 图像展示

添加 `--show` 后弹出窗口（窗口标题 `V7 YOLO+OCR`）：

- **原图**：先按 `runtime.show_width`（默认 1280）降采样，再叠加 YOLO 检测框（黄色框 + 类别/置信度）；
- **右上角**：目标区域截图放大 3 倍（绿色框），即送入 OCR 的内容；
- **上方**：当前帧号与识别数字（`frame=xxx value=xxx`）。

按 `q` 或 `Esc` 提前退出。

> 注意：`--show` 需要图形环境（本机桌面）。在无显示器的服务器上不要加该参数。

## 事件图片异步保存

- 事件触发后，主循环只把「事件 + 帧引用」放入队列（队列上限 16，满了会丢弃新事件并提示，避免内存膨胀）；
- 单个后台线程（`event-image-saver`）负责缩放、绘制、写盘，保存目录 `./result/events/{frame_idx}_{EVENT_TYPE}/`；
- 程序退出前会自动 `wait()` 等待队列清空，不会丢图。

## 结果说明

- 事件图片保存在 `./result/events/{frame_idx}_{EVENT_TYPE}/`（依赖配置 `image_save.event_enabled`）；
- 事件帧图片包发送依赖 `output.event_frames.enabled / send_rabbitmq`；
- 未检出目标（`hide` 遮挡）的帧会计入 `YOLO未检出`，不参与 OCR。

## 常见问题

| 问题 | 处理 |
| --- | --- |
| `ModuleNotFoundError: No module named 'yaml'` | 使用 `D:/App/Minconda/envs/ocr/python.exe` 运行，或 `pip install pyyaml` |
| `No module named 'ultralytics'` | `pip install ultralytics` |
| `YOLO 初始化失败 ... No such file` | 检查 `yolo.model_path`（相对路径基于仓库根目录解析），确认 `datasets/runs/detect/train-4/weights/best.pt` 存在 |
| 事件没有发送 | 检查 `mes.enabled`、`mes.mode`（http/rabbitmq）及 RabbitMQ 地址/交换机/路由键；测试可先用 `--no-send` |
| `--show` 窗口不弹出 | 确认在桌面环境运行；无显示器环境请去掉 `--show` |
| 事件图保存目录是空的 | 确认 `image_save.event_enabled: true` 且 `runtime.save_event_images: true`；事件需满足业务规则（`rules` 段）才会触发 |
