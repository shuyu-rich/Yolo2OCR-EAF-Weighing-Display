# V8 - EAF 称重显示 YOLO + OCR 识别与事件发送（24 小时不间断运行版）

V8 在 V7（事件图片异步保存 + `--show` 降采样）的基础上，针对**长时间不间断运行**做了增强：

- **存储后自动清理**：每次事件图片保存完成后，自动清空帧缓存（无待处理事件时）并按配置删除超期/超量的旧事件目录，防止内存与磁盘无限增长；
- **FPS 统计归零**：`runtime.fps_report_interval`（秒）内统计一次最近帧率并打印，随后计数归零，长时间运行不会累积失真；
- **自适应检测**：显示屏数值不变时按低帧率巡检（默认每秒 1 帧），检测到数值变化立即切换全功率逐帧检测，数值连续稳定后回到巡检模式；
- **文件名带时间戳**：事件图片目录与图片文件名加入保存时间戳，程序重启/长时间运行也不会覆盖旧图。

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
code/V8/
├── runtime_moniter_read.py   # 主程序（视频/RTSP/摄像头入口）
├── to_yolo.py                # YOLO 目标检测与裁剪
├── to_ocr.py                 # RapidOCR 识别（含裁剪区域检测模式）
├── send_rule.py              # 时序判断 + 事件机 + 事件图片异步保存 + 自动清理
├── mes_sender.py             # 事件发送（HTTP / RabbitMQ）
├── mes_publisher.py          # 发送底层实现（V8 自包含，不依赖 deploy）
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

进入 V8 目录后运行（示例使用仓库内视频 `Video/0-10.mp4`）：

```powershell
# 1. 本地测试：不发送 MES 事件（自适应默认开启）
python runtime_moniter_read.py --cfg xxx/ocr_config.yaml --source D:\Program\Yolo2OCR-EAF-Weighing-Display\Video\0-10.mp4 --fps 0 --no-send

# 2. 实时显示图像窗口（原图 + 右上角目标截图 + 识别数字，窗口宽默认 1280）
python runtime_moniter_read.py --source D:\Program\Yolo2OCR-EAF-Weighing-Display\Video\0-10.mp4 --fps 0 --no-send --show

# 3. 关闭自适应检测（数值稳定时也按正常帧率处理）
python runtime_moniter_read.py --source D:\Program\Yolo2OCR-EAF-Weighing-Display\Video\0-10.mp4 --fps 0 --no-send --adaptive-off

# 4. 正式运行：按配置发送事件（需配置好 mes / RabbitMQ）
python runtime_moniter_read.py --source "rtsp://user:pass@192.168.1.10:554/stream" --show
python runtime_moniter_read.py --source cam:0 --show

# 5. 仅处理前 300 帧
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
| `--adaptive-off` | 关闭自适应检测 |

## 配置说明（code/config/ocr_config.yaml）

| 配置段 | 说明 |
| --- | --- |
| `ocr` | OCR 模型路径、小数位、最大位数、`det_limit_side_len`（裁剪区域识别用，7 段数码管建议 128） |
| `yolo` | YOLO 模型路径、`imgsz`、`conf`、`iou`、`target_classes`（默认 `["moniter"]`）、`crop_padding` |
| `adaptive` | 自适应检测：`enabled`、`idle_fps`（稳定巡检帧率，默认 1）、`full_fps`（变化后全功率，0=不限）、`change_threshold`（变化判定阈值）、`stable_frames`（连续稳定多少帧回巡检） |
| `image_save.max_save_side` | 事件图片最大边长（默认 3840），防止 `resize_scale: 5.0` 放大成巨图 |
| `image_save.jpg_quality` | 事件图片 JPEG 质量（默认 92） |
| `image_save.max_event_dirs` | 事件目录最多保留个数（默认 50，0=不清理），超出删除最旧 |
| `image_save.event_retention_days` | 事件图片保留天数（默认 7，0=不按天数清理） |
| `runtime.fps_report_interval` | FPS 统计窗口（秒，默认 60，0=不打印），每过该时长打印并归零 |
| `runtime.show_width` | `--show` 展示窗口宽度上限（默认 1280） |
| `mes` | 事件发送开关、模式（http / rabbitmq）、HTTP 端点、RabbitMQ 地址/交换机/路由键 |
| `output.event_frames` | 事件帧图片包发送配置 |
| `runtime` | 输入源 `source` / `image_dir`、帧率 `fps`、`max_frames`、事件图片/发送开关 |

默认 YOLO 模型：`datasets/runs/detect/train-4/weights/best.pt`（由 `datasets/moniter.yaml` 训练，类别 `hide` / `moniter`）。当模型判为 `hide`（显示器被遮挡）时该帧标记为未检出，不送入 OCR。

## 自适应检测

长时间不间断运行时，摄像头画面大多数时间数值不变，逐帧识别浪费算力。V8 默认启用自适应：

```
数值稳定 → 按 idle_fps（默认 1 帧/秒）巡检采样
    │
    └─ 某次采样发现 |新值-旧值| >= change_threshold → 切换全功率逐帧检测
                                                        │
    ┌───────────────────────────────────────────────────┘
    └─ 数值连续 stable_frames 帧无变化 → 回到巡检模式
```

- 巡检模式跳过不处理，CPU/GPU 占用大幅降低；
- 变化瞬间仍能在一个巡检周期内（≤1 秒）被发现并转全功率，事件判稳（`stable_frames`）不受影响；
- 图片目录模式（`--dir`）自动关闭自适应。

## 日志输出说明

运行过程中不再逐帧打印，只输出：

1. **初始化信息**（OCR / YOLO / 自适应模式 / 输入源）；
2. **程序运行成功的第一帧信息**（表示流水线已跑通）；
3. **事件发送信息**（`[SEND OK]` / `[SEND SKIP]` / `[SEND FAIL]` / `[FRAME SEND SKIP]`）；
4. **FPS 统计**（每 `fps_report_interval` 秒一行，随后归零）；
5. 结束后的简要统计。

示例（`--no-send`）：

```
============================================================
初始化 OCR / 时序控制器 / 图片保存 / MES 发送
============================================================
YOLO: enabled model= D:\Program\Yolo2OCR-EAF-Weighing-Display\datasets\runs\detect\train-4\weights\best.pt
============================================================
输入源: D:\Program\Yolo2OCR-EAF-Weighing-Display\Video\0-10.mp4
自适应检测: 稳定1.0fps / 变化不限 / 阈值0.05 / 稳定5帧回巡检
============================================================
[000000] raw=164 value=1.64 state=EMPTY trend=UNKNOWN time=492.6ms
[SEND SKIP] {"device": "出钢工位秤", "weight": 9.84, "time": "2026-08-18 13:28:17.552"}
[FPS] 最近 60s: 24.5 fps，处理 1470 帧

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

添加 `--show` 后弹出窗口（窗口标题 `V8 YOLO+OCR`）：

- **原图**：先按 `runtime.show_width`（默认 1280）降采样，再叠加 YOLO 检测框（黄色框 + 类别/置信度）；
- **右上角**：目标区域截图放大 3 倍（绿色框），即送入 OCR 的内容；
- **上方**：当前帧号与识别数字（`frame=xxx value=xxx`）。

按 `q` 或 `Esc` 提前退出。

> 注意：`--show` 需要图形环境（本机桌面）。在无显示器的服务器上不要加该参数。

## 事件图片保存与自动清理

- 事件触发后，主循环只把「事件 + 帧引用」放入队列（队列上限 16，满了会丢弃新事件并提示），后台线程负责缩放、绘制、写盘；
- 目录格式：`./result/events/{YYYYMMDD_HHMMSS}_{frame_idx:08d}_{EVENT_TYPE}/`，文件名为 `{frame_idx:08d}_{YYYYMMDD_HHMMSS}.jpg`，带时间戳不会覆盖；
- 每次保存完成后：清空帧缓存（无待处理事件时）+ 按 `max_event_dirs` / `event_retention_days` 删除旧目录；
- 程序退出前自动 `wait()` 等待队列清空，不会丢图。

## 结果说明

- 事件图片保存在 `./result/events/{时间戳}_{frame_idx}_{EVENT_TYPE}/`（依赖配置 `image_save.event_enabled`）；
- 事件帧图片包发送依赖 `output.event_frames.enabled / send_rabbitmq`；
- 未检出目标（`hide` 遮挡）的帧会计入 `YOLO未检出`，不参与 OCR。

## 常见问题

| 问题 | 处理 |
| --- | --- |
| `ModuleNotFoundError: No module named 'yaml'` | 使用 `D:/App/Minconda/envs/ocr/python.exe` 运行，或 `pip install pyyaml` |
| `No module named 'ultralytics'` | `pip install ultralytics` |
| `YOLO 初始化失败 ... No such file` | 检查 `yolo.model_path`（相对路径基于仓库根目录解析），确认 `datasets/runs/detect/train-4/weights/best.pt` 存在 |
| 事件没有发送 | 检查 `mes.enabled`、`mes.mode`（http/rabbitmq）及 RabbitMQ 地址/交换机/路由键；测试可先用 `--no-send` |
| 数值稳定时识别太慢/太快 | 调整 `adaptive.idle_fps`（巡检帧率）与 `adaptive.change_threshold`（变化判定阈值） |
| 事件图保存太多占用磁盘 | 调小 `image_save.max_event_dirs` 或 `image_save.event_retention_days`（0 可关闭清理） |
| 想看长时间运行帧率 | 调小 `runtime.fps_report_interval`（如 10），每 10 秒打印一次并归零 |
| `--show` 窗口不弹出 | 确认在桌面环境运行；无显示器环境请去掉 `--show` |
