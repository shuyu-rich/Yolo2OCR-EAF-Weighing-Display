# -*- coding: utf-8 -*-
"""Parse runtime log, produce summary CSV, value chart and annotated frames."""
import re, json, os, glob
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

LOG = r'_preview/run_full.log'
OUT = r'_preview'
VIDEO = r'Video/0-10.mp4'

rows = []
summary = {}
events = []
line_re = re.compile(r'^\[(\d+)\] raw=([^ ]*) value=([^ ]*) state=([^ ]*) trend=([^ ]*) time=([\d.]+)ms(.*)$')
with open(LOG, 'rb') as _f:
    _head = _f.read(4)
enc = 'utf-16' if _head[:2] in (b'\xff\xfe', b'\xfe\xff') else 'utf-8'
with open(LOG, 'r', encoding=enc, errors='replace') as f:
    for line in f:
        m = line_re.match(line.strip())
        if m:
            idx, raw, value, state, trend, ms, tail = m.groups()
            rows.append({
                'frame': int(idx), 'raw': raw, 'value': value,
                'state': state, 'trend': trend,
                'time_ms': float(ms),
                'pending': ('PENDING' in tail),
            })
        elif line.startswith('[SEND'):
            events.append(line.strip())
        elif ':' in line and line.split(':', 1)[0].strip() in {
            '停止原因', '处理帧数', 'OCR成功', 'OCR失败', 'OCR异常', 'Pending等待',
            '业务事件', '事件发送成功', '事件发送失败', '平均OCR耗时', 'YOLO检出目标', 'YOLO未检出'}:
            k, v = line.split(':', 1)
            summary[k.strip()] = v.strip()

# 1. CSV
csv_path = os.path.join(OUT, 'ocr_values.csv')
with open(csv_path, 'w', encoding='utf-8-sig', newline='') as fp:
    fp.write('frame,raw,value,state,trend,time_ms,pending\n')
    for r in rows:
        fp.write('{frame},{raw},{value},{state},{trend},{time_ms},{pending}\n'.format(**r))

# 2. value chart
xs = [r['frame'] for r in rows]
ys = []
for r in rows:
    try:
        ys.append(float(r['value']))
    except (TypeError, ValueError):
        ys.append(np.nan)
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(xs, ys, '-', color='#1f77b4', lw=1.2)
ax.set_xlabel('frame')
ax.set_ylabel('weight')
ax.set_title('V5 YOLO+OCR weight over Video/0-10.mp4')
ax.grid(alpha=0.3)
for e in events:
    m = re.search(r'frame=(\d+)', e)
    if m:
        ax.axvline(int(m.group(1)), color='red', ls='--', alpha=0.6)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'ocr_values.png'), dpi=110)
plt.close(fig)

# 3. annotated frames
sys_path_ok = True
try:
    import sys
    sys.path.insert(0, r'code/V5')
    from to_yolo import YOLOProcessor
    from to_ocr import OCRProcessor
except Exception as exc:
    print('module import failed:', exc)
    sys_path_ok = False

if sys_path_ok:
    yolo = YOLOProcessor(r'code/config/ocr_config.yaml')
    ocr = OCRProcessor(r'code/config/ocr_config.yaml')
    cap = cv2.VideoCapture(VIDEO)
    by_frame = {r['frame']: r for r in rows}
    picks = [0, 200, 500, 1000, 1500, 2100, 2400, 2700, 2900]
    for i in picks:
        if i not in by_frame:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            continue
        crop, det = yolo.find_target(frame)
        box = det.get('box')
        info = by_frame[i]
        annot = frame.copy()
        if box:
            x1, y1, x2, y2 = box
            cv2.rectangle(annot, (x1, y1), (x2, y2), (0, 255, 255), 3)
            cv2.putText(annot, 'moniter %.2f' % (det['det']['confidence']),
                        (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        # zoomed crop inset (top-left)
        if crop is not None:
            zoom = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
            zh, zw = zoom.shape[:2]
            annot[10:10 + zh, 10:10 + zw] = zoom
        # OCR value text (bottom bar)
        txt = 'frame=%d raw=%s value=%s state=%s trend=%s' % (i, info['raw'], info['value'], info['state'], info['trend'])
        cv2.putText(annot, txt, (20, annot.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
        h, w = annot.shape[:2]
        scale = 1280 / w
        annot = cv2.resize(annot, (1280, int(h * scale)))
        out = os.path.join(OUT, 'annot_%04d.jpg' % i)
        cv2.imwrite(out, annot, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print('annotated', out)
    cap.release()

print('rows:', len(rows))
print('summary:', json.dumps(summary, ensure_ascii=False))
print('events:')
for e in events:
    print(e)
