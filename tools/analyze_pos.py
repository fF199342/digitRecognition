"""位置误差与典型错误分析：python work/analyze_pos.py --weights ... --data ... --imgsz 320 --name base_320"""
import warnings, argparse, os, sys, json, collections
warnings.filterwarnings('ignore')
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # digitRecognition
ROOT = os.path.dirname(REPO)  # 实验根目录（与 num1to6dataset 同级）
p = argparse.ArgumentParser()
p.add_argument('--weights', required=True)
p.add_argument('--data', required=True)
p.add_argument('--imgsz', type=int, default=320)
p.add_argument('--name', required=True)
p.add_argument('--conf', type=float, default=0.25)
p.add_argument('--limit', type=int, default=200, help='分析图片数量上限')
a = p.parse_args()

w_abs = a.weights if os.path.isabs(a.weights) else os.path.join(ROOT, a.weights)
d_abs = a.data if os.path.isabs(a.data) else os.path.join(ROOT, a.data)
os.chdir(REPO)
sys.path.insert(0, os.getcwd())
from ultralytics import YOLO

model = YOLO(w_abs)
img_dir = os.path.join(os.path.dirname(d_abs), 'images/test')
lab_dir = os.path.join(os.path.dirname(d_abs), 'labels/test')
files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.png'))])[:a.limit]

def iou(b1, b2):
    ax1, ay1, ax2, ay2 = b1; bx1, by1, bx2, by2 = b2
    ix = max(0, min(ax2, bx2) - max(ax1, bx1)); iy = max(0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0

def to_xyxy(c, x, y, w, h):
    return (x - w / 2, y - h / 2, x + w / 2, y + h / 2)

cm = np.zeros((7, 7), dtype=int)   # 行为真值(0~5 + background=6)，列为预测(0~5 + background=6)
res = {'tp': 0, 'fp': 0, 'fn': 0, 'loc_err': 0, 'cls_err': 0,
       'center_err': [], 'size_err': [], 'examples': [], 'per_conf': {}}
for f in files:
    stem = os.path.splitext(f)[0]
    lp = os.path.join(lab_dir, stem + '.txt')
    gt = []
    if os.path.exists(lp):
        for line in open(lp):
            s = line.split()
            if len(s) == 5:
                c = int(float(s[0]))
                if c < 6:
                    gt.append((c, *map(float, s[1:])))
    pred = model.predict(os.path.join(img_dir, f), imgsz=a.imgsz, conf=a.conf, iou=0.5, verbose=False)[0]
    pb, pc, pconf = pred.boxes.xyxyn.cpu().numpy(), pred.boxes.cls.cpu().numpy().astype(int), pred.boxes.conf.cpu().numpy()
    gtb = [to_xyxy(*g) for g in gt]
    used = [False] * len(gt)
    for i in range(len(pb)):
        best, bi = 0.0, -1
        for j, g in enumerate(gt):
            if used[j]:
                continue
            v = iou(pb[i], gtb[j])
            if v > best:
                best, bi = v, j
        if bi >= 0 and best >= 0.5:
            used[bi] = True
            if gt[bi][0] == pc[i]:
                res['tp'] += 1
                cm[gt[bi][0], pc[i]] += 1
                cx, cy = (pb[i][0] + pb[i][2]) / 2, (pb[i][1] + pb[i][3]) / 2
                res['center_err'].append([abs(cx - gt[bi][1]), abs(cy - gt[bi][2])])
                res['size_err'].append([abs((pb[i][2] - pb[i][0]) - gt[bi][3]), abs((pb[i][3] - pb[i][1]) - gt[bi][4])])
            else:
                res['cls_err'] += 1
                cm[gt[bi][0], pc[i]] += 1
                res['examples'].append({'file': f, 'type': 'cls_err', 'gt': int(gt[bi][0]), 'pred': int(pc[i]), 'conf': float(pconf[i])})
        elif bi >= 0 and best >= 0.1:
            res['loc_err'] += 1
            used[bi] = True
            cm[gt[bi][0], pc[i]] += 1
            res['examples'].append({'file': f, 'type': 'loc_err', 'iou': float(best), 'conf': float(pconf[i])})
        else:
            res['fp'] += 1
            cm[6, pc[i]] += 1
            res['examples'].append({'file': f, 'type': 'fp', 'conf': float(pconf[i])})
    for j, g in enumerate(gt):
        if not used[j]:
            res['fn'] += 1
            cm[gt[j][0], 6] += 1
            res['examples'].append({'file': f, 'type': 'fn', 'gt': int(g[0])})

ce = np.array(res['center_err']) if res['center_err'] else np.zeros((1, 2))
se = np.array(res['size_err']) if res['size_err'] else np.zeros((1, 2))
summary = {
    'images': len(files), 'tp': res['tp'], 'fp': res['fp'], 'fn': res['fn'],
    'cls_err': res['cls_err'], 'loc_err': res['loc_err'],
    'center_err_norm_mean': ce.mean(axis=0).tolist(),
    'center_err_px_mean_640x480': (ce.mean(axis=0) * [640, 480]).tolist(),
    'center_err_norm_p95': np.percentile(ce, 95, axis=0).tolist(),
    'size_err_norm_mean': se.mean(axis=0).tolist(),
    'size_err_px_mean': (se.mean(axis=0) * [640, 480]).tolist(),
    'examples': res['examples'][:60],
    'confusion': cm.tolist(),
}
json.dump(summary, open(os.path.join(ROOT, 'work', f'pos_{a.name}.json'), 'w'), indent=2, ensure_ascii=False)
print(json.dumps({k: v for k, v in summary.items() if k != 'examples'}, indent=1, ensure_ascii=False))
