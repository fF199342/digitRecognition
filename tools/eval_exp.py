"""验证 + 位置误差分析：python work/eval_exp.py --weights runs/train/base_320/weights/best.pt --data work/dataset_raw/data.yaml --imgsz 320 --name base_320"""
import warnings, argparse, os, sys, json
warnings.filterwarnings('ignore')
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # digitRecognition
ROOT = os.path.dirname(REPO)  # 实验根目录（与 num1to6dataset 同级）
p = argparse.ArgumentParser()
p.add_argument('--weights', required=True)
p.add_argument('--data', required=True)
p.add_argument('--imgsz', type=int, default=320)
p.add_argument('--name', required=True)
p.add_argument('--split', default='test')
p.add_argument('--conf', type=float, default=0.001)
a = p.parse_args()

w_abs = a.weights if os.path.isabs(a.weights) else os.path.join(ROOT, a.weights)
d_abs = a.data if os.path.isabs(a.data) else os.path.join(ROOT, a.data)
os.chdir(REPO)
sys.path.insert(0, os.getcwd())
from ultralytics import YOLO

model = YOLO(w_abs)
r = model.val(data=d_abs, split=a.split, imgsz=a.imgsz, batch=4,
              project=os.path.join(ROOT, 'runs/test'), name=a.name, exist_ok=True, plots=True,
              conf=a.conf, iou=0.7, verbose=False)

out = {
    'name': a.name, 'weights': w_abs, 'imgsz': a.imgsz,
    'precision': float(r.results_dict['metrics/precision(B)']),
    'recall': float(r.results_dict['metrics/recall(B)']),
    'mAP50': float(r.results_dict['metrics/mAP50(B)']),
    'mAP50-95': float(r.results_dict['metrics/mAP50-95(B)']),
    'f1': float(2 * r.results_dict['metrics/precision(B)'] * r.results_dict['metrics/recall(B)'] /
                max(1e-9, r.results_dict['metrics/precision(B)'] + r.results_dict['metrics/recall(B)'])),
    'speed': {k: float(v) for k, v in r.speed.items()},
    'per_class': {str(i): {'p': float(r.box.p[i]), 'r': float(r.box.r[i]),
                           'ap50': float(r.box.ap50[i]), 'ap': float(r.box.ap[i]),
                           'f1': float(r.box.f1[i])} for i in range(len(r.box.p))},
    'save_dir': str(r.save_dir),
}
json.dump(out, open(os.path.join(ROOT, 'work', f'eval_{a.name}.json'), 'w'), indent=2, ensure_ascii=False)
print(json.dumps({k: out[k] for k in ('precision', 'recall', 'mAP50', 'mAP50-95')}, indent=1))
