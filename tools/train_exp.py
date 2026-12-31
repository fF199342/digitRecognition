"""统一训练入口：python tools/train_exp.py --data work/dataset_raw/data.yaml --name base_320 --imgsz 320 --epochs 40"""
import warnings, argparse, os, sys
warnings.filterwarnings('ignore')
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # digitRecognition
ROOT = os.path.dirname(REPO)  # 实验根目录（与 num1to6dataset 同级）

p = argparse.ArgumentParser()
p.add_argument('--model', default='ultralytics/cfg/models/v5/yolov5.yaml')
p.add_argument('--data', required=True)
p.add_argument('--name', required=True)
p.add_argument('--imgsz', type=int, default=320)
p.add_argument('--epochs', type=int, default=40)
p.add_argument('--batch', type=int, default=8)
p.add_argument('--workers', type=int, default=2)
p.add_argument('--optimizer', default='SGD')
p.add_argument('--lr0', type=float, default=0.01)
p.add_argument('--cache', default='False')
p.add_argument('--resume', action='store_true', help='从 runs/train/<name>/weights/last.pt 断点续训')
a = p.parse_args()

data_abs = a.data if os.path.isabs(a.data) else os.path.join(ROOT, a.data)
model_path = a.model if os.path.isabs(a.model) else os.path.join(REPO, a.model)
assert os.path.exists(data_abs), data_abs

os.chdir(REPO)
sys.path.insert(0, os.getcwd())
from ultralytics import YOLO

if a.resume:
    last = os.path.join(ROOT, 'runs/train', a.name, 'weights/last.pt')
    assert os.path.exists(last), last
    model = YOLO(last, task='detect')
    model.train(resume=True)
    raise SystemExit
model = YOLO(model_path, task='detect')
model.train(data=data_abs,
            cache=a.cache.lower() == 'true',
            imgsz=a.imgsz,
            epochs=a.epochs,
            batch=a.batch,
            close_mosaic=0,
            workers=a.workers,
            optimizer=a.optimizer,
            lr0=a.lr0,
            device='cpu',
            project=os.path.join(ROOT, 'runs/train'),
            name=a.name,
            exist_ok=True,
            plots=True,
            )
