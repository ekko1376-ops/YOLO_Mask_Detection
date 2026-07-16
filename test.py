from pathlib import Path
from ultralytics import YOLO

ROOT=Path(__file__).resolve().parent

model_path = (
    ROOT
    / "runs"
    / "detect"
    / "mask_yolo11n_baseline"
    / "weights"
    / "best.pt"
)

model=YOLO(str(model_path))

model.val(
    data=str(ROOT/'data.yaml'),
    split='test',
    imgsz=640,
    batch=64,
    workers=0,
    device=0,
    name='mask_test'
)