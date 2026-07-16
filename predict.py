from pathlib import Path
from ultralytics import YOLO
import cv2

ROOT = Path(__file__).resolve().parent

model_path = (
    ROOT
    / "runs"
    / "detect"
    / "mask_yolo11n_baseline"
    / "weights"
    / "best.pt"
)

test_img_dir=ROOT/'input_images'
img_path=list(test_img_dir.glob('*.jpg'))[1]

model=YOLO(str(model_path))

result=model.predict(
    source=str(img_path),
    conf=0.25,
    imgsz=640,
    device=0,
    save=False,
    project=str(ROOT/'runs'/'predict'),
    name='single_img'
)

result=result[0]

height, width = result.orig_shape

line_width = max(round((height + width) / 2 * 0.003), 1)
font_size = max(round((height + width) / 2 * 0.015), 10)


for box in result.boxes:
    class_id=int(box.cls.item())
    confidence=float(box.conf.item())
    xmin,ymin,xmax,ymax=box.xyxy[0].tolist()

    class_name=result.names[class_id]

    print(
        f'类别：{class_name}',
        f'置信度：{confidence}',
        f'坐标：({xmin:.0f},{ymin:.0f}, {xmax:.0f},{ymax:.0f})'
    )

annotated_image=result.plot(
    line_width=line_width,
    font_size=font_size,
    labels=True,
    conf=True
)

output_img_dir=ROOT/'runs'/'predict'/'single_img_custom'
output_img_dir.mkdir(parents=True,exist_ok=True)

out_path=output_img_dir/img_path.name
cv2.imwrite(str(out_path),annotated_image)

print(f'结果已经保存在：{out_path}')