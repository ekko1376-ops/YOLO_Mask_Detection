from pathlib import Path
import cv2
import random

ROOT=Path(__file__).resolve().parent

image_dir=ROOT/'dataset'/'images'/'train'
label_dir=ROOT/'dataset'/'labels'/'train'

image_path = random.choice(list(image_dir.glob("*.png")))
label_path=label_dir/f'{image_path.stem}.txt'

image=cv2.imread(str(image_path))

print('图片:',image_path.name)
print('图片形状',image.shape)
print("标签内容：")
print(label_path.read_text(encoding="utf-8"))

CLASS_NAMES={
    0:'with_mask',
    1:'without_mask',
    2:'mask_weared_incorrect'
}

height,width=image.shape[:2]

for line in label_path.read_text(encoding='utf-8').splitlines():
    parts=line.split()

    class_id=int(parts[0])
    x_center,y_center,box_width,box_height=map(float,parts[1:])

    xmin = int((x_center - box_width / 2) * width)
    ymin = int((y_center - box_height / 2) * height)
    xmax = int((x_center + box_width / 2) * width)
    ymax = int((y_center + box_height / 2) * height)

    cv2.rectangle(
        image,
        (xmin,ymin),
        (xmax,ymax),
        (0,255,0),
        2
    )
    cv2.putText(
        image,
        CLASS_NAMES[class_id],
        (xmin, max(ymin - 5, 15)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0,255,0),
        1
    )

cv2.imshow("datacheak:",image)
cv2.waitKey(0)
cv2.destroyAllWindows()