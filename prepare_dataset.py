from pathlib import Path
import random
import shutil
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parent

IMAGE_DIR=ROOT/"raw_data"/"images"
ANNOTATION_DIR=ROOT/"raw_data"/"annotations"
DATASET_DIR=ROOT/"dataset"

CLASS_MAP={
    "with_mask":0,
    "without_mask":1,
    "mask_weared_incorrect":2
}

random.seed(42)

def convert_annotation(xml_path):
    tree=ET.parse(xml_path)
    xml_root=tree.getroot()

    label_lines=[]

    width=int(xml_root.findtext('size/width'))
    height=int(xml_root.findtext('size/height'))

    for obj in xml_root.findall('object'):
        class_name=obj.findtext('name')
        box=obj.find('bndbox')

        xmin=int(box.findtext('xmin'))
        ymin=int(box.findtext('ymin'))
        xmax=int(box.findtext('xmax'))
        ymax=int(box.findtext('ymax'))

        x_center=((xmax+xmin)/2)/width
        y_center=((ymax+ymin)/2)/height
        box_width=(xmax-xmin)/width
        box_height=(ymax-ymin)/height

        class_id=CLASS_MAP[class_name]

        label_line=(
            f'{class_id} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}' 
        )
        
        label_lines.append(label_line)
    return label_lines

def process_split(split_name,xml_files):
    output_img_dir=DATASET_DIR/'images'/split_name
    output_label_dir=DATASET_DIR/'labels'/split_name

    processed=0 #记录处理的个数

    for xml_path in xml_files:
        image_path=IMAGE_DIR/f'{xml_path.stem}.png'

        if not image_path.exists():
            print("can not find the image")
            continue
        output_img_path=output_img_dir/image_path.name
        output_label_path=output_label_dir/f'{xml_path.stem}.txt'

        shutil.copy2(image_path,output_img_path)

        label_lines=convert_annotation(xml_path)
        output_label_path.write_text(
            '\n'.join(label_lines)+'\n',
            encoding='utf-8'
        )
        processed+=1
    print(f"{split_name}处理完成:{processed}")



xml_files=list(ANNOTATION_DIR.glob("*.xml"))
total=len(xml_files)#记录全部文件长度
#按照8：1：1划分
train_end=int(0.8*total)
val_end=train_end+int(0.1*total)

splits={
    'train':xml_files[:train_end],
    'val':xml_files[train_end:val_end],
    'test':xml_files[val_end:]
}
print(f"total:{total}")
for split_name,files in splits.items():
    process_split(split_name,files)
