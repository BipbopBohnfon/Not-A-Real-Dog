import os

os.environ["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
os.environ["ROCM_PATH"] = "/opt/rocm"

from ultralytics import YOLO
import torch

def train_model():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, 'dataset')
    #data_path = "/mnt/ramdisk/dataset"
    model = YOLO('yolov8n-cls.pt')

    results = model.train(
        #data='/mnt/tmpfs/dataset',
        epochs=2,
        imgsz=256,
        batch=512,
        #cache='disk',
        device=0,
        workers=0,
        amp=False
    )


if __name__ == '__main__':
    train_model()
