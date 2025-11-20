import warnings
from ultralytics import YOLO
warnings.filterwarnings('ignore')

if __name__ == '__main__':
    model = YOLO("AM_yolov13.yaml")