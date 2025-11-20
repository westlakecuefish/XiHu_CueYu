import warnings
import os
import cv2
import numpy as np
import sys
from pathlib import Path

# Add project root directory to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from ultralytics import YOLO
warnings.filterwarnings('ignore')

def detect_single_image(model, image_path, conf_threshold=0.5):
    """
    Detect defects in a single image
    
    Parameters:
        model: YOLO model
        image_path: Image path
        conf_threshold: Confidence threshold
    
    Returns:
        results: Detection results
    """
    if not os.path.exists(image_path):
        print(f"❌ Image file does not exist: {image_path}")
        return None
    
    print(f"🔍 Detecting image: {os.path.basename(image_path)}")
    
    # Use model.predict for detection
    results = model.predict(
        source=image_path,
        conf=conf_threshold,
        imgsz=640,
        save=True,
        save_txt=True,
        project='runs/detect',
        name='best_model_test'
    )
    
    return results

def detect_batch_images(model, image_dir, conf_threshold=0.5):
    """
    Batch detect images in a directory
    
    Parameters:
        model: YOLO model
        image_dir: Image directory path
        conf_threshold: Confidence threshold
    
    Returns:
        results: Detection results
    """
    if not os.path.exists(image_dir):
        print(f"❌ Image directory does not exist: {image_dir}")
        return None
    
    print(f"📁 Batch detecting directory: {image_dir}")
    
    # Use model.predict for batch detection
    results = model.predict(
        source=image_dir,
        conf=conf_threshold,
        imgsz=640,
        save=True,
        save_txt=True,
        project='runs/detect',
        name='best_model_batch_test'
    )
    
    return results

def display_results(results):
    """Display detection results"""
    if not results:
        print("❌ No detection results")
        return
    
    print(f"\n📊 Detection Results Statistics:")
    print(f"   - Processed images: {len(results)}")
    
    total_detections = 0
    class_counts = {}
    
    for i, result in enumerate(results):
        if hasattr(result, 'boxes') and result.boxes is not None:
            detections = len(result.boxes)
            total_detections += detections
            
            print(f"\nImage {i+1}: {os.path.basename(result.path)}")
            print(f"   - Detected {detections} defects")
            
            if detections > 0:
                for box in result.boxes:
                    class_id = int(box.cls[0])
                    class_name = result.names[class_id]
                    confidence = float(box.conf[0])
                    
                    class_counts[class_name] = class_counts.get(class_name, 0) + 1
                    print(f"     • {class_name} (Confidence: {confidence:.3f})")
    
    print(f"\n📈 Overall Statistics:")
    print(f"   - Total defects: {total_detections}")
    print(f"   - Average per image: {total_detections/len(results):.2f} defects")
    
    if class_counts:
        print(f"\n🏷️ Defect Type Distribution:")
        for class_name, count in sorted(class_counts.items()):
            percentage = (count / total_detections) * 100
            print(f"   - {class_name}: {count} items ({percentage:.1f}%)")

if __name__ == '__main__':
    # Ensure running in project root directory
    os.chdir(project_root)
    
    # Load model
    print("🚀 Loading YOLOv13 model...")
    model = YOLO("best.pt")
    print("✅ Model loaded successfully")
    
    # Display model information
    print(f"\n📋 Model Information:")
    print(f"   - Number of classes: {len(model.names)}")
    print(f"   - Class names: {list(model.names.values())}")
    
    # Specify test image path
    image_path = r"D:\zhengli\yolov13-main\my_data\taiyangnengquexian\test\images\4.jpg"
    
    print(f"\n🔍 Starting detection for specified image: {os.path.basename(image_path)}")
    print(f"📁 Image path: {image_path}")
    
    # Detect image
    results = detect_single_image(model, image_path, conf_threshold=0.5)
    
    if results:
        display_results(results)
        print(f"\n🎉 Detection completed! Results saved to runs/detect/best_model_test/ directory")
    else:
        print("❌ Detection failed")
