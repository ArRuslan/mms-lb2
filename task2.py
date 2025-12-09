from pathlib import Path

from imageai.Detection import ObjectDetection

im_path = Path("~/Downloads/photo_2025-06-07_19-06-30.jpg").expanduser()
model_path = Path("~/Downloads/yolo.h5").expanduser()

detector = ObjectDetection()
detector.setModelTypeAsYOLOv3()
detector.setModelPath(str(model_path))
detector.loadModel()

detections = detector.detectObjectsFromImage(
    input_image=str(im_path),
    output_image_path="detected.jpg",
    minimum_percentage_probability=50,
)

for obj in detections:
    print(f"{obj['name']}: {obj['percentage_probability']:.2f}%, {obj['box_points']}")
