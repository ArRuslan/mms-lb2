from pathlib import Path

from imageai.Detection import VideoObjectDetection

vid_path = "Input video without annotations for Road Object Detection [R1AcYg8S4xY].mp4"
model_path = Path("~/Downloads/yolo-tiny.h5").expanduser()

detector = VideoObjectDetection()
detector.setModelTypeAsTinyYOLOv3()
detector.setModelPath(str(model_path))
detector.loadModel()

detector.detectObjectsFromVideo(
    input_file_path=vid_path,
    output_file_path="detected2.mp4",
    minimum_percentage_probability=20,
    frames_per_second=30,
    detection_timeout=1,
    log_progress=True,
)
