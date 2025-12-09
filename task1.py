from pathlib import Path

from imageai.Prediction import ImagePrediction

im_path = Path("~/Downloads/photo_2025-06-07_19-06-30.jpg").expanduser()
model_path = Path("~/Downloads/resnet50_imagenet_tf.2.0.h5").expanduser()

predictor = ImagePrediction()
predictor.setModelTypeAsResNet50()
predictor.setModelPath(str(model_path))
predictor.loadModel()

predictions, probabilities = predictor.predictImage(str(im_path), result_count=5)

for name, prob in zip(predictions, probabilities):
    print(f"{name}: {prob:.2f}%")
