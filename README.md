# Dog breed identification

This repository contains a dog breed identification app and PyTorch training experiments for 73 breeds.

## Train and evaluate

[![Open V2 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chrismontes22/static_dog_breed_id/blob/main/training/notebooks/v2.ipynb)

The [V2 training notebook](training/notebooks/v2.ipynb) combines features from DINOv2 and EfficientNet-B0. The classifier correctly identified 1,034 of 1,075 retained test photos (96.19% top-1 accuracy). The [training guide](training/README.md) covers setup, prediction, evaluation and the differences between test sets.

- [V2 classifier checkpoint](training/runs/v2/breed_head.pt) and [prediction script](training/runs/v2/predict.py)
- [V2 scores](training/runs/v2/metrics.json) and [per-breed metrics](training/runs/v2/per_breed.csv)
- [Five infographics](training/docs/dog-breed-five-infographics.pdf) and [label review worksheet](training/docs/dog-breed-review-84.pdf)
- [V1 notebook](training/notebooks/v1.ipynb) and [original notebook](train_image_model_full.ipynb)

For training in Colab, provide the original `Data.zip` in the runtime working directory or set `DATA_ROOT` to the extracted data. For predictions with the saved model, follow the [local prediction instructions](training/README.md#predict-a-breed). No training dataset is needed for prediction.

## Application

The [frontend](frontend/) uses the [ONNX classifier service](classifier/) and the [breed information service](rag/). The application continues to use its existing ONNX model. The V2 PyTorch checkpoint contains a classifier that requires both pretrained image encoders. It cannot replace the ONNX file directly.
