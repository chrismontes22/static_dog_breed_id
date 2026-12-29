# Dog breed identification

[Sniff & Tell](https://aidogs.pages.dev/) identifies 73 dog breeds from photos. This repository contains the web app, training notebooks, model checkpoints and evaluation results.

## Results

On the same 1,075 photos, V2 classified **41 more photos correctly** than the previous website model. It corrected 51 mistakes and missed 10 photos that the earlier model got right.

| Website model | Correct | Errors | Top-1 | Top-3 | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous ResNet | 993 | 82 | 92.37% | 98.51% | 92.33% |
| V2 · DINOv2 + EfficientNet-B0 | 1,034 | 41 | 96.19% | 99.16% | 96.20% |

Both classifiers ran locally on the original image files. The historical EfficientNet-B0 notebook scored 94.89% on a different test set.

[Results and graphics](training/docs/) · [Full comparison](training/docs/before-and-after.md) · [Measurement files](training/docs/measurements/) · [Download report and tables](https://github.com/chrismontes22/static_dog_breed_id/raw/refs/heads/main/training/docs/downloads/dog-breed-before-and-after.zip)

## Train and evaluate

[![Open V2 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chrismontes22/static_dog_breed_id/blob/main/training/notebooks/v2.ipynb)

The [V2 training notebook](training/notebooks/v2.ipynb) caches features from two frozen encoders and fits a linear classifier. The [training guide](training/README.md) covers setup, prediction, evaluation and the differences between test sets.

- [V2 classifier checkpoint](training/runs/v2/breed_head.pt) and [prediction script](training/runs/v2/predict.py)
- [V2 scores](training/runs/v2/metrics.json) and [per-breed metrics](training/runs/v2/per_breed.csv)
- [Five infographics](training/docs/dog-breed-five-infographics.pdf) and [label review worksheet](training/docs/dog-breed-review-84.pdf)
- [V1 notebook](training/notebooks/v1.ipynb) and [original notebook](train_image_model_full.ipynb)

For training in Colab, provide the original `Data.zip` in the runtime working directory or set `DATA_ROOT` to the extracted data. For predictions with the saved model, follow the [local prediction instructions](training/README.md#predict-a-breed). No training dataset is needed for prediction.

## Application

The [frontend](frontend/) sends photos to the [V2 classifier on Hugging Face](https://huggingface.co/spaces/chrismontes/dog_image_classifier_backend) and questions to a separate [breed information service](rag/). The [previous ONNX service](classifier/) is preserved for reference. V2 uses both pretrained image encoders and the learned PyTorch classifier.
