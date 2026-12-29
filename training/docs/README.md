# Evaluation and graphics

[Read the full report](before-and-after.md) · [Download report and tables (ZIP, 3.1 MB)](https://github.com/chrismontes22/static_dog_breed_id/raw/refs/heads/main/training/docs/downloads/dog-breed-before-and-after.zip) · [Training guide](../README.md)

On **1,075 shared photos**, the previous website model made 82 first-choice mistakes. V2 made 41. Of the 41 remaining misses, the correct breed appeared second or third in **32** cases.

| Classifier | Correct | Top-1 | Top-3 | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Previous website model · ResNet | 993 | 92.37% | 98.51% | 92.33% |
| V1 · single classifier | 1,032 | 96.00% | 99.26% | 96.00% |
| V2 · three classifiers averaged | 1,034 | 96.19% | 99.16% | 96.20% |

These scores come from local evaluation against the folder labels. V2 gained 3.81 percentage points over the previous website model, with a paired 95% interval of +2.42 to +5.12 points. The smaller V1-to-V2 difference remains uncertain. [See how the comparison was calculated](before-and-after.md#paired-changes-in-accuracy).

The original **EfficientNet-B0 notebook** was a separate experiment. It recorded 94.89% on a different test set. Its per-photo predictions were unavailable for this comparison.

## Explore the evidence

| Question | Analysis | Supporting data |
| --- | --- | --- |
| Which photos were retained? | [Inventory and filtering](before-and-after.md#image-inventory-and-filtering) | [10,608 source files](measurements/image_inventory.csv) |
| Which training choices mattered? | [Training and model selection](before-and-after.md#training-and-model-selection) | [Validation strategies](../runs/v2/strategies.csv) |
| How reliable was confidence? | [Calibration and review](before-and-after.md#confidence-and-review) | [Review thresholds](measurements/thresholds.csv) |
| Where did predictions change? | [Errors and examples](before-and-after.md#where-the-models-disagree) | [Shared test photos](measurements/same_photos.csv) |
| How did each breed perform? | [All 73 breeds](before-and-after.md#breed-tables) | [Scores by breed](measurements/same_photos_by_breed.csv) |
| Which original scores can be verified? | [Original notebook review](original-notebook-review.md) | [Seven recorded epochs](measurements/original_epochs_percent.csv) |

The [measurement guide](measurements/) describes the files, units and class order. It also includes a short NumPy example to reproduce the number of errors.

## Infographics

[View all five as a PDF](dog-breed-five-infographics.pdf) or select a graphic below to open the full-size PNG. The graphics describe the training experiments. The report also includes the later comparison against the archived website model.

| [Results](dog-breed-results.png) | [Training process](dog-breed-process.png) | [Scores](dog-breed-scores.png) | [Methods](dog-breed-methods.png) | [Next steps](dog-breed-next-steps.png) |
| --- | --- | --- | --- | --- |
| [![Model results](dog-breed-results.png)](dog-breed-results.png) | [![Training stages and timings](dog-breed-process.png)](dog-breed-process.png) | [![Metric comparison](dog-breed-scores.png)](dog-breed-scores.png) | [![Fine-tuning and frozen features](dog-breed-methods.png)](dog-breed-methods.png) | [![Proposed experiments](dog-breed-next-steps.png)](dog-breed-next-steps.png) |

## Label review

The [84-photo worksheet](dog-breed-review-84.pdf) covers the two most frequent pairs of training disagreements. The [full review queue](../runs/v2/training_review.csv) contains 434 cases. These are candidates for a human check. The review process left their folder labels unchanged.
