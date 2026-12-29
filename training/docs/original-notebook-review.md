# Original notebook review

[Results and graphics](README.md) · [Before-and-after report](before-and-after.md) · [Notebook with saved outputs](../../train_image_model_full.ipynb)

**The five scoring functions passed numerical checks.** The main uncertainty in the original 94.89% test accuracy comes from overlap between training and test images. The original checkpoint and individual predictions were unavailable, so the effect of the overlap on that score is unknown.

## What the recorded run establishes

The seven-epoch run trained EfficientNet-B0. It reported 95.07% validation accuracy, 94.98% validation macro F1 and 94.89% test accuracy. The notebook contains code for test top-3 and per-breed results, but those cells have no saved outputs. The [epoch history](measurements/original_epochs_percent.csv) preserves the available measurements.

The ResNet previously deployed to Hugging Face was a separate model. Its [archived predictions](measurements/old_space_reconstructed_test.csv) cannot supply the missing EfficientNet-B0 results.

## Findings that affect interpretation

### Training and test images overlapped

Reconstructing the original split once produced 1,095 test photos. Of these, **30 had byte-identical training copies**. Including likely edited copies, 218 test photos had a training match. Visual matching is approximate. The 218 already include the 30 exact matches.

V2 keeps one representative per detected group and sets aside mixed-label groups. The [overlap analysis](before-and-after.md#overlap-across-splits) shows how the counts change after each pass. A separate set of previously unseen dogs would provide the strongest check on generalization.

### The original split changed the files on disk

The splitting cell called `shutil.move` with fixed destination names. Repeating it on an already modified directory could move a different set of files and overwrite earlier destinations. There is no evidence that this happened during the recorded run.

The newer notebooks assign splits in a manifest. For the untouched archive use `SPLIT_MODE = 'legacy'`. For folders already split by the old notebook use `SPLIT_MODE = 'folders'`.

### Training measurements used separate random views

The original training loader applied random transformations on each pass. Accuracy and macro F1 therefore saw different versions of the photos. Subtracting deterministic validation accuracy from augmented training accuracy mixes the effects of augmentation and generalization.

For a comparable gap, evaluate both splits with deterministic inputs and compute all metrics from the same predictions for each split. The V2 [checkpoint measurements](before-and-after.md#final-checkpoint-measurements) use this approach.

### The experiment log had two misleading fields

- **Loss.** The W&B field used the final batch’s `loss.item()`. The reconstructed training split had 8,418 images, with 526 full batches of 16 and a final batch of **two**. For an epoch average, sum each batch mean times its size and divide by the total image count.
- **Architecture.** The configuration string was `resnet18`, while the constructor loaded `efficientnet_b0`. The constructor determines which model trained. Record the architecture from the instantiated model or a shared configuration.

## Risks in optional paths

| Code path | Effect | Status in the recorded run |
| --- | --- | --- |
| Checkpoint selection | The training function returned the best validation F1 but tested the final weights. Restore the selected checkpoint before testing. | Epoch seven also had the highest validation F1. |
| Optuna search | Each completed trial evaluated the test set. Keep trial decisions on validation and evaluate the selected model once. | Search was disabled. |
| Class balance analysis | Passing `counts.values()` directly to NumPy raised a type error in the check. Use `np.asarray(list(counts.values()), dtype=np.float32)`. | Analysis was disabled. |
| Class indexing | Separate folder datasets build their own label mappings. Check that all mappings agree and supply the full label range to per-class metrics. | All 73 breeds were present in each reconstructed split. |

## How the scoring functions were checked

The original functions were run with the saved V1 and V2 probability rows as model outputs in batches of 16. Independent calculations ranked the same rows and built the 73 × 73 confusion matrices. The largest absolute difference across both checks was below 0.00000003.

| Function | Reference calculation | Result |
| --- | --- | --- |
| `compute_accuracy` | Correct first choices divided by all images | Matched within rounding |
| `compute_top3_accuracy` | True breed among the first three choices | Matched |
| `compute_f1_score` | Mean of the breed-level F1 scores | Matched |
| `compute_per_class_accuracy` | True positives divided by actual examples of each breed, also called recall | Matched within rounding |
| `compute_f1_score_per_class` | Twice the true positives divided by actual plus predicted counts per breed | Matched |

These checks validate the arithmetic for complete 73-class splits. Reproducing the historical model’s score would also require its weights or individual predictions and the exact split used during training.
