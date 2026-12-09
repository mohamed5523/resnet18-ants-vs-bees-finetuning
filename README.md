# Ants vs Bees: Fine-tuning ResNet18 and Diagnosing Its Errors

An ImageNet-pretrained ResNet18 fine-tuned on a small image dataset (244 training photos) with the freeze, replace head, unfreeze `layer4` recipe. The project also runs one controlled experiment and diagnoses the model's mistakes with a confusion matrix and a grid of misclassified photos.

**Scenario.** A small agri-tech start-up is building a trap camera that counts pollinators in orchard photos. Its first task is to tell bees from ants, with only about 240 labelled photos. The question is whether a fine-tuned model is good enough to pilot, and where it fails.

This is Assignment 13 of AMIT Course 4 (Deep Learning, NLP, Deployment & Career Readiness), Topic 13: Deep Learning Foundations with PyTorch. The full write-up is in [report.md](report.md).

## Results

Final epoch (10 of 10) on the 153 validation images, seed 42:

| | Main run (layer4 lr 1e-4) | Experiment (layer4 lr 1e-3) |
|---|---|---|
| Train loss | 0.1015 | 0.1758 |
| Validation loss | 0.3384 | 0.5012 |
| Validation accuracy | 90.85% (139/153) | 92.81% (142/153) |

- **Curve diagnosis: mild overfitting.** Train loss keeps falling while validation loss is lowest after epoch 1 (0.2057) and ends at 0.3384.
- **Experiment.** Only the layer4 learning rate changes. The higher rate gives a higher and less stable validation loss. Its 3-image accuracy gain is within noise for 153 images, so 1e-4 is kept.
- **Errors.** Ants 92.86% (65/70), bees 89.16% (74/83), 14 errors in all. Most seem to follow the background rather than the insect: ants on flowers are called bees, and bees on the ground, in swarms or on a hive are called ants.

![Loss curves of the main run](loss_curves.png)

![Misclassified validation images](errors.png)

## Method

| Step | What is done |
|---|---|
| Data | `hymenoptera_data` downloaded with `download_and_extract_archive` and loaded with `ImageFolder`: 244 train (123 ants, 121 bees), 153 validation (70 ants, 83 bees) |
| Transforms | Train: `RandomResizedCrop(224)` and random horizontal flip. Validation: `Resize(256)` and `CenterCrop(224)`. Both use ImageNet normalisation |
| Model | `resnet18(weights=ResNet18_Weights.DEFAULT)`. All parameters frozen, `fc` replaced by `Linear(512, 2)`, then `layer4` unfrozen. 8,394,754 of 11,177,538 parameters trainable |
| Optimiser | One Adam with two parameter groups: layer4 at lr 1e-4, the new head at lr 1e-3 |
| Checks | Asserts on one batch before training: image shape `(16, 3, 224, 224)`, `float32` images, `int64` labels, output shape `(16, 2)` |
| Training | One `run_epoch` function for training (`model.train()`) and validation (`model.eval()` with `torch.no_grad()`), `CrossEntropyLoss` on raw logits, 10 epochs, batch size 16 |
| Experiment | Option (a) of the brief: layer4 lr raised to 1e-3. A fresh model is built with the same seed, data and number of epochs |
| Error analysis | Confusion matrix and per-class accuracy on the validation set, plus all misclassified images with normalisation undone |

## Setup

You need Python 3.10 or newer (the saved run used Python 3.13). Open a terminal in the project folder.

### Windows

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

If PowerShell blocks the activation script, use Command Prompt.

### macOS and Linux

```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

```
python a13_finetune.py
```

- On the first run the script downloads the dataset (about 45 MB) into `data/` and the ResNet18 weights into the PyTorch cache.
- It picks the device by itself (cuda, then mps, then cpu), trains the main run and the experiment, prints every number used in the report, and writes `loss_curves.png` and `errors.png`.
- On a 2-core CPU both runs take about 4 minutes.
- The seed is fixed to 42. Two runs on the same CPU gave identical output; on a GPU or another machine the numbers can differ slightly.

## Files

| File | Content |
|---|---|
| `a13_finetune.py` | The whole pipeline: data, model, checks, training, experiment, plots and error analysis |
| `report.md` | Setup, main run, curve diagnosis, experiment, error analysis, next steps and AI-use note |
| `loss_curves.png` | Train and validation loss per epoch for the main run |
| `errors.png` | The 14 misclassified validation images with true and predicted labels |
| `requirements.txt` | Pinned versions of torch, torchvision, scikit-learn and matplotlib |

The graded submission was `mohamed-ashraf-a13.zip` with the first four files only. `README.md`, `requirements.txt` and `.gitignore` are for this repository.

## Data

[Hymenoptera (ants and bees)](https://download.pytorch.org/tutorial/hymenoptera_data.zip), the small subset of ImageNet used in the [PyTorch transfer learning tutorial](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html). The data is not stored in this repository; the script downloads it.

The saved run used these official files, downloaded on 2026-12-08:

| File | Size (bytes) | SHA-256 |
|---|---|---|
| `hymenoptera_data.zip` | 47,286,322 | `fbc41b31d544714d18dd1230b1e2b455e1557766e13e67f9f5a7a23af7c02209` |
| `resnet18-f37072fd.pth` (`ResNet18_Weights.DEFAULT`) | 46,830,571 | `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` |
