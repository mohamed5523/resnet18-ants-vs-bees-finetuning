# Assignment 13: fine-tune a pretrained ResNet18 on ants vs bees, run one controlled
# experiment and diagnose the errors. Run with: python a13_finetune.py

# 1) imports, seed, device
import math
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torchvision
from sklearn.metrics import confusion_matrix
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from torchvision.datasets.utils import download_and_extract_archive
from torchvision.models import ResNet18_Weights

SEED = 42
EPOCHS = 10
BATCH_SIZE = 16
LAYER4_LR = 1e-4
HEAD_LR = 1e-3
EXPERIMENT_LAYER4_LR = 1e-3
DATA_URL = "https://download.pytorch.org/tutorial/hymenoptera_data.zip"
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "hymenoptera_data"

torch.manual_seed(SEED)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"Device: {device} | PyTorch {torch.__version__} | torchvision {torchvision.__version__} | seed {SEED}")


# 2) data and transforms
if not DATA_DIR.exists():
    download_and_extract_archive(DATA_URL, download_root=ROOT / "data")

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
val_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=train_tf)
val_ds = datasets.ImageFolder(DATA_DIR / "val", transform=val_tf)
class_names = train_ds.classes

print("Classes:", class_names)
print(f"Train images: {len(train_ds)} | Validation images: {len(val_ds)}")
for name, ds in [("train", train_ds), ("val", val_ds)]:
    counts = Counter(ds.targets)
    print(f"  {name}: " + ", ".join(f"{c} {counts[i]}" for i, c in enumerate(class_names)))


def make_loaders():
    shuffle_gen = torch.Generator().manual_seed(SEED)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=shuffle_gen)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    return train_dl, val_dl


# 3) build model: freeze everything, replace the head, unfreeze layer4, two-group Adam
def build_model(layer4_lr):
    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    for p in model.parameters():
        p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, 2)
    for p in model.layer4.parameters():
        p.requires_grad = True
    model = model.to(device)

    optimizer = torch.optim.Adam([
        {"params": model.layer4.parameters(), "lr": layer4_lr},
        {"params": model.fc.parameters(), "lr": HEAD_LR},
    ])
    return model, optimizer


torch.manual_seed(SEED)
train_dl, val_dl = make_loaders()
model, optimizer = build_model(LAYER4_LR)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"New head: {model.fc}")
print(f"Trainable parameters: {trainable:,} of {total:,} ({trainable / total:.1%})")
print(f"  layer4: {sum(p.numel() for p in model.layer4.parameters()):,} | fc: {sum(p.numel() for p in model.fc.parameters()):,}")


# 4) checks on one training batch before any training
images, labels = next(iter(train_dl))
assert tuple(images.shape) == (BATCH_SIZE, 3, 224, 224), f"unexpected image batch shape {tuple(images.shape)}"
assert images.dtype == torch.float32, f"images should be float32, got {images.dtype}"
assert labels.dtype == torch.int64, f"labels should be int64, got {labels.dtype}"
model.eval()
with torch.no_grad():
    out = model(images.to(device))
assert tuple(out.shape) == (len(images), 2), f"model output should be (batch, 2), got {tuple(out.shape)}"
print(f"Checks passed: images {tuple(images.shape)} {images.dtype}, labels {labels.dtype}, output {tuple(out.shape)}")


# 5) one epoch function for training and validation, and the fit loop
loss_fn = nn.CrossEntropyLoss()  # takes raw logits, so the model has no softmax


def run_epoch(model, loader, optimizer=None):
    if optimizer is not None:
        model.train()
    else:
        model.eval()

    total_loss, correct = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if optimizer is not None:
            optimizer.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                logits = model(images)
                loss = loss_fn(logits, labels)
        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()

    n = len(loader.dataset)
    return total_loss / n, correct / n


def fit(model, optimizer, train_dl, val_dl, epochs, run_name):
    train_losses, val_losses, val_accs = [], [], []
    for epoch in range(1, epochs + 1):
        train_loss, _ = run_epoch(model, train_dl, optimizer)
        val_loss, val_acc = run_epoch(model, val_dl)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        print(f"[{run_name}] epoch {epoch:2d}/{epochs} | train loss {train_loss:.4f} | "
              f"val loss {val_loss:.4f} | val acc {val_acc:.2%}")
    return train_losses, val_losses, val_accs


# 6) main run: layer4 lr 1e-4, head lr 1e-3, augmented training data
torch.manual_seed(SEED)
train_dl, val_dl = make_loaders()
model, optimizer = build_model(LAYER4_LR)
main_train, main_val, main_acc = fit(model, optimizer, train_dl, val_dl, EPOCHS, "main")


# 7) experiment (a): only the layer4 learning rate changes, from 1e-4 to 1e-3
torch.manual_seed(SEED)
train_dl, val_dl = make_loaders()
exp_model, exp_optimizer = build_model(EXPERIMENT_LAYER4_LR)
exp_train, exp_val, exp_acc = fit(exp_model, exp_optimizer, train_dl, val_dl, EPOCHS, "layer4 lr 1e-3")

n_val = len(val_ds)
print(f"\nFinal epoch ({EPOCHS}) results on the validation set")
print(f"{'Run':<28}{'train loss':>12}{'val loss':>10}{'val acc':>18}")
for run_name, tr, vl, acc in [("main (layer4 lr 1e-4)", main_train, main_val, main_acc),
                              ("experiment (layer4 lr 1e-3)", exp_train, exp_val, exp_acc)]:
    right = round(acc[-1] * n_val)
    print(f"{run_name:<28}{tr[-1]:>12.4f}{vl[-1]:>10.4f}{f'{acc[-1]:.2%} ({right}/{n_val})':>18}")


# 8) loss curves and error analysis of the main-run model on the validation set
epochs = range(1, EPOCHS + 1)
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(epochs, main_train, marker="o", label="Train loss")
ax.plot(epochs, main_val, marker="o", label="Validation loss")
ax.set_title("Main run: ResNet18 fine-tuned on ants vs bees")
ax.set_xlabel("Epoch")
ax.set_ylabel("Cross-entropy loss")
ax.set_xticks(list(epochs))
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(ROOT / "loss_curves.png", dpi=150)
plt.close(fig)

model.eval()
y_true, y_pred, confidence = [], [], []
with torch.no_grad():
    for images, labels in val_dl:
        logits = model(images.to(device))
        probs = torch.softmax(logits, dim=1).cpu()
        y_true += labels.tolist()
        y_pred += logits.argmax(1).cpu().tolist()
        confidence += probs.max(1).values.tolist()

cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
print("\nConfusion matrix on the validation set (rows = true, columns = predicted)")
print(" " * 12 + "".join(f"{c:>8}" for c in class_names))
for i, c in enumerate(class_names):
    print(f"{'true ' + c:<12}" + "".join(f"{v:>8}" for v in cm[i]))

print("\nPer-class accuracy")
for i, c in enumerate(class_names):
    print(f"  {c}: {cm[i, i] / cm[i].sum():.2%} ({cm[i, i]}/{cm[i].sum()})")

wrong = [i for i, (t, p) in enumerate(zip(y_true, y_pred)) if t != p]
print(f"\nMisclassified validation images: {len(wrong)}")
for i in wrong:
    file_name = Path(val_ds.samples[i][0]).name
    print(f"  {file_name:<40} true {class_names[y_true[i]]:<5} predicted {class_names[y_pred[i]]:<5} "
          f"(p = {confidence[i]:.2f})")

shown = wrong[:16]
mean = torch.tensor(MEAN).view(3, 1, 1)
std = torch.tensor(STD).view(3, 1, 1)
cols = 4
rows = max(1, math.ceil(len(shown) / cols))
fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.6), squeeze=False)
for ax in axes.flat:
    ax.axis("off")
for ax, i in zip(axes.flat, shown):
    img = (val_ds[i][0] * std + mean).clamp(0, 1).permute(1, 2, 0)
    ax.imshow(img)
    ax.set_title(f"true: {class_names[y_true[i]]} | pred: {class_names[y_pred[i]]}\n"
                 f"{Path(val_ds.samples[i][0]).name}", fontsize=9)
fig.suptitle(f"Misclassified validation images, main run ({len(wrong)} of {n_val})", fontsize=12)
fig.tight_layout()
fig.savefig(ROOT / "errors.png", dpi=150)
plt.close(fig)

print("\nSaved loss_curves.png and errors.png")
