# train_resnet50_kfold_anti_overfit.py
import os, json, math, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, transforms, models
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, auc, precision_recall_curve)
import matplotlib.pyplot as plt
from torch.cuda.amp import autocast, GradScaler
from PIL import Image

# (optional) silence PIL large-image warning if you know your data is safe
# Image.MAX_IMAGE_PIXELS = None

# ---------------- Config ----------------
data_dir = "dataset"
artifacts_dir = "artifacts"
image_size = 224
batch_size = 32
epochs = 20                      # longer training with early stopping
lr = 3e-4
freeze_backbone_epochs = 2
num_workers = 2
compute_roc_auc = True
n_splits = 5
weight_decay = 1e-4
label_smoothing = 0.05
patience = 4
mixup_alpha = 0.2

# -------------- Transforms --------------

transform_train = transforms.Compose([
    transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05),
    transforms.RandomRotation(degrees=10),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    transforms.RandomErasing(p=0.25, scale=(0.02, 0.2), ratio=(0.3, 3.3), value="random")
])

transform_val = transforms.Compose([
    transforms.Resize(int(image_size * 1.14)),
    transforms.CenterCrop(image_size),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])

# dataset once; we’ll wrap Subset for folds with the two transforms via a small adapter
_base_dataset = datasets.ImageFolder(data_dir)

class DatasetWithTransform(torch.utils.data.Dataset):
    def __init__(self, base_ds, indices, transform):
        self.base = base_ds
        self.indices = indices
        self.transform = transform
        self.samples = [self.base.samples[i] for i in indices]
        self.targets = [self.base.targets[i] for i in indices]
        self.classes = self.base.classes

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        path, target = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, target

class_names = _base_dataset.classes
num_classes = len(class_names)



def save_training_mapping(out_dir):
    """Save the class order used during training so evaluation can remap test labels."""
    os.makedirs(out_dir, exist_ok=True)
    mapping = {
        "classes": class_names,                     # e.g., ["folliculitis", "normal"]
        "class_to_idx": _base_dataset.class_to_idx  # e.g., {"folliculitis":0, "normal":1}
    }
    with open(os.path.join(out_dir, "train_class_index.json"), "w") as f:
        json.dump(mapping, f, indent=2)
    # (optional) also save a simple text list for quick inspection
    with open(os.path.join(out_dir, "classes.txt"), "w") as f:
        f.write("\n".join(class_names))




# --------- Utils: plots ----------
def plot_confusion(cm, class_names, fname):
    fig, ax = plt.subplots(figsize=(6,5))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.colorbar(im)
    ax.set_title("Confusion Matrix")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.set_yticklabels(class_names)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    fig.tight_layout()
    fig.savefig(fname, dpi=200)
    plt.close(fig)

def plot_curves(train_losses, val_losses, train_accs, val_accs, fname_prefix):
    # Loss curves
    plt.figure()
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Training vs Validation Loss")
    plt.savefig(fname_prefix + "_loss.png", dpi=200)
    plt.close()

    # Accuracy curves
    plt.figure()
    plt.plot(train_accs, label="Train Acc")
    plt.plot(val_accs, label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Training vs Validation Accuracy")
    plt.savefig(fname_prefix + "_accuracy.png", dpi=200)
    plt.close()

def plot_roc_pr(y_true, y_score, fname_prefix):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0,1],[0,1],"--",color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.savefig(fname_prefix + "_roc.png", dpi=200)
    plt.close()

    prec, rec, _ = precision_recall_curve(y_true, y_score)
    plt.figure()
    plt.plot(rec, prec)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.savefig(fname_prefix + "_pr.png", dpi=200)
    plt.close()

# --------- Model ----------
class Head(nn.Module):
    def __init__(self, in_features, num_classes, p=0.3):
        super().__init__()
        self.seq = nn.Sequential(
            nn.Dropout(p=p),
            nn.Linear(in_features, num_classes)
        )
    def forward(self, x):
        return self.seq(x)

def build_model(num_classes):
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    in_features = model.fc.in_features
    model.fc = Head(in_features, num_classes, p=0.35)  # dropout in head
    return model

# --------- Mixup ----------
def do_mixup(x, y, alpha=0.2):
    if alpha <= 0.0:
        return x, y, 1.0
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, (y_a, y_b), lam

def mixup_criterion(criterion, preds, targets, lam):
    y_a, y_b = targets
    return lam * criterion(preds, y_a) + (1 - lam) * criterion(preds, y_b)

# --------- Eval helper ----------
@torch.no_grad()
def predict_all(model, loader, device):
    model.eval()
    logits_list, y_true_list = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with autocast(enabled=torch.cuda.is_available()):
            logits = model(x)
        logits_list.append(logits.float().cpu())
        y_true_list.append(y)
    logits = torch.cat(logits_list, dim=0).numpy()
    y_true = torch.cat(y_true_list, dim=0).numpy()
    y_pred = logits.argmax(1)
    return logits, y_pred, y_true

# --------- Train/Eval one fold ----------
def train_and_eval(train_idx, val_idx, fold):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n===== Fold {fold+1} / {n_splits} =====")

    # datasets per fold with different transforms
    train_ds = DatasetWithTransform(_base_dataset, train_idx, transform_train)
    val_ds   = DatasetWithTransform(_base_dataset, val_idx, transform_val)

    # class-imbalance handling -> weights for sampler
    class_counts = np.bincount(train_ds.targets, minlength=num_classes)
    class_weights = 1.0 / np.clip(class_counts, 1, None)
    sample_weights = [class_weights[t] for t in train_ds.targets]
    sampler = WeightedRandomSampler(weights=torch.DoubleTensor(sample_weights),
                                    num_samples=len(sample_weights),
                                    replacement=True)

    train_ld = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                          num_workers=num_workers, pin_memory=torch.cuda.is_available(), drop_last=True)
    val_ld   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=torch.cuda.is_available())

    # model
    model = build_model(num_classes).to(device)

    # warm-up: freeze backbone
    backbone_params = [p for n,p in model.named_parameters() if not n.startswith("fc.")]
    for p in backbone_params:
        p.requires_grad = False

    # optimizer & schedulers
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=lr, weight_decay=weight_decay)
    scaler = GradScaler(enabled=torch.cuda.is_available())
    # cosine schedule over total steps
    total_steps = math.ceil(len(train_ld) * epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    # loss with label smoothing
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    best_val_loss = float("inf")
    best_epoch = 0
    train_losses, val_losses, train_accs, val_accs = [], [], [], []

    global_step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, correct, seen = 0.0, 0, 0

        for x, y in train_ld:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)

            # Mixup
            if mixup_alpha > 0:
                x_mixed, y_pair, lam = do_mixup(x, y, alpha=mixup_alpha)
            else:
                x_mixed, y_pair, lam = x, (y, y), 1.0

            with autocast(enabled=torch.cuda.is_available()):
                logits = model(x_mixed)
                loss = mixup_criterion(criterion, logits, y_pair, lam) if mixup_alpha > 0 else criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            global_step += 1

            running_loss += loss.item() * y.size(0)
            # use non-mixed preds for accuracy (argmax of logits from mixed batch is okay as proxy)
            pred = logits.argmax(1)
            correct += (pred == y).sum().item()
            seen += y.size(0)

        train_loss = running_loss / seen
        train_acc = correct / seen

        # Unfreeze after warmup
        if epoch == freeze_backbone_epochs:
            for p in backbone_params:
                p.requires_grad = True
            # lower LR after unfreezing
            opt = torch.optim.AdamW(model.parameters(), lr=lr * 0.1, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
            print(">> Unfroze backbone (reduced LR)")

        # Validation
        model.eval()
        val_running, val_correct, val_seen = 0.0, 0, 0
        with torch.no_grad():
            for x, y in val_ld:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with autocast(enabled=torch.cuda.is_available()):
                    logits = model(x)
                    loss = criterion(logits, y)
                val_running += loss.item() * y.size(0)
                val_correct += (logits.argmax(1) == y).sum().item()
                val_seen += y.size(0)

        val_loss = val_running / val_seen
        val_acc = val_correct / val_seen

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(f"Epoch {epoch:02d}/{epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
              f"train_acc={train_acc:.4f}  val_acc={val_acc:.4f}")

        # Early stopping + save best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), os.path.join(artifacts_dir, f"resnet50_fold{fold+1}.pt"))
        elif (epoch - best_epoch) >= patience:
            print(f">> Early stopping at epoch {epoch} (no val_loss improvement for {patience} epochs)")
            break

    # reload best
    model.load_state_dict(torch.load(os.path.join(artifacts_dir, f"resnet50_fold{fold+1}.pt"),
                                     map_location=device))

    # Final metrics (on val fold)
    logits, y_pred, y_true = predict_all(model, val_ld, device)
    acc = accuracy_score(y_true, y_pred)
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    plot_confusion(cm, class_names, os.path.join(artifacts_dir, f"confusion_matrix_fold{fold+1}.png"))
    plot_curves(train_losses, val_losses, train_accs, val_accs, os.path.join(artifacts_dir, f"resnet50_fold{fold+1}"))

    metrics = {
        "fold": fold+1,
        "accuracy": acc,
        "precision_macro": prec_m,
        "recall_macro": rec_m,
        "f1_macro": f1_m
    }

    # ROC/PR (binary only)
    if compute_roc_auc and num_classes == 2:
        POSITIVE_CLASS = "folliculitis" if "folliculitis" in class_names else class_names[1]
        pos_idx = class_names.index(POSITIVE_CLASS)
        y_true_bin = (y_true == pos_idx).astype(int)
        probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()[:, pos_idx]
        auc_val = roc_auc_score(y_true_bin, probs)
        metrics["roc_auc"] = auc_val
        plot_roc_pr(y_true_bin, probs, os.path.join(artifacts_dir, f"resnet50_fold{fold+1}"))

    # Save classification report
    with open(os.path.join(artifacts_dir, f"classification_report_fold{fold+1}.txt"), "w") as f:
        f.write(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    return metrics

# ---------------- Main ----------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        print("Memory Allocated:", torch.cuda.memory_allocated(0) / 1024**2, "MB")
        print("Memory Reserved:", torch.cuda.memory_reserved(0) / 1024**2, "MB")

    os.makedirs(artifacts_dir, exist_ok=True)

    # Save the label mapping once for this dataset/run
    save_training_mapping(artifacts_dir)

    # labels for stratification
    y_all = [label for _, label in _base_dataset.samples]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    all_metrics = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(y_all)), y_all)):
        m = train_and_eval(train_idx, val_idx, fold)
        all_metrics.append(m)

    avg_metrics = {k: float(np.mean([m[k] for m in all_metrics if k in m])) for k in all_metrics[0]}
    with open(os.path.join(artifacts_dir, "metrics_kfold.json"), "w") as f:
        json.dump({"folds": all_metrics, "average": avg_metrics}, f, indent=2)

    print("\n=== Average Results ===")
    for k, v in avg_metrics.items():
        if isinstance(v, float):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")

if __name__ == "__main__":
    main()
