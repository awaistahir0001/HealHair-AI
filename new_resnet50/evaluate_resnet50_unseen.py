import os, glob, json, csv
import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, roc_auc_score
)
import matplotlib.pyplot as plt

# ... keep your imports, Head, build_model, invert_map, plot_cm, etc. ...

UNSEEN_DIR = r"unseen dataset"
ARTIFACTS = "artifacts"
IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 2  # set to 0 if you prefer the quick band-aid on Windows
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
POSITIVE_CLASS_NAME = "folliculitis"


# ------------------ Utils ------------------
def invert_map(d):
    return {v: k for k, v in d.items()}

def plot_cm(cm, classes, outpng):
    import numpy as np
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im)
    ax.set_title("Confusion Matrix")
    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    ax.set_ylabel("True")
    ax.set_xlabel("Predicted")
    fig.tight_layout()
    fig.savefig(outpng, dpi=200)
    plt.close(fig)



def main():
    # ------------------ Load training mapping ------------------
    mapping_path = os.path.join(ARTIFACTS, "train_class_index.json")
    if not os.path.exists(mapping_path):
        raise FileNotFoundError(
            f"Expected {mapping_path}. Make sure you called save_training_mapping(...) during training."
        )
    with open(mapping_path, "r") as f:
        train_info = json.load(f)

    TRAIN_CLASSES = train_info["classes"]
    TRAIN_CLASS_TO_IDX = train_info["class_to_idx"]
    TRAIN_IDX_TO_CLASS = invert_map(TRAIN_CLASS_TO_IDX)

    print("Training classes     :", TRAIN_CLASSES)
    print("Training class_to_idx:", TRAIN_CLASS_TO_IDX)

    # ------------------ Unseen dataset ------------------
    tx = transforms.Compose([
        transforms.Resize(int(IMAGE_SIZE * 1.14)),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    unseen_ds = datasets.ImageFolder(UNSEEN_DIR, transform=tx)
    unseen_loader = DataLoader(
        unseen_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available()
    )

    TEST_CLASS_TO_IDX = unseen_ds.class_to_idx
    TEST_IDX_TO_CLASS = invert_map(TEST_CLASS_TO_IDX)
    TEST_CLASSES = [name for name, _ in sorted(TEST_CLASS_TO_IDX.items(), key=lambda kv: kv[1])]

    print("Unseen classes       :", TEST_CLASSES)
    print("Unseen class_to_idx  :", TEST_CLASS_TO_IDX)

    if set(TEST_CLASS_TO_IDX.keys()) != set(TRAIN_CLASS_TO_IDX.keys()):
        raise ValueError(
            "Unseen dataset classes differ from training classes.\n"
            f"Training: {sorted(TRAIN_CLASS_TO_IDX.keys())}\n"
            f"Unseen:   {sorted(TEST_CLASS_TO_IDX.keys())}"
        )

    remap_testidx_to_trainidx = {
        test_idx: TRAIN_CLASS_TO_IDX[TEST_IDX_TO_CLASS[test_idx]]
        for test_idx in TEST_IDX_TO_CLASS.keys()
    }

    if POSITIVE_CLASS_NAME in TRAIN_CLASS_TO_IDX:
        POS_TRAIN_IDX = TRAIN_CLASS_TO_IDX[POSITIVE_CLASS_NAME]
    else:
        POS_TRAIN_IDX = 1 if len(TRAIN_CLASSES) > 1 else 0
        print(f"[Warning] POSITIVE_CLASS_NAME '{POSITIVE_CLASS_NAME}' not in training classes. "
              f"Using index {POS_TRAIN_IDX} ({TRAIN_IDX_TO_CLASS[POS_TRAIN_IDX]}).")

    # ------------------ Evaluate each fold ------------------
    weight_paths = sorted(glob.glob(os.path.join(ARTIFACTS, "resnet50_fold*.pt")))
    if not weight_paths:
        raise FileNotFoundError("No resnet50_fold*.pt found in artifacts/")

    csv_path = os.path.join(ARTIFACTS, "resnet50_unseen_metrics.csv")
    csv_header = [
        "model", "fold", "acc", "macro_prec", "macro_rec", "macro_f1",
        "weighted_prec", "weighted_rec", "weighted_f1", "roc_auc"
    ]
    rows = []

    for wp in weight_paths:
        model = build_model(num_classes=len(TRAIN_CLASSES)).to(DEVICE)

        # You can add weights_only=True on newer PyTorch versions:
        # sd = torch.load(wp, map_location=DEVICE, weights_only=True)
        sd = torch.load(wp, map_location=DEVICE)
        model.load_state_dict(sd, strict=True)
        model.eval()

        logits_all = []
        y_true_testidx = []

        with torch.no_grad():
            for x, y in unseen_loader:
                x = x.to(DEVICE, non_blocking=True)
                logits = model(x)
                logits_all.append(logits.float().cpu())
                y_true_testidx.append(y)

        logits = torch.cat(logits_all, 0).numpy()
        y_true_testidx = torch.cat(y_true_testidx, 0).numpy()

        y_true = np.vectorize(remap_testidx_to_trainidx.get)(y_true_testidx)
        y_pred = logits.argmax(1)

        acc = accuracy_score(y_true, y_pred)
        prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )
        prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
            y_true, y_pred, average="weighted", zero_division=0
        )

        if len(TRAIN_CLASSES) == 2:
            probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()[:, POS_TRAIN_IDX]
            y_true_bin = (y_true == POS_TRAIN_IDX).astype(int)
            try:
                roc_auc = roc_auc_score(y_true_bin, probs)
            except Exception:
                roc_auc = float("nan")
        else:
            roc_auc = float("nan")

        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(TRAIN_CLASSES))))
        outpng = os.path.join(ARTIFACTS, f"cm_{os.path.splitext(os.path.basename(wp))[0]}.png")
        plot_cm(cm, TRAIN_CLASSES, outpng)

        fold_name = os.path.splitext(os.path.basename(wp))[0]
        print(f"\n== {fold_name} ==")
        print("Accuracy         :", acc)
        print("Macro P/R/F1     :", prec_m, rec_m, f1_m)
        print("Weighted P/R/F1  :", prec_w, rec_w, f1_w)
        print(f"ROC-AUC (pos={TRAIN_CLASSES[POS_TRAIN_IDX]}) :", roc_auc)
        print("Saved CM to:", outpng)

        rows.append([
            "resnet50", fold_name, acc, prec_m, rec_m, f1_m, prec_w, rec_w, f1_w, roc_auc
        ])

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(csv_header)
        writer.writerows(rows)

    print("\nSaved metrics CSV to:", csv_path)

# ------------------ Utils ------------------
def invert_map(d):
    return {v: k for k, v in d.items()}

# ------------------ Model head (matches training) ------------------
class Head(nn.Module):
    def __init__(self, in_features, num_classes, p=0.35):
        super().__init__()
        self.seq = nn.Sequential(nn.Dropout(p=p), nn.Linear(in_features, num_classes))
    def forward(self, x):
        return self.seq(x)

def build_model(num_classes: int):
    m = models.resnet50(weights=None)   # weights come from your .pt files
    in_features = m.fc.in_features
    m.fc = Head(in_features, num_classes, p=0.35)
    return m


if __name__ == "__main__":
    # Band-aid: if you still see issues, either set NUM_WORKERS = 0 above
    # or force the start method explicitly:
    # import torch.multiprocessing as mp
    # mp.set_start_method("spawn", force=True)
    main()
