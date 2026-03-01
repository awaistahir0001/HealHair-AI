# inference_resnet.py
# Ensemble of 5 ResNet50 folds using the SAME architecture as training

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# === SET YOUR CLASS NAMES HERE (same order as training ImageFolder) ===
# change if needed; common case for you is ["folliculitis", "normal"] or ["normal", "folliculitis"]
CLASS_NAMES = ["folliculitis", "normal"]
NUM_CLASSES = len(CLASS_NAMES)

# paths of the 5 folds (put your .pt files in models/ folder)
FOLD_PATHS = [
    "models/resnet50_fold1.pt",
    "models/resnet50_fold2.pt",
    "models/resnet50_fold3.pt",
    "models/resnet50_fold4.pt",
    "models/resnet50_fold5.pt",
]

IMAGE_SIZE = 224

# Use the SAME validation transforms as training script
IMG_TRANSFORM = transforms.Compose([
    transforms.Resize(int(IMAGE_SIZE * 1.14)),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406),
                         std=(0.229, 0.224, 0.225)),
])


# --------- Head + model same as training ---------
class Head(nn.Module):
    def __init__(self, in_features, num_classes, p=0.35):
        super().__init__()
        self.seq = nn.Sequential(
            nn.Dropout(p=p),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.seq(x)


def build_model(num_classes: int):
    """
    Build ResNet50 exactly like in train_resnet50_kfold_anti_overfit.py
    """
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    in_features = model.fc.in_features
    model.fc = Head(in_features, num_classes, p=0.35)
    return model


# --------- Loading ensemble ---------
def load_ensemble():

    models_list = []

    for path in FOLD_PATHS:
        print(f"Loading state_dict from {path} ...")
        model = build_model(NUM_CLASSES)
        state = torch.load(path, map_location=DEVICE)  # this is a pure state_dict
        model.load_state_dict(state)
        model.to(DEVICE)
        model.eval()
        models_list.append(model)

    return models_list


# --------- Preprocessing ---------
def read_and_preprocess(file_storage):

    image = Image.open(file_storage.stream).convert("RGB")
    tensor = IMG_TRANSFORM(image).unsqueeze(0).to(DEVICE)
    return image, tensor


# --------- Ensemble prediction ---------
def predict_ensemble(models_list, img_tensor):

    per_fold = []

    with torch.no_grad():
        probs_sum = None

        for i, m in enumerate(models_list):
            logits = m(img_tensor)
            probs = torch.softmax(logits, dim=1)

            # per-fold prediction
            conf_val, pred_idx = torch.max(probs, dim=1)
            pred_idx = pred_idx.item()
            conf_val = conf_val.item()

            # map probs to class names
            fold_probs = {
                CLASS_NAMES[j]: float(probs[0, j])
                for j in range(NUM_CLASSES)
            }

            per_fold.append({
                "fold_index": i + 1,
                "predicted_class_index": int(pred_idx),
                "predicted_class_name": CLASS_NAMES[pred_idx],
                "confidence": float(conf_val),
                "probabilities": fold_probs,
            })

            # accumulate for ensemble
            if probs_sum is None:
                probs_sum = probs
            else:
                probs_sum += probs

        # ensemble = average of probs
        probs_avg = probs_sum / len(models_list)
        conf_values, pred_indices = torch.max(probs_avg, dim=1)
        conf = conf_values.item()
        pred_idx = pred_indices.item()

    # ensemble probs mapped to class names
    all_probs = {}
    for i in range(NUM_CLASSES):
        all_probs[CLASS_NAMES[i]] = float(probs_avg[0, i])

    result = {
        "predicted_class_index": int(pred_idx),
        "predicted_class_name": CLASS_NAMES[pred_idx],
        "confidence": float(conf),
        "probabilities": all_probs,
        "folds": per_fold,          # 🔥 new field with per-fold details
    }

    return result

