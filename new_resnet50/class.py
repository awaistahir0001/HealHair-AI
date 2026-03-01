# right after you build the training dataset
dataset = datasets.ImageFolder(data_dir, transform=transform)
class_names = dataset.classes           # e.g., ['folliculitis', 'normal']
class_to_idx = dataset.class_to_idx     # e.g., {'folliculitis': 0, 'normal': 1}

import json, os
os.makedirs("artifacts", exist_ok=True)
with open("artifacts/train_class_index.json", "w") as f:
    json.dump({
        "classes": class_names,
        "class_to_idx": class_to_idx
    }, f, indent=2)
