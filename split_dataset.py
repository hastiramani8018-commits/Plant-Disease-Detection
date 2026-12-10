import os
import random
import shutil
from pathlib import Path

# Original dataset location
SOURCE_DIR = Path(".")

# New dataset location
OUTPUT_DIR = Path("dataset_split")

# Supported image formats
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

random.seed(42)

# Ignore unnecessary folders
IGNORE = {
    ".venv",
    ".venv310",
    ".venv313",
    ".vscode",
    "dataset_split",
    "model",
    "__pycache__"
}

for class_folder in SOURCE_DIR.iterdir():

    if not class_folder.is_dir():
        continue

    if class_folder.name in IGNORE:
        continue

    images = [
        p for p in class_folder.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    if not images:
        continue

    random.shuffle(images)

    total = len(images)

    train_end = int(total * 0.70)
    val_end = train_end + int(total * 0.15)

    splits = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split_name, files in splits.items():

        destination = (
            OUTPUT_DIR / split_name / class_folder.name
        )

        destination.mkdir(
            parents=True,
            exist_ok=True
        )

        for image in files:
            shutil.copy2(
                image,
                destination / image.name
            )

    print(
        class_folder.name,
        "completed:",
        total,
        "images"
    )

print("\nDataset splitting completed!")