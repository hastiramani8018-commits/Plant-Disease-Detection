import torch
import torch.nn as nn

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns

# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Image transformation
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# Load test dataset
test_data = datasets.ImageFolder(
    "dataset_split/test",
    transform=transform
)

test_loader = DataLoader(
    test_data,
    batch_size=32,
    shuffle=False,
    num_workers=0
)

classes = test_data.classes
num_classes = len(classes)

# CNN architecture
class PlantCNN(nn.Module):

    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# Load trained model
model = PlantCNN(num_classes).to(device)

model.load_state_dict(
    torch.load(
        "model/plant_disease_model.pth",
        map_location=device
    )
)

model.eval()

actual = []
predicted = []

# Predictions
with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        actual.extend(labels.numpy())
        predicted.extend(predictions.cpu().numpy())

# Metrics
accuracy = accuracy_score(actual, predicted)

precision = precision_score(
    actual, predicted, average="weighted", zero_division=0
)

recall = recall_score(
    actual, predicted, average="weighted", zero_division=0
)

f1 = f1_score(
    actual, predicted, average="weighted", zero_division=0
)

print("\n========== MODEL EVALUATION ==========")

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1 Score:  {f1 * 100:.2f}%")

print("\nClassification Report:")

print(classification_report(
    actual,
    predicted,
    labels=list(range(num_classes)),
    target_names=classes,
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(
    actual,
    predicted,
    labels=list(range(num_classes))
)

plt.figure(figsize=(15, 12))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=classes,
    yticklabels=classes
)

plt.xlabel("Predicted Disease")
plt.ylabel("Actual Disease")
plt.title("Plant Disease Detection - Confusion Matrix")

plt.xticks(rotation=90)
plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig("confusion_matrix.png", dpi=300)

plt.show()

print("\nEvaluation completed!")