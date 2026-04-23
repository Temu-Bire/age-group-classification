import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torchvision import transforms

IMAGE_SIZE = (128, 128)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -------------------------
# Same model architecture
# -------------------------
class AgeModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 14 * 14, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x


# -------------------------
# Load labels
# -------------------------
def load_labels(labels_path):
    with open(labels_path, "r", encoding="utf-8") as f:
        return json.load(f)


# -------------------------
# Prepare image
# -------------------------
def prepare_image(image_path):
    transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),  # converts to [0,1]
    ])

    image = Image.open(image_path).convert("RGB")
    image = transform(image)
    image = image.unsqueeze(0)  # pyright: ignore[reportAttributeAccessIssue] # add batch dimension

    return image.to(DEVICE)


# -------------------------
# Prediction
# -------------------------
def predict(image_path, model_path, labels_path):
    if not Path(image_path).exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    labels = load_labels(labels_path)

    model = AgeModel(num_classes=len(labels)).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    image = prepare_image(image_path)

    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()

    class_idx = int(np.argmax(probs))
    predicted = labels[class_idx]
    confidence = float(probs[class_idx])

    print(f"Predicted age group: {predicted}")
    print(f"Confidence: {confidence:.4f}")

    print("\nAll class probabilities:")
    for label, prob in zip(labels, probs):
        print(f"{label}: {float(prob):.4f}")


# -------------------------
# CLI
# -------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Predict age group from face image.")
    parser.add_argument("--image", required=True, help="Input image path")
    parser.add_argument("--model", default="models/age_group_cnn.pth")
    parser.add_argument("--labels", default="models/age_labels.json")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    predict(args.image, args.model, args.labels)