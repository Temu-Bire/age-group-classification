import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

DATA_DIR = "data/processed"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "age_group_cnn.pth")
LABELS_PATH = os.path.join(MODEL_DIR, "age_labels.json")

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 16
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -------------------------
# Dataset
# -------------------------
def build_datasets(data_dir, val_split):
    transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),  # also scales to [0,1]
    ])

    dataset = datasets.ImageFolder(data_dir, transform=transform)
    class_names = dataset.classes

    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size

    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, val_loader, class_names


# -------------------------
# Model
# -------------------------
class AgeModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3),  # (128→126)
            nn.ReLU(),
            nn.MaxPool2d(2),      # (126→63)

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
# Training Loop
# -------------------------
def train(args):
    if not Path(args.data_dir).exists():
        raise FileNotFoundError("Processed dataset not found.")

    os.makedirs(args.model_dir, exist_ok=True)

    train_loader, val_loader, class_names = build_datasets(args.data_dir, args.val_split)

    model = AgeModel(num_classes=len(class_names)).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2)

    best_val_acc = 0.0
    patience_counter = 0

    for epoch in range(args.epochs):
        # ---- Train ----
        model.train()
        train_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # ---- Validate ----
        model.eval()
        correct = 0
        total = 0
        val_loss = 0.0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)

                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / total

        print(f"Epoch {epoch+1}/{args.epochs}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

        scheduler.step(val_loss)

        # ---- Save Best Model ----
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), args.model_path)
            patience_counter = 0
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= 5:
            print("Early stopping triggered")
            break

    # Save labels
    with open(args.labels_path, "w") as f:
        json.dump(class_names, f)

    print(f"Saved model to: {args.model_path}")
    print(f"Saved labels to: {args.labels_path}")


# -------------------------
# CLI
# -------------------------
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--model-dir", default=MODEL_DIR)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--val-split", type=float, default=0.2)

    args = parser.parse_args()
    args.model_path = os.path.join(args.model_dir, "age_group_cnn.pth")
    args.labels_path = os.path.join(args.model_dir, "age_labels.json")
    return args


if __name__ == "__main__":
    torch.manual_seed(SEED)
    train(parse_args())