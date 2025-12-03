import os
import argparse
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns


# ===============================
# Dataset
# ===============================
class SkinDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.data = pd.read_csv(csv_file)
        self.data = self.data[self.data["diagnosis_1"].isin(["Benign", "Malignant"])]
        self.img_dir = img_dir
        self.transform = transform
        self.label_map = {"Benign": 0, "Malignant": 1}
        self.data["label"] = self.data["diagnosis_1"].map(self.label_map)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = os.path.join(self.img_dir, f"{row['isic_id']}.jpg")
        image = Image.open(img_path).convert("RGB")
        label = int(row["label"])
        if self.transform:
            image = self.transform(image)
        return image, label


# ===============================
# Split CSV
# ===============================
def prepare_data(csv_file):
    df = pd.read_csv(csv_file)
    df = df[df["diagnosis_1"].isin(["Benign", "Malignant"])]

    train_df, test_df = train_test_split(df, test_size=0.3, stratify=df["diagnosis_1"], random_state=42)
    val_df, test_df = train_test_split(test_df, test_size=0.5, stratify=test_df["diagnosis_1"], random_state=42)

    train_df.to_csv("train_split.csv", index=False)
    val_df.to_csv("val_split.csv", index=False)
    test_df.to_csv("test_split.csv", index=False)

    return "train_split.csv", "val_split.csv", "test_split.csv"


# ===============================
# Train
# ===============================
def train_model(model, criterion, optimizer, dataloaders, device, num_epochs=20):

    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")

        for phase in ["train", "val"]:
            if phase == "train":
                model.train()
            else:
                model.eval()

            running_loss, running_corrects = 0.0, 0

            for inputs, labels in tqdm(dataloaders[phase]):
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    _, preds = torch.max(outputs, 1)

                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels)

            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            epoch_acc = running_corrects.double() / len(dataloaders[phase].dataset)

            print(f"{phase} Loss: {epoch_loss:.4f}   Acc: {epoch_acc:.4f}")

            if phase == "train":
                train_losses.append(epoch_loss)
                train_accs.append(epoch_acc.item())
            else:
                val_losses.append(epoch_loss)
                val_accs.append(epoch_acc.item())

    # ===========================
    # Save curves
    # ===========================
    plt.plot(train_losses, label="Train")
    plt.plot(val_losses, label="Val")
    plt.legend()
    plt.title("Loss Curve")
    plt.savefig("loss_curve.png", dpi=300)
    plt.close()

    plt.plot(train_accs, label="Train")
    plt.plot(val_accs, label="Val")
    plt.legend()
    plt.title("Accuracy Curve")
    plt.savefig("acc_curve.png", dpi=300)
    plt.close()

    return model


# ===============================
# MAIN + ARGS
# ===============================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--csv", type=str, default="data/labels.csv")
    parser.add_argument("--img_dir", type=str, default="data/HAM10000_images")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Prepare CSVs
    train_csv, val_csv, test_csv = prepare_data(args.csv)

    # train set
    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # val/test set
    transform_val = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_ds = SkinDataset(train_csv, args.img_dir, transform_train)
    val_ds = SkinDataset(val_csv, args.img_dir, transform_val)
    test_ds = SkinDataset(test_csv, args.img_dir, transform_val)

    dataloaders = {
        "train": DataLoader(train_ds, batch_size=args.batch_size, shuffle=True),
        "val": DataLoader(val_ds, batch_size=args.batch_size, shuffle=False),
    }
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    # Load ResNet18
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    for param in model.parameters():
        param.requires_grad = False  # freeze backbone

    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.fc.parameters(), lr=args.lr)

    model = train_model(model, criterion, optimizer, dataloaders, device, args.epochs)

    # ======================================
    # Test Evaluation
    # ======================================
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    print("\nClassification Report:")
    cr = classification_report(y_true, y_pred, target_names=["Benign", "Malignant"])
    print(cr)

    with open("classification_report.txt", "w") as f:
        f.write(cr)

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.savefig("confusion_matrix.png", dpi=300)

    torch.save(model.state_dict(), "skin_model_resnet18.pth")
    print("Model saved.")


"""
python train.py --lr 0.0005 --epochs 20 --batch_size 64
python train.py --lr 0.0005 --epochs 20 --batch_size 32
python train.py --lr 0.0005 --epochs 20 --batch_size 16
python train.py --lr 0.001 --epochs 20 --batch_size 64
python train.py --lr 0.001 --epochs 20 --batch_size 32
python train.py --lr 0.001 --epochs 20 --batch_size 16

"""
