import os
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ================= Configuration =================
CSV_FILE = "data/labels.csv"
IMG_DIR = "data/HAM10000_images"
IMG_SIZE = (64, 64)


# =======================================

def load_data_flat(csv_file, img_dir):
    """Load the data and flatten it into a one-dimensional vector."""
    print("Data is being loaded for the Baseline...")
    df = pd.read_csv(csv_file)
    df = df[df["diagnosis_1"].isin(["Benign", "Malignant"])]
    label_map = {"Benign": 0, "Malignant": 1}
    df["label"] = df["diagnosis_1"].map(label_map)

    train_df, test_df = train_test_split(
        df, test_size=0.3, stratify=df["diagnosis_1"], random_state=42
    )
    val_df, test_df = train_test_split(
        test_df, test_size=0.5, stratify=test_df["diagnosis_1"], random_state=42
    )

    # Logistic Regression
    # load Train Set
    X_train, y_train = [], []
    print("Loading Training Set...")
    for _, row in tqdm(train_df.iterrows(), total=len(train_df)):
        img_path = os.path.join(img_dir, f"{row['isic_id']}.jpg")
        try:
            img = Image.open(img_path).resize(IMG_SIZE).convert("RGB")
            # Flatten: (64, 64, 3) -> (12288,)
            X_train.append(np.array(img).flatten())
            y_train.append(row["label"])
        except Exception as e:
            pass

    # load Test Set
    X_test, y_test = [], []
    print("Loading Test Set...")
    for _, row in tqdm(test_df.iterrows(), total=len(test_df)):
        img_path = os.path.join(img_dir, f"{row['isic_id']}.jpg")
        try:
            img = Image.open(img_path).resize(IMG_SIZE).convert("RGB")
            X_test.append(np.array(img).flatten())
            y_test.append(row["label"])
        except:
            pass

    return np.array(X_train), np.array(y_train), np.array(X_test), np.array(y_test)


def main():
    # 1. prepare dataset
    X_train, y_train, X_test, y_test = load_data_flat(CSV_FILE, IMG_DIR)
    print(f"\nThe shape of the training set: {X_train.shape}, The shape of the test set: {X_test.shape}")

    # ==========================================
    # Baseline 1: Majority Class
    # ==========================================
    print("\n>>> Running Baseline 1: Majority Vote (ZeroR)...")
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    y_pred_dummy = dummy.predict(X_test)

    acc_dummy = accuracy_score(y_test, y_pred_dummy)
    print(f"Majority Baseline Accuracy: {acc_dummy:.4f}")
    print(classification_report(y_test, y_pred_dummy, target_names=["Benign", "Malignant"], zero_division=0))

    # ==========================================
    # Baseline 2: Logistic Regression
    # ==========================================
    print("\n>>> running Baseline 2: Logistic Regression...")
    clf = LogisticRegression(max_iter=100, solver='liblinear')
    clf.fit(X_train, y_train)
    y_pred_lr = clf.predict(X_test)

    acc_lr = accuracy_score(y_test, y_pred_lr)
    print(f"Logistic Regression Accuracy: {acc_lr:.4f}")
    print(classification_report(y_test, y_pred_lr, target_names=["Benign", "Malignant"]))

    print("\n------------------------------------------------")
    print(f"Comparison Summary:")
    print(f"1. Majority: {acc_dummy:.4f}")
    print(f"2. LogReg:   {acc_lr:.4f}")
    print(f"3. My ResNet-18:      0.8400 (Reference)")
    print("------------------------------------------------")


if __name__ == "__main__":
    main()