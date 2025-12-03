# AI-Based Skin Disease Classification

##  Overview
This project implements a deep learning pipeline to classify dermatoscopic images of skin lesions as **Benign** or **Malignant**. Utilizing the **HAM10000** dataset and a **Transfer Learning** approach with **ResNet-18**, the model is designed to assist in the early screening of skin cancer. 

The project prioritizes **sensitivity (recall)** for malignant cases to minimize missed diagnoses in a medical screening context.

##  Statement of Contributions
This project was completed individually by Chengyuan Liu. All components including data preprocessing, model implementation, hyperparameter tuning, evaluation, and Grad-CAM visualization were implemented by the author.

## Dataset Setup (Important!)
Due to file size limits, the dataset is **not included** in this repository. Please follow these steps to set it up:

1.  **Download Data**:
    * Go to the [HAM10000 Dataset on Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000).
    * Download the files (you may need to register a free Kaggle account).

2.  **Organize Folders**:
    * Create a folder named `data` in the root directory of this project.
    * Extract the image files into `data/HAM10000_images/`.
    * Place the metadata CSV file (usually named `HAM10000_metadata.csv`) into `data/` and rename it to **`labels.csv`**.

3.  **Final Structure**:
    Your directory should look like this:
    ```text
    ├── data/
    │   ├── HAM10000_images/   <-- Contains 10,000+ .jpg images
    │   └── labels.csv         <-- The metadata CSV file            
    ├── train.py
    ├── baseline.py
    ├── gradcam_visualize.py
    ├── test_model.py
    └── README.md
    ```

##  Installation
1.  Clone the repository:
    ```bash
    git clone https://github.com/GGBong114514/AI-Based-Skin-Disease-Classification.git
    cd AI-Based-Skin-Disease-Classification.git
    ```

2.  Install dependencies:
    ```bash
    pip install torch torchvision pandas scikit-learn matplotlib seaborn tqdm grad-cam
    ```

##  Usage

### 1. Train the Deep Learning Model
Run the training script with the ResNet-18 architecture. This includes data augmentation and stratified splitting.
```bash

python train.py --lr 0.001 --epochs 20 --batch_size 32 --model resnet18
