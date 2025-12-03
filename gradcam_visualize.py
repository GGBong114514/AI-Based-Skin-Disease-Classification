import os
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import models, transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def load_image(path):
    img = Image.open(path).convert("RGB")
    img_resized = img.resize((224, 224))
    rgb_img = np.array(img_resized) / 255.0
    tensor_img = transform(img).unsqueeze(0)
    return rgb_img, tensor_img


def batch_generate_gradcam(model_path, img_dir, output_dir, num_samples=10):
    """Generate Grad-CAM in batches for easy selection"""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(output_dir, exist_ok=True)

    # load the Model
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    target_layer = model.layer4[-1]
    cam = GradCAM(model=model, target_layers=[target_layer])

    # Randomly select some pictures
    img_files = [f for f in os.listdir(img_dir) if f.endswith('.jpg')]
    np.random.seed(42)
    selected = np.random.choice(img_files, min(num_samples, len(img_files)), replace=False)

    results = []

    for img_file in selected:
        img_path = os.path.join(img_dir, img_file)
        rgb_img, tensor_img = load_image(img_path)
        tensor_img = tensor_img.to(device)

        # predict
        with torch.no_grad():
            output = model(tensor_img)
            probs = torch.softmax(output, dim=1)
            pred_idx = torch.argmax(output, dim=1).item()
            conf = probs[0][pred_idx].item()

        # Generate Grad-CAM
        targets = [ClassifierOutputTarget(pred_idx)]
        grayscale_cam = cam(input_tensor=tensor_img, targets=targets)[0]
        visualization = show_cam_on_image(rgb_img.astype(np.float32), grayscale_cam, use_rgb=True)

        # Stored
        class_names = ['Benign', 'Malignant']
        output_path = os.path.join(output_dir, f"{img_file[:-4]}_gradcam.png")

        plt.figure(figsize=(6, 6))
        plt.imshow(visualization)
        plt.title(f"Pred: {class_names[pred_idx]} ({conf:.2%})")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(output_path, dpi=200)
        plt.close()

        results.append({
            'file': img_file,
            'prediction': class_names[pred_idx],
            'confidence': conf,
            'output': output_path
        })

        print(f"✓ {img_file}: {class_names[pred_idx]} ({conf:.2%})")

    # Save the result list
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(output_dir, 'gradcam_results.csv'), index=False)
    print(f"\nGenerate {len(results)} Grad-CAM pictures，Stored in {output_dir}")
    print("Please look at the picture and select the appropriate heat map to include in the report!")


if __name__ == "__main__":
    batch_generate_gradcam(
        model_path="skin_model_resnet18.pth",
        img_dir="data/HAM10000_images",
        output_dir="gradcam_outputs",
        num_samples=20  # Generate 20 pictures
    )