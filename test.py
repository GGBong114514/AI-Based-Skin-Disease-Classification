import unittest
import torch
import os
import pandas as pd
from torchvision import transforms, models  # <--- 【修正1】补上了 models
from torch.utils.data import Dataset

class MockSkinDataset(Dataset):
    def __init__(self, length=10):
        self.length = length
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        return torch.randn(3, 224, 224), 0


class TestModel(unittest.TestCase):

    def test_dataset_loading(self):
        """Test: Whether the virtual dataset can be loaded correctly (logical test)"""
        # 使用虚拟数据集，不依赖本地是否有 'test_split.csv'
        dataset = MockSkinDataset(length=5)
        self.assertEqual(len(dataset), 5)
        img, label = dataset[0]
        self.assertEqual(img.shape, (3, 224, 224))
        print("[Pass] Dataset logic check: OK")

    def test_model_structure(self):
        """Test: Can the model be correctly modified to a 2-class classification and accept input?"""
        # 1. load modol
        model = models.resnet18(weights=None)

        # 2. Modify the fully connected layer
        num_ftrs = model.fc.in_features
        model.fc = torch.nn.Linear(num_ftrs, 2)

        # 3. Create fake data (Batch Size=2, RGB=3, 224x224)
        x = torch.randn(2, 3, 224, 224)

        # 4. Forward propagation
        try:
            output = model(x)
            # 5. Check the output shape: It should be (Batch_Size, Num_Classes) -> (2, 2)
            self.assertEqual(output.shape, (2, 2))
            print("[Pass] Model structure & forward pass: OK")
        except Exception as e:
            self.fail(f"Model failed to run: {e}")


if __name__ == '__main__':
    print("Running Unit Tests...")
    unittest.main()