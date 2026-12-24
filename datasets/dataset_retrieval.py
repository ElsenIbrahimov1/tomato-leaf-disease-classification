# dataset_retrieval.py (FIXED for CrossEntropyLoss)
import torch
import os
from torch.utils.data import Dataset
from PIL import Image

class custom_dataset(Dataset):
    def __init__(self, mode="train", root="datasets/tomato", transforms=None):
        super().__init__()
        self.mode = mode
        self.root = root
        self.transforms = transforms

        self.folder = os.path.join(self.root, self.mode)
        self.image_list = []
        self.label_list = []

        self.class_list = sorted(os.listdir(self.folder))

        for class_id, cname in enumerate(self.class_list):
            class_folder = os.path.join(self.folder, cname)
            for image in os.listdir(class_folder):
                self.image_list.append(os.path.join(class_folder, image))
                self.label_list.append(class_id)   # <– FIX: integer label

    def __getitem__(self, index):
        img_path = self.image_list[index]
        label = self.label_list[index]

        image = Image.open(img_path).convert("RGB")
        if self.transforms:
            image = self.transforms(image)

        return image, label

    def __len__(self):
        return len(self.image_list)
