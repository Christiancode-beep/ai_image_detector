import os
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms

class FakeRealDataset(Dataset):
    def __init__(self, root_dir):
        self.real_path = os.path.join(root_dir, "real")
        self.fake_path = os.path.join(root_dir, "fake")
        self.real_images = [os.path.join(self.real_path, f) for f in os.listdir(self.real_path)]
        self.fake_images = [os.path.join(self.fake_path, f) for f in os.listdir(self.fake_path)]
        self.all_images = self.real_images + self.fake_images
        self.labels = [0] * len(self.real_images) + [1] * len(self.fake_images)
        self.transform = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.all_images)

    def __getitem__(self, idx):
        img = Image.open(self.all_images[idx]).convert("RGB")
        return self.transform(img), self.labels[idx]