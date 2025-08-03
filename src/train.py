import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import os

# ABSOLUTE PATHS (NO MORE ERRORS)
BASE = r"C:\Users\HP\Desktop\ai_image_detector"
REAL = os.path.join(BASE, "data", "train", "real")
FAKE = os.path.join(BASE, "data", "train", "fake")

print(f"Real path: {REAL}")
print(f"Fake path: {FAKE}")


class FastDataset(Dataset):
    def __init__(self):
        self.real = [os.path.join(REAL, f) for f in os.listdir(REAL) if f.endswith(('.jpg', '.png'))]
        self.fake = [os.path.join(FAKE, f) for f in os.listdir(FAKE) if f.endswith(('.jpg', '.png'))]

        print(f"Found {len(self.real)} real and {len(self.fake)} fake images")

        self.all_files = self.real + self.fake
        self.labels = [0] * len(self.real) + [1] * len(self.fake)
        self.transform = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.all_files)

    def __getitem__(self, idx):
        img = Image.open(self.all_files[idx]).convert("RGB")
        return self.transform(img), self.labels[idx]


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(16 * 16 * 16, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.layers(x)


def train():
    # Verify paths
    if not all(os.path.exists(p) for p in [REAL, FAKE]):
        missing = [p for p in [REAL, FAKE] if not os.path.exists(p)]
        raise FileNotFoundError(f"Missing folders: {missing}")

    # Training
    device = "cpu"
    model = TinyCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCELoss()

    train_data = FastDataset()
    train_loader = DataLoader(train_data, batch_size=4, shuffle=True)

    for epoch in range(10):
        for imgs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(imgs).squeeze()
            loss = criterion(outputs, labels.float())
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch + 1}/10, Loss: {loss.item():.4f}")

    os.makedirs(os.path.join(BASE, "models"), exist_ok=True)
    torch.save(model.state_dict(), os.path.join(BASE, "models", "tiny_cnn.pt"))
    print("Training successful! Model saved.")


if __name__ == "__main__":
    train()