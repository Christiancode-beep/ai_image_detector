import torch
from torchvision import transforms
from PIL import Image
import os

# ABSOLUTE PATHS
BASE = r"C:\Users\HP\Desktop\ai_image_detector"
MODEL_PATH = os.path.join(BASE, "models", "tiny_cnn.pt")
TEST_REAL = os.path.join(BASE, "data", "test", "real")
TEST_FAKE = os.path.join(BASE, "data", "test", "fake")


class NanoDetector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Conv2d(3, 8, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(8, 16, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
            torch.nn.Flatten(),
            torch.nn.Linear(16 * 16 * 16, 1),
            torch.nn.Sigmoid()
        )

    def forward(self, x):  # THIS WAS MISSING
        return self.layers(x)


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")

    model = NanoDetector()
    model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
    model.eval()
    return model


def predict(image_path, model):
    """Safe prediction with error handling"""
    if not os.path.exists(image_path):
        return ("MISSING", 0.0)

    try:
        transform = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ])
        img = Image.open(image_path).convert('RGB')
        with torch.no_grad():
            prob = model(transform(img).unsqueeze(0)).item()
        return ("REAL", 1 - prob) if prob < 0.5 else ("FAKE", prob)
    except Exception as e:
        print(f"Error processing {image_path}: {str(e)}")
        return ("ERROR", 0.0)


if __name__ == "__main__":
    torch.set_num_threads(1)

    try:
        print("Loading model...")
        model = load_model()
        print("✓ Model loaded successfully")

        # Get test images
        test_images = []
        if os.path.exists(TEST_REAL):
            test_images.extend([
                                   os.path.join(TEST_REAL, f)
                                   for f in os.listdir(TEST_REAL)
                                   if f.lower().endswith(('.jpg', '.png'))
                               ][:1])  # Just test first image

        if os.path.exists(TEST_FAKE):
            test_images.extend([
                                   os.path.join(TEST_FAKE, f)
                                   for f in os.listdir(TEST_FAKE)
                                   if f.lower().endswith(('.jpg', '.png'))
                               ][:1])

        if not test_images:
            raise FileNotFoundError(f"No test images found in {TEST_REAL} or {TEST_FAKE}")

        print("\nTest Results:")
        for img_path in test_images:
            label, confidence = predict(img_path, model)
            print(f"- {os.path.basename(img_path)}: {label} ({confidence:.0%} confidence)")

    except Exception as e:
        print(f"! Critical error: {str(e)}")
        print("Debug info:")
        print(f"- Model exists: {os.path.exists(MODEL_PATH)}")
        print(f"- Real test folder: {os.path.exists(TEST_REAL)}")
        print(f"- Fake test folder: {os.path.exists(TEST_FAKE)}")