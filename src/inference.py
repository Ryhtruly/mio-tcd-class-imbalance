import argparse

import numpy as np
import torch
from PIL import Image

from dataset import CLASS_NAMES, get_eval_transform
from model import build_model


def load_model(checkpoint_path, backbone, device):
    model = build_model(backbone, num_classes=len(CLASS_NAMES), pretrained=False)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval().to(device)
    return model


def predict_image(model, image_path, device):
    image = Image.open(image_path).convert("RGB")
    tensor = get_eval_transform()(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1).cpu().numpy()[0]
    index = int(np.argmax(probabilities))
    return CLASS_NAMES[index], float(probabilities[index])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="weights/best_resnet18.pt")
    parser.add_argument("--backbone", default="resnet18")
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, args.backbone, device)
    label, score = predict_image(model, args.image, device)
    print(f"{label} {score:.4f}")


if __name__ == "__main__":
    main()
