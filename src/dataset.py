from glob import glob
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode


CLASS_NAMES = ["bus", "pedestrian", "truck", "work_van"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
VALID_EXTENSIONS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class ImageFolderSplitDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = Image.open(self.paths[index]).convert("RGB")
        return self.transform(image), self.labels[index]


def list_images(folder):
    paths = []
    for pattern in VALID_EXTENSIONS:
        paths.extend(glob(str(Path(folder) / "**" / pattern), recursive=True))
    return sorted(paths)


def build_split(data_dir, split):
    paths = []
    labels = []
    for class_name in CLASS_NAMES:
        class_paths = list_images(Path(data_dir) / split / class_name)
        paths.extend(class_paths)
        labels.extend([CLASS_TO_IDX[class_name]] * len(class_paths))
    return paths, labels


def get_train_transform(image_size=224):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(8),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def get_eval_transform(image_size=224):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
