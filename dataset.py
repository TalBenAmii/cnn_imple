import os
import torch, torchvision, torch.utils.data
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def create_dataloaders(
    input_dir: str = "",
    transform: transforms.Compose = transforms.Compose([transforms.ToTensor()]),
    batch_size: int = 128,
    num_workers: int = 1,
    use_augmentation: bool = True,
):

    # Training augmentation
    if use_augmentation:
        train_transform = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        val_transform = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        train_transform = val_transform = transform

    # Setup training data
    train_dataset = torchvision.datasets.Imagenette(
        root=input_dir, split="train", size="160px", download=False, transform=train_transform
    )
    valid_dataset = torchvision.datasets.Imagenette(
        root=input_dir, split="val", size="160px", download=False, transform=val_transform
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    valid_loader = torch.utils.data.DataLoader(
        valid_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    return train_loader, valid_loader, valid_dataset.classes
