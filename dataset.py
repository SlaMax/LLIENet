"""
Učitavanje i obrada LOL dataseta
"""
import os
from pathlib import Path
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import cv2

class LOLDataset(Dataset):
    """LOL dataset - parovi slika (dark, bright)"""
    
    def __init__(self, data_path, img_size=512, augment=False):
        """
        Args:
            data_path: Putanja do /low i /high direktorija
            img_size: Veličina slike
            augment: Da li primijeniti augmentaciju
        """
        self.low_path = Path(data_path) / "low"
        self.high_path = Path(data_path) / "high"
        self.img_size = img_size
        self.augment = augment
        
        # Sortira slike po imenu
        self.low_images = sorted([f for f in os.listdir(self.low_path) 
                                  if f.endswith(('.png', '.jpg', '.jpeg'))])
        
        print(f"Učitan dataset s {len(self.low_images)} slika iz {data_path}")
    
    def __len__(self):
        return len(self.low_images)
    
    def __getitem__(self, idx):
        # Učitaj dark i bright slike
        low_img = Image.open(self.low_path / self.low_images[idx]).convert('RGB')
        high_img = Image.open(self.high_path / self.low_images[idx]).convert('RGB')
        
        # Pretvori u numpy array
        low_np = np.array(low_img, dtype=np.float32) / 255.0
        high_np = np.array(high_img, dtype=np.float32) / 255.0
        
        # Augmentacija (random flip, rotation, itd.)
        if self.augment:
            low_np, high_np = self._augment(low_np, high_np)
        
        # Resize
        low_np = cv2.resize(low_np, (self.img_size, self.img_size))
        high_np = cv2.resize(high_np, (self.img_size, self.img_size))
        
        # Pretvori HWC -> CHW za PyTorch
        low_tensor = torch.from_numpy(low_np.transpose(2, 0, 1))
        high_tensor = torch.from_numpy(high_np.transpose(2, 0, 1))
        
        return {
            'low': low_tensor,      # Tamna slika (input)
            'high': high_tensor,    # Svijetla slika (target)
            'filename': self.low_images[idx]
        }
    
    def _augment(self, low, high):
        """Osnovna augmentacija"""
        # Random horizontal flip
        if np.random.rand() > 0.5:
            low = np.fliplr(low)
            high = np.fliplr(high)
        
        # Random vertical flip
        if np.random.rand() > 0.5:
            low = np.flipud(low)
            high = np.flipud(high)
        
        return low, high


def get_dataloaders(train_path, val_path, batch_size=4, img_size=512, num_workers=0):
    """Kreira DataLoadere za treniranje i validaciju"""
    
    train_dataset = LOLDataset(train_path, img_size=img_size, augment=True)
    val_dataset = LOLDataset(val_path, img_size=img_size, augment=False)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


if __name__ == "__main__":
    # Test
    from config import DATASET_CONFIG
    train_loader, val_loader = get_dataloaders(
        DATASET_CONFIG["train_path"],
        DATASET_CONFIG["val_path"],
        batch_size=DATASET_CONFIG["batch_size"],
        img_size=DATASET_CONFIG["img_size"]
    )
    
    batch = next(iter(train_loader))
    print(f"Input shape: {batch['low'].shape}")
    print(f"Target shape: {batch['high'].shape}")
    print(f"Val loader size: {len(val_loader)}")
