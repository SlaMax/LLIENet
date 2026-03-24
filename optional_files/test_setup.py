#!/usr/bin/env python
"""Quick test script - provjera je li sve instaliran i dataset dostupan"""

from dataset import get_dataloaders
from config import DATASET_CONFIG
import torch

print("\n" + "="*60)
print("TEST SETUP")
print("="*60)

print(f"\n✓ PyTorch verzija: {torch.__version__}")
print(f"✓ CUDA dostupan: {torch.cuda.is_available()}")
print(f"✓ Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")

# Učitaj dataset
print(f"\n📁 Učitavanje dataseta...")
print(f"   Train path: {DATASET_CONFIG['train_path']}")
print(f"   Val path: {DATASET_CONFIG['val_path']}")

try:
    train_loader, val_loader = get_dataloaders(
        DATASET_CONFIG['train_path'],
        DATASET_CONFIG['val_path'],
        batch_size=2,
        img_size=256,
        num_workers=0
    )
    print(f"✓ Dataset učitan!")
    
    # Provjeri prvi batch
    batch = next(iter(train_loader))
    print(f"\n✓ Prvi batch:")
    print(f"   Low shape: {batch['low'].shape}")
    print(f"   High shape: {batch['high'].shape}")
    print(f"   Filename: {batch['filename'][0]}")
    
    print(f"\n✓ Validacijski set: {len(val_loader)} slika")
    
    print("\n" + "="*60)
    print("✅ SVE RADI! Spreman za treniranje.")
    print("="*60)
    
except Exception as e:
    print(f"✗ Greška: {e}")
    import traceback
    traceback.print_exc()
