#!/usr/bin/env python
"""Test GPU dostupnosti"""
import torch

print("\n" + "="*60)
print("PROVJERA GPU SETUP-A")
print("="*60)

print(f"\nPyTorch verzija: {torch.__version__}")

try:
    cuda_available = torch.cuda.is_available()
    print(f"CUDA dostupan: {cuda_available}")
    
    if cuda_available:
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        print(f"CUDA compute capability: {torch.cuda.get_device_capability(0)}")
        
        # Test GPU
        x = torch.randn(100, 100).cuda()
        y = torch.randn(100, 100).cuda()
        z = torch.mm(x, y)
        print(f"\n✓ GPU radi! Testirano matrično množenje.")
        
        print("\n✅ SPREMAN ZA TRENIRANJE NA GPU!")
    else:
        print("\n✗ GPU nije dostupan - koristit ćemo CPU")
        
except Exception as e:
    print(f"Greška: {e}")

print("="*60 + "\n")
