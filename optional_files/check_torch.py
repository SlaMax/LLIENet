import torch

print("PyTorch verzija:", torch.__version__)
print("CUDA dostupan:", torch.cuda.is_available())
print("CUDA versija:", torch.version.cuda)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU Memory:", torch.cuda.get_device_properties(0).total_memory / 1e9, "GB")
    
    # Test GPU
    x = torch.ones(10, 10, device='cuda')
    y = x * 2
    print("GPU test:", x.device, "->", y.device)
