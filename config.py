"""
Konfiguracija za LLIE projekt
"""
import os
from pathlib import Path

# Putanje
PROJECT_ROOT = Path(__file__).parent
DATA_ROOT = Path(r"c:\Users\SlaMax\Desktop\projekt osirv\lol_dataset")
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
LOGS_DIR = PROJECT_ROOT / "logs"
RESULTS_DIR = PROJECT_ROOT / "results"

# Kreiraj direktorije ako ne postoje
for dir_path in [CHECKPOINTS_DIR, LOGS_DIR, RESULTS_DIR]:
    dir_path.mkdir(exist_ok=True)

# Dataset konfiguracija
DATASET_CONFIG = {
    "train_path": DATA_ROOT / "our485",
    "val_path": DATA_ROOT / "eval15",
    "img_size": 256,  # Optimalno za VRAM
    "batch_size": 4,  # RTX 3050 - 4GB VRAM (može 4 ako GPU ima slobodnog memorije nakon modela)
    "num_workers": 0,  # Za Windows, često je bolje 0
}

# Model konfiguracija - Restormer (Transformer-based LLIE)
MODEL_CONFIG = {
    "architecture": "Restormer",  # ili "ZeroDCE"
    "in_channels": 3,
    "out_channels": 3,
    "num_layers": 3,  # Smanjeno s 4 za RTX 3050 s 4GB VRAM
    "num_heads": 8,
    "hidden_dim": 256,
}

# Training konfiguracija
TRAINING_CONFIG = {
    "epochs": 100,
    "initial_lr": 1e-3,
    "lr_scheduler": "cosine",  # da li da koristimo cosine annealing
    "weight_decay": 1e-4,
    "device": "cuda",  # ili "cpu"
}

# Loss funkcije
LOSS_CONFIG = {
    "use_l1_loss": True,
    "use_perceptual_loss": False,  # Onemogućen - VGG19 troši memoriju na GPU s 4GB
    "use_color_loss": True,
    "use_spatial_consistency": True,
    "perceptual_weight": 0.1,
    "color_weight": 0.05,
    "spatial_weight": 0.02,
}

# Evaluacijske metrike
EVAL_CONFIG = {
    "calculate_psnr": True,
    "calculate_ssim": True,
    "calculate_lpips": True,
    "save_results": True,
}
