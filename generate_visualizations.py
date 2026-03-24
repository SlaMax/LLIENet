#!/usr/bin/env python3

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import DATASET_CONFIG, TRAINING_CONFIG
from dataset import LOLDataset, get_dataloaders
from models import LLIENet
from metrics import calculate_psnr, calculate_ssim
from inference import LLIEInference

def generate_comparison_visualizations():

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Korišten uređaj: {device}")

    data_config = DATASET_CONFIG
    training_config = TRAINING_CONFIG

    checkpoint_path = 'llie_project/checkpoints/best_model.pt'

    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint ne postoji: {checkpoint_path}")
        return

    test_dataset = LOLDataset(data_config["val_path"], img_size=256, augment=False)
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    output_dir = Path('results_with_metrics')
    output_dir.mkdir(exist_ok=True)

    inference = LLIEInference(checkpoint_path, device)

    print("Generiram vizualizacije s metrikama...")

    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            if i >= 2:  
                break

            print(f"Obrada slike {i+1}/5...")

            low_img = batch['low'].to(device)
            high_img = batch['high'].to(device)

            low_np = low_img.squeeze(0).permute(1, 2, 0).cpu().numpy()
            high_np = high_img.squeeze(0).permute(1, 2, 0).cpu().numpy()

            
            enhanced_np = inference.enhance_tensor(low_img)

            
            enhanced_tensor = torch.from_numpy(enhanced_np).permute(2, 0, 1).unsqueeze(0).to(device)
            psnr_value = calculate_psnr(enhanced_tensor, high_img)
            ssim_value = calculate_ssim(enhanced_tensor, high_img)

            metrics = {
                'psnr': psnr_value,
                'ssim': ssim_value
            }

            
            save_path = output_dir / f'comparison_{i+1}.png'
            inference.visualize_results(
                low_np, enhanced_np, high_np,
                save_path=str(save_path),
                metrics=metrics
            )

            print(f"  PSNR: {psnr_value:.2f} dB, SSIM: {ssim_value:.4f}")

    print(f"\nVizualizacije spremljene u: {output_dir}")
    print("Sve slike sadrze metrike u naslovima!")

if __name__ == "__main__":
    generate_comparison_visualizations()