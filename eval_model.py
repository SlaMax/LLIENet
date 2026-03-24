#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Evaluacija treniranog modela na eval15 setu
pokretanje: python eval_model.py ili
&"C:/Users/SlaMax/Desktop/projekt osirv/.venv/Scripts/python.exe" eval_model.py
"""
import torch
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from config import *
from metrics import calculate_psnr, calculate_ssim, calculate_color_error,calculate_niqe, calculate_brisque
from models import LLIENet


def load_image(path, size=256):
    img = Image.open(path).convert('RGB')
    img = img.resize((size, size), Image.Resampling.LANCZOS)
    return torch.from_numpy(np.array(img)).float().permute(2, 0, 1).unsqueeze(0) / 255.0


def evaluate():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n{'='*60}")
    print(f"EVALUACIJA MODELA")
    print(f"Device: {device}")
    print(f"{'='*60}\n")
    
    
    model = LLIENet(
        in_channels=3,
        out_channels=3,
        num_layers=3,
        channels=48,
    ).to(device)
    checkpoint = torch.load(CHECKPOINTS_DIR / 'best_model_improved.pt', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f" Model učitan: {CHECKPOINTS_DIR / 'best_model_improved.pt'}")  
    
    eval_low_dir = DATASET_CONFIG['val_path'] / 'low'
    eval_high_dir = DATASET_CONFIG['val_path'] / 'high'
    
    if not eval_low_dir.exists():
        print(f" Eval direktorij ne postoji: {eval_low_dir}")
        return
    
    low_images = sorted(eval_low_dir.glob('*.png'))
    print(f" Pronađeno {len(low_images)} slika za evaluaciju\n")
    
    results_dir = Path('results') / 'eval15'
    results_dir.mkdir(parents=True, exist_ok=True)
    
    metrics_list = []
    
    with torch.no_grad():
        for low_path in tqdm(low_images, desc="Evaluacija"):
            
            low = load_image(low_path, size=256).to(device)
            high_path = eval_high_dir / low_path.name
            high = load_image(high_path, size=256).to(device)
            
           
            output = model(low)
            
            
            output = torch.clamp(output, 0, 1)
            
            
            psnr = calculate_psnr(output, high)
            ssim = calculate_ssim(output, high)
            color_error= calculate_color_error(output, high)
            niqe=calculate_niqe(output)
            brisque=calculate_brisque(output)


            gamma = 0.8
            output = output ** gamma
            
            
            output = (output - output.min()) / (output.max() - output.min() + 1e-8)
            
            


            metrics_list.append({
                'name': low_path.stem,
                'psnr': psnr,
                'ssim': ssim,
                'color_error': color_error,
                'niqe': niqe,
                'brisque': brisque
            })
            
            
            visualize_result(
                low.squeeze().permute(1, 2, 0).cpu().numpy(),
                output.squeeze().permute(1, 2, 0).cpu().numpy(),
                high.squeeze().permute(1, 2, 0).cpu().numpy(),
                low_path.stem,
                results_dir,
                psnr,
                ssim,
                color_error,
            )
    
    
    print(f"\n{'='*60}")
    print(f"REZULTATI EVALUACIJE (eval15)")
    print(f"{'='*60}")
    
    avg_psnr = np.mean([m['psnr'] for m in metrics_list])
    avg_ssim = np.mean([m['ssim'] for m in metrics_list])
    avg_color_error = np.mean([m['color_error'] for m in metrics_list])
    avg_niqe = np.mean([m['niqe'] for m in metrics_list])
    avg_brisque = np.mean([m['brisque'] for m in metrics_list])
    
    print(f"\nProsječne metrike:")
    print(f"  PSNR: {avg_psnr:.2f} dB")
    print(f"  SSIM: {avg_ssim:.4f}")
    print(f"  Greška boja: {avg_color_error:.4f}")
    print(f"  NIQE: {avg_niqe:.4f}")
    print(f"  BRISQUE: {avg_brisque:.4f}")

    
    print(f"\nPo slici:")
    for m in metrics_list:
        print(f"  {m['name']:20s} - PSNR: {m['psnr']:6.2f} dB, SSIM: {m['ssim']:.4f}, Greška boja: {m['color_error']:.4f}, NIQE: {m['niqe']:.4f}, BRISQUE: {m['brisque']:.4f}")


    metrics_file = Path('results') / 'metrics.csv'
    with open(metrics_file, 'w') as f:
        f.write("Image,PSNR,SSIM,ColorError,NIQE,BRISQUE\n")
        for m in metrics_list:
            f.write(f"{m['name']},{m['psnr']:.2f},{m['ssim']:.4f},{m['color_error']:.4f},{m['niqe']:.4f},{m['brisque']:.4f}\n")
        f.write(f"\nAverage,{avg_psnr:.2f},{avg_ssim:.4f},{np.mean([m['color_error'] for m in metrics_list]):.4f},{avg_niqe:.4f},{avg_brisque:.4f}\n")
    
    print(f"\nMetrikes spremnone u: {metrics_file}")
    print(f"Vizualizacije spremnone u: {results_dir}")
    print(f"{'='*60}\n")


def visualize_result(low, output, high, name, results_dir, psnr, ssim,color_error):
    
    fig = plt.figure(figsize=(15, 5))
    gs = GridSpec(1, 3, figure=fig, wspace=0.05)
   
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(np.clip(low, 0, 1))
    ax1.set_title('Tamna (Input)', fontsize=10)
    ax1.axis('off')
   
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(np.clip(output, 0, 1))
    ax2.set_title(f'Poboljšana\nPSNR: {psnr:.2f} dB\nGreška boja: {color_error:.4f}\nSSIM: {ssim:.4f}', fontsize=10)
    ax2.axis('off')
   
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.imshow(np.clip(high, 0, 1))
    ax3.set_title('Referenca (GT)', fontsize=10)
    ax3.axis('off')
   
    plt.savefig(results_dir / f'{name}.png', bbox_inches='tight', dpi=100)
    plt.close()

if __name__ == "__main__":
    evaluate()
