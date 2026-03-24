"""
Evaluacija i inferencija na test slikama
"""
import torch
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

from config import *
from models import LLIENet


class LLIEInference:
    """Jednostavna klasa za pokretanje modela"""

    def __init__(self, checkpoint_path, device='cuda'):
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.model = LLIENet(in_channels=3, out_channels=3, num_layers=3, channels=48)

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()

        print(f"Model ucitan: {checkpoint_path}")

    def enhance_tensor(self, img_tensor):
        
        with torch.no_grad():
            enhanced = self.model(img_tensor)

        # Post-processing
        enhanced = torch.clamp(enhanced, 0, 1)
        gamma = 0.8
        enhanced = enhanced ** gamma
        enhanced = (enhanced - enhanced.min()) / (enhanced.max() - enhanced.min() + 1e-8)

        enhanced_np = enhanced[0].permute(1, 2, 0).cpu().numpy()
        enhanced_np = np.clip(enhanced_np, 0, 1)
        return enhanced_np

    def visualize_results(self, low_img, enhanced_img, high_img=None, save_path=None, metrics=None):
        n_cols = 3 if high_img is not None else 2
        fig, axes = plt.subplots(1, n_cols, figsize=(15, 5))

        axes[0].imshow(low_img)
        axes[0].set_title('Originalna (tamna)')
        axes[0].axis('off')

        title = 'Poboljsana'
        if metrics:
            if 'psnr' in metrics and metrics['psnr'] is not None:
                title += f'\nPSNR: {metrics["psnr"]:.2f} dB'
            if 'ssim' in metrics and metrics['ssim'] is not None:
                title += f'\nSSIM: {metrics["ssim"]:.4f}'
        axes[1].imshow(enhanced_img)
        axes[1].set_title(title)
        axes[1].axis('off')

        if high_img is not None:
            axes[2].imshow(high_img)
            axes[2].set_title('Target (referenca)')
            axes[2].axis('off')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Rezultat spreman: {save_path}")
        plt.show()
