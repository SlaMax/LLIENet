#!/usr/bin/env python
"""
JEDNOSTAVNI TRENING - bez checkpoint-ova, samo najbolji model
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import os
from tqdm import tqdm
from datetime import datetime
from pathlib import Path

from config import *
from dataset import get_dataloaders
from models import LLIENet
from loss import EnhancedLoss
from metrics import calculate_psnr


class SimpleLLIETrainer:
    """Jednostavni trainer bez nepotrebnih checkpoint-ova"""

    def __init__(self, device='cuda'):
        self.device = device

        # Optimiziran model za RTX 3050
        self.model = LLIENet(
            in_channels=3,
            out_channels=3,
            num_layers=3,
            channels=48
        ).to(self.device)

        # Poboljšana loss funkcija
        self.loss_fn = EnhancedLoss(device=self.device)

        # AdamW optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=5e-4,
            weight_decay=1e-4,
            betas=(0.9, 0.999)
        )

        # Scheduler
        self.scheduler = CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=20,
            T_mult=2
        )

        self.best_val_psnr = 0
        self.current_epoch = 0

        print(f"Model: {sum(p.numel() for p in self.model.parameters()):,} parameters")
        print(f"Device: {self.device}")

    def train_epoch(self, train_loader):
        """Treniraj jednu epohu"""
        self.model.train()
        total_loss = 0
        num_batches = 0

        for batch in tqdm(train_loader, desc=f"Epoch {self.current_epoch+1}"):
            low_imgs = batch['low'].to(self.device)
            high_imgs = batch['high'].to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(low_imgs)

            loss, _ = self.loss_fn(outputs, high_imgs)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        return total_loss / num_batches

    def validate(self, val_loader):
        """Validacija"""
        self.model.eval()
        total_psnr = 0
        total_loss = 0
        num_samples = 0

        with torch.no_grad():
            for batch in val_loader:
                low_imgs = batch['low'].to(self.device)
                high_imgs = batch['high'].to(self.device)

                outputs = self.model(low_imgs)
                loss, _ = self.loss_fn(outputs, high_imgs)
                total_loss += loss.item()

                for i in range(len(outputs)):
                    psnr = calculate_psnr(outputs[i], high_imgs[i])
                    total_psnr += psnr
                    num_samples += 1

        return {
            'loss': total_loss / len(val_loader),
            'psnr': total_psnr / num_samples
        }

    def save_best_model(self):
        """Spremi samo najbolji model"""
        try:
            checkpoint = {
                'model_state_dict': self.model.state_dict(),
                'epoch': self.current_epoch,
                'best_val_psnr': self.best_val_psnr
            }

            path = CHECKPOINTS_DIR / "best_model_improved.pt"
            torch.save(checkpoint, path)
            print(f"💾 Najbolji model spremljen: {path}")
        except Exception as e:
            print(f"❌ Greška pri spremanju: {e}")

    def train(self, num_epochs=150):
        """Glavna trening petlja"""
        train_loader, val_loader = get_dataloaders(
            train_path=DATASET_CONFIG['train_path'],
            val_path=DATASET_CONFIG['val_path'],
            batch_size=1,
            img_size=DATASET_CONFIG['img_size'],
            num_workers=0
        )

        print(f"📊 Dataset: {len(train_loader)} train, {len(val_loader)} val batches")
        print(f"🔄 Počinjem trening na {num_epochs} epoha...\n")

        for epoch in range(num_epochs):
            self.current_epoch = epoch

            # Train
            train_loss = self.train_epoch(train_loader)

            # Validate
            val_result = self.validate(val_loader)

            # Scheduler
            self.scheduler.step()

            # Log
            print(f"📈 Epoch {epoch+1:3d}/{num_epochs} | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_result['loss']:.4f} | "
                  f"PSNR: {val_result['psnr']:.2f} dB")

            # Spremi najbolji model
            if val_result['psnr'] > self.best_val_psnr:
                self.best_val_psnr = val_result['psnr']
                self.save_best_model()

        print(f"\n🎉 TRENING ZAVRŠEN! Najbolji PSNR: {self.best_val_psnr:.2f} dB")
        return CHECKPOINTS_DIR / "best_model_improved.pt"


def main():
    """Pokreni jednostavni trening"""
    print("🚀 JEDNOSTAVNI LLIE TRENING")
    print("=" * 40)

    trainer = SimpleLLIETrainer(device='cuda')
    best_model_path = trainer.train(num_epochs=150)

    print(f"\n📁 Najbolji model: {best_model_path}")
    print("💡 Sada možete koristiti inference.py za testiranje!")


if __name__ == "__main__":
    main()