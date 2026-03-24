"""
Loss funkcije za LLIE (Low-Light Image Enhancement)
Standard MSE nije dovoljan - trebam kombinirati više kompleksnih loss funkcija
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torchvision.models import vgg19


class PerceptualLoss(nn.Module):
    """Loss na osnovu VGG19 - mjeri perceptualnu razliku između slika"""
    
    def __init__(self, device='cuda'):
        super().__init__()
        # Učitaj pretreniran VGG19
        vgg = vgg19(pretrained=True).to(device)
        
        # Koristimo layers do relu5_2
        self.feature_extractor = nn.Sequential(
            *list(vgg.features.children())[:36]
        ).to(device)
        
        # Zamrzni težine
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        
        self.device = device
    
    def forward(self, x, y):
        """Izračunaj perceptualnu distancu"""
        # Normaliziraj slike (VGG19 normalizacija)
        x_norm = self._normalize(x)
        y_norm = self._normalize(y)
        
        # Ekstrahiraj features
        x_feat = self.feature_extractor(x_norm)
        y_feat = self.feature_extractor(y_norm)
        
        # MSE na feature razini
        loss = F.mse_loss(x_feat, y_feat)
        return loss
    
    def _normalize(self, x):
        """VGG19 normalizacija"""
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(self.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(self.device)
        return (x - mean) / std


class ColorLoss(nn.Module):
    """Loss za zadržavanje boja - osiguraj da model ne "pojačava" ili "slabi" boje"""
    
    def forward(self, out, target):
        """
        Usporedi srednje vrijednosti kanala (R, G, B)
        Ako zadržiš srednje vrijednosti, slike neće biti previše plavo/žuto
        """
        # Srednje vrijednosti po kanalima
        out_mean = torch.mean(out, dim=[2, 3])  # [B, 3]
        target_mean = torch.mean(target, dim=[2, 3])
        
        loss = F.mse_loss(out_mean, target_mean)
        return loss


class EnhancedLoss(nn.Module):
    """Poboljšana loss funkcija za LLIE"""
    
    def __init__(self, device='cpu'):
        super().__init__()
        self.device = device
        self.l1 = nn.L1Loss()
        self.mse = nn.MSELoss()
        
        # SSIM loss (strukturalna sličnost)
        self.ssim_loss = SSIMLoss()
        
    def forward(self, output, target):
        # L1 loss - osnovna rekonstrukcija
        l1_loss = self.l1(output, target)
        
        # MSE loss - za fine detalje
        mse_loss = self.mse(output, target)
        
        # SSIM loss - za strukturalnu sličnost
        ssim_loss = self.ssim_loss(output, target)
        
        # Color consistency - očuvanje srednjih vrijednosti kanala
        out_mean = torch.mean(output, dim=[2, 3])
        tgt_mean = torch.mean(target, dim=[2, 3])
        color_loss = self.mse(out_mean, tgt_mean)
        
        # Brightness preservation - ukupna svjetlina
        out_brightness = torch.mean(output, dim=[1, 2, 3])
        tgt_brightness = torch.mean(target, dim=[1, 2, 3])
        brightness_loss = self.mse(out_brightness, tgt_brightness)
        
        # Contrast preservation - varijanca po kanalima
        out_var = torch.var(output, dim=[2, 3])
        tgt_var = torch.var(target, dim=[2, 3])
        contrast_loss = self.mse(out_var, tgt_var)
        
        # Spatial consistency - gradijenti
        spatial_loss = self._spatial_consistency_loss(output, target)
        
        # Kombinirana loss s težinama
        total_loss = (
            1.0 * l1_loss +           # Osnovna rekonstrukcija
            0.5 * mse_loss +          # Fine detalji
            0.2 * ssim_loss +         # Strukturalna sličnost
            0.1 * color_loss +        # Boje
            0.05 * brightness_loss +  # Svjetlina
            0.05 * contrast_loss +    # Kontrast
            0.02 * spatial_loss       # Prostorna konzistentnost
        )
        
        return total_loss, {
            'l1': l1_loss.item(),
            'mse': mse_loss.item(),
            'ssim': ssim_loss.item(),
            'color': color_loss.item(),
            'brightness': brightness_loss.item(),
            'contrast': contrast_loss.item(),
            'spatial': spatial_loss.item()
        }
    
    def _spatial_consistency_loss(self, output, target):
        """Spatial consistency loss koristeći gradijente"""
        device = output.device
        kernel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                               dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0) / 8.0
        kernel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                               dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0) / 8.0
        
        loss = 0
        for c in range(3):
            out_ch = output[:, c:c+1, :, :]
            tgt_ch = target[:, c:c+1, :, :]
            
            out_gx = F.conv2d(out_ch, kernel_x, padding=1)
            out_gy = F.conv2d(out_ch, kernel_y, padding=1)
            
            tgt_gx = F.conv2d(tgt_ch, kernel_x, padding=1)
            tgt_gy = F.conv2d(tgt_ch, kernel_y, padding=1)
            
            loss += self.mse(out_gx, tgt_gx) + self.mse(out_gy, tgt_gy)
        
        return loss / 3.0


class SSIMLoss(nn.Module):
    """SSIM loss za strukturalnu sličnost"""
    
    def __init__(self, window_size=11, size_average=True):
        super().__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = self._create_window(window_size)
    
    def forward(self, img1, img2):
        (_, channel, _, _) = img1.size()
        
        if channel == self.channel and self.window.data.type() == img1.data.type():
            window = self.window
        else:
            window = self._create_window(self.window_size, channel)
            
            if img1.is_cuda:
                window = window.cuda(img1.get_device())
            window = window.type_as(img1)
            
            self.window = window
            self.channel = channel
        
        return 1 - self._ssim(img1, img2, window, self.window_size, channel, self.size_average)
    
    def _ssim(self, img1, img2, window, window_size, channel, size_average=True):
        mu1 = F.conv2d(img1, window, groups=channel)
        mu2 = F.conv2d(img2, window, groups=channel)
        
        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2
        
        sigma1_sq = F.conv2d(img1 * img1, window, groups=channel) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, window, groups=channel) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, groups=channel) - mu1_mu2
        
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        
        if size_average:
            return ssim_map.mean()
        else:
            return ssim_map.mean(1).mean(1).mean(1)
    
    def _create_window(self, window_size, channel=1):
        _1D_window = self._gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
        return window
    
    def _gaussian(self, window_size, sigma):
        gauss = torch.Tensor([math.exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
        return gauss / gauss.sum()


class LLIELoss(nn.Module):
    """Kombinirana loss funkcija za LLIE"""
    
    def __init__(self, device='cuda', 
                 use_l1=True, 
                 use_perceptual=True, 
                 use_color=True, 
                 use_spatial=True,
                 perceptual_weight=0.1,
                 color_weight=0.05,
                 spatial_weight=0.02):
        super().__init__()
        
        self.use_l1 = use_l1
        self.use_perceptual = use_perceptual
        self.use_color = use_color
        self.use_spatial = use_spatial
        
        self.perceptual_weight = perceptual_weight
        self.color_weight = color_weight
        self.spatial_weight = spatial_weight
        
        if self.use_l1:
            self.l1_loss = nn.L1Loss()
        
        if self.use_perceptual:
            self.perceptual_loss = PerceptualLoss(device)
        
        if self.use_color:
            self.color_loss = ColorLoss()
        
        if self.use_spatial:
            self.spatial_loss = SpatialConsistencyLoss()
    
    def forward(self, output, target):
        """Izračunaj kombiniranu loss"""
        total_loss = 0
        loss_breakdown = {}
        
        # L1 Loss (MAE) - osnovna rekonstrukcija
        if self.use_l1:
            l1 = self.l1_loss(output, target)
            total_loss += l1
            loss_breakdown['l1'] = l1.item()
        
        # Perceptual Loss - kvaliteta tekstura
        if self.use_perceptual:
            perc = self.perceptual_loss(output, target)
            total_loss += self.perceptual_weight * perc
            loss_breakdown['perceptual'] = perc.item()
        
        # Color Loss - kvaliteta boja
        if self.use_color:
            color = self.color_loss(output, target)
            total_loss += self.color_weight * color
            loss_breakdown['color'] = color.item()
        
        # Spatial Consistency Loss - zadržavanje ivica
        if self.use_spatial:
            spatial = self.spatial_loss(output, target)
            total_loss += self.spatial_weight * spatial
            loss_breakdown['spatial'] = spatial.item()
        
        return total_loss, loss_breakdown


if __name__ == "__main__":
    # Test loss funkcija
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Dummy batch
    output = torch.rand(2, 3, 256, 256, device=device)
    target = torch.rand(2, 3, 256, 256, device=device)
    
    llie_loss = LLIELoss(device=device)
    loss, breakdown = llie_loss(output, target)
    
    print("Loss breakdown:")
    for key, val in breakdown.items():
        print(f"  {key}: {val:.4f}")
    print(f"  Total: {loss.item():.4f}")
