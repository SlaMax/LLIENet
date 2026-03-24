"""
Metrike za evaluaciju LLIE modela
"""
import torch
import torch.nn.functional as F
import numpy as np
from skimage.metrics import structural_similarity as ssim_sk
from scipy.ndimage import gaussian_filter


def calculate_psnr(img1, img2, max_value=1.0):
    """
    PSNR (Peak Signal-to-Noise Ratio)
    
    Args:
        img1: Predviđena slika [B, C, H, W] u [0, 1]
        img2: Target slika [B, C, H, W] u [0, 1]
    
    Returns:
        PSNR vrijednost u dB
    """
    mse = F.mse_loss(img1, img2, reduction='mean')
    
    if mse == 0:
        return float('inf')
    
    psnr = 20 * torch.log10(max_value / torch.sqrt(mse))
    return psnr.item()


def calculate_ssim(img1, img2, window_size=11, sigma=1.5):
    """
    SSIM (Structural Similarity Index)
    
    Args:
        img1: Predviđena slika [B, C, H, W] u [0, 1]
        img2: Target slika [B, C, H, W] u [0, 1]
    
    Returns:
        SSIM vrijednost
    """
    img1_np = img1.detach().cpu().numpy().transpose(0, 2, 3, 1)
    img2_np = img2.detach().cpu().numpy().transpose(0, 2, 3, 1)
    
    ssim_values = []
    
    for i in range(img1_np.shape[0]):
        # Za svaki kanal posebno, pa prosječi
        ssim_val = ssim_sk(
            img2_np[i],
            img1_np[i],
            data_range=1.0,
            channel_axis=2,
            gaussian_weights=True,
            sigma=sigma,
            use_sample_covariance=False
        )
        ssim_values.append(ssim_val)
    
    return np.mean(ssim_values)


def calculate_lpips(img1, img2, net='alex', version='0.1'):
    """
    LPIPS (Learned Perceptual Image Patch Similarity)
    - Koristi pretreniranu mrežu za računanje perceptualne distancije
    - Bolje korelira s ljudskim vidom od PSNR/SSIM
    
    Args:
        img1: Predviđena slika [B, C, H, W] u [0, 1]
        img2: Target slika [B, C, H, W] u [0, 1]
        net: 'alex', 'vgg', ili 'squeeze'
    
    Returns:
        LPIPS vrijednost (manja je bolja)
    """
    try:
        import lpips
        loss_fn = lpips.LPIPS(net=net, version=version)
        loss_fn = loss_fn.to(img1.device)
        loss_fn.eval()
        
        with torch.no_grad():
            # LPIPS očekuje slike u [-1, 1]
            img1_lpips = 2 * img1 - 1
            img2_lpips = 2 * img2 - 1
            lpips_distance = loss_fn(img1_lpips, img2_lpips)
        
        return lpips_distance.item()
    except ImportError:
        print("LPIPS nije dostupan. Instalirajte: pip install lpips")
        return None


def calculate_niqe(img):
    """
    NIQE (Natural Image Quality Evaluator)
    - Mjeri koliko je slika "prirodna" i bez artefakata
    - Ne trebaju reference/target slike
    - Manja vrijednost je bolja
    
    Args:
        img: Slika [B, C, H, W] u [0, 1]
    
    Returns:
        NIQE vrijednost
    """
    # Jednostavnija inačica - srednja vrijednost gradijenta entropije
    img_np = img.detach().cpu().numpy()
    
    niqe_scores = []
    
    for b in range(img_np.shape[0]):
        img_gray = np.mean(img_np[b], axis=0)  # Skaliraj na [0, 1]
        
        # Izračunaj lokalne Laplacian vrijednosti
        kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32)
        laplacian = np.abs(np.convolve(img_gray.flatten(), kernel.flatten(), mode='same').reshape(img_gray.shape))
        
        # NIQE kao srednja vrijednost Laplaciana (mjera "sharpness")
        niqe = np.mean(laplacian)
        niqe_scores.append(niqe)
    
    return np.mean(niqe_scores)


def calculate_brisque(img):
    """
    BRISQUE (Blind/Referenceless Image Spatial Quality Evaluator)
    - Ne trebaju reference slike
    - Detektira artefakte poput blur-a, šuma, distorzija
    
    Napomena: Puna implementacija je kompleksna
    Evo simplified verzije koja se fokusira na lokalne sharp/bluriness
    """
    img_np = img.detach().cpu().numpy()
    scores = []
    
    for b in range(img_np.shape[0]):
        # Pretvori u grayscale
        img_gray = np.mean(img_np[b], axis=0)
        
        # Izračunaj Laplacian variance (fokus na blur)
        kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32)
        laplacian_var = np.var(np.abs(np.convolve(
            img_gray.flatten(), 
            kernel.flatten(), 
            mode='same'
        ).reshape(img_gray.shape)))
        
        scores.append(laplacian_var)
    
    return np.mean(scores)


def calculate_color_error(img1, img2):
    """
    Greška u boji - mjera koliko se boje razlikuju
    
    Args:
        img1: Predviđena slika [B, C, H, W]
        img2: Target slika [B, C, H, W]
    
    Returns:
        Mean absolute error po kanalu
    """
    img1_np = img1.detach().cpu().numpy()
    img2_np = img2.detach().cpu().numpy()
    
    # Average color po kanalu (R, G, B)
    color_error = np.mean(np.abs(img1_np - img2_np))
    return color_error


def calculate_dynamic_range(img):
    """
    Dinamički raspon slike (koliko je boja "živa")
    
    Args:
        img: Slika [B, C, H, W] u [0, 1]
    
    Returns:
        Dinamički raspon od 0 do 1
    """
    img_np = img.detach().cpu().numpy()
    
    min_val = np.min(img_np)
    max_val = np.max(img_np)
    
    dynamic_range = max_val - min_val
    return dynamic_range


class MetricCalculator:
    """Kalkulator za sve metrike"""
    
    def __init__(self, device='cuda'):
        self.device = device
    
    def calculate_all(self, output, target, calculate_lpips=True):
        """Izračunaj sve dostupne metrike"""
        metrics = {}
        
        # PSNR i SSIM - standardne metrike
        metrics['psnr'] = calculate_psnr(output, target)
        metrics['ssim'] = calculate_ssim(output, target)
        
        # LPIPS - perceptualna metrika (ako je dostupna)
        if calculate_lpips:
            metrics['lpips'] = calculate_lpips(output, target)
        
        # Nereferencijske metrike
        metrics['niqe'] = calculate_niqe(output)
        metrics['brisque'] = calculate_brisque(output)
        metrics['color_error'] = calculate_color_error(output, target)
        metrics['dynamic_range'] = calculate_dynamic_range(output)
        
        return metrics
    
    def print_metrics(self, metrics):
        """Ispis metrika u čitljivom formatu"""
        print("\\n" + "="*50)
        print("METRIČKI REZULTATI")
        print("="*50)
        
        print(f"PSNR: {metrics.get('psnr', 'N/A'):.2f} dB")
        print(f"SSIM: {metrics.get('ssim', 'N/A'):.4f}")
        
        if 'lpips' in metrics and metrics['lpips'] is not None:
            print(f"LPIPS: {metrics['lpips']:.4f}")
        
        if 'niqe' in metrics:
            print(f"NIQE: {metrics['niqe']:.4f}")
        
        if 'brisque' in metrics:
            print(f"BRISQUE: {metrics['brisque']:.4f}")
        
        if 'color_error' in metrics:
            print(f"Greška boja: {metrics['color_error']:.4f}")
        
        if 'dynamic_range' in metrics:
            print(f"Dinamički raspon: {metrics['dynamic_range']:.4f}")
        
        print("="*50 + "\\n")


if __name__ == "__main__":
    # Test
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Dummy batch
    output = torch.rand(2, 3, 256, 256, device=device)
    target = torch.rand(2, 3, 256, 256, device=device)
    
    calculator = MetricCalculator(device)
    metrics = calculator.calculate_all(output, target, calculate_lpips=False)
    calculator.print_metrics(metrics)
