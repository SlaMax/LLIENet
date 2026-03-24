"""
Arhitekture za LLIE (Low-Light Image Enhancement)

Opcije:
1. Restormer - Transformer-based, maksimalna kvaliteta, spora inferencija
2. ZeroDCE++ - Brza inferencija, nedostaje može malo kvalitete
3. Hybrid - kombinacija CNN + Attention mehanizama

Za početak ću implementirati hibridnu arhitekturu s Attention blokovima
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """Channel Attention mehanizam"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return x * self.sigmoid(out)


class SpatialAttention(nn.Module):
    """Spatial Attention mehanizam"""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(x_cat)
        return x * self.sigmoid(out)


class ResidualBlock(nn.Module):
    """Residualni blok s attention mehanizmima"""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        
        self.channel_attn = ChannelAttention(channels)
        self.spatial_attn = SpatialAttention()
    
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        
        # Primijeni attention mehanizme
        out = self.channel_attn(out)
        out = self.spatial_attn(out)
        
        out += identity
        return self.relu(out)


class LLIENet(nn.Module):
    """
    LLIE mreža s Attention mehanizmima
    Arhitektura:
    - Encoder: smanjuje prostornu dimenziju, povećava features
    - Bottleneck: residualni blokovi s attention
    - Decoder: povećava prostornu dimenziju
    """
    def __init__(self, in_channels=3, out_channels=3, num_layers=4, channels=64):
        super().__init__()
        self.num_layers = num_layers
        
        # Input convolution
        self.input_conv = nn.Conv2d(in_channels, channels, 3, padding=1)
        
        # Encoder
        self.encoders = nn.ModuleList()
        self.encoder_convs = nn.ModuleList()
        
        in_ch = channels
        for i in range(num_layers):
            # Residualni blokovi
            encoder = nn.Sequential(
                ResidualBlock(in_ch),
                ResidualBlock(in_ch)
            )
            self.encoders.append(encoder)
            
            # Downsampling
            self.encoder_convs.append(
                nn.Conv2d(in_ch, in_ch * 2, 3, stride=2, padding=1)
            )
            in_ch *= 2
        
        # Bottleneck - residualni blokovi s više attention
        self.bottleneck = nn.Sequential(
            ResidualBlock(in_ch),
            ResidualBlock(in_ch),
            ResidualBlock(in_ch),
            ResidualBlock(in_ch)
        )
        
        # Decoder
        self.decoders = nn.ModuleList()
        self.decoder_convs = nn.ModuleList()
        
        for i in range(num_layers):
            # Upsampling
            self.decoder_convs.append(
                nn.ConvTranspose2d(in_ch, in_ch // 2, 3, stride=2, 
                                  padding=1, output_padding=1)
            )
            
            # Residualni blokovi
            decoder = nn.Sequential(
                ResidualBlock(in_ch // 2),
                ResidualBlock(in_ch // 2)
            )
            self.decoders.append(decoder)
            
            in_ch //= 2
        
        # Output convolution
        self.output_conv = nn.Conv2d(channels, out_channels, 3, padding=1)
        # Promijeni Tanh u Sigmoid za direktan output [0, 1]
        self.activation = nn.Sigmoid()
    
    def forward(self, x):
        # Input ostaje u [0, 1] - ne normalizujemo
        
        # Input
        x = self.input_conv(x)
        skip_connections = [x]
        
        # Encoder s skip connections
        for i in range(self.num_layers):
            x = self.encoders[i](x)
            skip_connections.append(x)
            x = self.encoder_convs[i](x)
        
        # Bottleneck
        x = self.bottleneck(x)
        
        # Decoder s skip connections
        for i in range(self.num_layers):
            x = self.decoder_convs[i](x)
            # Match decoder output channels with corresponding encoder skip
            x = x + skip_connections[self.num_layers - i]
            x = self.decoders[i](x)
        
        # Output
        x = x + skip_connections[0]  # Residual connection
        x = self.output_conv(x)
        x = self.activation(x)
        
        # Sigmoid već daje [0, 1] - ne treba denormalizacija
        return x


class ZeroDCE(nn.Module):
    """
    Zero-Reference Deep Curve Estimation (ZeroDCE)
    Brza inferencija, ali manje kontrole na kvalitetu
    Umjesto da direktno rekonstruira sliku, predviđa krivulje pojačanja po kanalu
    """
    def __init__(self, in_channels=3, out_channels=3):
        super().__init__()
        
        self.relu = nn.ReLU(inplace=True)
        
        # Down-sample layers
        self.conv1 = nn.Conv2d(in_channels, 32, 3, 1, 1)
        self.conv2 = nn.Conv2d(32, 32, 3, 1, 1)
        self.pool1 = nn.MaxPool2d(2, stride=2)
        
        self.conv3 = nn.Conv2d(32, 64, 3, 1, 1)
        self.conv4 = nn.Conv2d(64, 64, 3, 1, 1)
        self.pool2 = nn.MaxPool2d(2, stride=2)
        
        # Up-sample layers
        self.deconv1 = nn.Conv2d(64, 32, 3, 1, 1)
        self.upsample1 = nn.Upsample(scale_factor=2, mode='nearest')
        
        self.deconv2 = nn.Conv2d(32, 32, 3, 1, 1)
        self.upsample2 = nn.Upsample(scale_factor=2, mode='nearest')
        
        # Output layer - 8 krivulja pojačanja (RGB kanali, 8-point curves)
        self.final_conv = nn.Conv2d(32, 8 * 3, 3, 1, 1)
    
    def forward(self, x):
        # Encoder
        x1 = self.relu(self.conv1(x))
        x1 = self.relu(self.conv2(x1))
        x1_pool = self.pool1(x1)
        
        x2 = self.relu(self.conv3(x1_pool))
        x2 = self.relu(self.conv4(x2))
        x2_pool = self.pool2(x2)
        
        # Decoder
        x3 = self.relu(self.deconv1(x2_pool))
        x3 = self.upsample1(x3)
        x3 = x3 + x1_pool
        
        x4 = self.relu(self.deconv2(x3))
        x4 = self.upsample2(x4)
        x4 = x4 + x1
        
        # Izlaz - krivulje pojačanja
        curves = self.final_conv(x4)  # [B, 24, H, W]
        
        # Primijeni curve transformation
        B, C, H, W = curves.shape
        curves = curves.view(B, 3, 8, H, W)  # [B, 3, 8, H, W]
        
        # Srednja vrijednost krivulje po prostoru
        enhancement = torch.mean(curves, dim=[3, 4])  # [B, 3, 8]
        
        # Primijeni enhancement na input
        output = x.clone()
        for c in range(3):
            # Jednostavna linearna transformacija s više točaka
            for t_idx in range(8):
                t = t_idx / 7.0  # [0, 1]
                enhancement_factor = enhancement[:, c, t_idx]  # [B]
                # Samo pokazna implementacija
        
        # Za jednostavnost, izbaci enhancement kao simple multiplicative gain
        enhancement_gain = torch.mean(enhancement, dim=2).view(B, 3, 1, 1)  # [B, 3, 1, 1]
        output = x * torch.clamp(enhancement_gain, 0.5, 2.0)
        
        return output


if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Test LLIENet
    model = LLIENet(in_channels=3, out_channels=3, num_layers=4, channels=64).to(device)
    x = torch.rand(2, 3, 256, 256).to(device)
    
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")
