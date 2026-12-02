import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Iterable, Tuple
from flash_attn.modules.mha import MHA as FlashMHA




# losses
# criterion = nn.SmoothL1Loss()
criterion = nn.MSELoss()
# criterion_spectral = spectral_loss()



# ---------- Building blocks ----------

def _gn_groups(c: int) -> int:
    # Stable choice for a wide range of widths
    return max(1, min(32, c // 4))

class GSC(nn.Module):
    """GroupNorm -> SiLU -> Conv2d (3x3 by default)."""
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.norm = nn.GroupNorm(_gn_groups(in_ch), in_ch)
        self.act  = nn.SiLU(inplace=True)
        self.conv = nn.Conv2d(in_ch, out_ch, k, stride=s, padding=p)
    def forward(self, x):
        return self.conv(self.act(self.norm(x)))

class ResNetBlock2D(nn.Module):
    """Two GSCs with residual skip (1x1 if channels change)."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.gsc1 = GSC(in_ch, out_ch, 3, 1, 1)
        self.gsc2 = GSC(out_ch, out_ch, 3, 1, 1)
        self.skip = (in_ch != out_ch)
        if self.skip:
            self.proj = nn.Conv2d(in_ch, out_ch, 1)
    def forward(self, x):
        h = self.gsc1(x)
        h = self.gsc2(h)
        if self.skip: x = self.proj(x)
        return x + h

class FlashAttention2D(nn.Module):
    """Channel-wise multihead self-attention over HxW."""
    def __init__(self, ch, num_heads=4, dropout=0.05):
        super().__init__()
        # self.num_heads = num_heads
        self.norm = nn.GroupNorm(_gn_groups(ch), ch)
        # self.qkv  = nn.Conv2d(ch, ch * 3, 1)
        # self.proj = nn.Conv2d(ch, ch, 1)
        self.flashattn = FlashMHA(ch, num_heads, dropout=dropout, use_flash_attn=True)

    def forward(self, x):
        B, C, H, _ = x.shape
        
        h = self.norm(x)
        
        # qkv = self.qkv(h).reshape(B, 3, self.num_heads, C // self.num_heads, H * W)
        # q, k, v = qkv[:,0], qkv[:,1], qkv[:,2]                           # [B, heads, C_head, HW]
        # q = q.permute(0,1,3,2)                                           # [B, heads, HW, C_head]
        # k = k.reshape(B, self.num_heads, C // self.num_heads, H * W)     # [B, heads, C_head, HW]
        # attn = torch.matmul(q, k) / (C // self.num_heads) ** 0.5         # [B, heads, HW, HW]
        # attn = attn.softmax(dim=-1)
        # v = v.permute(0,1,3,2)                                           # [B, heads, HW, C_head]
        # out = torch.matmul(attn, v)                                      # [B, heads, HW, C_head]
        # out = out.permute(0,1,3,2).reshape(B, C, H, W)
        # out = self.proj(out)

        h = h.reshape(B, C, -1).permute(0,2,1)
        out = self.flashattn(h) # B, H*W, C
        out = out.permute(0,2,1).reshape(B, C, H, H)
        return x + out

class MidBlock2D(nn.Module):
    """ResBlock -> SelfAttention -> ResBlock."""
    def __init__(self, ch, num_heads=4):
        super().__init__()
        self.res1 = ResNetBlock2D(ch, ch)
        self.attn = FlashAttention2D(ch, num_heads=num_heads)
        self.res2 = ResNetBlock2D(ch, ch)
    def forward(self, x):
        x = self.res1(x)
        x = self.attn(x)
        x = self.res2(x)
        return x

class DownBlock(nn.Module):
    """[ResBlock x n] (+ optional attn) -> Downsample x2."""
    def __init__(self, in_ch, out_ch, num_res=2, attn=False, num_heads=4):
        super().__init__()
        blocks = []
        ch = in_ch
        for _ in range(num_res):
            blocks.append(ResNetBlock2D(ch, out_ch))
            ch = out_ch
            if attn:
                blocks.append(FlashAttention2D(ch, num_heads=num_heads))
        self.blocks = nn.Sequential(*blocks)
        self.down = nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1)    # anti-aliased stride2 conv

    def forward(self, x):
        x = self.blocks(x)
        x = self.down(x)
        return x

class UpBlock(nn.Module):
    """Upsample x2 -> [ResBlock x n] (+ optional attn)."""
    def __init__(self, in_ch, out_ch, num_res=2, attn=False, num_heads=4):
        super().__init__()
        blocks = []
        ch = in_ch
        for _ in range(num_res):
            blocks.append(ResNetBlock2D(ch, out_ch))
            ch = out_ch
            if attn:
                blocks.append(FlashAttention2D(out_ch, num_heads=num_heads))
        self.blocks = nn.Sequential(*blocks)

        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
        )

    def forward(self, x):
        x = self.blocks(x)
        x = self.up(x)
        return x

# ---------- SD-style KL-VAE ----------

class PFFT_VAE(nn.Module):
    """
    Stable-Diffusion-style KL VAE (128x128 -> 16x16 latent with d channels).
    - Encoder: Conv -> [DownBlock x 3] -> MidBlock -> Heads (mu, logvar)
    - Decoder: Project z -> MidBlock -> [UpBlock x 3] -> Conv to RGB
    """
    def __init__(
        self,
        base_ch: int = 128,           # width at the first stage
        num_res: int = 2,
        num_heads: int = 2,
        d_latent: int = 4,             # latent channels (z)
        in_ch: int = 3,
        out_ch: int = 3,
    ):
        super().__init__()

        # Stem
        self.stem = nn.Conv2d(in_ch, base_ch, 3, padding=1)

        # Encoder stages
        enc = []
        for _ in range(num_res):
            enc.append(ResNetBlock2D(base_ch, base_ch))
        enc.append(DownBlock(base_ch, base_ch * 2, num_res=num_res, attn=False))
        # enc.append(DownBlock(base_ch * 2, base_ch * 2, num_res=num_res, attn=True, num_heads = num_heads*2))
        enc.append(DownBlock(base_ch * 2, base_ch * 2, num_res=num_res, attn=False))
        enc.append(DownBlock(base_ch * 2, base_ch * 4, num_res=num_res, attn=False))
        for _ in range(num_res):
            enc.append(ResNetBlock2D(base_ch * 4, base_ch * 4))
        self.encoder_blocks = nn.Sequential(*enc)
        ch_in = base_ch * 4

        # Mid block
        self.mid = MidBlock2D(ch_in, num_heads=num_heads*8)
        self.enc_gsc = GSC(ch_in, ch_in)

        # Heads: μ and logσ²
        self.mu_head     = nn.Conv2d(ch_in, d_latent, 1)
        self.logvar_head = nn.Conv2d(ch_in, d_latent, 1)

        # Decoder: project from z to width, then mirror with Mid + Up blocks
        self.z_proj = nn.Conv2d(d_latent, ch_in, 1)
        self.mid_dec = MidBlock2D(ch_in, num_heads=num_heads*4)

        # Decoder stages (mirror)
        dec = []
        for _ in range(num_res+1):
            dec.append(ResNetBlock2D(ch_in, ch_in))
        # dec.append(UpBlock(ch_in, base_ch * 4, num_res=num_res+1, attn=True, num_heads = num_heads*4))
        dec.append(UpBlock(ch_in, base_ch * 4, num_res=num_res+1, attn=False))
        dec.append(UpBlock(base_ch * 4, base_ch * 2, num_res=num_res+1, attn=False))
        dec.append(UpBlock(base_ch * 2, base_ch, num_res=num_res+1, attn=False))
        for _ in range(num_res+1):
            dec.append(ResNetBlock2D(base_ch, base_ch))

        self.decoder_blocks = nn.Sequential(*dec)

        # Output head
        self.dec_gsc = GSC(base_ch, out_ch)

    # --------- API ---------

    def encode(self, x):
        h = self.stem(x)
        h = self.encoder_blocks(h)
        h = self.mid(h)
        h = self.enc_gsc(h)
        with torch.amp.autocast('cuda', enabled=False):
            h = h.float()
            mu, logvar = self.mu_head(h), self.logvar_head(h)
        return mu, logvar

    def decode(self, z):
        h = self.z_proj(z)
        h = self.mid_dec(h)
        h = self.decoder_blocks(h)
        h = self.dec_gsc(h)
        return h

    def forward(self, sample):

        # sample = torch.cat((sample4, sample3, sample2, sample1, sample0), dim=0)
        z, loss_kl = self.forward_encode_trunk(sample)
        # print(z.dtype) # float
        x = self.forward_decode_trunk(z)
        loss_mse = criterion(x, sample)
        loss_vae = loss_mse

        return loss_vae, loss_kl

    @staticmethod
    def kl_per_dim(mu, logvar):
        # mean over B,H,W, then average over dims
        var = torch.exp(logvar)
        kl = 0.5 * (mu.pow(2) + var - logvar - 1.0)
        return kl.mean()  # nats per latent dim
    
    # trunk is suitable for aligned shapes input; in other words, all other methods excluding PFFT.
    def forward_encode_trunk(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        kl = self.kl_per_dim(mu, logvar)
        return z, kl
    
    # def forward_encode_trunk_eval(self, x):
    #     z, _ = self.encode(x)
    #     return z

    def forward_decode_trunk(self, z):
        x = self.decode(z)
        return x

    def forward_decode(self, z4, z3, z2, z1, z0):
        x4_recon = self.decode(z4)
        x3_recon = self.decode(z3)
        x2_recon = self.decode(z2)
        x1_recon = self.decode(z1)
        x0_recon = self.decode(z0)
        return x4_recon, x3_recon, x2_recon, x1_recon, x0_recon

    def forward_encode(self, x4, x3, x2, x1, x0):
        mu4, logvar4 = self.encode(x4)
        z4 = mu4 + torch.randn_like(mu4) * torch.exp(0.5 * logvar4)
        mu3, logvar3 = self.encode(x3)
        z3 = mu3 + torch.randn_like(mu3) * torch.exp(0.5 * logvar3)
        mu2, logvar2 = self.encode(x2)
        z2 = mu2 + torch.randn_like(mu2) * torch.exp(0.5 * logvar2)
        mu1, logvar1 = self.encode(x1)
        z1 = mu1 + torch.randn_like(mu1) * torch.exp(0.5 * logvar1)
        mu0, logvar0 = self.encode(x0)
        z0 = mu0 + torch.randn_like(mu0) * torch.exp(0.5 * logvar0)
        kl = self.kl_per_dim(mu4, logvar4) + self.kl_per_dim(mu3, logvar3) + \
                self.kl_per_dim(mu2, logvar2) + self.kl_per_dim(mu1, logvar1) + self.kl_per_dim(mu0, logvar0)

        return z4, z3, z2, z1, z0, kl
    # write a separate function for eval mode, where you do not add noise in z.
    def forward_encode_eval(self, x4, x3, x2, x1, x0):
        z4, _ = self.encode(x4)
        z3, _ = self.encode(x3)
        z2, _ = self.encode(x2)
        z1, _ = self.encode(x1)
        z0, _ = self.encode(x0)
        return z4, z3, z2, z1, z0
    
    

import math
import numpy as np

epsilon = 1e-4 # prevent overflow.


class L2RELoss(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, prediction, ground_truth):
        numerator = torch.norm(prediction - ground_truth, p=2)
        denominator = torch.norm(ground_truth, p=2)
        return numerator / (denominator + epsilon)

class VRMSELoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, prediction, ground_truth):
        mse = torch.mean((prediction - ground_truth)**2, dim=(-2,-1))
        scale = torch.std(ground_truth, dim=(-2,-1)) ** 2

        return torch.mean(torch.sqrt(mse / (scale + epsilon)))

class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(
                x, self.normalized_shape, self.weight, self.bias, self.eps
            )
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


class ConvNectBlock(nn.Module):
    def __init__(self, dim, drop_path=0.0, layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = (
            nn.Parameter(layer_scale_init_value * torch.ones((dim)), requires_grad=True)
            if layer_scale_init_value > 0
            else None
        )
        self.drop_path = nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)
        x = input + self.drop_path(x)
        return x


class UpConvNext2(nn.Module):
    def __init__(self, ch_in, ch_out):
        super().__init__()
        self.upscale_factor = 2
        self.pixel = nn.PixelShuffle(upscale_factor=self.upscale_factor)
        self.up = nn.ConvTranspose2d(
            ch_in // self.upscale_factor ** 2,
            ch_out,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.norm = LayerNorm(ch_out, eps=1e-6)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.pixel(x)
        x = self.up(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2)
        x = self.act(x)
        return x


class ConvNext_block(nn.Module):
    def __init__(self, ch_in, ch_out):
        super().__init__()
        self.conv_next = nn.Sequential(ConvNectBlock(dim=ch_out))
        self.Conv_1x1 = nn.Conv2d(ch_in, ch_out, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x = self.Conv_1x1(x)
        return self.conv_next(x)


class U_ConvNext(nn.Module):
    def __init__(self, img_ch=3, output_ch=1, channels=24):
        super().__init__()
        self.Maxpool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.dropout = nn.Dropout(0.5)

        self.Conv1 = ConvNext_block(ch_in=img_ch, ch_out=channels)
        self.Conv2 = ConvNext_block(ch_in=channels, ch_out=channels * 2)
        self.Conv3 = ConvNext_block(ch_in=channels * 2, ch_out=channels * 4)
        self.Conv4 = ConvNext_block(ch_in=channels * 4, ch_out=channels * 8)
        self.Conv5 = ConvNext_block(ch_in=channels * 8, ch_out=channels * 16)

        self.Up5 = UpConvNext2(ch_in=channels * 16, ch_out=channels * 8)
        self.Up_conv5 = ConvNext_block(ch_in=channels * 16, ch_out=channels * 8)

        self.Up4 = UpConvNext2(ch_in=channels * 8, ch_out=channels * 4)
        self.Up_conv4 = ConvNext_block(ch_in=channels * 8, ch_out=channels * 4)

        self.Up3 = UpConvNext2(ch_in=channels * 4, ch_out=channels * 2)
        self.Up_conv3 = ConvNext_block(ch_in=channels * 4, ch_out=channels * 2)

        self.Up2 = UpConvNext2(ch_in=channels * 2, ch_out=channels)
        self.Up_conv2 = ConvNext_block(ch_in=channels * 2, ch_out=channels)

        self.Conv_1x1 = nn.Conv2d(
            channels, output_ch, kernel_size=1, stride=1, padding=0
        )
        self.last_activation = nn.Hardtanh()

    def forward(self, x):
        x1 = self.Conv1(x)

        x2 = self.Maxpool(x1)
        x2 = self.Conv2(x2)
        x2 = self.dropout(x2)

        x3 = self.Maxpool(x2)
        x3 = self.Conv3(x3)
        x3 = self.dropout(x3)

        x4 = self.Maxpool(x3)
        x4 = self.Conv4(x4)
        x4 = self.dropout(x4)

        x5 = self.Maxpool(x4)
        x5 = self.Conv5(x5)
        x5 = self.dropout(x5)

        d5 = self.Up5(x5)
        d5 = torch.cat((x4, d5), dim=1)
        d5 = self.Up_conv5(d5)

        d4 = self.Up4(d5)
        d4 = torch.cat((x3, d4), dim=1)
        d4 = self.Up_conv4(d4)

        d3 = self.Up3(d4)
        d3 = torch.cat((x2, d3), dim=1)
        d3 = self.Up_conv3(d3)

        d2 = self.Up2(d3)
        d2 = torch.cat((x1, d2), dim=1)
        d2 = self.Up_conv2(d2)

        d1 = self.Conv_1x1(d2)
        d1 = self.last_activation(d1)

        return d1


ACTIVATION = {
    "gelu": nn.GELU(),
    "tanh": nn.Tanh(),
    "sigmoid": nn.Sigmoid(),
    "relu": nn.ReLU(),
    "leaky_relu": nn.LeakyReLU(0.1),
    "softplus": nn.Softplus(),
    "elu": nn.ELU(),
    "silu": nn.SiLU(),
}


class AFNO2D(nn.Module):
    def __init__(self, hidden_size, num_blocks=8, sparsity_threshold=0.01,
                 hard_thresholding_fraction=1, hidden_size_factor=1):
        super().__init__()
        assert hidden_size % num_blocks == 0, f"hidden_size {hidden_size} should be divisble by num_blocks {num_blocks}"

        self.hidden_size = hidden_size
        self.sparsity_threshold = sparsity_threshold
        self.num_blocks = num_blocks
        self.block_size = self.hidden_size // self.num_blocks
        self.hard_thresholding_fraction = hard_thresholding_fraction
        self.hidden_size_factor = hidden_size_factor
        self.scale = 0.02

        self.w1 = nn.Parameter(self.scale * torch.randn(2, self.num_blocks, self.block_size, self.block_size * self.hidden_size_factor))
        self.b1 = nn.Parameter(self.scale * torch.randn(2, self.num_blocks, self.block_size * self.hidden_size_factor))
        self.w2 = nn.Parameter(self.scale * torch.randn(2, self.num_blocks, self.block_size * self.hidden_size_factor, self.block_size))
        self.b2 = nn.Parameter(self.scale * torch.randn(2, self.num_blocks, self.block_size))

    def forward(self, x, spatial_size=None):
        bias = x

        dtype = x.dtype
        x = x.float()
        b, n, c = x.shape

        if spatial_size is None:
            h = w = int(math.sqrt(n))
        else:
            h, w = spatial_size

        x = x.reshape(b, h, w, c)
        x = torch.fft.rfft2(x, dim=(1, 2), norm="ortho")
        x = x.reshape(b, x.shape[1], x.shape[2], self.num_blocks, self.block_size)

        o1_real = torch.zeros([b, x.shape[1], x.shape[2], self.num_blocks, self.block_size * self.hidden_size_factor], device=x.device)
        o1_imag = torch.zeros([b, x.shape[1], x.shape[2], self.num_blocks, self.block_size * self.hidden_size_factor], device=x.device)
        o2_real = torch.zeros(x.shape, device=x.device)
        o2_imag = torch.zeros(x.shape, device=x.device)

        total_modes = n // 2 + 1
        kept_modes = int(total_modes * self.hard_thresholding_fraction)

        o1_real[:, :, :kept_modes] = F.relu(
            torch.einsum("...bi,bio->...bo", x[:, :, :kept_modes].real, self.w1[0]) -
            torch.einsum("...bi,bio->...bo", x[:, :, :kept_modes].imag, self.w1[1]) +
            self.b1[0]
        )

        o1_imag[:, :, :kept_modes] = F.relu(
            torch.einsum("...bi,bio->...bo", x[:, :, :kept_modes].imag, self.w1[0]) +
            torch.einsum("...bi,bio->...bo", x[:, :, :kept_modes].real, self.w1[1]) +
            self.b1[1]
        )

        o2_real[:, :, :kept_modes] = (
            torch.einsum("...bi,bio->...bo", o1_real[:, :, :kept_modes], self.w2[0]) -
            torch.einsum("...bi,bio->...bo", o1_imag[:, :, :kept_modes], self.w2[1]) +
            self.b2[0]
        )

        o2_imag[:, :, :kept_modes] = (
            torch.einsum("...bi,bio->...bo", o1_imag[:, :, :kept_modes], self.w2[0]) +
            torch.einsum("...bi,bio->...bo", o1_real[:, :, :kept_modes], self.w2[1]) +
            self.b2[1]
        )

        x = torch.stack([o2_real, o2_imag], dim=-1)
        x = F.softshrink(x, lambd=self.sparsity_threshold)
        x = torch.view_as_complex(x)
        x = x.reshape(b, x.shape[1], x.shape[2], c)
        x = torch.fft.irfft2(x, s=(h, w), dim=(1, 2), norm="ortho")
        x = x.reshape(b, n, c)
        x = x.type(dtype)
        return x + bias


class DPOTBlock(nn.Module):
    def __init__(self, mixing_type="afno", double_skip=True, width=32, n_blocks=4,
                 mlp_ratio=1.0, channel_first=True, modes=32, act="gelu"):
        super().__init__()
        self.norm1 = torch.nn.GroupNorm(8, width)
        self.width = width
        self.modes = modes
        self.act = ACTIVATION[act]
        self.channel_first = channel_first

        if mixing_type == "afno":
            self.filter = AFNO2D(hidden_size=width, num_blocks=n_blocks, sparsity_threshold=0.01)
        else:
            raise ValueError(f"Unsupported mixing_type: {mixing_type}")

        self.norm2 = torch.nn.GroupNorm(8, width)

        mlp_hidden_dim = int(width * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels=width, out_channels=mlp_hidden_dim, kernel_size=1, stride=1),
            self.act,
            nn.Conv2d(in_channels=mlp_hidden_dim, out_channels=width, kernel_size=1, stride=1),
        )

        self.double_skip = double_skip

    def forward(self, x):
        residual = x
        x = self.norm1(x)
        if self.channel_first:
            b, c, h, w = x.shape
            x = x.permute(0, 2, 3, 1).reshape(b, h * w, c)
            x = self.filter(x, spatial_size=(h, w))
            x = x.reshape(b, h, w, c).permute(0, 3, 1, 2)
        else:
            x = self.filter(x)

        if self.double_skip:
            x = x + residual
            residual = x

        x = self.norm2(x)
        x = self.mlp(x)
        x = x + residual
        return x


class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768, out_dim=128, act="gelu"):
        super().__init__()
        img_size = (img_size, img_size)
        patch_size = (patch_size, patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.out_size = (img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.out_dim = out_dim
        self.act = ACTIVATION[act]

        self.proj = nn.Sequential(
            nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size),
            self.act,
            nn.Conv2d(embed_dim, out_dim, kernel_size=1, stride=1),
        )

    def forward(self, x):
        b, c, h, w = x.shape
        assert h == self.img_size[0] and w == self.img_size[1], (
            f"Input image size ({h}*{w}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        )
        x = self.proj(x)
        return x


class TimeAggregator(nn.Module):
    def __init__(self, n_channels, n_timesteps, out_channels, type="mlp"):
        super().__init__()
        self.n_channels = n_channels
        self.n_timesteps = n_timesteps
        self.out_channels = out_channels
        self.type = type
        if self.type == "mlp":
            self.w = nn.Parameter(
                1 / (n_timesteps * out_channels ** 0.5) *
                torch.randn(n_timesteps, out_channels, out_channels),
                requires_grad=True,
            )
        elif self.type == "exp_mlp":
            self.w = nn.Parameter(
                1 / (n_timesteps * out_channels ** 0.5) *
                torch.randn(n_timesteps, out_channels, out_channels),
                requires_grad=True,
            )
            self.gamma = nn.Parameter(2 ** torch.linspace(-10, 10, out_channels).unsqueeze(0), requires_grad=True)
        else:
            raise ValueError(f"Unsupported time_agg: {type}")

    def forward(self, x):
        if self.type == "mlp":
            x = torch.einsum("tij, ...ti->...j", self.w, x)
        elif self.type == "exp_mlp":
            t = torch.linspace(0, 1, x.shape[-2]).unsqueeze(-1).to(x.device)
            t_embed = torch.cos(t @ self.gamma)
            x = torch.einsum("tij, ...ti->...j", self.w, x * t_embed)

        return x


class DPOTNet(nn.Module):
    def __init__(self, img_size=224, patch_size=16, mixing_type="afno", in_channels=1, out_channels=4,
                 in_timesteps=1, out_timesteps=1, n_blocks=4, embed_dim=768, out_layer_dim=32, depth=12,
                 modes=32, mlp_ratio=1.0, n_cls=12, normalize=False, act="gelu", time_agg="exp_mlp"):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.in_timesteps = in_timesteps
        self.out_timesteps = out_timesteps
        self.n_blocks = n_blocks
        self.modes = modes
        self.num_features = self.embed_dim = embed_dim
        self.mlp_ratio = mlp_ratio
        self.act = ACTIVATION[act]
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_channels + 3,
            embed_dim=out_channels * patch_size + 3,
            out_dim=embed_dim,
            act=act,
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, embed_dim, self.patch_embed.out_size[0], self.patch_embed.out_size[1]))
        self.normalize = normalize
        self.time_agg = time_agg
        self.n_cls = n_cls

        self.blocks = nn.ModuleList([
            DPOTBlock(
                mixing_type=mixing_type,
                modes=modes,
                width=embed_dim,
                mlp_ratio=mlp_ratio,
                channel_first=True,
                n_blocks=n_blocks,
                double_skip=False,
                act=act,
            )
            for _ in range(depth)
        ])

        if self.normalize:
            self.scale_feats_mu = nn.Linear(2 * in_channels, embed_dim)
            self.scale_feats_sigma = nn.Linear(2 * in_channels, embed_dim)

        # self.cls_head = nn.Sequential(
        #     nn.Linear(embed_dim, embed_dim),
        #     self.act,
        #     nn.Linear(embed_dim, embed_dim),
        #     self.act,
        #     nn.Linear(embed_dim, n_cls),
        # )

        self.time_agg_layer = TimeAggregator(in_channels, in_timesteps, embed_dim, time_agg)

        self.out_layer = nn.Sequential(
            nn.ConvTranspose2d(in_channels=embed_dim, out_channels=out_layer_dim, kernel_size=patch_size, stride=patch_size),
            self.act,
            nn.Conv2d(in_channels=out_layer_dim, out_channels=out_layer_dim, kernel_size=1, stride=1),
            self.act,
            nn.Conv2d(in_channels=out_layer_dim, out_channels=self.out_channels * self.out_timesteps, kernel_size=1, stride=1),
        )

        torch.nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.mixing_type = mixing_type

    def get_grid_3d(self, x):
        batchsize, size_x, size_y, size_z = x.shape[0], x.shape[1], x.shape[2], x.shape[3]
        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1, 1, 1).to(x.device).repeat([batchsize, 1, size_y, size_z, 1])
        gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float)
        gridy = gridy.reshape(1, 1, size_y, 1, 1).to(x.device).repeat([batchsize, size_x, 1, size_z, 1])
        gridz = torch.tensor(np.linspace(0, 1, size_z), dtype=torch.float)
        gridz = gridz.reshape(1, 1, 1, size_z, 1).to(x.device).repeat([batchsize, size_x, size_y, 1, 1])

        grid = torch.cat((gridx, gridy, gridz), dim=-1)
        return grid

    def forward(self, x):
        b, size_x, size_y, t, c = x.shape
        if self.normalize:
            mu = x.mean(dim=(1, 2, 3), keepdim=True)
            sigma = x.std(dim=(1, 2, 3), keepdim=True) + 1e-6
            x = (x - mu) / sigma
            scale_mu = self.scale_feats_mu(torch.cat([mu, sigma], dim=-1)).squeeze(-2).permute(0, 3, 1, 2)
            scale_sigma = self.scale_feats_sigma(torch.cat([mu, sigma], dim=-1)).squeeze(-2).permute(0, 3, 1, 2)

        grid = self.get_grid_3d(x)
        x = torch.cat((x, grid), dim=-1).contiguous()
        x = x.permute(0, 3, 4, 1, 2).contiguous().view(b * t, c + 3, size_x, size_y)
        x = self.patch_embed(x)
        x = x + self.pos_embed
        x = x.view(b, t, x.shape[1], x.shape[2], x.shape[3]).permute(0, 3, 4, 1, 2).contiguous()
        x = self.time_agg_layer(x)
        x = x.permute(0, 3, 1, 2).contiguous()

        if self.normalize:
            x = scale_sigma * x + scale_mu

        for blk in self.blocks:
            x = blk(x)

        # cls_token = x.mean(dim=(2, 3), keepdim=False)
        # cls_pred = self.cls_head(cls_token)

        x = self.out_layer(x).permute(0, 2, 3, 1)
        x = x.reshape(*x.shape[:3], self.out_timesteps, self.out_channels).contiguous()

        if self.normalize:
            x = x * sigma + mu

        return x
      
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.scale = dim ** -0.5
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x.norm(2, dim=-1, keepdim=True) * self.scale
        return x / (norm + self.eps) * self.weight

class AdaRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.scale = dim ** -0.5
        self.ada_agb = nn.Linear(dim, 3*dim, bias=False)
        nn.init.normal_(self.ada_agb.weight, std=0.02)
        self.eps = eps

    def forward(self, x, z):
        a, g, b = self.ada_agb(z).chunk(3, dim=-1)
        norm = x.norm(2, dim=-1, keepdim=True) * self.scale
        return x / (norm + self.eps) * (1+g) + b, a

class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)
        
        # Initialize w3 with small values
        nn.init.normal_(self.w3.weight, std=0.02)  # <--- HERE
        
        self.swish = nn.SiLU()

    def forward(self, x):
        return self.w3(self.swish(self.w1(x)) * self.w2(x))

class PFFT(nn.Module):
    def __init__(self, layers = 4, embed_dim=1024, num_heads=8, ff_hidden_dim=512, d_vae=8, dropout=0.05):
        super().__init__()
        # request
        self.layers = layers
        self.embed_dim = embed_dim
        self.in_proj = nn.Conv2d(d_vae, embed_dim, kernel_size=1, bias=False)
        self.out_proj = nn.Linear(embed_dim, d_vae, bias=False)

        # self.condition_time_mlp = SwiGLU(embed_dim, ff_hidden_dim)
        self.time_mlp = SwiGLU(embed_dim, ff_hidden_dim)

        resolution = [16, 8, 4, 2, 32, 64]
        s_div_term = torch.exp(torch.arange(0, self.embed_dim, 2) * 
                            -(math.log(10000.0) / self.embed_dim))

        for i, res in enumerate(resolution):
            centers = torch.linspace(0, 1, res+1)
            pos_x, pos_y = ((centers[:-1]+centers[1:])/2).unsqueeze(0), ((centers[:-1]+centers[1:])/2).unsqueeze(1)
            pos_X, pos_Y = pos_x.unsqueeze(-1) * s_div_term, pos_y.unsqueeze(-1) * s_div_term
            pos_embed_temp = torch.cat([torch.sin(pos_X), torch.cos(pos_X)], dim=-1) + torch.cat([torch.sin(pos_Y), torch.cos(pos_Y)], dim=-1)
            self.register_buffer(f"s_pos{i}", pos_embed_temp.reshape(-1, embed_dim))
        
        self.register_buffer('s_div_term', s_div_term)

        self.self_attn = nn.ModuleList([FlashMHA(embed_dim, num_heads, dropout=dropout, use_flash_attn=True) for _ in range(layers)])
        self.cross_attn = FlashMHA(embed_dim, num_heads, dropout=dropout, cross_attn=True, use_flash_attn=True)
        self.ada_rms_norm_1 = nn.ModuleList([AdaRMSNorm(embed_dim) for _ in range(layers)])
        self.ada_rms_norm_2 = nn.ModuleList([AdaRMSNorm(embed_dim) for _ in range(layers)])
        self.pre_norm = RMSNorm(embed_dim)
        self.Wr = nn.Linear(embed_dim*2, embed_dim)
        self.Wu = nn.Linear(embed_dim*2, embed_dim)
        self.Wh = nn.Linear(embed_dim*2, embed_dim)
        self.final_field_norm = RMSNorm(embed_dim)
        self.swiglu = nn.ModuleList([SwiGLU(embed_dim, ff_hidden_dim) for _ in range(layers)])  # Initialization happens inside SwiGLU
        self.dropout = nn.Dropout(dropout)


    def add_pos(self, z3, z2, z1, z0):
        b = z3.shape[0]
        pos3 = self.s_pos3.unsqueeze(0).repeat(b, 1, 1)
        pos2 = self.s_pos2.unsqueeze(0).repeat(b, 1, 1)
        pos1 = self.s_pos1.unsqueeze(0).repeat(b, 1, 1)
        pos0 = self.s_pos0.unsqueeze(0).repeat(b, 1, 1)
        # print(pos3.shape, pos2.shape, pos1.shape, pos0.shape)
        return z3+pos3, z2+pos2, z1+pos1, z0+pos0
    
    def add_time(self, time):
        time = time.unsqueeze(-1) * self.s_div_term # b, 1, embed_dim//2
        time_embed = torch.cat([torch.sin(time), torch.cos(time)], dim=-1)
        return time_embed

    def time_embedding(self, t3, t2, t1, t0):
        time3_embed = self.time_mlp(self.add_time(t3))
        time2_embed = self.time_mlp(self.add_time(t2))
        time1_embed = self.time_mlp(self.add_time(t1))
        time_embed = self.time_mlp(self.add_time(t0))
        return time3_embed, time2_embed, time1_embed, time_embed

    def forward_unit(self, s_embed, z, time_embed):
        # update s
        cond = z + time_embed # b, 1, embed_dim
        for layer in range(self.layers):
            s_norm, ada_scale = self.ada_rms_norm_1[layer](s_embed, cond)
            self_attn = (1+ada_scale) * self.self_attn[layer](s_norm)
            s_embed = s_embed + self_attn

            s_norm, ada_scale = self.ada_rms_norm_2[layer](s_embed, cond)
            ff_out = (1+ada_scale) * self.swiglu[layer](s_norm)
            s_embed = s_embed + self.dropout(ff_out)
        
        # update z
        z = self.pre_norm(z)
        ctx = self.cross_attn(z, x_kv=s_embed)
        cat = torch.cat([z, ctx], dim=-1)  # b, 1, embed_dim*2
        r = torch.sigmoid(self.Wr(cat)) # b, 1, embed_dim
        u = torch.sigmoid(self.Wu(cat))
        h_tilde = torch.tanh(self.Wh(torch.cat([r*z, ctx], dim=-1)))
        z = (1-u)*z + u*h_tilde # put this before generation would result in error amplification.
        
        return s_embed, z
    
    def out_proj_parallel(self, s3_embed, s2_embed, s1_embed, s_embed):
        b = s3_embed.shape[0]
        # b, 2^2, embed_dim -> b, 2^2, d_vae -> b, d_vae, 2^2 -> b, d_vae, 2, 2
        p3 = self.out_proj(s3_embed).permute(0,2,1).view(b, -1, 2, 2)
        p2 = self.out_proj(s2_embed).permute(0,2,1).view(b, -1, 4, 4)
        p1 = self.out_proj(s1_embed).permute(0,2,1).view(b, -1, 8, 8)
        p0 = self.out_proj(s_embed).permute(0,2,1).view(b, -1, 16, 16)
        return p3, p2, p1, p0

    def forward(self, z3, z2, z1, z0,
                t3, t2, t1, t0):

        b, _ = t3.shape
        z3, z2, z1, z0 = self.in_proj(z3), self.in_proj(z2), self.in_proj(z1), self.in_proj(z0) # b, embed_dim, 2, 2
        z3, z2, z1, z0 = z3.flatten(2).transpose(1, 2), z2.flatten(2).transpose(1, 2), z1.flatten(2).transpose(1, 2), z0.flatten(2).transpose(1, 2) # b, 4, embed_dim
        s3_embed, s2_embed, s1_embed, s_embed = self.add_pos(z3, z2, z1, z0) # b, 2^2, embed_dim

        z = torch.ones(b, 1, self.embed_dim, device=z3.device)
        time3_embed, time2_embed, time1_embed, time_embed = self.time_embedding(t3, t2, t1, t0)
        # cte3, cte2, cte1, cte = self.condition_time_embedding(t3, t2, t1, t0)
        
        # s3, s2, s1, s = s3_embed, s2_embed, s1_embed, s_embed
        # s3, s2, s1, s = s3+cte3, s2+cte2, s1+cte1, s+cte
        
        s3_embed, z = self.forward_unit(s3_embed, z, time3_embed)
        s2_embed, z = self.forward_unit(s2_embed, z, time2_embed)
        s1_embed, z = self.forward_unit(s1_embed, z, time1_embed)
        s_embed, z = self.forward_unit(s_embed, z, time_embed)
            
        s3_embed, s2_embed, s1_embed, s_embed = self.final_field_norm(s3_embed), self.final_field_norm(s2_embed), self.final_field_norm(s1_embed), self.final_field_norm(s_embed)
        
        p3, p2, p1, p0 = self.out_proj_parallel(s3_embed, s2_embed, s1_embed, s_embed)

        # z is discarded in the end.
        return p3, p2, p1, p0

# w/o pyramidal reduction
class FFT(nn.Module):
    def __init__(self, layers = 4, embed_dim=1024, num_heads=8, ff_hidden_dim=512, d_vae=8, dropout=0.05):
        super().__init__()
        # request
        self.layers = layers
        self.embed_dim = embed_dim
        self.in_proj = nn.Conv2d(d_vae, embed_dim, kernel_size=1, bias=False)
        self.out_proj = nn.Linear(embed_dim, d_vae, bias=False)

        # self.condition_time_mlp = SwiGLU(embed_dim, ff_hidden_dim)
        self.time_mlp = SwiGLU(embed_dim, ff_hidden_dim)

        # resolution = [16, 8, 4, 2, 32, 64]
        s_div_term = torch.exp(torch.arange(0, self.embed_dim, 2) * 
                            -(math.log(10000.0) / self.embed_dim))

        # for i, res in enumerate(resolution):
        res = 16
        centers = torch.linspace(0, 1, res+1)
        pos_x, pos_y = ((centers[:-1]+centers[1:])/2).unsqueeze(0), ((centers[:-1]+centers[1:])/2).unsqueeze(1)
        pos_X, pos_Y = pos_x.unsqueeze(-1) * s_div_term, pos_y.unsqueeze(-1) * s_div_term
        pos_embed_temp = torch.cat([torch.sin(pos_X), torch.cos(pos_X)], dim=-1) + torch.cat([torch.sin(pos_Y), torch.cos(pos_Y)], dim=-1)
        self.register_buffer(f"s_pos", pos_embed_temp.reshape(-1, embed_dim))
        
        self.register_buffer('s_div_term', s_div_term)

        self.self_attn = nn.ModuleList([FlashMHA(embed_dim, num_heads, dropout=dropout, use_flash_attn=True) for _ in range(layers)])
        self.cross_attn = FlashMHA(embed_dim, num_heads, dropout=dropout, cross_attn=True, use_flash_attn=True)
        self.ada_rms_norm_1 = nn.ModuleList([AdaRMSNorm(embed_dim) for _ in range(layers)])
        self.ada_rms_norm_2 = nn.ModuleList([AdaRMSNorm(embed_dim) for _ in range(layers)])
        self.pre_norm = RMSNorm(embed_dim)
        self.Wr = nn.Linear(embed_dim*2, embed_dim)
        self.Wu = nn.Linear(embed_dim*2, embed_dim)
        self.Wh = nn.Linear(embed_dim*2, embed_dim)
        self.final_field_norm = RMSNorm(embed_dim)
        self.swiglu = nn.ModuleList([SwiGLU(embed_dim, ff_hidden_dim) for _ in range(layers)])  # Initialization happens inside SwiGLU
        self.dropout = nn.Dropout(dropout)


    def add_pos(self, z3, z2, z1, z0):
        b = z3.shape[0]
        pos = self.s_pos.unsqueeze(0).repeat(b, 1, 1)
        # print(pos3.shape, pos2.shape, pos1.shape, pos0.shape)
        return z3+pos, z2+pos, z1+pos, z0+pos
    
    def add_time(self, time):
        time = time.unsqueeze(-1) * self.s_div_term # b, 1, embed_dim//2
        time_embed = torch.cat([torch.sin(time), torch.cos(time)], dim=-1)
        return time_embed

    def time_embedding(self, t3, t2, t1, t0):
        time3_embed = self.time_mlp(self.add_time(t3))
        time2_embed = self.time_mlp(self.add_time(t2))
        time1_embed = self.time_mlp(self.add_time(t1))
        time_embed = self.time_mlp(self.add_time(t0))
        return time3_embed, time2_embed, time1_embed, time_embed

    def forward_unit(self, s_embed, z, time_embed):
        # update s
        cond = z + time_embed # b, 1, embed_dim
        for layer in range(self.layers):
            s_norm, ada_scale = self.ada_rms_norm_1[layer](s_embed, cond)
            self_attn = (1+ada_scale) * self.self_attn[layer](s_norm)
            s_embed = s_embed + self_attn

            s_norm, ada_scale = self.ada_rms_norm_2[layer](s_embed, cond)
            ff_out = (1+ada_scale) * self.swiglu[layer](s_norm)
            s_embed = s_embed + self.dropout(ff_out)
        
        # update z
        z = self.pre_norm(z)
        ctx = self.cross_attn(z, x_kv=s_embed)
        cat = torch.cat([z, ctx], dim=-1)  # b, 1, embed_dim*2
        r = torch.sigmoid(self.Wr(cat)) # b, 1, embed_dim
        u = torch.sigmoid(self.Wu(cat))
        h_tilde = torch.tanh(self.Wh(torch.cat([r*z, ctx], dim=-1)))
        z = (1-u)*z + u*h_tilde # put this before generation would result in error amplification.
        
        return s_embed, z
    
    def out_proj_parallel(self, s3_embed, s2_embed, s1_embed, s_embed):
        b = s3_embed.shape[0]
        # b, 2^2, embed_dim -> b, 2^2, d_vae -> b, d_vae, 2^2 -> b, d_vae, 2, 2
        p3 = self.out_proj(s3_embed).permute(0,2,1).view(b, -1, 16, 16)
        p2 = self.out_proj(s2_embed).permute(0,2,1).view(b, -1, 16, 16)
        p1 = self.out_proj(s1_embed).permute(0,2,1).view(b, -1, 16, 16)
        p0 = self.out_proj(s_embed).permute(0,2,1).view(b, -1, 16, 16)
        return p3, p2, p1, p0

    def forward(self, z3, z2, z1, z0,
                t3, t2, t1, t0):

        b, _ = t3.shape
        z3, z2, z1, z0 = self.in_proj(z3), self.in_proj(z2), self.in_proj(z1), self.in_proj(z0) # b, embed_dim, 2, 2
        z3, z2, z1, z0 = z3.flatten(2).transpose(1, 2), z2.flatten(2).transpose(1, 2), z1.flatten(2).transpose(1, 2), z0.flatten(2).transpose(1, 2) # b, 4, embed_dim
        s3_embed, s2_embed, s1_embed, s_embed = self.add_pos(z3, z2, z1, z0) # b, 2^2, embed_dim

        z = torch.ones(b, 1, self.embed_dim, device=z3.device)
        time3_embed, time2_embed, time1_embed, time_embed = self.time_embedding(t3, t2, t1, t0)
        # cte3, cte2, cte1, cte = self.condition_time_embedding(t3, t2, t1, t0)
        
        # s3, s2, s1, s = s3_embed, s2_embed, s1_embed, s_embed
        # s3, s2, s1, s = s3+cte3, s2+cte2, s1+cte1, s+cte
        
        s3_embed, z = self.forward_unit(s3_embed, z, time3_embed)
        s2_embed, z = self.forward_unit(s2_embed, z, time2_embed)
        s1_embed, z = self.forward_unit(s1_embed, z, time1_embed)
        s_embed, z = self.forward_unit(s_embed, z, time_embed)
            
        s3_embed, s2_embed, s1_embed, s_embed = self.final_field_norm(s3_embed), self.final_field_norm(s2_embed), self.final_field_norm(s1_embed), self.final_field_norm(s_embed)
        
        p3, p2, p1, p0 = self.out_proj_parallel(s3_embed, s2_embed, s1_embed, s_embed)

        # z is discarded in the end.
        return p3, p2, p1, p0

# w/o context filtering
class FlowT(nn.Module):
    def __init__(self, layers = 4, embed_dim=1024, num_heads=8, ff_hidden_dim=512, d_vae=8, dropout=0.05):
        super().__init__()
        # request
        self.layers = layers
        self.embed_dim = embed_dim
        self.in_proj = nn.Conv2d(d_vae, embed_dim, kernel_size=1, bias=False)
        self.out_proj = nn.Linear(embed_dim, d_vae, bias=False)

        # self.condition_time_mlp = SwiGLU(embed_dim, ff_hidden_dim)
        self.time_mlp = SwiGLU(embed_dim, ff_hidden_dim)

        # resolution = [16, 8, 4, 2, 32, 64]
        s_div_term = torch.exp(torch.arange(0, self.embed_dim, 2) * 
                            -(math.log(10000.0) / self.embed_dim))

        # for i, res in enumerate(resolution):
        res = 16
        centers = torch.linspace(0, 1, res+1)
        pos_x, pos_y = ((centers[:-1]+centers[1:])/2).unsqueeze(0), ((centers[:-1]+centers[1:])/2).unsqueeze(1)
        pos_X, pos_Y = pos_x.unsqueeze(-1) * s_div_term, pos_y.unsqueeze(-1) * s_div_term
        pos_embed_temp = torch.cat([torch.sin(pos_X), torch.cos(pos_X)], dim=-1) + torch.cat([torch.sin(pos_Y), torch.cos(pos_Y)], dim=-1)
        self.register_buffer(f"s_pos", pos_embed_temp.reshape(-1, embed_dim))
        
        self.register_buffer('s_div_term', s_div_term)

        self.self_attn = nn.ModuleList([FlashMHA(embed_dim, num_heads, dropout=dropout, use_flash_attn=True) for _ in range(layers)])
        self.cross_attn = FlashMHA(embed_dim, num_heads, dropout=dropout, cross_attn=True, use_flash_attn=True)
        self.ada_rms_norm_1 = nn.ModuleList([AdaRMSNorm(embed_dim) for _ in range(layers)])
        self.ada_rms_norm_2 = nn.ModuleList([AdaRMSNorm(embed_dim) for _ in range(layers)])
        self.pre_norm = RMSNorm(embed_dim)
        # self.Wr = nn.Linear(embed_dim*2, embed_dim)
        # self.Wu = nn.Linear(embed_dim*2, embed_dim)
        # self.Wh = nn.Linear(embed_dim*2, embed_dim)
        self.final_field_norm = RMSNorm(embed_dim)
        self.swiglu = nn.ModuleList([SwiGLU(embed_dim, ff_hidden_dim) for _ in range(layers)])  # Initialization happens inside SwiGLU
        self.dropout = nn.Dropout(dropout)


    def add_pos(self, z3, z2, z1, z0):
        b = z3.shape[0]
        pos = self.s_pos.unsqueeze(0).repeat(b, 1, 1)
        # print(pos3.shape, pos2.shape, pos1.shape, pos0.shape)
        return z3+pos, z2+pos, z1+pos, z0+pos
    
    def add_time(self, time):
        time = time.unsqueeze(-1) * self.s_div_term # b, 1, embed_dim//2
        time_embed = torch.cat([torch.sin(time), torch.cos(time)], dim=-1)
        return time_embed

    def time_embedding(self, t3, t2, t1, t0):
        time3_embed = self.time_mlp(self.add_time(t3))
        time2_embed = self.time_mlp(self.add_time(t2))
        time1_embed = self.time_mlp(self.add_time(t1))
        time_embed = self.time_mlp(self.add_time(t0))
        return time3_embed, time2_embed, time1_embed, time_embed

    def forward_unit(self, s_embed, s_context, time_embed):
        # update s (cross_attn)
        s_embed = self.pre_norm(s_embed)
        if s_context != None:
            s_context = self.pre_norm(s_context)
            ctx = self.cross_attn(s_embed, x_kv=s_context)
            s_embed = s_embed + ctx
        # also suits with the p(x_0:s) as context idea... (instead of x_0:s-1)
        
        # update s
        cond = time_embed # b, 1, embed_dim
        for layer in range(self.layers):
            s_norm, ada_scale = self.ada_rms_norm_1[layer](s_embed, cond)
            self_attn = (1+ada_scale) * self.self_attn[layer](s_norm)
            s_embed = s_embed + self_attn

            s_norm, ada_scale = self.ada_rms_norm_2[layer](s_embed, cond)
            ff_out = (1+ada_scale) * self.swiglu[layer](s_norm)
            s_embed = s_embed + self.dropout(ff_out)
        
        return s_embed
    
    def out_proj_parallel(self, s3_embed, s2_embed, s1_embed, s_embed):
        b = s3_embed.shape[0]
        # b, 2^2, embed_dim -> b, 2^2, d_vae -> b, d_vae, 2^2 -> b, d_vae, 2, 2
        p3 = self.out_proj(s3_embed).permute(0,2,1).view(b, -1, 16, 16)
        p2 = self.out_proj(s2_embed).permute(0,2,1).view(b, -1, 16, 16)
        p1 = self.out_proj(s1_embed).permute(0,2,1).view(b, -1, 16, 16)
        p0 = self.out_proj(s_embed).permute(0,2,1).view(b, -1, 16, 16)
        return p3, p2, p1, p0

    def forward(self, z3, z2, z1, z0,
                t3, t2, t1, t0):

        b, _ = t3.shape
        z3, z2, z1, z0 = self.in_proj(z3), self.in_proj(z2), self.in_proj(z1), self.in_proj(z0) # b, embed_dim, 2, 2
        z3, z2, z1, z0 = z3.flatten(2).transpose(1, 2), z2.flatten(2).transpose(1, 2), z1.flatten(2).transpose(1, 2), z0.flatten(2).transpose(1, 2) # b, 4, embed_dim
        s3_embed, s2_embed, s1_embed, s_embed = self.add_pos(z3, z2, z1, z0) # b, 2^2, embed_dim

        time3_embed, time2_embed, time1_embed, time_embed = self.time_embedding(t3, t2, t1, t0)

        s3_embed = self.forward_unit(s3_embed, None, time3_embed)
        s2_embed = self.forward_unit(s2_embed, s3_embed, time2_embed)
        s1_embed = self.forward_unit(s1_embed, torch.cat([s3_embed, s2_embed], dim=1), time1_embed)
        s_embed = self.forward_unit(s_embed, torch.cat([s3_embed,s2_embed,s1_embed], dim=1), time_embed)
            
        s3_embed, s2_embed, s1_embed, s_embed = self.final_field_norm(s3_embed), self.final_field_norm(s2_embed), self.final_field_norm(s1_embed), self.final_field_norm(s_embed)
        
        p3, p2, p1, p0 = self.out_proj_parallel(s3_embed, s2_embed, s1_embed, s_embed)

        # z is discarded in the end.
        return p3, p2, p1, p0

# w/o noise label - keep using FlowT.

# w/o forcing(teacher) coverage - where we would have significant difference: we simply predict once, at last step.
class StagFlowT(nn.Module): # we call it stag flow because it stops at the end.
    def __init__(self, layers = 4, embed_dim=1024, num_heads=8, ff_hidden_dim=512, d_vae=8, dropout=0.05):
        super().__init__()
        # request
        self.layers = layers
        self.embed_dim = embed_dim
        self.in_proj = nn.Conv2d(d_vae, embed_dim, kernel_size=1, bias=False)
        self.out_proj = nn.Linear(embed_dim, d_vae, bias=False)

        # self.condition_time_mlp = SwiGLU(embed_dim, ff_hidden_dim)
        self.time_mlp = SwiGLU(embed_dim, ff_hidden_dim)

        # resolution = [16, 8, 4, 2, 32, 64]
        s_div_term = torch.exp(torch.arange(0, self.embed_dim, 2) * 
                            -(math.log(10000.0) / self.embed_dim))

        # for i, res in enumerate(resolution):
        res = 16
        centers = torch.linspace(0, 1, res+1)
        pos_x, pos_y = ((centers[:-1]+centers[1:])/2).unsqueeze(0), ((centers[:-1]+centers[1:])/2).unsqueeze(1)
        pos_X, pos_Y = pos_x.unsqueeze(-1) * s_div_term, pos_y.unsqueeze(-1) * s_div_term
        pos_embed_temp = torch.cat([torch.sin(pos_X), torch.cos(pos_X)], dim=-1) + torch.cat([torch.sin(pos_Y), torch.cos(pos_Y)], dim=-1)
        self.register_buffer(f"s_pos", pos_embed_temp.reshape(-1, embed_dim))
        
        self.register_buffer('s_div_term', s_div_term)

        self.self_attn = nn.ModuleList([FlashMHA(embed_dim, num_heads, dropout=dropout, use_flash_attn=True) for _ in range(layers)])
        self.cross_attn = FlashMHA(embed_dim, num_heads, dropout=dropout, cross_attn=True, use_flash_attn=True)
        self.ada_rms_norm_1 = nn.ModuleList([AdaRMSNorm(embed_dim) for _ in range(layers)])
        self.ada_rms_norm_2 = nn.ModuleList([AdaRMSNorm(embed_dim) for _ in range(layers)])
        self.pre_norm = RMSNorm(embed_dim)
        # self.Wr = nn.Linear(embed_dim*2, embed_dim)
        # self.Wu = nn.Linear(embed_dim*2, embed_dim)
        # self.Wh = nn.Linear(embed_dim*2, embed_dim)
        self.final_field_norm = RMSNorm(embed_dim)
        self.swiglu = nn.ModuleList([SwiGLU(embed_dim, ff_hidden_dim) for _ in range(layers)])  # Initialization happens inside SwiGLU
        self.dropout = nn.Dropout(dropout)


    def add_pos(self, z4, z3, z2, z1, z0):
        b = z3.shape[0]
        pos = self.s_pos.unsqueeze(0).repeat(b, 1, 1)
        # print(pos3.shape, pos2.shape, pos1.shape, pos0.shape)
        return z4+pos, z3+pos, z2+pos, z1+pos, z0+pos
    
    def add_time(self, time):
        time = time.unsqueeze(-1) * self.s_div_term # b, 1, embed_dim//2
        time_embed = torch.cat([torch.sin(time), torch.cos(time)], dim=-1)
        return time_embed

    def forward_unit(self, s_embed, s_context, time_embed):
        # update s (cross_attn)
        s_embed = self.pre_norm(s_embed)
        s_context = self.pre_norm(s_context)
        ctx = self.cross_attn(s_embed, x_kv=s_context)
        s_embed = s_embed + ctx
        # also suits with the p(x_0:s) as context idea... (instead of x_0:s-1)
        
        # update s
        cond = time_embed # b, 1, embed_dim
        for layer in range(self.layers):
            s_norm, ada_scale = self.ada_rms_norm_1[layer](s_embed, cond)
            self_attn = (1+ada_scale) * self.self_attn[layer](s_norm)
            s_embed = s_embed + self_attn

            s_norm, ada_scale = self.ada_rms_norm_2[layer](s_embed, cond)
            ff_out = (1+ada_scale) * self.swiglu[layer](s_norm)
            s_embed = s_embed + self.dropout(ff_out)
        
        return s_embed

    def forward(self, z4, z3, z2, z1, z0, t0):

        b, _ = t0.shape
        # print(z4.dtype, t0.dtype)
        with torch.autocast("cuda", enabled=False):
            z4, z3, z2, z1, z0 = self.in_proj(z4.float()), self.in_proj(z3.float()), self.in_proj(z2.float()), self.in_proj(z1.float()), self.in_proj(z0.float()) # b, embed_dim, 2, 2
        # print(z4.dtype)
        z4, z3, z2, z1, z0 = z4.flatten(2).transpose(1,2), z3.flatten(2).transpose(1, 2), z2.flatten(2).transpose(1, 2), z1.flatten(2).transpose(1, 2), z0.flatten(2).transpose(1, 2) # b, 4, embed_dim
        s4_embed, s3_embed, s2_embed, s1_embed, s_embed = self.add_pos(z4, z3, z2, z1, z0) # b, 2^2, embed_dim

        time_embed = self.time_mlp(self.add_time(t0))
        # cte = self.condition_time_mlp(self.add_time(t0))
        
        s4, s3, s2, s1 = s4_embed, s3_embed, s2_embed, s1_embed
        s = torch.cat([s4, s3, s2, s1], dim=1)
        # print(s.dtype)

        s_embed = self.forward_unit(s_embed, s, time_embed)
        s_embed = self.final_field_norm(s_embed)
        
        p0 = self.out_proj(s_embed).permute(0,2,1).view(b, -1, 16, 16)
        return p0

# w/o generative kernel - we would implement a Transformer for [b,d=16,16,16] resolution still
class StagT(nn.Module): # 
    def __init__(self, layers = 4, embed_dim=1024, num_heads=8, ff_hidden_dim=512, d_vae=8, dropout=0.05):
        super().__init__()
        # request
        self.layers = layers
        self.embed_dim = embed_dim
        self.in_proj = nn.Conv2d(d_vae, embed_dim, kernel_size=1, bias=False)
        self.out_proj = nn.Linear(embed_dim, d_vae, bias=False)

        # self.condition_time_mlp = SwiGLU(embed_dim, ff_hidden_dim)
        # self.time_mlp = SwiGLU(embed_dim, ff_hidden_dim)

        # resolution = [16, 8, 4, 2, 32, 64]
        s_div_term = torch.exp(torch.arange(0, self.embed_dim, 2) * 
                            -(math.log(10000.0) / self.embed_dim))

        # for i, res in enumerate(resolution):
        res = 16
        centers = torch.linspace(0, 1, res+1)
        pos_x, pos_y = ((centers[:-1]+centers[1:])/2).unsqueeze(0), ((centers[:-1]+centers[1:])/2).unsqueeze(1)
        pos_X, pos_Y = pos_x.unsqueeze(-1) * s_div_term, pos_y.unsqueeze(-1) * s_div_term
        pos_embed_temp = torch.cat([torch.sin(pos_X), torch.cos(pos_X)], dim=-1) + torch.cat([torch.sin(pos_Y), torch.cos(pos_Y)], dim=-1)
        self.register_buffer(f"s_pos", pos_embed_temp.reshape(-1, embed_dim))
        
        self.register_buffer('s_div_term', s_div_term)

        self.self_attn = nn.ModuleList([FlashMHA(embed_dim, num_heads, dropout=dropout, use_flash_attn=True) for _ in range(layers)])
        self.cross_attn = FlashMHA(embed_dim, num_heads, dropout=dropout, cross_attn=True, use_flash_attn=True)
        self.rms_norm_1 = nn.ModuleList([RMSNorm(embed_dim) for _ in range(layers)])
        self.rms_norm_2 = nn.ModuleList([RMSNorm(embed_dim) for _ in range(layers)])
        self.pre_norm = RMSNorm(embed_dim)
        # self.Wr = nn.Linear(embed_dim*2, embed_dim)
        # self.Wu = nn.Linear(embed_dim*2, embed_dim)
        # self.Wh = nn.Linear(embed_dim*2, embed_dim)
        self.final_field_norm = RMSNorm(embed_dim)
        self.swiglu = nn.ModuleList([SwiGLU(embed_dim, ff_hidden_dim) for _ in range(layers)])  # Initialization happens inside SwiGLU
        self.dropout = nn.Dropout(dropout)


    def add_pos(self, z3, z2, z1, z0):
        b = z3.shape[0]
        pos = self.s_pos.unsqueeze(0).repeat(b, 1, 1)
        # print(pos3.shape, pos2.shape, pos1.shape, pos0.shape)
        return z3+pos, z2+pos, z1+pos, z0+pos

    def forward_unit(self, s_embed, s_context):
        # update s (cross_attn)
        s_embed = self.pre_norm(s_embed)
        if s_context!=None:
            s_context = self.pre_norm(s_context)
            ctx = self.cross_attn(s_embed, x_kv=s_context)
            s_embed = s_embed + ctx
        # also suits with the p(x_0:s) as context idea... (instead of x_0:s-1)
        
        # update s
        for layer in range(self.layers):
            s_norm = self.rms_norm_1[layer](s_embed)
            self_attn = self.self_attn[layer](s_norm)
            s_embed = s_embed + self_attn

            s_norm = self.rms_norm_2[layer](s_embed)
            ff_out = self.swiglu[layer](s_norm)
            s_embed = s_embed + self.dropout(ff_out)
        
        return s_embed
    def out_proj_parallel(self, s3_embed, s2_embed, s1_embed, s_embed):
        b = s3_embed.shape[0]
        # b, 2^2, embed_dim -> b, 2^2, d_vae -> b, d_vae, 2^2 -> b, d_vae, 2, 2
        p3 = self.out_proj(s3_embed).permute(0,2,1).view(b, -1, 16, 16)
        p2 = self.out_proj(s2_embed).permute(0,2,1).view(b, -1, 16, 16)
        p1 = self.out_proj(s1_embed).permute(0,2,1).view(b, -1, 16, 16)
        p0 = self.out_proj(s_embed).permute(0,2,1).view(b, -1, 16, 16)
        return p3, p2, p1, p0
    def forward(self, z3, z2, z1, z0):

        b= z3.shape[0]
        z3, z2, z1, z0 = self.in_proj(z3), self.in_proj(z2), self.in_proj(z1), self.in_proj(z0) # b, embed_dim, 2, 2
        z3, z2, z1, z0 = z3.flatten(2).transpose(1, 2), z2.flatten(2).transpose(1, 2), z1.flatten(2).transpose(1, 2), z0.flatten(2).transpose(1, 2) # b, 4, embed_dim
        # s3_embed, s2_embed, s1_embed, s_embed = self.add_pos(z3, z2, z1, z0) # b, 2^2, embed_dim
        s3_embed, s2_embed, s1_embed, s_embed = z3, z2, z1, z0

        # time3_embed, time2_embed, time1_embed, time_embed = self.time_embedding(t3, t2, t1, t0)

        s3_embed = self.forward_unit(s3_embed, None)
        s2_embed = self.forward_unit(s2_embed, s3_embed)
        s1_embed = self.forward_unit(s1_embed, torch.cat([s3_embed, s2_embed], dim=1))
        s_embed = self.forward_unit(s_embed, torch.cat([s3_embed,s2_embed,s1_embed], dim=1))
            
        s3_embed, s2_embed, s1_embed, s_embed = self.final_field_norm(s3_embed), self.final_field_norm(s2_embed), self.final_field_norm(s1_embed), self.final_field_norm(s_embed)
        
        p3, p2, p1, p0 = self.out_proj_parallel(s3_embed, s2_embed, s1_embed, s_embed)

        # z is discarded in the end.
        return p3, p2, p1, p0

# w/o latent space - we should implement: CNextU-Net/AFNO/DPOT for [b,d=3,128,128] resolution.
class CNextUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, base_channels=312):
        super().__init__()
        self.net = U_ConvNext(img_ch=in_channels * 4, output_ch=out_channels, channels=base_channels)

    def forward(self, x4, x3, x2, x1):
        x = torch.cat([x4, x3, x2, x1], dim=1)
        p0 = self.net(x)
        return p0


class AFNO(nn.Module):
    def __init__(self, layers=16, embed_dim=3136, in_channels=3, out_channels=3,
                 n_blocks=8, modes=32, mlp_ratio=1.0, act="gelu"):
        super().__init__()
        base_channels = max(embed_dim // 8, 32)
        self.in_proj = nn.Sequential(
            nn.Conv2d(in_channels * 4, base_channels, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
        )

        self.down1 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
            nn.Conv2d(base_channels * 2, base_channels * 2, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
            nn.Conv2d(base_channels * 4, base_channels * 4, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
        )
        self.down3 = nn.Sequential(
            nn.Conv2d(base_channels * 4, embed_dim, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
        )

        self.pool = nn.Conv2d(base_channels, base_channels, kernel_size=4, stride=2, padding=1, bias=True)
        self.pool2 = nn.Conv2d(base_channels * 2, base_channels * 2, kernel_size=4, stride=2, padding=1, bias=True)
        self.pool3 = nn.Conv2d(base_channels * 4, base_channels * 4, kernel_size=4, stride=2, padding=1, bias=True)

        self.bottleneck = nn.ModuleList([
            DPOTBlock(mixing_type="afno", double_skip=True, width=embed_dim, n_blocks=n_blocks,
                      mlp_ratio=mlp_ratio, channel_first=True, modes=modes, act=act)
            for _ in range(layers)
        ])

        self.up3 = nn.ConvTranspose2d(embed_dim, base_channels * 4, kernel_size=4, stride=2, padding=1, bias=True)
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=4, stride=2, padding=1, bias=True)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=4, stride=2, padding=1, bias=True)

        self.up_block3 = nn.Sequential(
            nn.Conv2d(base_channels * 8, base_channels * 4, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
            nn.Conv2d(base_channels * 4, base_channels * 4, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
        )
        self.up_block2 = nn.Sequential(
            nn.Conv2d(base_channels * 4, base_channels * 2, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
            nn.Conv2d(base_channels * 2, base_channels * 2, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
        )
        self.up_block1 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
        )

        self.out_proj = nn.Conv2d(base_channels, out_channels, kernel_size=1, bias=True)

    def forward(self, x4, x3, x2, x1):
        x = torch.cat([x4, x3, x2, x1], dim=1)
        x0 = self.in_proj(x)                 # [b, C, 128, 128]
        d1 = self.pool(x0)                   # [b, C, 64, 64]
        x1 = self.down1(d1)                  # [b, 2C, 64, 64]
        d2 = self.pool2(x1)                  # [b, 2C, 32, 32]
        x2 = self.down2(d2)                  # [b, 4C, 32, 32]
        d3 = self.pool3(x2)                  # [b, 4C, 16, 16]
        x3 = self.down3(d3)                  # [b, D, 16, 16]

        for blk in self.bottleneck:
            x3 = blk(x3)                     # [b, D, 16, 16]

        u3 = self.up3(x3)                    # [b, 4C, 32, 32]
        u3 = self.up_block3(torch.cat([u3, x2], dim=1))  # [b, 4C, 32, 32]
        u2 = self.up2(u3)                    # [b, 2C, 64, 64]
        u2 = self.up_block2(torch.cat([u2, x1], dim=1))  # [b, 2C, 64, 64]
        u1 = self.up1(u2)                    # [b, C, 128, 128]
        u1 = self.up_block1(torch.cat([u1, x0], dim=1))  # [b, C, 128, 128]

        p0 = self.out_proj(u1)
        return p0


class DPOT(nn.Module):
    def __init__(self, layers=16, embed_dim=2688, in_channels=3, out_channels=3, img_size=128, patch_size=8,
                 n_blocks=4, out_layer_dim=64, mlp_ratio=1.0, modes=32, normalize=False,
                 act="gelu", time_agg="exp_mlp"):
        super().__init__()
        self.net = DPOTNet(
            img_size=img_size,
            patch_size=patch_size,
            mixing_type="afno",
            in_channels=in_channels,
            out_channels=out_channels,
            in_timesteps=4,
            out_timesteps=1,
            n_blocks=n_blocks,
            embed_dim=embed_dim,
            out_layer_dim=out_layer_dim,
            depth=layers,
            modes=modes,
            mlp_ratio=mlp_ratio,
            normalize=normalize,
            act=act,
            time_agg=time_agg,
        )

    def forward(self, x4, x3, x2, x1):
        x = torch.stack([x4, x3, x2, x1], dim=1)
        x = x.permute(0, 3, 4, 1, 2).contiguous()
        pred = self.net(x)
        p0 = pred[:, :, :, 0, :].permute(0, 3, 1, 2).contiguous()
        return p0
#############################################
############ Main-Model-Wrapper #############
#############################################


def flow_target_loss(
    prediction,
    target,
    time,
    normalization="mse",
    time_eps=0.05,
    norm_eps=1.0e-6,
    sample_weights=None,
):
    """Flow endpoint loss with optional per-sample target normalization."""
    denominator = (1.0 - time).clamp_min(time_eps).view(-1, 1, 1, 1)
    squared_error = ((prediction - target) / denominator).pow(2)
    if normalization == "mse":
        per_sample_loss = squared_error.flatten(1).mean(dim=1)
    elif normalization == "relative":
        error_energy = squared_error.flatten(1).mean(dim=1)
        target_energy = target.pow(2).flatten(1).mean(dim=1).clamp_min(norm_eps)
        per_sample_loss = error_energy / target_energy
    else:
        raise ValueError("flow loss normalization must be 'mse' or 'relative'")
    if sample_weights is None:
        return per_sample_loss.mean()
    sample_weights = sample_weights.to(
        device=per_sample_loss.device, dtype=per_sample_loss.dtype
    ).flatten()
    if sample_weights.numel() != per_sample_loss.numel():
        raise ValueError("flow loss requires one weight per sample")
    return (per_sample_loss * sample_weights).sum() / sample_weights.sum()


class LGS(nn.Module):
    def __init__(self, layers=4, embed_dim=1024, num_heads=8, ff_hidden_dim=512, d_vae=16, dropout=0.05,
                 pyramid_loss_weights=(1.0, 1.0, 1.0, 1.0), loss_normalization="mse"):
        super().__init__()
        self.lgs_pred = PFFT(
            layers=layers,
            embed_dim=embed_dim,
            num_heads=num_heads,
            ff_hidden_dim=ff_hidden_dim,
            d_vae=d_vae,
            dropout=dropout,
        )
        self.d_vae = d_vae
        if len(pyramid_loss_weights) != 4 or any(
            float(weight) <= 0 for weight in pyramid_loss_weights
        ):
            raise ValueError("pyramid loss requires four positive weights")
        self.pyramid_loss_weights = tuple(
            float(weight) for weight in pyramid_loss_weights
        )
        if loss_normalization not in ("mse", "relative"):
            raise ValueError("flow loss normalization must be 'mse' or 'relative'")
        self.loss_normalization = loss_normalization


    def forward(self, z04, z03, z02, z01, z00,
                k3, k2, k1, k0, t3, t2, t1, t0,
                sample_weights=None):
        # PFFT, pyramidal step (inputs are already latents).
        z04, z03, z02, z01, z00 = z04.detach(), z03.detach(), z02.detach(), z01.detach(), z00.detach()
        z4 = F.avg_pool2d(z04, 8)
        z3_, z3 = F.avg_pool2d(z03, 8), F.avg_pool2d(z03, 4)
        z2_, z2 = F.avg_pool2d(z02, 4), F.avg_pool2d(z02, 2)
        z1_, z1 = F.avg_pool2d(z01, 2), z01
        z0_ = z00

        # k=1: full intensity noise; k=0: bridge setting.
        k3_, k2_, k1_, k0_ = (1-t3)*k3, (1-t2)*k2, (1-t1)*k1, (1-t0)*k0
        k3_, k2_, k1_, k0_ = k3_.unsqueeze(-1).unsqueeze(-1), k2_.unsqueeze(-1).unsqueeze(-1), k1_.unsqueeze(-1).unsqueeze(-1), k0_.unsqueeze(-1).unsqueeze(-1)
        
        n3 = torch.randn_like(z4)
        z3i = z4+t3.unsqueeze(-1).unsqueeze(-1)*(z3_-z4)-k3_*(z4-n3)
        # v3 = z3_ - z3i
        n2 = torch.randn_like(z3)
        z2i = z3+t2.unsqueeze(-1).unsqueeze(-1)*(z2_-z3)-k2_*(z3-n2)
        # v2 = z2_ - z2i
        n1 = torch.randn_like(z2)
        z1i = z2+t1.unsqueeze(-1).unsqueeze(-1)*(z1_-z2)-k1_*(z2-n1)
        # v1 = z1_ - z1i
        n0 = torch.randn_like(z1)
        z0i = z1+t0.unsqueeze(-1).unsqueeze(-1)*(z0_-z1)-k0_*(z1-n0)
        # v0 = z0_ - z0i

        # x-pred + v-loss (JiT)
        p3, p2, p1, p0 = self.lgs_pred(z3i, z2i, z1i, z0i,
                                      t3, t2, t1, t0)
        # we can clip the 1-t above 0.05, because later in real adoption, we will use 20 steps at maximum.
        losses = (
            flow_target_loss(
                p3, z3_, t3, self.loss_normalization,
                sample_weights=sample_weights,
            ),
            flow_target_loss(
                p2, z2_, t2, self.loss_normalization,
                sample_weights=sample_weights,
            ),
            flow_target_loss(
                p1, z1_, t1, self.loss_normalization,
                sample_weights=sample_weights,
            ),
            flow_target_loss(
                p0, z0_, t0, self.loss_normalization,
                sample_weights=sample_weights,
            ),
        )
        loss_pred = sum(
            weight * value
            for weight, value in zip(self.pyramid_loss_weights, losses)
        )

        return loss_pred

# w/o pyramidal reduction
class LGS_A1(nn.Module):
    def __init__(self, layers=4, embed_dim=1024, num_heads=8, ff_hidden_dim=512, d_vae=16, dropout=0.05):
        super().__init__()
        self.lgs_pred = FFT(layers=layers, embed_dim=embed_dim, num_heads=num_heads, ff_hidden_dim=ff_hidden_dim, d_vae=d_vae, dropout=dropout)
        self.d_vae = d_vae


    def forward(self, z4, z3, z2, z1, z0,
                k3, k2, k1, k0, t3, t2, t1, t0):
        # FFT, w/o pyramidal step (inputs are already latents).
        z4, z3, z2, z1, z0 = z4.detach(), z3.detach(), z2.detach(), z1.detach(), z0.detach()
        

        # k=1: full intensity noise; k=0: bridge setting.
        k3_, k2_, k1_, k0_ = (1-t3)*k3, (1-t2)*k2, (1-t1)*k1, (1-t0)*k0
        k3_, k2_, k1_, k0_ = k3_.unsqueeze(-1).unsqueeze(-1), k2_.unsqueeze(-1).unsqueeze(-1), k1_.unsqueeze(-1).unsqueeze(-1), k0_.unsqueeze(-1).unsqueeze(-1)
        
        n3 = torch.randn_like(z4)
        z3i = z4+t3.unsqueeze(-1).unsqueeze(-1)*(z3-z4)-k3_*(z4-n3)
        # v3 = z3_ - z3i
        n2 = torch.randn_like(z3)
        z2i = z3+t2.unsqueeze(-1).unsqueeze(-1)*(z2-z3)-k2_*(z3-n2)
        # v2 = z2_ - z2i
        n1 = torch.randn_like(z2)
        z1i = z2+t1.unsqueeze(-1).unsqueeze(-1)*(z1-z2)-k1_*(z2-n1)
        # v1 = z1_ - z1i
        n0 = torch.randn_like(z1)
        z0i = z1+t0.unsqueeze(-1).unsqueeze(-1)*(z0-z1)-k0_*(z1-n0)
        # v0 = z0_ - z0i

        # x-pred + v-loss (JiT)
        p3, p2, p1, p0 = self.lgs_pred(z3i, z2i, z1i, z0i,
                                      t3, t2, t1, t0)
        # we can clip the 1-t above 0.05, because later in real adoption, we will use 20 steps at maximum.
        def scaled_mse(p, z, t, eps=0.05):
            den = (1.0 - t).clamp_min(eps).view(-1, 1, 1, 1)  # [b,1,1,1]
            return ((p - z) / den).pow(2).mean()

        loss_pred = (
            scaled_mse(p3, z3, t3) +
            scaled_mse(p2, z2, t2) +
            scaled_mse(p1, z1, t1) +
            scaled_mse(p0, z0, t0)
        )

        return loss_pred

# w/o context filtering
class LGS_A2(nn.Module):
    def __init__(self, layers=4, embed_dim=1024, num_heads=8, ff_hidden_dim=512, d_vae=16, dropout=0.05):
        super().__init__()
        self.lgs_pred = FlowT(layers=layers, embed_dim=embed_dim, num_heads=num_heads, ff_hidden_dim=ff_hidden_dim, d_vae=d_vae, dropout=dropout)
        self.d_vae = d_vae


    def forward(self, z4, z3, z2, z1, z0,
                k3, k2, k1, k0, t3, t2, t1, t0):
        # FlowT, w/o pyramidal step (inputs are already latents).
        z4, z3, z2, z1, z0 = z4.detach(), z3.detach(), z2.detach(), z1.detach(), z0.detach()

        # k=1: full intensity noise; k=0: bridge setting.
        k3_, k2_, k1_, k0_ = (1-t3)*k3, (1-t2)*k2, (1-t1)*k1, (1-t0)*k0
        k3_, k2_, k1_, k0_ = k3_.unsqueeze(-1).unsqueeze(-1), k2_.unsqueeze(-1).unsqueeze(-1), k1_.unsqueeze(-1).unsqueeze(-1), k0_.unsqueeze(-1).unsqueeze(-1)
        
        n3 = torch.randn_like(z4)
        z3i = z4+t3.unsqueeze(-1).unsqueeze(-1)*(z3-z4)-k3_*(z4-n3)
        # v3 = z3_ - z3i
        n2 = torch.randn_like(z3)
        z2i = z3+t2.unsqueeze(-1).unsqueeze(-1)*(z2-z3)-k2_*(z3-n2)
        # v2 = z2_ - z2i
        n1 = torch.randn_like(z2)
        z1i = z2+t1.unsqueeze(-1).unsqueeze(-1)*(z1-z2)-k1_*(z2-n1)
        # v1 = z1_ - z1i
        n0 = torch.randn_like(z1)
        z0i = z1+t0.unsqueeze(-1).unsqueeze(-1)*(z0-z1)-k0_*(z1-n0)
        # v0 = z0_ - z0i

        # x-pred + v-loss (JiT)
        p3, p2, p1, p0 = self.lgs_pred(z3i, z2i, z1i, z0i,
                                      t3, t2, t1, t0)
        # we can clip the 1-t above 0.05, because later in real adoption, we will use 20 steps at maximum.
        def scaled_mse(p, z, t, eps=0.05):
            den = (1.0 - t).clamp_min(eps).view(-1, 1, 1, 1)  # [b,1,1,1]
            return ((p - z) / den).pow(2).mean()

        loss_pred = (
            scaled_mse(p3, z3, t3) +
            scaled_mse(p2, z2, t2) +
            scaled_mse(p1, z1, t1) +
            scaled_mse(p0, z0, t0)
        )

        return loss_pred

# w/o noise label
class LGS_A3(nn.Module):
    def __init__(self, layers=4, embed_dim=1024, num_heads=8, ff_hidden_dim=512, d_vae=16, dropout=0.05):
        super().__init__()
        # we can keep using FlowT.
        self.lgs_pred = FlowT(layers=layers, embed_dim=embed_dim, num_heads=num_heads, ff_hidden_dim=ff_hidden_dim, d_vae=d_vae, dropout=dropout)
        self.d_vae = d_vae


    def forward(self, z4, z3, z2, z1, z0,
                k3, k2, k1, k0, t3, t2, t1, t0):
        # FlowT, w/o pyramidal step (inputs are already latents).
        z4, z3, z2, z1, z0 = z4.detach(), z3.detach(), z2.detach(), z1.detach(), z0.detach()
        

        # k=1: full intensity noise; k=0: bridge setting.
        # we set all k=0
        # k3_, k2_, k1_, k0_ = (1-t3)*k3, (1-t2)*k2, (1-t1)*k1, (1-t0)*k0
        # k3_, k2_, k1_, k0_ = k3_.unsqueeze(-1).unsqueeze(-1), k2_.unsqueeze(-1).unsqueeze(-1), k1_.unsqueeze(-1).unsqueeze(-1), k0_.unsqueeze(-1).unsqueeze(-1)
        
        n3 = torch.randn_like(z4)
        z3i = z4+t3.unsqueeze(-1).unsqueeze(-1)*(z3-z4)
        # v3 = z3_ - z3i
        n2 = torch.randn_like(z3)
        z2i = z3+t2.unsqueeze(-1).unsqueeze(-1)*(z2-z3)
        # v2 = z2_ - z2i
        n1 = torch.randn_like(z2)
        z1i = z2+t1.unsqueeze(-1).unsqueeze(-1)*(z1-z2)
        # v1 = z1_ - z1i
        n0 = torch.randn_like(z1)
        z0i = z1+t0.unsqueeze(-1).unsqueeze(-1)*(z0-z1)
        # v0 = z0_ - z0i

        # x-pred + v-loss (JiT)
        p3, p2, p1, p0 = self.lgs_pred(z3i, z2i, z1i, z0i,
                                      t3, t2, t1, t0)
        # we can clip the 1-t above 0.05, because later in real adoption, we will use 20 steps at maximum.
        def scaled_mse(p, z, t, eps=0.05):
            den = (1.0 - t).clamp_min(eps).view(-1, 1, 1, 1)  # [b,1,1,1]
            return ((p - z) / den).pow(2).mean()

        loss_pred = (
            scaled_mse(p3, z3, t3) +
            scaled_mse(p2, z2, t2) +
            scaled_mse(p1, z1, t1) +
            scaled_mse(p0, z0, t0)
        )

        return loss_pred

# w/o forcing coverage
class LGS_A4(nn.Module):
    def __init__(self, layers=4, embed_dim=1024, num_heads=8, ff_hidden_dim=512, d_vae=16, dropout=0.05):
        super().__init__()
        self.lgs_pred = StagFlowT(layers=layers, embed_dim=embed_dim, num_heads=num_heads, ff_hidden_dim=ff_hidden_dim, d_vae=d_vae, dropout=dropout)
        self.d_vae = d_vae


    def forward(self, z4, z3, z2, z1, z0,
                k3, k2, k1, k0, t3, t2, t1, t0):
        # StagFlowT, w/o pyramidal step (inputs are already latents).
        z4, z3, z2, z1, z0 = z4.detach(), z3.detach(), z2.detach(), z1.detach(), z0.detach()

        # k=1: full intensity noise; k=0: bridge setting.
        # we set all k=0
        # k3_, k2_, k1_, k0_ = (1-t3)*k3, (1-t2)*k2, (1-t1)*k1, (1-t0)*k0
        # k3_, k2_, k1_, k0_ = k3_.unsqueeze(-1).unsqueeze(-1), k2_.unsqueeze(-1).unsqueeze(-1), k1_.unsqueeze(-1).unsqueeze(-1), k0_.unsqueeze(-1).unsqueeze(-1)
        
        n0 = torch.randn_like(z1)
        z0i = z1+t0.unsqueeze(-1).unsqueeze(-1)*(z0-z1)

        # x-pred + v-loss (JiT)
        p0 = self.lgs_pred(z4, z3, z2, z1, z0i, t0)
        # we can clip the 1-t above 0.05, because later in real adoption, we will use 20 steps at maximum.
        def scaled_mse(p, z, t, eps=0.05):
            den = (1.0 - t).clamp_min(eps).view(-1, 1, 1, 1)  # [b,1,1,1]
            return ((p - z) / den).pow(2).mean()

        loss_pred = scaled_mse(p0, z0, t0)

        return loss_pred

# Single-component ablation: w/o context only (keep pyramids, k, generative)
class PFlowT(nn.Module):
    def __init__(self, layers = 4, embed_dim=1024, num_heads=8, ff_hidden_dim=512, d_vae=8, dropout=0.05):
        super().__init__()
        self.layers = layers
        self.embed_dim = embed_dim
        self.in_proj = nn.Conv2d(d_vae, embed_dim, kernel_size=1, bias=False)
        self.out_proj = nn.Linear(embed_dim, d_vae, bias=False)

        self.time_mlp = SwiGLU(embed_dim, ff_hidden_dim)

        resolution = [16, 8, 4, 2, 32, 64]
        s_div_term = torch.exp(torch.arange(0, self.embed_dim, 2) *
                            -(math.log(10000.0) / self.embed_dim))

        for i, res in enumerate(resolution):
            centers = torch.linspace(0, 1, res+1)
            pos_x, pos_y = ((centers[:-1]+centers[1:])/2).unsqueeze(0), ((centers[:-1]+centers[1:])/2).unsqueeze(1)
            pos_X, pos_Y = pos_x.unsqueeze(-1) * s_div_term, pos_y.unsqueeze(-1) * s_div_term
            pos_embed_temp = torch.cat([torch.sin(pos_X), torch.cos(pos_X)], dim=-1) + torch.cat([torch.sin(pos_Y), torch.cos(pos_Y)], dim=-1)
            self.register_buffer(f"s_pos{i}", pos_embed_temp.reshape(-1, embed_dim))

        self.register_buffer('s_div_term', s_div_term)

        self.self_attn = nn.ModuleList([FlashMHA(embed_dim, num_heads, dropout=dropout, use_flash_attn=True) for _ in range(layers)])
        self.cross_attn = FlashMHA(embed_dim, num_heads, dropout=dropout, cross_attn=True, use_flash_attn=True)
        self.ada_rms_norm_1 = nn.ModuleList([AdaRMSNorm(embed_dim) for _ in range(layers)])
        self.ada_rms_norm_2 = nn.ModuleList([AdaRMSNorm(embed_dim) for _ in range(layers)])
        self.pre_norm = RMSNorm(embed_dim)
        self.final_field_norm = RMSNorm(embed_dim)
        self.swiglu = nn.ModuleList([SwiGLU(embed_dim, ff_hidden_dim) for _ in range(layers)])
        self.dropout = nn.Dropout(dropout)


    def add_pos(self, z3, z2, z1, z0):
        b = z3.shape[0]
        pos3 = self.s_pos3.unsqueeze(0).repeat(b, 1, 1)
        pos2 = self.s_pos2.unsqueeze(0).repeat(b, 1, 1)
        pos1 = self.s_pos1.unsqueeze(0).repeat(b, 1, 1)
        pos0 = self.s_pos0.unsqueeze(0).repeat(b, 1, 1)
        return z3+pos3, z2+pos2, z1+pos1, z0+pos0

    def add_time(self, time):
        time = time.unsqueeze(-1) * self.s_div_term
        time_embed = torch.cat([torch.sin(time), torch.cos(time)], dim=-1)
        return time_embed

    def time_embedding(self, t3, t2, t1, t0):
        time3_embed = self.time_mlp(self.add_time(t3))
        time2_embed = self.time_mlp(self.add_time(t2))
        time1_embed = self.time_mlp(self.add_time(t1))
        time_embed = self.time_mlp(self.add_time(t0))
        return time3_embed, time2_embed, time1_embed, time_embed

    def forward_unit(self, s_embed, s_context, time_embed):
        # cross-attention from previous resolutions (replaces GRU context)
        s_embed = self.pre_norm(s_embed)
        if s_context is not None:
            s_context = self.pre_norm(s_context)
            ctx = self.cross_attn(s_embed, x_kv=s_context)
            s_embed = s_embed + ctx

        # self-attention + FF conditioned on time
        cond = time_embed
        for layer in range(self.layers):
            s_norm, ada_scale = self.ada_rms_norm_1[layer](s_embed, cond)
            self_attn = (1+ada_scale) * self.self_attn[layer](s_norm)
            s_embed = s_embed + self_attn

            s_norm, ada_scale = self.ada_rms_norm_2[layer](s_embed, cond)
            ff_out = (1+ada_scale) * self.swiglu[layer](s_norm)
            s_embed = s_embed + self.dropout(ff_out)

        return s_embed

    def out_proj_parallel(self, s3_embed, s2_embed, s1_embed, s_embed):
        b = s3_embed.shape[0]
        p3 = self.out_proj(s3_embed).permute(0,2,1).view(b, -1, 2, 2)
        p2 = self.out_proj(s2_embed).permute(0,2,1).view(b, -1, 4, 4)
        p1 = self.out_proj(s1_embed).permute(0,2,1).view(b, -1, 8, 8)
        p0 = self.out_proj(s_embed).permute(0,2,1).view(b, -1, 16, 16)
        return p3, p2, p1, p0

    def forward(self, z3, z2, z1, z0,
                t3, t2, t1, t0):

        b, _ = t3.shape
        z3, z2, z1, z0 = self.in_proj(z3), self.in_proj(z2), self.in_proj(z1), self.in_proj(z0)
        z3, z2, z1, z0 = z3.flatten(2).transpose(1, 2), z2.flatten(2).transpose(1, 2), z1.flatten(2).transpose(1, 2), z0.flatten(2).transpose(1, 2)
        s3_embed, s2_embed, s1_embed, s_embed = self.add_pos(z3, z2, z1, z0)

        time3_embed, time2_embed, time1_embed, time_embed = self.time_embedding(t3, t2, t1, t0)

        s3_embed = self.forward_unit(s3_embed, None, time3_embed)
        s2_embed = self.forward_unit(s2_embed, s3_embed, time2_embed)
        s1_embed = self.forward_unit(s1_embed, torch.cat([s3_embed, s2_embed], dim=1), time1_embed)
        s_embed = self.forward_unit(s_embed, torch.cat([s3_embed, s2_embed, s1_embed], dim=1), time_embed)

        s3_embed, s2_embed, s1_embed, s_embed = self.final_field_norm(s3_embed), self.final_field_norm(s2_embed), self.final_field_norm(s1_embed), self.final_field_norm(s_embed)

        p3, p2, p1, p0 = self.out_proj_parallel(s3_embed, s2_embed, s1_embed, s_embed)

        return p3, p2, p1, p0

# Single-component ablation: w/o generative only (keep pyramids, context, k)
class StagPFFT(nn.Module):
    def __init__(self, layers = 4, embed_dim=1024, num_heads=8, ff_hidden_dim=512, d_vae=8, dropout=0.05):
        super().__init__()
        self.layers = layers
        self.embed_dim = embed_dim
        self.in_proj = nn.Conv2d(d_vae, embed_dim, kernel_size=1, bias=False)
        self.out_proj = nn.Linear(embed_dim, d_vae, bias=False)

        resolution = [16, 8, 4, 2, 32, 64]
        s_div_term = torch.exp(torch.arange(0, self.embed_dim, 2) *
                            -(math.log(10000.0) / self.embed_dim))

        for i, res in enumerate(resolution):
            centers = torch.linspace(0, 1, res+1)
            pos_x, pos_y = ((centers[:-1]+centers[1:])/2).unsqueeze(0), ((centers[:-1]+centers[1:])/2).unsqueeze(1)
            pos_X, pos_Y = pos_x.unsqueeze(-1) * s_div_term, pos_y.unsqueeze(-1) * s_div_term
            pos_embed_temp = torch.cat([torch.sin(pos_X), torch.cos(pos_X)], dim=-1) + torch.cat([torch.sin(pos_Y), torch.cos(pos_Y)], dim=-1)
            self.register_buffer(f"s_pos{i}", pos_embed_temp.reshape(-1, embed_dim))

        self.register_buffer('s_div_term', s_div_term)

        self.self_attn = nn.ModuleList([FlashMHA(embed_dim, num_heads, dropout=dropout, use_flash_attn=True) for _ in range(layers)])
        self.cross_attn = FlashMHA(embed_dim, num_heads, dropout=dropout, cross_attn=True, use_flash_attn=True)
        self.ada_rms_norm_1 = nn.ModuleList([AdaRMSNorm(embed_dim) for _ in range(layers)])
        self.ada_rms_norm_2 = nn.ModuleList([AdaRMSNorm(embed_dim) for _ in range(layers)])
        self.pre_norm = RMSNorm(embed_dim)
        self.Wr = nn.Linear(embed_dim*2, embed_dim)
        self.Wu = nn.Linear(embed_dim*2, embed_dim)
        self.Wh = nn.Linear(embed_dim*2, embed_dim)
        self.final_field_norm = RMSNorm(embed_dim)
        self.swiglu = nn.ModuleList([SwiGLU(embed_dim, ff_hidden_dim) for _ in range(layers)])
        self.dropout = nn.Dropout(dropout)


    def add_pos(self, z3, z2, z1, z0):
        b = z3.shape[0]
        pos3 = self.s_pos3.unsqueeze(0).repeat(b, 1, 1)
        pos2 = self.s_pos2.unsqueeze(0).repeat(b, 1, 1)
        pos1 = self.s_pos1.unsqueeze(0).repeat(b, 1, 1)
        pos0 = self.s_pos0.unsqueeze(0).repeat(b, 1, 1)
        return z3+pos3, z2+pos2, z1+pos1, z0+pos0

    def forward_unit(self, s_embed, z):
        # conditioned on context z only (no time — non-generative)
        cond = z
        for layer in range(self.layers):
            s_norm, ada_scale = self.ada_rms_norm_1[layer](s_embed, cond)
            self_attn = (1+ada_scale) * self.self_attn[layer](s_norm)
            s_embed = s_embed + self_attn

            s_norm, ada_scale = self.ada_rms_norm_2[layer](s_embed, cond)
            ff_out = (1+ada_scale) * self.swiglu[layer](s_norm)
            s_embed = s_embed + self.dropout(ff_out)

        # GRU update z
        z = self.pre_norm(z)
        ctx = self.cross_attn(z, x_kv=s_embed)
        cat = torch.cat([z, ctx], dim=-1)
        r = torch.sigmoid(self.Wr(cat))
        u = torch.sigmoid(self.Wu(cat))
        h_tilde = torch.tanh(self.Wh(torch.cat([r*z, ctx], dim=-1)))
        z = (1-u)*z + u*h_tilde

        return s_embed, z

    def out_proj_parallel(self, s3_embed, s2_embed, s1_embed, s_embed):
        b = s3_embed.shape[0]
        p3 = self.out_proj(s3_embed).permute(0,2,1).view(b, -1, 2, 2)
        p2 = self.out_proj(s2_embed).permute(0,2,1).view(b, -1, 4, 4)
        p1 = self.out_proj(s1_embed).permute(0,2,1).view(b, -1, 8, 8)
        p0 = self.out_proj(s_embed).permute(0,2,1).view(b, -1, 16, 16)
        return p3, p2, p1, p0

    def forward(self, z3, z2, z1, z0):

        b = z3.shape[0]
        z3, z2, z1, z0 = self.in_proj(z3), self.in_proj(z2), self.in_proj(z1), self.in_proj(z0)
        z3, z2, z1, z0 = z3.flatten(2).transpose(1, 2), z2.flatten(2).transpose(1, 2), z1.flatten(2).transpose(1, 2), z0.flatten(2).transpose(1, 2)
        s3_embed, s2_embed, s1_embed, s_embed = self.add_pos(z3, z2, z1, z0)

        z = torch.ones(b, 1, self.embed_dim, device=z3.device)

        s3_embed, z = self.forward_unit(s3_embed, z)
        s2_embed, z = self.forward_unit(s2_embed, z)
        s1_embed, z = self.forward_unit(s1_embed, z)
        s_embed, z = self.forward_unit(s_embed, z)

        s3_embed, s2_embed, s1_embed, s_embed = self.final_field_norm(s3_embed), self.final_field_norm(s2_embed), self.final_field_norm(s1_embed), self.final_field_norm(s_embed)

        p3, p2, p1, p0 = self.out_proj_parallel(s3_embed, s2_embed, s1_embed, s_embed)

        return p3, p2, p1, p0

# Single-component ablation: w/o context only
class LGS_A2S(nn.Module):
    def __init__(self, layers=4, embed_dim=1024, num_heads=8, ff_hidden_dim=512, d_vae=16, dropout=0.05):
        super().__init__()
        self.lgs_pred = PFlowT(
            layers=layers, embed_dim=embed_dim, num_heads=num_heads,
            ff_hidden_dim=ff_hidden_dim, d_vae=d_vae, dropout=dropout,
        )
        self.d_vae = d_vae

    def forward(self, z04, z03, z02, z01, z00,
                k3, k2, k1, k0, t3, t2, t1, t0):
        # PFlowT, pyramidal step (inputs are already latents).
        z04, z03, z02, z01, z00 = z04.detach(), z03.detach(), z02.detach(), z01.detach(), z00.detach()
        z4 = F.avg_pool2d(z04, 8)
        z3_, z3 = F.avg_pool2d(z03, 8), F.avg_pool2d(z03, 4)
        z2_, z2 = F.avg_pool2d(z02, 4), F.avg_pool2d(z02, 2)
        z1_, z1 = F.avg_pool2d(z01, 2), z01
        z0_ = z00

        k3_, k2_, k1_, k0_ = (1-t3)*k3, (1-t2)*k2, (1-t1)*k1, (1-t0)*k0
        k3_, k2_, k1_, k0_ = k3_.unsqueeze(-1).unsqueeze(-1), k2_.unsqueeze(-1).unsqueeze(-1), k1_.unsqueeze(-1).unsqueeze(-1), k0_.unsqueeze(-1).unsqueeze(-1)

        n3 = torch.randn_like(z4)
        z3i = z4+t3.unsqueeze(-1).unsqueeze(-1)*(z3_-z4)-k3_*(z4-n3)
        n2 = torch.randn_like(z3)
        z2i = z3+t2.unsqueeze(-1).unsqueeze(-1)*(z2_-z3)-k2_*(z3-n2)
        n1 = torch.randn_like(z2)
        z1i = z2+t1.unsqueeze(-1).unsqueeze(-1)*(z1_-z2)-k1_*(z2-n1)
        n0 = torch.randn_like(z1)
        z0i = z1+t0.unsqueeze(-1).unsqueeze(-1)*(z0_-z1)-k0_*(z1-n0)

        p3, p2, p1, p0 = self.lgs_pred(z3i, z2i, z1i, z0i,
                                      t3, t2, t1, t0)

        def scaled_mse(p, z, t, eps=0.05):
            den = (1.0 - t).clamp_min(eps).view(-1, 1, 1, 1)
            return ((p - z) / den).pow(2).mean()

        loss_pred = (
            scaled_mse(p3, z3_, t3) +
            scaled_mse(p2, z2_, t2) +
            scaled_mse(p1, z1_, t1) +
            scaled_mse(p0, z0_, t0)
        )

        return loss_pred

# Single-component ablation: w/o generative only
class LGS_A4S(nn.Module):
    def __init__(self, layers=4, embed_dim=1024, num_heads=8, ff_hidden_dim=512, d_vae=16, dropout=0.05):
        super().__init__()
        self.lgs_pred = StagPFFT(
            layers=layers, embed_dim=embed_dim, num_heads=num_heads,
            ff_hidden_dim=ff_hidden_dim, d_vae=d_vae, dropout=dropout,
        )
        self.d_vae = d_vae

    def forward(self, z04, z03, z02, z01, z00,
                k3, k2, k1, k0, t3, t2, t1, t0):
        criterion = nn.MSELoss()

        z04, z03, z02, z01, z00 = z04.detach(), z03.detach(), z02.detach(), z01.detach(), z00.detach()
        z4 = F.avg_pool2d(z04, 8)
        z3_, z3 = F.avg_pool2d(z03, 8), F.avg_pool2d(z03, 4)
        z2_, z2 = F.avg_pool2d(z02, 4), F.avg_pool2d(z02, 2)
        z1_, z1 = F.avg_pool2d(z01, 2), z01
        z0_ = z00

        # no noising — feed source frames directly
        p3, p2, p1, p0 = self.lgs_pred(z4, z3, z2, z1)

        loss_pred = criterion(p3, z3_) + criterion(p2, z2_) + criterion(p1, z1_) + criterion(p0, z0_)

        return loss_pred

# w/o generative kernel
class LGS_A5(nn.Module):
    def __init__(self, layers=4, embed_dim=1024, num_heads=8, ff_hidden_dim=512, d_vae=16, dropout=0.05):
        super().__init__()
        self.lgs_pred = StagT(layers=layers, embed_dim=embed_dim, num_heads=num_heads, ff_hidden_dim=ff_hidden_dim, d_vae=d_vae, dropout=dropout)
        self.d_vae = d_vae


    def forward(self, z4, z3, z2, z1, z0,
                k3, k2, k1, k0, t3, t2, t1, t0): # 
        criterion = nn.MSELoss()

        # StagT, w/o pyramidal step (inputs are already latents).
        z4, z3, z2, z1, z0 = z4.detach(), z3.detach(), z2.detach(), z1.detach(), z0.detach()

        # x-loss (1-step)
        p3, p2, p1, p0 = self.lgs_pred(z4, z3, z2, z1)
        loss_pred = criterion(p3, z3) + criterion(p2, z2) + criterion(p1, z1) + criterion(p0, z0)

        return loss_pred

# w/o latent space - input: fixed at [b,3*4,128,128]; output: fixed at [b,3,128,128].
class LGS_A6_CNextUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, base_channels=312):
        super().__init__()
        self.lgs_pred = CNextUNet(in_channels=in_channels, out_channels=out_channels, base_channels=base_channels)

    def forward(self, sample4, sample3, sample2, sample1, sample0, 
                k3, k2, k1, k0, t3, t2, t1, t0): # 
        criterion = nn.MSELoss()
        l2_criterion = L2RELoss()
        vrmse_criterion = VRMSELoss()

        # x-loss (1-step)
        p0 = self.lgs_pred(sample4, sample3, sample2, sample1)
        loss_pred = criterion(p0, sample0)

        loss_x0_l2, loss_x0_vrmse = l2_criterion(p0, sample0), vrmse_criterion(p0, sample0)

        return loss_pred, loss_x0_l2, loss_x0_vrmse


class LGS_A6_AFNO(nn.Module):
    def __init__(self, layers=16, embed_dim=3136, in_channels=3, out_channels=3,
                 n_blocks=8, modes=32, mlp_ratio=1.0, act="gelu"):
        super().__init__()
        self.lgs_pred = AFNO(
            layers=layers,
            embed_dim=embed_dim,
            in_channels=in_channels,
            out_channels=out_channels,
            n_blocks=n_blocks,
            modes=modes,
            mlp_ratio=mlp_ratio,
            act=act,
        )

    def forward(self, sample4, sample3, sample2, sample1, sample0,
                k3, k2, k1, k0, t3, t2, t1, t0): # 
        criterion = nn.MSELoss()
        l2_criterion = L2RELoss()
        vrmse_criterion = VRMSELoss()

        p0 = self.lgs_pred(sample4, sample3, sample2, sample1)
        loss_pred = criterion(p0, sample0)

        loss_x0_l2, loss_x0_vrmse = l2_criterion(p0, sample0), vrmse_criterion(p0, sample0)

        return loss_pred, loss_x0_l2, loss_x0_vrmse


class LGS_A6_DPOT(nn.Module):
    def __init__(self, layers=16, embed_dim=2688, in_channels=3, out_channels=3, img_size=128, patch_size=8,
                 n_blocks=4, out_layer_dim=64, mlp_ratio=1.0, modes=32, normalize=False,
                 act="gelu", time_agg="exp_mlp"):
        super().__init__()
        self.lgs_pred = DPOT(
            layers=layers,
            embed_dim=embed_dim,
            in_channels=in_channels,
            out_channels=out_channels,
            img_size=img_size,
            patch_size=patch_size,
            n_blocks=n_blocks,
            out_layer_dim=out_layer_dim,
            mlp_ratio=mlp_ratio,
            modes=modes,
            normalize=normalize,
            act=act,
            time_agg=time_agg,
        )

    def forward(self, sample4, sample3, sample2, sample1, sample0,
                k3, k2, k1, k0, t3, t2, t1, t0): # 
        criterion = nn.MSELoss()
        l2_criterion = L2RELoss()
        vrmse_criterion = VRMSELoss()

        p0 = self.lgs_pred(sample4, sample3, sample2, sample1)
        loss_pred = criterion(p0, sample0)

        loss_x0_l2, loss_x0_vrmse = l2_criterion(p0, sample0), vrmse_criterion(p0, sample0)

        return loss_pred, loss_x0_l2, loss_x0_vrmse


###############################################################################
# DiffusionPDE — SongUNet (DDPM++) with EDM preconditioning
###############################################################################

def _gn(ch):
    """GroupNorm with the largest valid group count <= 32."""
    for g in [32, 16, 8, 4, 2, 1]:
        if ch % g == 0:
            return nn.GroupNorm(g, ch)
    return nn.GroupNorm(1, ch)


class DiffPDE_PositionalEmbedding(nn.Module):
    """Sinusoidal positional embedding for noise level (DDPM++ / EDM)."""
    def __init__(self, num_channels, max_positions=10000, endpoint=True):
        super().__init__()
        self.num_channels = num_channels
        self.max_positions = max_positions
        self.endpoint = endpoint

    def forward(self, x):
        freqs = torch.arange(0, self.num_channels // 2, device=x.device, dtype=torch.float32)
        freqs = freqs / (self.num_channels // 2 - (1 if self.endpoint else 0))
        freqs = (1 / self.max_positions) ** freqs
        x = x.to(torch.float32).unsqueeze(1) * freqs.unsqueeze(0)
        x = torch.cat([x.cos(), x.sin()], dim=-1)
        return x


class DiffPDE_ResBlock(nn.Module):
    """Residual block with additive time conditioning (DDPM++ / SongUNet style)."""
    def __init__(self, in_ch, out_ch, emb_channels, dropout=0.1, skip_scale=0.5**0.5):
        super().__init__()
        self.norm0 = _gn(in_ch)
        self.conv0 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.affine = nn.Linear(emb_channels, out_ch)
        self.norm1 = _gn(out_ch)
        self.conv1 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        nn.init.zeros_(self.conv1.weight)
        nn.init.zeros_(self.conv1.bias)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.dropout = dropout
        self.skip_scale = skip_scale

    def forward(self, x, emb):
        h = self.conv0(F.silu(self.norm0(x)))
        h = h + self.affine(emb).unsqueeze(-1).unsqueeze(-1)
        h = self.conv1(F.dropout(F.silu(self.norm1(h)), p=self.dropout, training=self.training))
        return (h + self.skip(x)) * self.skip_scale


class DiffPDE_AttnBlock(nn.Module):
    """Self-attention block with skip-connection scaling."""
    def __init__(self, channels, channels_per_head=64, skip_scale=0.5**0.5):
        super().__init__()
        nh = max(1, channels // channels_per_head)
        while channels % nh != 0 and nh > 1:
            nh -= 1
        self.num_heads = nh
        self.norm = _gn(channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.skip_scale = skip_scale

    def forward(self, x):
        B, C, H, W = x.shape
        nh = self.num_heads
        hd = C // nh
        qkv = self.qkv(self.norm(x)).reshape(B, nh, 3, hd, H * W).permute(2, 0, 1, 4, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.permute(0, 1, 3, 2).reshape(B, C, H, W)
        return (x + self.proj(out)) * self.skip_scale


class DiffPDE_ResAttnBlock(nn.Module):
    """Combined residual + optional attention block."""
    def __init__(self, in_ch, out_ch, emb_channels, dropout=0.1, attention=False,
                 skip_scale=0.5**0.5):
        super().__init__()
        self.res = DiffPDE_ResBlock(in_ch, out_ch, emb_channels, dropout, skip_scale)
        self.attn = DiffPDE_AttnBlock(out_ch, skip_scale=skip_scale) if attention else nn.Identity()

    def forward(self, x, emb):
        return self.attn(self.res(x, emb))


class DiffPDE_UNet(nn.Module):
    """SongUNet (DDPM++) from DiffusionPDE with timestep conditioning.
    Conditions on 4 input frames concatenated with noisy target.
    """
    def __init__(self, in_channels=3, out_channels=3, model_channels=128,
                 channel_mult=(1, 2, 2, 2), channel_mult_emb=4, num_blocks=4,
                 attn_resolutions=(16,), dropout=0.1, img_resolution=128):
        super().__init__()
        self.num_levels = len(channel_mult)
        self.num_blocks = num_blocks
        channels = [model_channels * m for m in channel_mult]
        emb_channels = model_channels * channel_mult_emb
        skip_scale = 0.5 ** 0.5

        # Timestep embedding: noise_level → positional → MLP
        self.map_noise = DiffPDE_PositionalEmbedding(model_channels)
        self.map_layer0 = nn.Linear(model_channels, emb_channels)
        self.map_layer1 = nn.Linear(emb_channels, emb_channels)

        # Input: 4 conditioning frames + 1 noisy target
        self.conv_in = nn.Conv2d(in_channels * 5, channels[0], 3, padding=1)

        # Encoder
        ch = channels[0]
        enc_ch_list = [ch]
        self.enc_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        for level in range(self.num_levels):
            ch_out = channels[level]
            res = img_resolution >> level
            for _ in range(num_blocks):
                attn = (res in attn_resolutions)
                self.enc_blocks.append(
                    DiffPDE_ResAttnBlock(ch, ch_out, emb_channels, dropout, attn, skip_scale))
                ch = ch_out
                enc_ch_list.append(ch)
            if level < self.num_levels - 1:
                self.downsamples.append(nn.Conv2d(ch, ch, 4, stride=2, padding=1))
                enc_ch_list.append(ch)

        # Bottleneck
        self.mid_block1 = DiffPDE_ResAttnBlock(
            ch, ch, emb_channels, dropout, attention=True, skip_scale=skip_scale)
        self.mid_block2 = DiffPDE_ResAttnBlock(
            ch, ch, emb_channels, dropout, attention=False, skip_scale=skip_scale)

        # Decoder
        self.dec_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()

        for level in reversed(range(self.num_levels)):
            ch_out = channels[level]
            res = img_resolution >> level
            for i in range(num_blocks + 1):
                skip_ch = enc_ch_list.pop()
                attn = (i == num_blocks and res in attn_resolutions)
                self.dec_blocks.append(
                    DiffPDE_ResAttnBlock(ch + skip_ch, ch_out, emb_channels, dropout, attn, skip_scale))
                ch = ch_out
            if level > 0:
                self.upsamples.append(nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1))

        # Output
        self.norm_out = _gn(ch)
        self.conv_out = nn.Conv2d(ch, out_channels, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, x_cond, x_noisy, c_noise):
        """
        x_cond:  [B, 4*C, H, W] conditioning frames concatenated
        x_noisy: [B, C, H, W]   noisy target frame (pre-scaled by c_in)
        c_noise: [B]             noise-level embedding input (ln(sigma)/4)
        """
        # Timestep embedding
        emb = self.map_noise(c_noise)
        emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape)  # swap sin/cos
        emb = F.silu(self.map_layer0(emb))
        emb = F.silu(self.map_layer1(emb))

        x = torch.cat([x_cond, x_noisy], dim=1)
        x = self.conv_in(x)
        skips = [x]

        # Encoder
        block_idx = 0
        for level in range(self.num_levels):
            for _ in range(self.num_blocks):
                x = self.enc_blocks[block_idx](x, emb)
                skips.append(x)
                block_idx += 1
            if level < self.num_levels - 1:
                x = self.downsamples[level](x)
                skips.append(x)

        # Bottleneck
        x = self.mid_block1(x, emb)
        x = self.mid_block2(x, emb)

        # Decoder
        block_idx = 0
        up_idx = 0
        for level in reversed(range(self.num_levels)):
            for _ in range(self.num_blocks + 1):
                x = torch.cat([x, skips.pop()], dim=1)
                x = self.dec_blocks[block_idx](x, emb)
                block_idx += 1
            if level > 0:
                x = self.upsamples[up_idx](x)
                up_idx += 1

        x = self.conv_out(F.silu(self.norm_out(x)))
        return x


class LGS_A6_DiffPDE(nn.Module):
    """DiffusionPDE baseline with EDM preconditioning for next-frame prediction.

    Training: samples sigma ~ log-normal, noises target, runs conditioned UNet
    with EDM preconditioning, returns weighted denoising loss.
    Inference: iterative Heun sampler via .sample().
    """
    def __init__(self, sigma_data=0.5, P_mean=-1.2, P_std=1.2, **kwargs):
        super().__init__()
        self.lgs_pred = DiffPDE_UNet(**kwargs)
        self.sigma_data = sigma_data
        self.P_mean = P_mean
        self.P_std = P_std

    def forward(self, sample4, sample3, sample2, sample1, sample0,
                k3, k2, k1, k0, t3, t2, t1, t0):
        l2_criterion = L2RELoss()
        vrmse_criterion = VRMSELoss()

        B = sample0.shape[0]

        # Sample sigma from log-normal (EDM schedule)
        rnd_normal = torch.randn(B, device=sample0.device)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()

        # Noise the target
        noise = torch.randn_like(sample0)
        x_noisy = sample0 + sigma.view(B, 1, 1, 1) * noise

        # EDM preconditioning scalars
        sigma_v = sigma.view(B, 1, 1, 1)
        c_skip = self.sigma_data ** 2 / (sigma_v ** 2 + self.sigma_data ** 2)
        c_out  = sigma_v * self.sigma_data / (sigma_v ** 2 + self.sigma_data ** 2).sqrt()
        c_in   = 1 / (sigma_v ** 2 + self.sigma_data ** 2).sqrt()
        c_noise = sigma.log() / 4

        # Condition on 4 input frames (unscaled); noisy target scaled by c_in
        x_cond = torch.cat([sample4, sample3, sample2, sample1], dim=1)
        F_x = self.lgs_pred(x_cond, c_in * x_noisy, c_noise)

        # EDM denoised output
        D_x = c_skip * x_noisy + c_out * F_x

        # EDM loss weighting: lambda = (sigma^2 + sigma_data^2) / (sigma * sigma_data)^2
        weight = (sigma_v ** 2 + self.sigma_data ** 2) / (sigma_v * self.sigma_data) ** 2
        loss = (weight * (D_x - sample0) ** 2).mean()

        with torch.no_grad():
            loss_l2 = l2_criterion(D_x, sample0)
            loss_vrmse = vrmse_criterion(D_x, sample0)

        return loss, loss_l2, loss_vrmse

    @torch.no_grad()
    def sample(self, sample4, sample3, sample2, sample1, num_steps=50,
               sigma_min=0.002, sigma_max=80, rho=7):
        """EDM deterministic (Heun) sampler for inference."""
        x_cond = torch.cat([sample4, sample3, sample2, sample1], dim=1)
        B = sample4.shape[0]

        # Karras noise schedule
        step_indices = torch.arange(num_steps, device=sample4.device, dtype=torch.float64)
        t_steps = (sigma_max ** (1/rho) + step_indices / (num_steps - 1) *
                   (sigma_min ** (1/rho) - sigma_max ** (1/rho))) ** rho
        t_steps = torch.cat([t_steps, torch.zeros(1, device=sample4.device, dtype=torch.float64)])
        t_steps = t_steps.float()

        x = torch.randn_like(sample4) * t_steps[0]

        for i in range(num_steps):
            sigma = t_steps[i]
            sigma_next = t_steps[i + 1]

            c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
            c_out  = sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2).sqrt()
            c_in   = 1 / (sigma ** 2 + self.sigma_data ** 2).sqrt()
            c_noise = (sigma.log() / 4).expand(B)

            D_x = c_skip * x + c_out * self.lgs_pred(x_cond, c_in * x, c_noise)
            d_cur = (x - D_x) / sigma

            x_next = x + (sigma_next - sigma) * d_cur

            # 2nd-order Heun correction
            if sigma_next > 0 and i < num_steps - 1:
                c_skip_n = self.sigma_data ** 2 / (sigma_next ** 2 + self.sigma_data ** 2)
                c_out_n  = sigma_next * self.sigma_data / (sigma_next ** 2 + self.sigma_data ** 2).sqrt()
                c_in_n   = 1 / (sigma_next ** 2 + self.sigma_data ** 2).sqrt()
                c_noise_n = (sigma_next.log() / 4).expand(B)

                D_x_n = c_skip_n * x_next + c_out_n * self.lgs_pred(x_cond, c_in_n * x_next, c_noise_n)
                d_next = (x_next - D_x_n) / sigma_next
                x_next = x + (sigma_next - sigma) * (0.5 * d_cur + 0.5 * d_next)

            x = x_next

        return x


###############################################################################
# FunDiff — Function Autoencoder + Latent Rectified Flow (DiT)
###############################################################################

# ---- FAE building blocks ----

class FunDiff_PatchEmbed(nn.Module):
    """Image-to-patch tokenization via strided convolution."""
    def __init__(self, in_channels, emb_dim, patch_size):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, emb_dim, patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)                              # [B, D, H/P, W/P]
        B, D, H, W = x.shape
        return x.reshape(B, D, H * W).permute(0, 2, 1)  # [B, N, D]


class FunDiff_SelfAttnBlock(nn.Module):
    """Pre-LN transformer self-attention block."""
    def __init__(self, emb_dim, num_heads, mlp_ratio=2):
        super().__init__()
        self.norm1 = nn.LayerNorm(emb_dim)
        self.attn = nn.MultiheadAttention(emb_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(emb_dim)
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, emb_dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(emb_dim * mlp_ratio, emb_dim))

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.mlp(self.norm2(x))
        return x


class FunDiff_CrossAttnBlock(nn.Module):
    """Pre-LN cross-attention block (query attends to key-value context)."""
    def __init__(self, emb_dim, num_heads, mlp_ratio=2):
        super().__init__()
        self.norm_q = nn.LayerNorm(emb_dim)
        self.norm_kv = nn.LayerNorm(emb_dim)
        self.attn = nn.MultiheadAttention(emb_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(emb_dim)
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, emb_dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(emb_dim * mlp_ratio, emb_dim))

    def forward(self, q, kv):
        q_n = self.norm_q(q)
        kv_n = self.norm_kv(kv)
        q = q + self.attn(q_n, kv_n, kv_n, need_weights=False)[0]
        q = q + self.mlp(self.norm2(q))
        return q


class FunDiff_PerceiverBlock(nn.Module):
    """Perceiver: learned latent queries cross-attend into input tokens."""
    def __init__(self, emb_dim, num_latents, depth=2, num_heads=8, mlp_ratio=2):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(num_latents, emb_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [FunDiff_CrossAttnBlock(emb_dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(emb_dim)

    def forward(self, x):
        latents = self.latents.unsqueeze(0).expand(x.shape[0], -1, -1)
        for blk in self.blocks:
            latents = blk(latents, x)
        return self.norm(latents)


# ---- FAE Encoder / Decoder ----

class FunDiff_Encoder(nn.Module):
    """Perceiver-based encoder: patches → positional embed → Perceiver → Transformer."""
    def __init__(self, in_channels=3, emb_dim=256, patch_size=8, img_size=128,
                 num_latents=128, perceiver_depth=2, depth=4, num_heads=8, mlp_ratio=2):
        super().__init__()
        self.patch_embed = FunDiff_PatchEmbed(in_channels, emb_dim, patch_size)
        nh, nw = img_size // patch_size, img_size // patch_size
        self.register_buffer('pos_embed', self._sincos_2d(emb_dim, nh, nw))
        self.perceiver = FunDiff_PerceiverBlock(emb_dim, num_latents, perceiver_depth, num_heads, mlp_ratio)
        self.post_perceiver_norm = nn.LayerNorm(emb_dim)
        self.transformer = nn.ModuleList(
            [FunDiff_SelfAttnBlock(emb_dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(emb_dim)

    @staticmethod
    def _sincos_2d(emb_dim, h, w):
        assert emb_dim % 4 == 0
        d = emb_dim // 4
        gy, gx = torch.meshgrid(torch.arange(h, dtype=torch.float32),
                                  torch.arange(w, dtype=torch.float32), indexing='ij')
        grid = torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=-1)   # [N, 2]
        omega = 1.0 / (10000.0 ** (torch.arange(d, dtype=torch.float32) / d))
        pe_h = grid[:, 0:1] * omega.unsqueeze(0)
        pe_w = grid[:, 1:2] * omega.unsqueeze(0)
        return torch.cat([pe_h.sin(), pe_h.cos(), pe_w.sin(), pe_w.cos()], dim=-1).unsqueeze(0)

    def forward(self, x):
        x = self.patch_embed(x) + self.pos_embed
        x = self.perceiver(x)
        x = self.post_perceiver_norm(x)
        for blk in self.transformer:
            x = blk(x)
        return self.norm(x)


class FunDiff_FourierEmbs(nn.Module):
    """Random Fourier features for coordinate embedding."""
    def __init__(self, coord_dim, emb_dim, scale=1.0):
        super().__init__()
        self.linear = nn.Linear(coord_dim, emb_dim // 2, bias=False)
        nn.init.normal_(self.linear.weight, std=scale)
        self.linear.weight.requires_grad = False          # fixed random projection

    def forward(self, x):
        proj = self.linear(x)
        return torch.cat([proj.cos(), proj.sin()], dim=-1)


class FunDiff_Decoder(nn.Module):
    """Coordinate-conditioned decoder: Fourier-embed coords → cross-attend into latents → MLP."""
    def __init__(self, emb_dim=256, dec_emb_dim=256, out_channels=3,
                 depth=2, num_heads=8, mlp_ratio=2, fourier_scale=10.0,
                 num_mlp_layers=1, periodic=True):
        super().__init__()
        self.periodic = periodic
        coord_dim = 4 if periodic else 2
        self.fourier = FunDiff_FourierEmbs(coord_dim, dec_emb_dim, fourier_scale)
        self.latent_proj = nn.Linear(emb_dim, dec_emb_dim)
        self.blocks = nn.ModuleList(
            [FunDiff_CrossAttnBlock(dec_emb_dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(dec_emb_dim)
        layers = []
        for _ in range(num_mlp_layers):
            layers += [nn.Linear(dec_emb_dim, dec_emb_dim), nn.GELU()]
        layers.append(nn.Linear(dec_emb_dim, out_channels))
        self.mlp = nn.Sequential(*layers)

    def _embed_coords(self, coords):
        if self.periodic:
            coords = torch.cat([torch.cos(2 * math.pi * coords),
                                torch.sin(2 * math.pi * coords)], dim=-1)
        return self.fourier(coords)

    def forward(self, z, coords):
        """
        z:      [B, L, D]  latent tokens
        coords: [N, 2]     normalised query coordinates in [0, 1]
        Returns [B, N, C]   predicted values at those coordinates.
        """
        B = z.shape[0]
        q = self._embed_coords(coords).unsqueeze(0).expand(B, -1, -1)   # [B, N, Dd]
        z = self.latent_proj(z)                                          # [B, L, Dd]
        for blk in self.blocks:
            q = blk(q, z)
        return self.mlp(self.norm(q))


class FunDiff_FAE(nn.Module):
    """Function AutoEncoder (Perceiver encoder + coordinate-based decoder)."""
    def __init__(self, encoder_kwargs, decoder_kwargs, img_size=128):
        super().__init__()
        self.encoder = FunDiff_Encoder(**encoder_kwargs)
        self.decoder = FunDiff_Decoder(**decoder_kwargs)
        self.img_size = img_size

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z, coords):
        return self.decoder(z, coords)

    def make_grid(self, H, W, device):
        ys = torch.linspace(0, 1, H, device=device)
        xs = torch.linspace(0, 1, W, device=device)
        g = torch.stack(torch.meshgrid(ys, xs, indexing='ij'), dim=-1)
        return g.reshape(-1, 2)

    @staticmethod
    def sample_at_coords(x, coords):
        """Bilinear sample from image x at normalised (y,x) coords."""
        B = x.shape[0]
        N = coords.shape[0]
        grid = torch.stack([coords[:, 1] * 2 - 1, coords[:, 0] * 2 - 1], dim=-1)
        grid = grid.unsqueeze(0).unsqueeze(1).expand(B, 1, N, 2)
        s = F.grid_sample(x, grid, mode='bilinear', align_corners=True, padding_mode='border')
        return s.squeeze(2).permute(0, 2, 1)          # [B, N, C]

    def forward(self, x, coords=None, num_queries=1024):
        """Reconstruction training: encode → decode at random coords → MSE."""
        B, C, H, W = x.shape
        z = self.encode(x)
        if coords is None:
            idx = torch.randint(H * W, (num_queries,), device=x.device)
            ys = (idx // W).float() / max(H - 1, 1)
            xs = (idx %  W).float() / max(W - 1, 1)
            coords = torch.stack([ys, xs], dim=-1)
        pred = self.decode(z, coords)
        gt   = self.sample_at_coords(x, coords)
        return F.mse_loss(pred, gt)

    def reconstruct(self, x):
        """Full-image reconstruction (inference)."""
        B, C, H, W = x.shape
        z = self.encode(x)
        coords = self.make_grid(H, W, x.device)
        pred = self.decode(z, coords)                  # [B, H*W, C]
        return pred.permute(0, 2, 1).reshape(B, C, H, W)


# ---- Latent Diffusion Transformer (DiT with adaLN-Zero) ----

class FunDiff_TimestepEmbedder(nn.Module):
    """Sinusoidal timestep → MLP embedding."""
    def __init__(self, emb_dim, max_period=10000):
        super().__init__()
        self.emb_dim = emb_dim
        self.max_period = max_period
        self.mlp = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.GELU(),
                                  nn.Linear(emb_dim, emb_dim))

    def forward(self, t):
        half = self.emb_dim // 2
        freqs = torch.exp(-math.log(self.max_period) *
                          torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = t.unsqueeze(-1).float() * freqs.unsqueeze(0)
        return self.mlp(torch.cat([args.cos(), args.sin()], dim=-1))


class FunDiff_DiTBlock(nn.Module):
    """DiT block with adaptive LayerNorm Zero (adaLN-Zero) modulation."""
    def __init__(self, emb_dim, num_heads, mlp_ratio=2):
        super().__init__()
        self.norm1 = nn.LayerNorm(emb_dim, elementwise_affine=False)
        self.attn  = nn.MultiheadAttention(emb_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(emb_dim, elementwise_affine=False)
        self.mlp   = nn.Sequential(
            nn.Linear(emb_dim, emb_dim * mlp_ratio), nn.GELU(),
            nn.Linear(emb_dim * mlp_ratio, emb_dim))
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(emb_dim, 6 * emb_dim))
        nn.init.zeros_(self.adaLN[1].weight)
        nn.init.zeros_(self.adaLN[1].bias)

    def forward(self, x, t_emb):
        s1, sc1, g1, s2, sc2, g2 = self.adaLN(t_emb).unsqueeze(1).chunk(6, dim=-1)
        h = self.norm1(x) * (1 + sc1) + s1
        h = self.attn(h, h, h, need_weights=False)[0]
        x = x + g1 * h
        h = self.norm2(x) * (1 + sc2) + s2
        x = x + g2 * self.mlp(h)
        return x


class FunDiff_DiT(nn.Module):
    """Latent rectified-flow transformer conditioned on encoded frames."""
    def __init__(self, emb_dim=256, depth=8, num_heads=8, mlp_ratio=2,
                 num_latents=128):
        super().__init__()
        self.t_embed = FunDiff_TimestepEmbedder(emb_dim)
        self.x_embed = nn.Linear(emb_dim, emb_dim)
        self.c_embed = nn.Linear(emb_dim, emb_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_latents, emb_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList(
            [FunDiff_DiTBlock(emb_dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(emb_dim, elementwise_affine=False)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(emb_dim, 2 * emb_dim))
        self.final_linear = nn.Linear(emb_dim, emb_dim)
        nn.init.zeros_(self.final_adaLN[1].weight); nn.init.zeros_(self.final_adaLN[1].bias)
        nn.init.zeros_(self.final_linear.weight);    nn.init.zeros_(self.final_linear.bias)

    def forward(self, x, t, c=None):
        """
        x: [B, L, D] noisy latent     t: [B] timestep     c: [B, L, D] conditioning
        """
        t_emb = self.t_embed(t)
        x = self.x_embed(x) + self.pos_embed
        if c is not None:
            x = x + self.c_embed(c)
        for blk in self.blocks:
            x = blk(x, t_emb)
        s, sc = self.final_adaLN(t_emb).unsqueeze(1).chunk(2, dim=-1)
        x = self.final_linear(self.final_norm(x) * (1 + sc) + s)
        return x


# ---- A6 wrapper ----

class LGS_A6_FunDiff(nn.Module):
    """FunDiff baseline: FAE (frozen) + latent rectified-flow DiT.

    Training: encode frames with frozen FAE, fuse 4-frame conditioning,
    apply rectified flow in latent space.
    Inference: Euler ODE sampling via .sample().
    """
    def __init__(self, fae_kwargs, dit_kwargs, emb_dim=256):
        super().__init__()
        self.fae = FunDiff_FAE(**fae_kwargs)
        self.dit = FunDiff_DiT(**dit_kwargs)
        self.cond_fuse = nn.Linear(emb_dim * 4, emb_dim)

    def forward(self, sample4, sample3, sample2, sample1, sample0,
                k3, k2, k1, k0, t3, t2, t1, t0):
        l2_criterion = L2RELoss()
        vrmse_criterion = VRMSELoss()

        # Encode all frames with frozen FAE
        with torch.no_grad():
            z4 = self.fae.encode(sample4)
            z3 = self.fae.encode(sample3)
            z2 = self.fae.encode(sample2)
            z1 = self.fae.encode(sample1)
            z0 = self.fae.encode(sample0)              # target latent

        # Fuse 4 conditioning latents
        c = self.cond_fuse(torch.cat([z4, z3, z2, z1], dim=-1))  # [B, L, D]

        # Rectified flow: z_t = t*z0 + (1-t)*eps,  target velocity = z0 - eps
        B = z0.shape[0]
        t = torch.rand(B, device=z0.device)
        eps = torch.randn_like(z0)
        tv = t.view(B, 1, 1)
        z_t = tv * z0 + (1 - tv) * eps
        v_target = z0 - eps

        v_pred = self.dit(z_t, t, c)
        loss = F.mse_loss(v_pred, v_target)

        # Evaluation metrics (single-step z0 estimate → decode)
        with torch.no_grad():
            z0_hat = z_t + (1 - tv) * v_pred
            H, W = sample0.shape[2], sample0.shape[3]
            coords = self.fae.make_grid(H, W, sample0.device)
            pred = self.fae.decode(z0_hat, coords).permute(0, 2, 1).reshape_as(sample0)
            loss_l2    = l2_criterion(pred, sample0)
            loss_vrmse = vrmse_criterion(pred, sample0)

        return loss, loss_l2, loss_vrmse

    @torch.no_grad()
    def sample(self, sample4, sample3, sample2, sample1, num_steps=100):
        """Euler ODE sampling for inference."""
        z4 = self.fae.encode(sample4)
        z3 = self.fae.encode(sample3)
        z2 = self.fae.encode(sample2)
        z1 = self.fae.encode(sample1)
        c = self.cond_fuse(torch.cat([z4, z3, z2, z1], dim=-1))

        z = torch.randn_like(z4)
        dt = 1.0 / num_steps
        for i in range(num_steps):
            t = torch.full((z.shape[0],), i / num_steps, device=z.device)
            z = z + self.dit(z, t, c) * dt

        H, W = sample4.shape[2], sample4.shape[3]
        coords = self.fae.make_grid(H, W, sample4.device)
        return self.fae.decode(z, coords).permute(0, 2, 1).reshape(
            sample4.shape[0], sample4.shape[1], H, W)
# end of file
