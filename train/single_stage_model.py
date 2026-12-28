"""SingleStageModel definition for the 47-channel single-stage architecture.
Inputs: 47-channel input tensors.
Outputs: six-channel increment predictions."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from terrain_backbone import TerrainBackbone, WindowAttentionBlock

class SingleStageModel(TerrainBackbone):

    def __init__(self, in_ch=47, out_ch=6, width=136, heads=8, window_bottleneck=True, up_bilinear=True, extreme_heads=4):
        super().__init__(history_steps=1, state_channels=out_ch, global_channels=in_ch, static_channels=3, terrain_feature_channels=3, width=width, heads=heads, extreme_heads=extreme_heads, ecology_latent_channels=32, use_sfilm=False, use_terrain_features=False, use_enc1_attn=False, window_bottleneck=window_bottleneck, up_bilinear=up_bilinear, binned_bins=0, use_lead_film=False)
        del self.global_film
        del self.terrain_encoder
        self.dynamic = nn.Conv2d(in_ch, width, 3, padding=1)
        nn.init.zeros_(self.increment_head.weight)
        nn.init.zeros_(self.increment_head.bias)
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.width = int(width)
        assert self.window_bottleneck is True, 'window_bottleneck must be True'
        assert isinstance(self.enc2[-1], WindowAttentionBlock), 'enc2 attention is not WindowAttentionBlock'
        assert self.history_steps == 1 and self.state_channels == out_ch

    def forward(self, z):
        if z.dim() != 4 or z.shape[1] != self.in_ch:
            raise ValueError(f'Expected z [B,{self.in_ch},H,W], got {tuple(z.shape)}')
        dynamic = self.dynamic(z)
        global_feature = self.global_proj(z)
        level1_in = dynamic + global_feature
        level1 = self.enc1(level1_in)
        level2 = self.enc2(self.down(level1))
        if self.up_bilinear:
            decoded = self.up_proj(F.interpolate(level2, size=level1.shape[-2:], mode='bilinear', align_corners=False))
            latent = self.fuse[1](self.fuse[0](torch.cat([decoded, level1], dim=1)))
        else:
            decoded = self.up(level2)
            if decoded.shape[-2:] != level1.shape[-2:]:
                decoded = F.interpolate(decoded, size=level1.shape[-2:], mode='bilinear', align_corners=False)
            latent = self.fuse(torch.cat([decoded, level1], dim=1))
        return {'increment': self.increment_head(latent), 'log_sigma': self.log_sigma_head(latent).clamp(-6.0, 3.0), 'ecology_latent': self.ecology_latent_head(latent), 'extreme_logits': self.extreme_head(latent)}
