"""BarrierBackbone model with directional barrier features and Stage-1 conditioning.
Inputs: barrier lookup table and model configuration.
Outputs: increment and auxiliary prediction heads used by training scripts."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from terrain_backbone import TerrainBackbone

class BarrierBackbone(TerrainBackbone):

    def __init__(self, barrier_lut, variant='S', *args, **kw):
        assert variant == 'S', f'unsupported variant: {variant}'
        super().__init__(*args, **kw)
        width = self.sfilm.to_gammabeta.in_channels
        self.dyn_gammabeta = nn.Conv2d(width + 2, width * 2, 1)
        nn.init.zeros_(self.dyn_gammabeta.weight)
        nn.init.zeros_(self.dyn_gammabeta.bias)
        self._barrier_lut = barrier_lut
        yy, xx = torch.meshgrid(torch.arange(121), torch.arange(121), indexing='ij')
        self._yy, self._xx = (yy, xx)

    def directional_barrier_from_wind(self, u_n, v_n, q_n, theta_clim=None):
        u = u_n * self._sd[1] + self._mu[1]
        v = v_n * self._sd[2] + self._mu[2]
        theta = torch.atan2(-u, -v)
        if theta_clim is not None:
            theta = torch.full_like(theta, theta_clim)
        deg = theta * 180.0 / torch.pi % 360.0
        pos = deg / 22.5
        k0 = torch.floor(pos).long() % 16
        k1 = (k0 + 1) % 16
        w = (pos - torch.floor(pos)).float()
        lut = self._barrier_lut
        bar = lut[k0, self._yy, self._xx] * (1 - w) + lut[k1, self._yy, self._xx] * w
        s = torch.sqrt(u * u + v * v)
        sn = torch.tanh(s / 15.0)
        directional_barrier = (bar * sn)[None]
        directional_barrier_moisture = directional_barrier * q_n[None]
        return (directional_barrier, directional_barrier_moisture)

    def forward(self, history, global_background, static, lead=0, directional_barrier=None, directional_barrier_moisture=None):
        b, t, c, h, w = history.shape
        if t != self.history_steps or c != self.state_channels:
            raise ValueError(f'Expected [B,{self.history_steps},{self.state_channels},H,W], got {history.shape}')
        dynamic = self.dynamic(history.reshape(b, t * c, h, w))
        global_feature = self.global_proj(global_background)
        global_static, terrain_features_selected = self._split_static(static)
        fused = dynamic + global_feature
        cond = terrain_features_selected if self.use_terrain_features and terrain_features_selected is not None else global_static
        terrain_feat = self.terrain_encoder(cond)
        if self.lead_film is not None:
            gamma0, beta0 = self.lead_film(terrain_feat, min(max(lead, 0), 11))
        else:
            gamma0, beta0 = self.sfilm(terrain_feat)
        dgamma, dbeta = self.dyn_gammabeta(torch.cat([terrain_feat, directional_barrier, directional_barrier_moisture], dim=1)).chunk(2, dim=1)
        level1_in = fused * (1.0 + gamma0 + dgamma) + (beta0 + dbeta)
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
        out = {'increment': self.increment_head(latent), 'log_sigma': self.log_sigma_head(latent).clamp(-6.0, 3.0), 'ecology_latent': self.ecology_latent_head(latent)}
        out['extreme_logits'] = self.extreme_head(latent)
        return out
