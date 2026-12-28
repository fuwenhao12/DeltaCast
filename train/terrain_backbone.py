"""TerrainBackbone architecture with terrain encoder, window attention, and FiLM conditioning.
Inputs: history, background, and static terrain feature tensors.
Outputs: increment and auxiliary prediction heads."""
from __future__ import annotations
import argparse
import json
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
TERRAIN_FEATURE_CHANNELS = ['z', 'slope', 'aspect_sin', 'aspect_cos', 'tpi', 'tri', 'valley_depth', 'barrier_sw', 'barrier_w', 'subg_std']

def _shift_max(arr: np.ndarray, dy: int, dx: int, fill: float) -> np.ndarray:
    out = np.full_like(arr, fill, dtype=arr.dtype)
    h, w = arr.shape
    ys_src = slice(max(0, -dy), h - max(0, dy))
    xs_src = slice(max(0, -dx), w - max(0, dx))
    ys_dst = slice(max(0, dy), h - max(0, -dy))
    xs_dst = slice(max(0, dx), w - max(0, -dx))
    out[ys_dst, xs_dst] = arr[ys_src, xs_src]
    return out

def _directional_barrier(dem: np.ndarray, bearing_deg: float, max_px: int) -> np.ndarray:
    theta = np.deg2rad(bearing_deg)
    ux, uy = (np.sin(theta), -np.cos(theta))
    running = dem.copy()
    for k in range(1, max_px + 1):
        shifted = _shift_max(dem, int(round(uy * k)), int(round(ux * k)), -1000000000.0)
        running = np.maximum(running, shifted)
    return (running - dem).astype('float32')

def build_terrain_features(dem: np.ndarray, px_per_deg: float=90.0, tpi_win_px: int=25, barrier_px: int=60, bearing_sw: float=225.0, bearing_w: float=270.0, subgrid_std: np.ndarray | None=None) -> np.ndarray:
    dem = dem.astype('float32')
    z = (dem - dem.min()) / max(0.001, dem.max() - dem.min()) * 2 - 1
    gy, gx = np.gradient(dem)
    slope = np.hypot(gx, gy) * px_per_deg / 1000.0
    slope = np.tanh(slope / 100.0)
    aspect = np.arctan2(-gx, -gy)
    aspect_sin, aspect_cos = (np.sin(aspect), np.cos(aspect))
    from scipy.ndimage import uniform_filter, maximum_filter, generic_filter
    win = max(3, tpi_win_px | 1)
    z_mean = uniform_filter(dem, size=win)
    tpi = np.tanh((dem - z_mean) / 300.0)
    tri = generic_filter(dem, np.std, size=win)
    tri = np.tanh(tri / 200.0)
    valley_depth = np.tanh((maximum_filter(dem, size=win) - dem) / 500.0)
    b_sw = np.tanh(_directional_barrier(dem, bearing_sw, barrier_px) / 800.0)
    b_w = np.tanh(_directional_barrier(dem, bearing_w, barrier_px) / 800.0)
    subgrid_std_values = np.zeros_like(z) if subgrid_std is None else np.tanh(subgrid_std / 300.0)
    chans = dict(z=z, slope=slope, aspect_sin=aspect_sin, aspect_cos=aspect_cos, tpi=tpi, tri=tri, valley_depth=valley_depth, barrier_sw=b_sw, barrier_w=b_w, subgrid_std=subgrid_std_values)
    tensor = np.stack([chans[c].astype('float32') for c in TERRAIN_FEATURE_CHANNELS], axis=0)
    return tensor

def load_or_build_terrain_features(path: str, h: int, w: int) -> np.ndarray:
    try:
        t = np.load(path)
        if t.shape[1:] == (h, w):
            return t
    except Exception:
        pass
    return np.zeros((len(TERRAIN_FEATURE_CHANNELS), h, w), dtype='float32')

class ResidualConvBlock(nn.Module):

    def __init__(self, channels: int):
        super().__init__()
        groups = max(1, min(8, channels // 8))
        self.net = nn.Sequential(nn.GroupNorm(groups, channels), nn.Conv2d(channels, channels, 3, padding=1), nn.GELU(), nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, x: Tensor) -> Tensor:
        return x + self.net(x)

class SpatialAttentionBlock(nn.Module):

    def __init__(self, channels: int, heads: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, channels * 4), nn.GELU(), nn.Linear(channels * 4, channels))

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        seq = x.flatten(2).transpose(1, 2)
        seq = seq + self.attn(self.norm(seq), self.norm(seq), self.norm(seq), need_weights=False)[0]
        seq = seq + self.ffn(seq)
        return seq.transpose(1, 2).reshape(b, c, h, w)

class WindowAttentionBlock(nn.Module):

    def __init__(self, channels: int, heads: int, window: int=8):
        super().__init__()
        self.win = window
        self.norm = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, channels * 4), nn.GELU(), nn.Linear(channels * 4, channels))
        self.rpb = nn.Parameter(torch.zeros(window * window))

    def forward(self, x: Tensor) -> Tensor:
        global _wab_calls
        try:
            _wab_calls += 1
        except NameError:
            _wab_calls = 0
        if _wab_calls < 4:
            print(f'[WAB#{_wab_calls}] in={tuple(x.shape)}', flush=True)
        b, c, h, w = x.shape
        pad_h = (self.win - h % self.win) % self.win
        pad_w = (self.win - w % self.win) % self.win
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        _, _, hp, wp = x.shape
        nwh, nww = (hp // self.win, wp // self.win)
        xw = x.reshape(b, c, nwh, self.win, nww, self.win).permute(0, 2, 4, 3, 5, 1).reshape(-1, self.win * self.win, c)
        bias = self.rpb.reshape(1, -1, 1).expand(xw.shape[0], -1, -1)
        normed = self.norm(xw)
        try:
            xw = xw + self.attn(normed, normed, normed, need_weights=False)[0] + bias
        except RuntimeError:
            print(f'[WAB] xw={tuple(xw.shape)} normed={tuple(normed.shape)} bias={tuple(bias.shape)} hp={hp} wp={wp} b={b}', flush=True)
            raise
        xw = xw + self.ffn(self.norm(xw))
        out = xw.reshape(b, nwh, nww, self.win, self.win, c).permute(0, 5, 1, 3, 2, 4).reshape(b, c, hp, wp)
        return out[:, :, :h, :w]

class BinnedProbabilityHead(nn.Module):

    def __init__(self, width: int, n_bins: int=32, n_thresholds: int=1):
        super().__init__()
        self.n_bins = n_bins
        self.head = nn.Conv2d(width, n_bins * n_thresholds, 1)

    def forward(self, latent: Tensor) -> Tensor:
        return self.head(latent).unsqueeze(1)

def binned_targets(field: Tensor, edges: Tensor) -> Tensor:
    return torch.bucketize(field, edges) - 1

def binned_extreme_probability(logits: Tensor, edges: Tensor, thr: float) -> Tensor:
    probs = torch.softmax(logits.float(), dim=2)
    return 1.0 - probs[:, 0, 0]

class LeadFiLM(nn.Module):

    def __init__(self, width: int, max_lead: int=12):
        super().__init__()
        self.emb = nn.Embedding(max_lead, width)
        self.to_gb = nn.Conv2d(width, width * 2, 1)

    def forward(self, terrain_feat: Tensor, lead: int) -> tuple[Tensor, Tensor]:
        idx = torch.tensor(min(max(int(lead), 0), self.emb.num_embeddings - 1), device=terrain_feat.device)
        x = terrain_feat + self.emb(idx)[None, :, None, None]
        gamma, beta = self.to_gb(x).chunk(2, dim=1)
        return (gamma, beta)

class TerrainEncoder(nn.Module):

    def __init__(self, terrain_feature_channels: int, width: int):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(terrain_feature_channels, width // 2, 3, padding=1), nn.GELU(), nn.Conv2d(width // 2, width, 3, padding=1), nn.GELU(), nn.Conv2d(width, width, 3, padding=1), nn.GELU())

    def forward(self, terrain_features: Tensor) -> Tensor:
        return self.net(terrain_features)

class SpatialFiLM(nn.Module):

    def __init__(self, width: int):
        super().__init__()
        self.to_gammabeta = nn.Conv2d(width, width * 2, 1)

    def forward(self, terrain_feat: Tensor) -> tuple[Tensor, Tensor]:
        gamma, beta = self.to_gammabeta(terrain_feat).chunk(2, dim=1)
        return (gamma, beta)

class GlobalFiLM(nn.Module):

    def __init__(self, static_channels: int, width: int):
        super().__init__()
        self.static_proj = nn.Sequential(nn.Conv2d(static_channels, width, 3, padding=1), nn.GELU())
        self.film = nn.Conv2d(width, width * 2, 1)

    def forward(self, static: Tensor) -> tuple[Tensor, Tensor]:
        feat = self.static_proj(static)
        gamma, beta = self.film(feat).chunk(2, dim=1)
        return (gamma, beta)

class MonsoonBarrierBias(nn.Module):
    PAIR_FEAT_DIM = 6

    def __init__(self, hidden: int=32):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(self.PAIR_FEAT_DIM, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, pair_feat: Tensor) -> Tensor:
        return self.mlp(pair_feat).squeeze(-1)

class TerrainBackbone(nn.Module):

    def __init__(self, history_steps: int, state_channels: int, global_channels: int, static_channels: int, terrain_feature_channels: int=len(TERRAIN_FEATURE_CHANNELS), width: int=128, heads: int=8, extreme_heads: int=4, ecology_latent_channels: int=32, use_sfilm: bool=True, use_terrain_features: bool=True, use_enc1_attn: bool=True, window_bottleneck: bool=False, up_bilinear: bool=False, binned_bins: int=0, use_lead_film: bool=False, max_lead: int=12):
        super().__init__()
        self.history_steps = history_steps
        self.state_channels = state_channels
        self.use_sfilm = use_sfilm
        self.use_terrain_features = use_terrain_features
        self.use_enc1_attn = use_enc1_attn
        self.binned_bins = binned_bins
        self.window_bottleneck = window_bottleneck
        self.up_bilinear = up_bilinear
        self.use_lead_film = use_lead_film
        self.cond_channels = terrain_feature_channels if use_terrain_features else static_channels
        self.dynamic = nn.Conv2d(history_steps * state_channels, width, 3, padding=1)
        self.global_proj = nn.Conv2d(global_channels, width, 1)
        self.terrain_encoder = TerrainEncoder(self.cond_channels, width)
        self.sfilm = SpatialFiLM(width) if use_sfilm else None
        self.global_film = None if use_sfilm else GlobalFiLM(static_channels, width)
        self.enc1 = nn.Sequential(ResidualConvBlock(width), SpatialAttentionBlock(width, heads)) if use_enc1_attn else ResidualConvBlock(width)
        self.down = nn.Conv2d(width, width * 2, 4, stride=2, padding=1)
        bottleneck_attn = WindowAttentionBlock(width * 2, heads) if window_bottleneck else SpatialAttentionBlock(width * 2, heads)
        self.enc2 = nn.Sequential(ResidualConvBlock(width * 2), bottleneck_attn)
        self.up = nn.Identity() if up_bilinear else nn.ConvTranspose2d(width * 2, width, 4, stride=2, padding=1)
        self.up_proj = nn.Conv2d(width * 2, width, 1) if up_bilinear else None
        self.fuse = nn.Sequential(nn.Conv2d(width * 2, width, 1), ResidualConvBlock(width))
        self.increment_head = nn.Conv2d(width, state_channels, 1)
        self.extreme_head = BinnedProbabilityHead(width, n_bins=binned_bins) if binned_bins > 0 else nn.Conv2d(width, extreme_heads, 1)
        self.log_sigma_head = nn.Conv2d(width, state_channels, 1)
        self.ecology_latent_head = nn.Conv2d(width, ecology_latent_channels, 1)
        self.lead_film = LeadFiLM(width, max_lead) if use_lead_film else None

    def _split_static(self, static: Tensor) -> tuple[Tensor, Tensor | None]:
        if self.use_terrain_features and static.shape[1] > self.cond_channels > 0:
            return (static[:, :-self.cond_channels], static[:, -self.cond_channels:])
        return (static, None)

    def forward(self, history: Tensor, global_background: Tensor, static: Tensor, lead: int=0) -> dict[str, Tensor]:
        b, t, c, h, w = history.shape
        if t != self.history_steps or c != self.state_channels:
            raise ValueError(f'Expected history [B,{self.history_steps},{self.state_channels},H,W], got {history.shape}')
        dynamic = self.dynamic(history.reshape(b, t * c, h, w))
        global_feature = self.global_proj(global_background)
        global_static, terrain_features_selected = self._split_static(static)
        if self.use_sfilm:
            cond = terrain_features_selected if self.use_terrain_features and terrain_features_selected is not None else global_static
            terrain_feat = self.terrain_encoder(cond)
            if self.lead_film is not None:
                gamma, beta = self.lead_film(terrain_feat, min(max(lead, 0), 11))
            else:
                gamma, beta = self.sfilm(terrain_feat)
            level1_in = (dynamic + global_feature) * (1.0 + gamma) + beta
        else:
            gamma, beta = self.global_film(global_static)
            level1_in = (dynamic + global_feature) * (1.0 + 0.1 * torch.tanh(gamma)) + beta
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
        if self.binned_bins > 0:
            out['extreme_bins'] = self.extreme_head(latent)
        else:
            out['extreme_logits'] = self.extreme_head(latent)
        return out

    @torch.no_grad()
    def rollout(self, history: Tensor, global_background: Tensor, static: Tensor, steps: int) -> list[dict[str, Tensor]]:
        outputs: list[dict[str, Tensor]] = []
        window = history
        for _ in range(steps):
            prediction = self(window, global_background, static)
            next_state = window[:, -1] + prediction['increment']
            outputs.append({**prediction, 'state': next_state})
            window = torch.cat([window[:, 1:], next_state[:, None]], dim=1)
        return outputs

def weather_multitask_loss(prediction, target_increment, target_extreme, physics_penalty=None):
    continuous = F.smooth_l1_loss(prediction['increment'], target_increment)
    grad_x = F.l1_loss(torch.diff(prediction['increment'], dim=-1), torch.diff(target_increment, dim=-1))
    grad_y = F.l1_loss(torch.diff(prediction['increment'], dim=-2), torch.diff(target_increment, dim=-2))
    extreme = F.binary_cross_entropy_with_logits(prediction['extreme_logits'], target_extreme)
    sigma = prediction['log_sigma'].exp()
    nll = torch.mean(0.5 * ((prediction['increment'] - target_increment) / sigma) ** 2 + prediction['log_sigma'])
    physics = torch.zeros((), device=continuous.device) if physics_penalty is None else physics_penalty
    total = continuous + 0.1 * (grad_x + grad_y) + 0.5 * extreme + 0.05 * nll + 0.01 * physics
    return {'total': total, 'continuous': continuous, 'gradient': grad_x + grad_y, 'extreme': extreme, 'nll': nll, 'physics': physics}

class LearnableLapseRate(nn.Module):

    def __init__(self, init_c_per_km: float=6.5):
        super().__init__()
        self.raw = nn.Parameter(torch.full((12,), float(init_c_per_km)))

    def forward(self) -> Tensor:
        return F.softplus(self.raw)

def lapse_rate_consistency_loss(temp_pred: Tensor, elevation: Tensor, pair_idx: Tensor, gamma_lr: Tensor) -> Tensor:
    d_t = temp_pred[pair_idx[:, 0]] - temp_pred[pair_idx[:, 1]]
    d_z = (elevation[pair_idx[:, 0]] - elevation[pair_idx[:, 1]]) / 1000.0
    return F.l1_loss(d_t, -gamma_lr * d_z)

def elevation_band_weights(elevation: Tensor, bands=(0.0, 800.0, 1500.0, 2500.0, 99999.0), max_boost: float=4.0) -> Tensor:
    flat = elevation.flatten()
    n = flat.numel()
    w = torch.zeros_like(flat)
    for lo, hi in zip(bands[:-1], bands[1:]):
        mask = (flat >= lo) & (flat < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        w[mask] = 1.0 / max(1.0, cnt ** 0.5)
    if w.max() > 0:
        w = w / w.mean()
        w = torch.clamp(w, max=max_boost)
    return w.reshape(elevation.shape)

def ebs_weighted_loss(prediction: Tensor, target: Tensor, elevation: Tensor, base_loss: str='l1') -> Tensor:
    w = elevation_band_weights(elevation)
    if base_loss == 'l1':
        raw = (prediction - target).abs()
    else:
        raw = (prediction - target) ** 2
    return (raw * w).mean()

def _selftest(device: str='cpu') -> dict:
    torch.manual_seed(0)
    results = {}
    h = w = 32
    history = torch.randn(2, 4, 6, h, w, device=device)
    background = torch.randn(2, 5, h, w, device=device)
    global_static = torch.randn(2, 3, h, w, device=device)
    terrain_features = torch.randn(2, len(TERRAIN_FEATURE_CHANNELS), h, w, device=device)
    static_full = torch.cat([global_static, terrain_features], dim=1)

    def n_params(m):
        return sum((p.numel() for p in m.parameters()))
    for name, kw, static_in, cs in [('baseline-replica(use_sfilm=False)', dict(use_sfilm=False, use_terrain_features=False), global_static, 3), ('sfilm-only(static-cond)', dict(use_sfilm=True, use_terrain_features=False), global_static, 3), ('terrain-full(feature-cond)', dict(use_sfilm=True, use_terrain_features=True), static_full, 3 + len(TERRAIN_FEATURE_CHANNELS))]:
        m = TerrainBackbone(history_steps=4, state_channels=6, global_channels=5, static_channels=cs, terrain_feature_channels=len(TERRAIN_FEATURE_CHANNELS), width=64, **kw).to(device)
        st = m(history, background, static_in)
        results[name] = {'params': n_params(m), 'increment': tuple(st['increment'].shape)}
        st['increment'].sum().backward()
        if m.use_sfilm:
            g = m.sfilm.to_gammabeta.weight.grad
            results[name]['sfilm_grad_norm'] = float(g.norm())
        m.zero_grad()
    mba = MonsoonBarrierBias()
    pair = torch.randn(1, 19, 6, MonsoonBarrierBias.PAIR_FEAT_DIM)
    results['mba_bias_shape'] = tuple(mba(pair).shape)
    z = torch.tensor([200.0, 1200.0, 2500.0, 3200.0])
    T = torch.tensor([18.0, 11.0, 4.0, 0.0])
    pairs = torch.tensor([[0, 1], [1, 2], [2, 3]])
    results['lrc'] = float(lapse_rate_consistency_loss(T, z, pairs, torch.tensor(6.5)))
    w = elevation_band_weights(z)
    results['ebs_weights'] = [round(float(x), 3) for x in w]
    results['ebs_loss'] = float(ebs_weighted_loss(T, T + 0.1, z))
    return results
if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='TerrainBackbone architecture with terrain encoder, window attention, and FiLM conditioning.')
    ap.add_argument('--selftest', action='store_true', help='run built-in self-test')
    ap.add_argument('--device', default='cpu', help='torch device (cuda or cpu)')
    args = ap.parse_args()
    if args.selftest:
        out = _selftest(args.device)
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        ap.print_help()
