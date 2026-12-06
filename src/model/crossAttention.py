import math

import torch
import torch.nn as nn


def featureMapToTokens(x):
    '''(B, C, H, W) feature map -> (B, H*W, C) tokens, one per spatial cell, row-major.'''
    return x.flatten(2).transpose(1, 2)


def tokensToFeatureMap(x, height, width):
    '''(B, H*W, C) tokens -> (B, C, H, W) feature map.'''
    return x.transpose(1, 2).reshape(x.shape[0], x.shape[2], height, width)


class positionalEncoding2D(nn.Module):
    '''
    Fixed 2D sine / cosine encoding of the token positions (Transformer / DETR style).
    Half of the channels encode the row, half the column; positions are in feature-map cells.

    Dot products of these encodings depend on the relative position of two cells, so
    attention scores can prefer image cells at a particular offset from the LiDAR cell.
    temperature sets the longest wavelength: with 100 the wavelengths run from 2*pi cells
    to 200*pi cells, which covers the ~11 x 28 cell feature maps (fine and coarse offsets).
    '''
    def __init__(self, channels, temperature=100.0):
        super().__init__()
        if channels % 4:
            raise ValueError(f'positional encoding needs channels divisible by 4, got {channels}')
        self.channels = channels
        self.temperature = temperature
        self._cache = {}

    def forward(self, height, width, device, dtype):
        key = (height, width, device, dtype)
        if key not in self._cache:
            quarter = self.channels // 4
            freq = self.temperature ** (-torch.arange(quarter, device=device, dtype=torch.float32) / quarter)
            rows = torch.arange(height, device=device, dtype=torch.float32)[:, None] * freq    # (H, C/4)
            cols = torch.arange(width, device=device, dtype=torch.float32)[:, None] * freq     # (W, C/4)
            rowEnc = torch.cat((rows.sin(), rows.cos()), dim=1)[:, None, :].expand(height, width, -1)
            colEnc = torch.cat((cols.sin(), cols.cos()), dim=1)[None, :, :].expand(height, width, -1)
            self._cache[key] = torch.cat((rowEnc, colEnc), dim=2).reshape(height * width, self.channels).to(dtype)
        return self._cache[key]


def normalizedGrid(height, width, device):
    '''(H*W, 2) token positions (x, y), each in [-1, 1], row-major like featureMapToTokens.'''
    ys = torch.linspace(-1, 1, height, device=device) if height > 1 else torch.zeros(1, device=device)
    xs = torch.linspace(-1, 1, width, device=device) if width > 1 else torch.zeros(1, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing='ij')
    return torch.stack((gx, gy), dim=-1).reshape(-1, 2)


class crossAttention(nn.Module):
    '''
    Token cross-attention from LiDAR tokens (queries) to camera tokens (keys / values).

    Pre-norm transformer block: multi-head attention + feed-forward, both residual.
    - The positional encoding is added to the queries and keys, so attention can use where a
      camera cell is relative to the LiDAR cell.
    - Each head also returns where its match came from: the attention-weighted mean position of
      the camera cells minus the LiDAR cell's own position (a soft-argmax offset, sub-cell
      precise, in normalized [-1, 1] units). The per-head (dx, dy) offsets are projected to the
      token width and added to the output. A plain weighted sum of values only carries what was
      matched; the offset carries how far the camera content is from where the LiDAR puts it,
      which is the de-calibration (a yaw error is a horizontal offset everywhere).

    Inputs are token sequences (B, N, C) with their positional encodings (N, C) and normalized
    positions (N, 2). Returns the updated LiDAR tokens, the per-head offsets (B, N, heads, 2) and the
    per-head attention weights (B, heads, N_lidar, N_cam), which the matching supervision trains.
    '''
    def __init__(self, channels=1024, heads=8, ffnMultiplier=2, dropout=0.0):
        super().__init__()
        self.heads = heads
        self.normQuery = nn.LayerNorm(channels)
        self.normKeyValue = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(channels, heads, dropout=dropout, batch_first=True)
        self.offsetProjection = nn.Linear(2 * heads, channels)
        self.normFeedForward = nn.LayerNorm(channels)
        self.feedForward = nn.Sequential(nn.Linear(channels, ffnMultiplier * channels),
                                         nn.GELU(),
                                         nn.Dropout(dropout),
                                         nn.Linear(ffnMultiplier * channels, channels))

    def forward(self, lidar, cam, lidarPos, camPos, lidarGrid, camGrid):
        query = self.normQuery(lidar) + lidarPos
        value = self.normKeyValue(cam)
        key = value + camPos

        # Per-head weights (B, heads, Nq, Nk) are needed for the offsets
        attended, weights = self.attention(query, key, value, need_weights=True, average_attn_weights=False)

        source = weights @ camGrid.to(weights.dtype)                    # (B, heads, Nq, 2) mean matched position
        offsets = (source - lidarGrid.to(weights.dtype)).transpose(1, 2)  # (B, Nq, heads, 2)

        x = lidar + attended + self.offsetProjection(offsets.flatten(2))
        x = x + self.feedForward(self.normFeedForward(x))
        return x, offsets, weights


def initAttentionWeights(module):
    # Small initial weights keep the residual stream close to the LiDAR features at the start
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight, gain=1 / math.sqrt(2))
            if m.bias is not None:
                nn.init.zeros_(m.bias)
