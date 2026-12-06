import torch
import torch.nn as nn

from model.crossAttention import (crossAttention, featureMapToTokens, initAttentionWeights, normalizedGrid,
                                  positionalEncoding2D, tokensToFeatureMap)


class crossFeatureHighlight(nn.Module):
    '''
    Fuses the LiDAR and camera feature maps (both (B, C, H, W), same size) with token cross-attention.

    Each feature map is split into H*W tokens (one per cell, C channels). LiDAR tokens attend to
    the camera tokens through `layers` cross-attention blocks with 2D positional encoding; each
    block also adds the per-head offset to where its match came from (see crossAttention).
    The attended LiDAR tokens go back to a (B, C, H, W) map and are concatenated with the
    LiDAR feature map: output (B, 2C, H, W), as before.

    Also returns the matching of every layer, for the matching supervision (model/matchingLoss.py):
        {'offsets': [(B, N, heads, 2)] per layer, normalized [-1, 1] grid units,
         'attention': [(B, heads, N, N)] per layer, 'grid': (H, W)}
    '''
    def __init__(self, channels=1024, heads=8, layers=2, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.positionalEncoding = positionalEncoding2D(channels)
        self.attLayers = nn.ModuleList([crossAttention(channels, heads) for _ in range(layers)])
        self.normOut = nn.LayerNorm(channels)
        initAttentionWeights(self)

    def forward(self, lidar, image):
        if lidar.shape[2:] != image.shape[2:]:
            raise ValueError(f'LiDAR and camera feature maps must have the same size, '
                             f'got {tuple(lidar.shape[2:])} and {tuple(image.shape[2:])}')
        height, width = lidar.shape[2:]
        pos = self.positionalEncoding(height, width, lidar.device, lidar.dtype)
        grid = normalizedGrid(height, width, lidar.device)

        x = featureMapToTokens(lidar)
        cam = featureMapToTokens(image)
        matching = {'offsets': [], 'attention': [], 'grid': (height, width)}
        for layer in self.attLayers:
            x, offsets, weights = layer(x, cam, pos, pos, grid, grid)
            matching['offsets'].append(offsets)
            matching['attention'].append(weights)

        x = tokensToFeatureMap(self.normOut(x), height, width)
        return torch.cat((x, lidar), dim=1), matching
