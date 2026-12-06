import torch
import torch.nn as nn
import torch.nn.functional as F


def correlation(lidar, cam, maxRows, maxCols):
    '''
    Local cost volume: cosine similarity of every LiDAR cell with the camera cells displaced by
    (dy, dx), dy in -maxRows..maxRows, dx in -maxCols..maxCols (feature-map cells).
    Inputs (B, C, H, W), L2-normalized over C. Returns (B, D, H, W), D = (2*maxRows+1) * (2*maxCols+1),
    displacements in row-major order (dy outer, dx inner). Camera cells outside the map count as 0.
    '''
    height, width = lidar.shape[2:]
    padded = F.pad(cam, (maxCols, maxCols, maxRows, maxRows))
    costs = [(lidar * padded[:, :, i:i + height, j:j + width]).sum(dim=1)
             for i in range(2 * maxRows + 1) for j in range(2 * maxCols + 1)]
    return torch.stack(costs, dim=1)


class costVolumeFusion(nn.Module):
    '''
    Fuses the LiDAR and camera feature maps (both (B, C, H, W), same size) with a local cost volume,
    as an alternative to the token cross-attention (config.fusion = 'costVolume').

    1. Both maps are projected to `corrChannels` (1x1 conv, separate per modality) and L2-normalized.
    2. Cost volume: cosine similarity of each LiDAR cell with the camera cells displaced by up to
       maxDisplacement = (rows, columns) cells. A de-calibration shifts the camera content relative
       to the LiDAR (a yaw error horizontally, a pitch error vertically), which moves the peak.
    3. Soft-argmax over the displacements (learned sharpness): the expected (dx, dy) offset of the
       match for each cell, sub-cell precise, in cells. Same sign as the attention offsets: where the
       camera content is relative to the LiDAR cell.
    4. A conv head fuses the costs, the offsets and the projected LiDAR features back to C channels.
    Output: concatenation with the LiDAR feature map, (B, 2C, H, W), as crossFeatureHighlight, and the
    matching in crossFeatureHighlight's format (one layer, one head), for the matching loss:
        'offsets'    [(B, N, 1, 2)] soft-argmax offset, normalized [-1, 1] grid units
        'attention'  [(B, 1, N, N)] the displacement softmax scattered onto the camera cells it scores
                     (cells outside the window get 0)
        'grid'       (H, W)
    '''
    def __init__(self, channels=1024, corrChannels=256, maxDisplacement=(4, 6), *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.maxRows, self.maxCols = maxDisplacement
        displacements = (2 * self.maxRows + 1) * (2 * self.maxCols + 1)

        self.projLidar = nn.Conv2d(channels, corrChannels, kernel_size=1, bias=False)
        self.projCam = nn.Conv2d(channels, corrChannels, kernel_size=1, bias=False)
        # Softmax sharpness for the soft-argmax (cosine similarities are in -1..1), learned
        self.logSharpness = nn.Parameter(torch.tensor(float(torch.log(torch.tensor(10.0)))))

        dy, dx = torch.meshgrid(torch.arange(-self.maxRows, self.maxRows + 1, dtype=torch.float32),
                                torch.arange(-self.maxCols, self.maxCols + 1, dtype=torch.float32), indexing='ij')
        self.register_buffer('displacementGrid', torch.stack((dx.flatten(), dy.flatten()), dim=1), persistent=False)

        inChannels = displacements + 2 + corrChannels
        self.fuse = nn.Sequential(
            nn.Conv2d(inChannels, 512, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Conv2d(512, channels, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.ReLU(inplace=True))

    def forward(self, lidar, image):
        if lidar.shape[2:] != image.shape[2:]:
            raise ValueError(f'LiDAR and camera feature maps must have the same size, '
                             f'got {tuple(lidar.shape[2:])} and {tuple(image.shape[2:])}')
        lidarProj = self.projLidar(lidar)
        cost = correlation(F.normalize(lidarProj, dim=1), F.normalize(self.projCam(image), dim=1),
                           self.maxRows, self.maxCols)                                   # (B, D, H, W)

        weights = torch.softmax(cost * self.logSharpness.exp(), dim=1)
        offsets = torch.einsum('bdhw,dk->bkhw', weights, self.displacementGrid.to(weights.dtype))  # (B, 2, H, W)

        x = self.fuse(torch.cat((cost, offsets, lidarProj), dim=1))
        return torch.cat((x, lidar), dim=1), self.matching(weights, offsets)

    def windowIndex(self, height, width, device):
        '''(N, D) flat camera-cell index of each LiDAR cell's displacements, and (N, D) inside-the-map mask.'''
        key = (height, width, device)
        if getattr(self, '_windowKey', None) != key:
            qy, qx = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device),
                                    indexing='ij')
            grid = self.displacementGrid.to(device).long()                     # (D, 2) as (dx, dy)
            cx = qx.flatten()[:, None] + grid[None, :, 0]
            cy = qy.flatten()[:, None] + grid[None, :, 1]
            inside = (cx >= 0) & (cx < width) & (cy >= 0) & (cy < height)
            self._window = ((cy * width + cx).clamp(0, height * width - 1) * inside, inside)
            self._windowKey = key
        return self._window

    def matching(self, weights, offsets):
        B, D, height, width = weights.shape
        N = height * width
        index, inside = self.windowIndex(height, width, weights.device)
        perCell = weights.flatten(2).transpose(1, 2) * inside                  # (B, N, D)
        attention = weights.new_zeros(B, N, N).scatter_add_(2, index.expand(B, N, D), perCell)
        scale = offsets.new_tensor([max(width - 1, 1) / 2, max(height - 1, 1) / 2])
        normalized = offsets.flatten(2).transpose(1, 2) / scale                # cells -> [-1, 1] grid units
        return {'offsets': [normalized[:, :, None]], 'attention': [attention[:, None]], 'grid': (height, width)}
