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
    Output: concatenation with the LiDAR feature map, (B, 2C, H, W), as crossFeatureHighlight, and None
    for the matching (only the cross-attention's matching is supervised / evaluated).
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
        return torch.cat((x, lidar), dim=1), None
