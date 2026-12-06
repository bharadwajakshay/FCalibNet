import torch
import torch.nn as nn
import torch.nn.functional as F


def matchingTargets(flowImage, grid, backboneGrid, stride, minPixels, withDistribution=True):
    '''
    Ground-truth matching per LiDAR token, from the calibration flow of the dataloader.

    flowImage (B, 3, H, W): at each pixel of the de-calibrated depth image, (du, dv, valid) to where
    its LiDAR point really appears in the camera image. Feature-map geometry: backbone cell i is
    centred on input pixel stride*i (ResNet, stride 32); the up-scaling (two 3x3 transposed convs)
    adds pad = (grid - backboneGrid) / 2 cells on each side, so a pixel at column c sits at feature
    column c/stride + pad (rows likewise). All targets are in feature cells.

    Each depth-image pixel belongs to the LiDAR token whose centre is nearest. For a token q:
        offset   mean true camera position of its pixels minus q's own position: where the camera
                 content of the token's LiDAR points is (the attention offsets' convention)
        dist     the true camera positions bilinearly splatted over the camera tokens, normalized:
                 which camera tokens q should attend to (withDistribution)
        valid    q has at least minPixels pixels whose true position is inside the feature map
    Returns offset (B, N, 2) as (dx, dy), dist (B, N, N) or None, valid (B, N) bool; N = H*W cells.
    '''
    B, _, H, W = flowImage.shape
    rows, cols = grid
    padY, padX = (rows - backboneGrid[0]) / 2, (cols - backboneGrid[1]) / 2
    N = rows * cols
    device = flowImage.device

    b, r, c = (flowImage[:, 2] > 0.5).nonzero(as_tuple=True)
    du, dv = flowImage[b, 0, r, c], flowImage[b, 1, r, c]
    r, c = r.float(), c.float()

    qx = (torch.round(c / stride) + padX).clamp(0, cols - 1)
    qy = (torch.round(r / stride) + padY).clamp(0, rows - 1)
    gx = (c + du) / stride + padX
    gy = (r + dv) / stride + padY
    inside = (gx >= 0) & (gx <= cols - 1) & (gy >= 0) & (gy <= rows - 1)
    b, qx, qy, gx, gy = b[inside], qx[inside], qy[inside], gx[inside], gy[inside]

    token = b * N + (qy * cols + qx).long()                         # flat (sample, LiDAR token)
    count = torch.zeros(B * N, device=device).index_add_(0, token, torch.ones_like(gx))
    gsum = torch.zeros(B * N, 2, device=device).index_add_(0, token, torch.stack((gx, gy), dim=1))
    valid = (count >= minPixels).view(B, N)

    cellY, cellX = torch.meshgrid(torch.arange(rows, device=device, dtype=torch.float32),
                                  torch.arange(cols, device=device, dtype=torch.float32), indexing='ij')
    centres = torch.stack((cellX.flatten(), cellY.flatten()), dim=1)               # (N, 2) as (x, y)
    offset = (gsum / count.clamp(min=1)[:, None]).view(B, N, 2) - centres[None]

    dist = None
    if withDistribution:
        x0, y0 = gx.floor(), gy.floor()
        wx, wy = gx - x0, gy - y0
        x1, y1 = (x0 + 1).clamp(max=cols - 1), (y0 + 1).clamp(max=rows - 1)
        dist = torch.zeros(B * N * N, device=device)
        for xs, ys, w in ((x0, y0, (1 - wx) * (1 - wy)), (x1, y0, wx * (1 - wy)),
                          (x0, y1, (1 - wx) * wy), (x1, y1, wx * wy)):
            dist.index_add_(0, token * N + (ys * cols + xs).long(), w)
        dist = (dist.view(B * N, N) / count.clamp(min=1)[:, None]).view(B, N, N)
    return offset, dist, valid


class matchingLoss(nn.Module):
    '''
    Supervises the fusion's matching (cross-attention or cost volume, same format) with the
    ground-truth calibration flow, so it has to
    find, for each LiDAR token, the camera tokens of the same points (not only regress a pose):

        flow       SmoothL1 between each supervised head's offset and the true offset (cells)
        attention  cross-entropy between each supervised head's attention over the camera tokens
                   and the true distribution (bilinear splat of the true positions)

    Both are averaged over the valid LiDAR tokens, the supervised heads (the first `supervisedHeads`
    of each layer; the others stay free for context) and the layers.
    Also returns the end-point error per sample: distance (cells) between the mean offset of the
    supervised heads of the last layer and the true offset, averaged over valid tokens; the direct
    measure of whether the network matches. NaN for samples without valid tokens.
    '''
    def __init__(self, flowWeight=1.0, attentionWeight=1.0, supervisedHeads=4, minPixels=3, featureStride=32):
        super().__init__()
        self.flowWeight, self.attentionWeight = flowWeight, attentionWeight
        self.supervisedHeads, self.minPixels, self.stride = supervisedHeads, minPixels, featureStride

    def forward(self, matching, flowImage):
        rows, cols = matching['grid']
        target, dist, valid = matchingTargets(flowImage, matching['grid'], matching['backboneGrid'], self.stride,
                                              self.minPixels, withDistribution=self.attentionWeight > 0)
        validF = valid.float()
        nValid = validF.sum().clamp(min=1)
        toCells = flowImage.new_tensor([(cols - 1) / 2, (rows - 1) / 2])   # normalized grid units -> cells
        heads = self.supervisedHeads

        flowLoss = attentionLoss = flowImage.new_zeros(())
        for offsets, attention in zip(matching['offsets'], matching['attention']):
            pred = offsets[:, :, :heads].float() * toCells                                  # (B, N, h, 2)
            err = F.smooth_l1_loss(pred, target[:, :, None].expand_as(pred), reduction='none').sum(-1)
            flowLoss = flowLoss + (err.mean(-1) * validF).sum() / nValid
            if dist is not None:
                logAtt = attention[:, :heads].float().clamp_min(1e-8).log()                 # (B, h, N, N)
                ce = -(dist[:, None] * logAtt).sum(-1).mean(1)                              # (B, N)
                attentionLoss = attentionLoss + (ce * validF).sum() / nValid
        layers = len(matching['offsets'])
        flowLoss, attentionLoss = flowLoss / layers, attentionLoss / layers

        with torch.no_grad():
            last = matching['offsets'][-1][:, :, :heads].float().mean(2) * toCells        # (B, N, 2)
            epe = ((last - target).norm(dim=-1) * validF).sum(1) / validF.sum(1)            # NaN without valid tokens

        total = self.flowWeight * flowLoss + self.attentionWeight * attentionLoss
        return total, {'flow': flowLoss.detach(), 'attention': attentionLoss.detach(), 'epe': epe}
