import torch
import torch.nn as nn
import torch.nn.functional as F


def backboneLevels(backbone, x):
    '''Runs a ResNet trunk (Sequential of its named children up to layer4), returning the layer2
    (stride 8), layer3 (stride 16) and final layer4 (stride 32) feature maps.'''
    levels = {}
    for name, module in backbone.named_children():
        x = module(x)
        levels[name] = x
    return levels['layer2'], levels['layer3'], x


def convBlock(inChannels, outChannels, stride=1):
    return nn.Sequential(nn.Conv2d(inChannels, outChannels, kernel_size=3, stride=stride, padding=1, bias=False),
                         nn.BatchNorm2d(outChannels), nn.ReLU(inplace=True))


class multiScaleEmbedding(nn.Module):
    '''
    Embeds finer ResNet features into the stride-32 tokens of the cross-attention, so each token carries
    the detail of its cell (edges, thin structures, exact positions) along with the deep features.

    A stride-32 cell i is centred on input pixel 32*i, as are stride-16 cell 2i and stride-8 cell 4i.
    So a 3x3 stride-2 conv (padding 1) on layer3, and two of them on layer2, give maps on the layer4
    grid whose cell i summarizes the finer cells around the same centre: a learned, detail-preserving
    downsampling (more channels, not an average). Both are merged by a 1x1 conv and added to the
    up-scaled feature map at the cells that hold the backbone grid (the up-scaling pads `pad` cells
    around it, which get no detail).

    The merge ends in a BatchNorm whose weight starts at 0: the embedding starts as an exact no-op, so
    the network starts as the stride-32 model and learns how much detail to let in.

    forward(features (B, C, H, W) up-scaled map, layer2 (B, 512, h8, w8), layer3 (B, 1024, h16, w16))
    returns (B, C, H, W).
    '''
    def __init__(self, channels=1024, layer2Channels=512, layer3Channels=1024, detailChannels=256):
        super().__init__()
        self.fromLayer3 = convBlock(layer3Channels, detailChannels, stride=2)
        self.fromLayer2 = nn.Sequential(convBlock(layer2Channels, detailChannels, stride=2),
                                        convBlock(detailChannels, detailChannels, stride=2))
        self.merge = nn.Sequential(nn.Conv2d(2 * detailChannels, channels, kernel_size=1, bias=False),
                                   nn.BatchNorm2d(channels))
        nn.init.zeros_(self.merge[1].weight)

    def forward(self, features, layer2, layer3):
        detail = torch.cat((self.fromLayer2(layer2), self.fromLayer3(layer3)), dim=1)
        detail = self.merge(detail)                                                   # (B, C, h32, w32)
        padY, padX = features.shape[2] - detail.shape[2], features.shape[3] - detail.shape[3]
        if padY < 0 or padX < 0 or padY % 2 or padX % 2:
            raise ValueError(f'detail map {tuple(detail.shape[2:])} does not centre in the feature map '
                             f'{tuple(features.shape[2:])}')
        return features + F.pad(detail, (padX // 2, padX // 2, padY // 2, padY // 2))
