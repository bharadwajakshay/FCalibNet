import torch.nn as nn
from model import efficientNet
from model.crossFeatureMatching import crossFeatureMatching
from model.featureAnalysis import featureAnalysis
from model.regressor import transRegression, rotRegression
import torch
import torchvision
from model.efficientNet import Conv2dNormActivation
from collections import OrderedDict
from torchinfo import summary
from model.crossFeatureHighlight import crossFeatureHighlight
from model.multiScale import backboneLevels, multiScaleEmbedding
import config

class fCalibNet(nn.Module):
    def __init__(self, multiScale=None, *args, **kwargs) -> None:
        '''multiScale: embed layer2 / layer3 detail into the cross-attention tokens (default
        config.multiScaleTokens['enabled']). Checkpoints without it load with multiScale=False.'''
        super().__init__(*args, **kwargs)
        self.multiScale = config.multiScaleTokens['enabled'] if multiScale is None else multiScale

        self.colorEfficientNet = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.DEFAULT)
        self.colorEfficientNet = torch.nn.Sequential(OrderedDict([*(list(self.colorEfficientNet.named_children())[:-2])]))

        self.lidarEfficientNet = torchvision.models.resnet50()
        # Replace the 1st layer to accept the 3-channel depth image (depth, intensity, valid mask)
        self.lidarEfficientNet.conv1 = nn.Conv2d(3, 64, kernel_size=(7,7), stride=(2,2), padding=(3,3), bias=False)

        self.lidarEfficientNet = torch.nn.Sequential(OrderedDict([*(list(self.lidarEfficientNet.named_children())[:-2])]))

        #TODO: This operation takes a lot of memory. This can be replaced by a 1x1 kernel.. Check if that works later
        # The depth image has the camera image's size, so both branches upscale the same way and their
        # feature maps line up (cross-attention needs the same feature-map height)
        self.lidarUpScaleNet = nn.Sequential(*[nn.ConvTranspose2d(2048,2048,kernel_size=(3,3),stride=(1,1)),nn.ConvTranspose2d(2048,1024,kernel_size=(3,3),stride=(1,1))])
        self.imageUpScaleNet = nn.Sequential(*[nn.ConvTranspose2d(2048,2048,kernel_size=(3,3),stride=(1,1)),nn.ConvTranspose2d(2048,1024,kernel_size=(3,3),stride=(1,1))])

        if self.multiScale:
            # layer2 (stride 8) and layer3 (stride 16) detail added to each branch's stride-32 tokens
            detail = config.multiScaleTokens['detailChannels']
            self.colorMultiScale = multiScaleEmbedding(1024, detailChannels=detail)
            self.lidarMultiScale = multiScaleEmbedding(1024, detailChannels=detail)

        # self.featureAnalysis = featureAnalysis()
        self.featureAnalysis = crossFeatureHighlight()
        self.featureMatching = crossFeatureMatching()
        
        # Regressor input size depends on the input resolution: find it with a dummy pass
        # (eval mode so the dummy pass does not touch the BatchNorm running statistics)
        self.eval()
        with torch.no_grad():
            featureLength = self.extractFeatures(torch.zeros(1,3,config.imageHeight,config.imageWidth),
                                                 torch.zeros(1,3,config.imageHeight,config.imageWidth))[0].shape[-1]
        self.train()

        self.transRegression = transRegression(featureLength, scale=config.translationScale)
        self.rotRegression = rotRegression(featureLength)
    


    
    def extractFeatures(self, colorImage, lidarImage):
        if self.multiScale:
            colorLayer2, colorLayer3, colorFeatureMap = backboneLevels(self.colorEfficientNet, colorImage)
            lidarLayer2, lidarLayer3, lidarFeatureMap = backboneLevels(self.lidarEfficientNet, lidarImage)
        else:
            colorFeatureMap = self.colorEfficientNet(colorImage)
            lidarFeatureMap = self.lidarEfficientNet(lidarImage)
        lidarBackboneGrid = lidarFeatureMap.shape[2:]

        colorFeatureMap = self.imageUpScaleNet(colorFeatureMap)
        lidarFeatureMap = self.lidarUpScaleNet(lidarFeatureMap)
        if self.multiScale:
            colorFeatureMap = self.colorMultiScale(colorFeatureMap, colorLayer2, colorLayer3)
            lidarFeatureMap = self.lidarMultiScale(lidarFeatureMap, lidarLayer2, lidarLayer3)

        x, matching = self.featureAnalysis(lidarFeatureMap, colorFeatureMap)
        # Backbone grid before the up-scaling: the up-scaling adds cells around it (see matchingLoss.py)
        matching['backboneGrid'] = tuple(lidarBackboneGrid)
        x = self.featureMatching(x)
        x = x.view(x.shape[0],x.shape[1],-1)
        return x, matching

    def forward(self, colorImage, lidarImage, returnMatching=False):
        '''Returns [rot, trans]; with returnMatching=True also the fusion's matching (for the matching loss).'''
        x, matching = self.extractFeatures(colorImage, lidarImage)
        trans = self.transRegression(x)
        rot = self.rotRegression(x)

        return [rot, trans, matching] if returnMatching else [rot, trans]
        
