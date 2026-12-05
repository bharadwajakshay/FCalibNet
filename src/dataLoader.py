import os
import numpy as np
# Moving from PIL to opnvCV as PIL is much slower
import cv2
import json
from torch.utils.data import Dataset
import logging
from torchvision import transforms
from dataLoaderUtils import renderLiDARImageOverLap

import config


_debug = False


class dataLoader(Dataset):
    '''
    Reads samples from the index built by src/dataprep/src/dataindex.py.

    Each item is built from the raw files listed in the index entry:
        colorImage   (3, H, W)  RGB camera image, resized to config.imageHeight x config.imageWidth,
                                ImageNet-normalized
        depthImage   (3, H, W)  the de-calibrated LiDAR cloud projected onto the (resized) image plane:
                                  0: depth / maxRange   1: intensity (0..1)   2: valid-pixel mask
                                empty pixels are 0 in every channel
        lidarPoints  (N, 3)     N = config.lossPoints metric LiDAR-frame points that land on the
                                depth image (sampled with replacement if fewer). Used by the loss
                                and validation, which apply the transforms themselves.
        deAlignTransMat  (4, 4) de-calibration applied on top of the ground truth (the network target)
        alignTransMat    (4, 4) ground-truth LiDAR -> camera transform
        projMat          (3, 4) camera projection matrix rescaled to the resized image

    The network input cloud in the camera frame is  deAlignTransMat @ alignTransMat @ p.
    '''
    def __init__ (self, filename,
                        mode='train', reducedList = False, overfit=False):
        logging.info(f"initializing data loader.")

        self.datafile = filename

        with open(self.datafile,'r') as jsonFile:
            index = json.load(jsonFile)
        # Index from dataprep/src/dataindex.py: {'meta': ..., 'samples': [...]}; older files are a plain list
        self.data = index['samples'] if isinstance(index, dict) else index
        # Relative file paths in the index are joined with the data root: $FCALIB_DATA_ROOT
        # (/datasets in Docker / Apptainer), else the root the index was built from
        meta = index.get('meta', {}) if isinstance(index, dict) else {}
        self.dataRoot = os.environ.get('FCALIB_DATA_ROOT') or meta.get('dataRoot', '')

        self.colorImageHeight = config.imageHeight
        self.colorImageWidth = config.imageWidth
        self.lossPoints = config.lossPoints
        self.minDepth = config.minDepth
        self.mode = mode

        if self.data and 'split' in self.data[0]:
            # 'train' / 'val' / 'test' select a split ('evaluate' = 'test'); 'whole' keeps everything
            split = {'evaluate': 'test'}.get(mode, mode)
            if split != 'whole':
                self.data = [sample for sample in self.data if sample['split'] == split]
            if reducedList:
                self.data = self.data[:300 if split == 'train' else 200]
            elif overfit and split == 'train':
                self.data = self.data[:10000]
        else:
            self.legacySplit(mode, reducedList, overfit)

        # Define preprocessing Pipeline (the image is resized with OpenCV before this)
        self.imgTensorPreProc = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

        logging.info(f"Dataloader details.\n \
                     \t Filename:{filename}\n \
                     \t Data root:{self.dataRoot}\n \
                     \t Image Dimensions: {self.colorImageHeight}x{self.colorImageWidth}\n \
                     \t Loss points per sample: {self.lossPoints}\n \
                     \t Mode: {mode}\n \
                     \t Data Length: {len(self.data)}")

    def legacySplit(self, mode, reducedList, overfit):
        # Older index files have no split field: split by position in the list
        if not reducedList:
            trainIdx = int(len(self.data)*0.8)
        else:
            trainIdx = 300

        if not reducedList:
            testIdx = int(len(self.data)*0.9)
        else:
            testIdx = 500

        if overfit and not reducedList:
            trainIdx = 10000

        if mode =='train':
            self.data = self.data[:trainIdx]

        if mode in ('test', 'val'):
            if overfit and not reducedList:
                trainIdx = int(len(self.data)*0.8)

            self.data = self.data[trainIdx:testIdx]

        if mode =='evaluate':
            self.data = self.data[testIdx:]

    def __len__(self):
        return(len(self.data))

    def __getitem__(self, key):
        return(self.getItem(key))

    def readColorImage(self, pathToFile):
        # Returns the RGB image resized to the network size and the (sx, sy) scale applied
        image = cv2.imread(pathToFile, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Unable to read image {pathToFile}")
        # OpenCV loads BGR; the pretrained ResNet and ImageNet mean/std expect RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        srcHeight, srcWidth = image.shape[:2]
        image = cv2.resize(image, (self.colorImageWidth, self.colorImageHeight), interpolation=cv2.INTER_LINEAR)
        scale = (self.colorImageWidth/srcWidth, self.colorImageHeight/srcHeight)
        return image, scale

    def projectToDepthImage(self, points, intensity, transform, projMat, maxRange):
        '''
        Projects LiDAR-frame points through transform (LiDAR -> camera) and projMat onto the
        image plane and rasterizes a sparse depth image, keeping the nearest point per pixel.
        Returns the (3, H, W) depth image and the indices of the points that landed on it.
        '''
        height, width = self.colorImageHeight, self.colorImageWidth

        camPoints = points @ transform[:3,:3].T + transform[:3,3]
        homPoints = np.concatenate((camPoints, np.ones((camPoints.shape[0],1))), axis=1)
        pixels = homPoints @ projMat.T
        depth = pixels[:,2]

        inFront = depth > self.minDepth
        u = np.full(depth.shape, -1, dtype=np.int64)
        v = np.full(depth.shape, -1, dtype=np.int64)
        u[inFront] = np.floor(pixels[inFront,0]/depth[inFront]).astype(np.int64)
        v[inFront] = np.floor(pixels[inFront,1]/depth[inFront]).astype(np.int64)

        visible = inFront & (depth < maxRange) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        visibleIdx = np.flatnonzero(visible)

        depthImage = np.zeros((3, height, width), dtype=np.float32)
        if visibleIdx.size:
            # Write far points first so the nearest point of each pixel is written last and wins
            order = visibleIdx[np.argsort(-depth[visibleIdx])]
            depthImage[0, v[order], u[order]] = depth[order]/maxRange
            depthImage[1, v[order], u[order]] = intensity[order]
            depthImage[2, v[order], u[order]] = 1.0

        return depthImage, visibleIdx

    def sampleLossPoints(self, points, visibleIdx):
        # Fixed number of points per sample so batches stack. Validation always picks the same points.
        candidates = visibleIdx if visibleIdx.size else np.arange(points.shape[0])
        rng = np.random.default_rng() if self.mode == 'train' else np.random.default_rng(0)
        choice = rng.choice(candidates, self.lossPoints, replace=candidates.size < self.lossPoints)
        return points[choice]

    def getItem(self,key):

        sample = self.data[key]

        trainImgFilename = os.path.join(self.dataRoot, sample['leftImageFP'])
        pointCldFilename = os.path.join(self.dataRoot, sample['pointCldFP'])

        # x, y, z, intensity (nuScenes / Lyft files carry a 5th ring-index value)
        pointcloud = np.fromfile(pointCldFilename, dtype=np.float32).reshape(-1, sample.get('ptCldDims', 4))[:, :4]
        maxRange = sample.get('lidar', {}).get('maxRange', 80)

        # Drop empty (0,0,0) returns and points beyond the LiDAR range
        dist = np.linalg.norm(pointcloud[:,:3], axis=1)
        pointcloud = pointcloud[(dist > 0) & (dist < maxRange)]
        points = pointcloud[:,:3].astype(np.float64)
        # KITTI intensity is 0..1, nuScenes / Lyft 0..255: scale per scan
        intensity = pointcloud[:,3]
        if intensity.size and intensity.max() > 0:
            intensity = intensity/intensity.max()

        alignTransMat = np.asarray(sample['alignTransMat'])
        misAlignTransMat = np.asarray(sample['deAlignTransMat'])

        srcClrImg, (sx, sy) = self.readColorImage(trainImgFilename)
        colorImage = self.imgTensorPreProc(np.array(srcClrImg, dtype=np.float32)/255)

        # The projection matrix follows the image resize: scale the u and v rows
        projectMat = np.diag([sx, sy, 1.0]) @ np.asarray(sample['leftProjMat'])

        # Depth image of the de-calibrated cloud: this is what the network sees
        totalTransform = misAlignTransMat @ alignTransMat
        depthImage, visibleIdx = self.projectToDepthImage(points, intensity, totalTransform, projectMat, maxRange)

        lidarPoints = self.sampleLossPoints(points, visibleIdx)

        if _debug:
            renderLiDARImageOverLap(points.T, srcClrImg, alignTransMat, projectMat, np.eye(4), "testoverlapGT.png")
            renderLiDARImageOverLap(points.T, srcClrImg, totalTransform, projectMat, np.eye(4), "testoverlapDeCalib.png")

        return(colorImage, depthImage, np.float32(lidarPoints), np.float32(misAlignTransMat),
               np.float32(alignTransMat), np.float32(projectMat))
