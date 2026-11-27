import numpy as np
# Moving from PIL to opnvCV as PIL is much slower
# from PIL import Image
import cv2
import json
from torch.utils.data import Dataset
import matplotlib.pyplot as plt
import time
import logging
import torch
from torchvision import transforms
from nuscenes.utils.data_classes import LidarPointCloud
from dataLoaderUtils import range_projection, applyTransformation, renderLiDARImageOverLap



_debug = True



class dataLoader(Dataset):
    def __init__ (self, filename, arch='resnet',
                        mode='train', reducedList = False, overfit=False):
        logging.info(f"initializing data loader.")

        self.datafile = filename
    
        with open(self.datafile,'r') as jsonFile:
            self.data = json.load(jsonFile)
            
        self.arch = arch

        if self.arch == 'resnet':
            self.colorImageHeight = 224
            self.colorImageWidth = 740
        elif self.arch == 'swin':
            self.colorImageHeight = 256
            self.colorImageWidth = 845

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
           
        if mode =='test':
            if overfit and not reducedList:
                trainIdx = int(len(self.data)*0.8)
                
            self.data = self.data[trainIdx:testIdx]
       
        if mode =='evaluate':
            self.data = self.data[testIdx:]
            
        # Define preprocessing Pipeline
        self.imgTensorPreProc = transforms.Compose([
            transforms.ToTensor(),
            transforms.
            transforms.Resize((self.colorImageHeight,self.colorImageWidth),antialias=None),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
        
        self.ptCldPerProc =  transforms.Compose([transforms.ToTensor()])

        logging.info(f"Dataloader details.\n \
                     \t Filename:{filename}\n \
                     \t Image Dimensions: {self.colorImageHeight}x{self.colorImageWidth}\n \
                     \t Mode: {mode}\n \
                     \t Data Length: {len(self.data)}")

    def __len__(self):
        return(len(self.data))

    def __getitem__(self, key):
        return(self.getItem(key))
    
    def readimgfromfilePIL(self,pathToFile,resizeRows=None, resizeCols=None):
        # Moving from PIL to openCV
        
        image = cv2.imread(pathToFile,cv2.IMREAD_COLOR )
    
        if resizeRows != None and resizeCols != None:
            image = cv2.resize(image,(resizeCols,resizeRows),cv2.INTER_LINEAR)

        elif resizeRows != None and resizeCols == None:
            resizeRatio = resizeRows/image.shape[0]
            height = resizeRows
            width = image.shape[1] * resizeRatio
            image = cv2.resize(image,(int(np.round(width)),height),cv2.INTER_LINEAR)
        elif resizeRows == None and resizeCols != None:
            resizeRatio = resizeCols/image.shape[1]
            width = resizeCols
            height = image.shape[0] * resizeRatio
            image = cv2.resize(image,(width,int(np.round(height))),cv2.INTER_LINEAR)

        return(image.shape[1],image.shape[0],image)
    
    def readProjectionData(self,pathToFile):
        projectionData = np.fromfile(pathToFile,dtype=np.float64)
        
        return projectionData.reshape([64,900,-1])
    
    def readProjectionDataMemmap(self,pathToFile):        
        return np.memmap(pathToFile,dtype=np.float64, mode='r', shape=(64,900,5))
    
    def readTransform(self,strTransform, mode='TR'):
        transform = strTransform.replace('[','').replace(']','').split('\n')
        if mode == 'TR':
            matsize = [4,4]
        else:
            matsize = [3,4]
        mat = np.zeros(matsize)
        count = 0
        for each in transform:
            data = each.split(' ')
            array = []
            for eachelement in range(0,len(data)):
                if data[eachelement] != '':
                    array.append(float(data[eachelement]))

            mat[count,:] = np.asarray(array)
            count+=1

        return mat
    
    '''
    def normalizePtCld(self,ptcld):
        points = np.zeros_like(ptcld)
        mean = np.mean(ptcld,axis=(0,1))
        scale = np.linalg.norm(ptcld[:,:,:3],2,axis=2)
        points[:,:,:3] = ptcld[:,:,:3] - mean[:3]
        points[:,:,:3] /=scale.max()
        
        # Normalize intensity 
        points[:,:,-1] /= ptcld[:,:,-1].max(axis=(0,1))

        points[:,:,3] = ptcld[:,:,3]
        return points
    
    '''

    def normalizePtCld(self,ptcld):
        # The input structure to the normalize pointcloud is 
        # ptcld [h,w,0] = x
        # ptcld [h,w,1] = y
        # ptcld [h,w,2] = z
        # ptcld [h,w,3] = pixel validity recognized by -1 where pixel
        # ptcld [h,w,4] = pixel intensity
         
        # The data cannot be normalized directly as some values are -1 where data is not present.
        # This skews the represented mean and posibly scale. Hence. Need to get only valid points 
        # from the pointcloud to calculate the mean and scale

        assert len(ptcld.shape) == 3
        assert ptcld.shape[-1] == 5
        
        points = np.ones_like(ptcld)*-1


        [r,c] = np.where(ptcld[:,:,3]!=-1)

        mean = np.mean(ptcld[r,c,:3],axis=0)
        scale = np.linalg.norm(ptcld[r,c,:3],2,axis=1)
        meanSubPts = ptcld[r,c,:3] - mean[:3]
        meanSubPts /= scale.max()

        points[r,c,:3] = meanSubPts
        points[:,:,3:] = ptcld[:,:,3:]

        # Normalize intensity values
        points[r,c,-1] /= ptcld[r,c,-1].max()

        return points
    
        
        
        
    
    def getItem(self,key):
        
        #getItemStartTime = time.time()
        
        sample = self.data[key]

        trainImgFilename = sample['leftImageFP']
        pointCldFilename = sample['pointCldFP']
        
        if  sample['dataset'] == "kitti":
            pointcloud = np.fromfile(pointCldFilename, dtype=np.float32).reshape(-1, 4)
        elif sample['dataset'] == "nuscenes":
            pointcloud = LidarPointCloud.from_file(pointCldFilename)
        
        alignTransMat = np.asarray(sample['alignTransMat'])
        misAlignTransMat = np.asarray(sample['deAlignTransMat'])
        
        projectMat = np.asarray(sample['leftProjMat'])

        __, __, srcClrImg = self.readimgfromfilePIL(trainImgFilename)
        colorImage = self.imgTensorPreProc(np.array(srcClrImg, dtype=np.float32)/255)

        # get projection
        if  sample['dataset'] == "kitti":
            [__,pointcloudproj,intensityproj,__] = range_projection(pointcloud)
            
        elif sample['dataset'] == "nuscenes":
            
            # Velodyne HDL32E Specifications:
            #   Beams: 32
            #   FOV: +10 to -30
            #   No of points in one line: 1080
            #   Usable distance: 70m +/- 2cm
            [__,pointcloudproj,intensityproj,__] = range_projection(pointcloud, fov_up=10, fov_down=-30, proj_H=32,
                                                                    proj_W=1080, max_range=70)
            
        # combine intensity and pointcloud
        combinedPtCld = np.concatenate((pointcloudproj,np.expand_dims(intensityproj,2)),axis=2)
        
        
        # Combine alignment and misalignment transforms 
        totalTransform = np.matmul(misAlignTransMat, alignTransMat)
            
        normPtCld = self.normalizePtCld(combinedPtCld)

        
        # Apply the transformation
        trainPointCloud = np.ones([normPtCld.shape[0],normPtCld.shape[1],5], dtype=np.float32)
        trainPointCloud[:,:,:3] = applyTransformation(normPtCld[:,:,:3],totalTransform)
        trainPointCloud[:,:,3] = intensityproj
        trainPointCloud[:,:,4] = normPtCld[:,:,4]
        trainPointCloud = np.moveaxis(trainPointCloud,2,0)
        


        
        # Raw pointcloud
        rawPointCloud = np.ones([normPtCld.shape[0],normPtCld.shape[1],5], dtype=np.float32)
        rawPointCloud[:,:,:3] = normPtCld[:,:,:3]
        rawPointCloud[:,:,3] = intensityproj
        rawPointCloud[:,:,4] = normPtCld[:,:,4]
        rawPointCloud = np.moveaxis(rawPointCloud,2,0)
        
        
        
        if _debug:
            
            renderLiDARImageOverLap(np.moveaxis(rawPointCloud,0,2)[:,:,:3].reshape(-1,3).transpose(), srcClrImg, 
                                    alignTransMat, projectMat,np.eye(4), "testoverlapKitti.png" )
            
            pointsGT = applyTransformation(np.moveaxis(rawPointCloud,0,2)[:,:,:3],alignTransMat)
            pointsTrain = applyTransformation(pointsGT, misAlignTransMat)
            trainPointCloud = np.moveaxis(trainPointCloud,0,2)
            np.linalg.norm(pointsTrain.reshape(-1,3)- trainPointCloud.reshape(-1,4)[:,:3],ord=2,axis=1)
            
            print("Breakpoint")
            
    
        #getItemEndTime = time.time()
        #print(f"total timeElapsed={getItemEndTime - getItemStartTime}, \
        #        time to fetch color image={getcolorEndTime - getcolorStartTime}, \
        #        time to fetch 1st PC = {getpointsEndTime - getcolorEndTime}, \
        #        time to fetch 1st PC MemMap = {getpointsmemMapEndTime - getpointsEndTime} \
        #        time to fetch 2nd PC = {getgtpointsEndTime - getpointsmemMapEndTime}\
        #        time to fetch 2nd PC MemMap= {getgtpointsmemMapEndTime - getgtpointsEndTime}")


        return(colorImage, trainPointCloud, rawPointCloud, np.float32(misAlignTransMat), np.float32(alignTransMat), np.float32(projectMat))
