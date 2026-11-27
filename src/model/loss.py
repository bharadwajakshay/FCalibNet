import torch
import torch.nn as nn
import numpy as np
from common import tensorTools, pytorch3D 

from external.Chamfer3D.dist_chamfer_3D import chamfer_3DDist

from dataLoaderUtils import renderLiDARImageOverLap

import config
import logging

from tqdm import tqdm

from sklearn.neighbors import KernelDensity
chamfer_dist = chamfer_3DDist()

from joblib import Parallel, delayed

_debug = False


class getLoss(nn.Module):
    def __init__(self, device = 'cuda', *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.loss = config.loss
        self.lossWeight = config.lossWeight
        self.device = device
        logging.info(f"Initializing the loss function. Loss details:\n \
                     \t Loss Options:[{config.loss}]\n \
                     \t Loss Weight: [{config.lossWeight}]")
    
    '''
    def kde(self,point_cloud, bandwidth, grid_points):
        n = point_cloud.shape[0]
        d = point_cloud.shape[1]
        kde_values = torch.zeros(grid_points.shape[0])
        for i in range(grid_points.shape[0]):
            diff = point_cloud - grid_points[i]
            norm_sq = torch.sum(diff ** 2, dim=1)
            del diff
            kde_values[i] = torch.sum(torch.exp(-norm_sq / (2 * bandwidth ** 2)))
        kde_values /= (n * (bandwidth * np.sqrt(2 * np.pi)) ** d)
        return kde_values
    '''
    def kl_divergence(self, p, q):
        # Flatten the voxel grids
        p = p.flatten()
        q = q.flatten()
    
        # Ensure no zeros in q for numerical stability
        q = torch.where(q == 0, torch.ones_like(q) * 1e-10, q)
    
        # Compute KL divergence
        kl_div = torch.sum(p * torch.log(p / q))
        return kl_div

    
    def ptCld2VoxelGrid(self, point_cloud, min_coords, max_coords, grid_size):
        voxel_grid = torch.zeros((point_cloud.shape[0],grid_size, grid_size, grid_size), dtype=torch.float32)
        voxel_size = (max_coords - min_coords) / grid_size
        
        # Currently taking a lot of time. Need to parallelize
        voxel_indicesBatch = ((point_cloud - min_coords.unsqueeze(1)) / voxel_size.unsqueeze(1)).long()
        cond1 = (voxel_indicesBatch<grid_size)
        cond2 = (voxel_indicesBatch >= 0)
        cond = (cond1[:,:,0] & cond1[:,:,1] & cond1[:,:,2])&(cond2[:,:,0] & cond2[:,:,1] & cond2[:,:,2]) 


        
        for batch in tqdm(range(point_cloud.shape[0])):

            """
            # Calculate voxel indices for each point
            voxel_indices = ((point_cloud[batch,:,:] - min_coords[batch,:]) / voxel_size[batch,:]).long()
    
            x = (voxel_indices<grid_size)
            y = (voxel_indices >= 0)
            truth = (x[:,0] & x[:,1] & x[:,2])&(y[:,0] & y[:,1] & y[:,2])

            voxel_grid1 = torch.zeros((grid_size, grid_size, grid_size), dtype=torch.float32,device=voxel_indices.device)

            
            voxel_grid2 = torch.zeros((grid_size, grid_size, grid_size), dtype=torch.float32,device=voxel_grid.device)
            voxel_grid2[voxel_indicesBatch[batch,cond[batch]]] +=1 
            """

            for idx in voxel_indicesBatch[batch,cond[batch,:]]:
                    voxel_grid[batch,idx[0], idx[1], idx[2]] += 1
            
    
            # Normalize to create a probability distribution
            voxel_grid[batch,:,:] /= torch.sum(voxel_grid[batch,:,:])
        
        return voxel_grid
    
        
    def forward(self, predTR, colorImg, lidarImg, lidarImgRAW, gtTR, alignMatrix, projMat):
        
        lidarImgRAW = lidarImgRAW
        alignMatrix = alignMatrix

        gtTR = gtTR
        
        rot = pytorch3D.quaternion_to_matrix(predTR[0])
        transformationMat =  tensorTools.convSO3NTToSE3(rot,predTR[1])
        invTransformMat = tensorTools.calculateInvRTTensorWhole(transformationMat)
        transformedPoints = tensorTools.applyTransformationOnTensor(lidarImg[:,:3,:,:].moveaxis(1,3), invTransformMat)

        # Align the points raw
        lidarImgGT = tensorTools.applyTransformationOnTensor(lidarImgRAW[:,:3,:,:].moveaxis(1,3),alignMatrix)

        # Debug:
        if _debug:
            gtLidarNP = lidarImgGT.cpu().numpy()
            for batch in range(0,alignMatrix.shape[1]):
                renderLiDARImageOverLap(gtLidarNP[batch,:,:,:].reshape(-1,3).transpose(),
                                        np.moveaxis(colorImg[batch,:,:,:].cpu().numpy(),0,2), np.eye(4), projMat[batch,:,:].cpu().numpy(),
                                        np.eye(4), f'testoverlapfromtensor{batch}.png')
                
                print("Breakpoint")
                

        
        WEUCLoss = torch.tensor(0,device=self.device)
        EUCLoss = torch.tensor(0,device=self.device)
        CHAMPLoss = torch.tensor(0,device=self.device)
        EMDLoss = torch.tensor(0,device=self.device)
        MANLoss = torch.tensor(0,device=self.device)
        geodesicLoss = torch.tensor(0,device=self.device)
        
        if ("WEUC" in self.loss) or ("EUC" in self.loss):
            # get Eucledian distance
            eucledeanDistance = torch.norm(lidarImgGT.transpose(1,3)[:,:,:,:3]-transformedPoints,2,dim=3)

            if("WEUC" in self.loss):
                # get Weighted Euclidian distance
                rangeImg = torch.norm(transformedPoints,2,dim=3)
                idx = torch.where(rangeImg < 1)
                rangeImg = rangeImg.clone()
                rangeImg[rangeImg < 1] = 1e-5
        
                weightImg = torch.div(80, rangeImg)
                weightImg = weightImg.clone()
                weightImg[idx] = 0
                weightedEucledeanDist = eucledeanDistance * weightImg

                mean = weightedEucledeanDist.view(weightedEucledeanDist.shape[0],-1).mean(-1,keepdim=True).mean()

                # get weight of the loss function
                lossweight = self.lossWeight[self.loss.index("WEUC")]

                WEUCLoss = mean*lossweight
                
            elif ("EUC" in self.loss):
                mean = eucledeanDistance.view(eucledeanDistance.shape[0],-1).mean(-1,keepdim=True).mean()
                lossweight = self.lossWeight[self.loss.index("EUC")]
                EUCLoss = mean*lossweight

        if ("MANHATTAN" in self.loss):
            manhattanDistance = torch.norm(lidarImgGT-transformedPoints,1,dim=3)
            mean = manhattanDistance.view(manhattanDistance.shape[0],-1).mean(-1,keepdim=True).mean()
            lossweight = self.lossWeight[self.loss.index("MANHATTAN")]
            MANLoss = mean * lossweight

        if ("CHAMP" in self.loss):
            # Get Champer distance'
            d1, d2, _, _ = chamfer_dist(transformedPoints.reshape((transformedPoints.shape[0],-1,3)),
                                        lidarImgGT.transpose(1,3)[:,:,:,:3].reshape((lidarImgGT.shape[0],-1, 3)))
            d1 = torch.mean(torch.sqrt(d1))
            d2 = torch.mean(torch.sqrt(d2))
            d = (d1 + d2) / 2
            lossweight = self.lossWeight[self.loss.index("CHAMP")]
            CHAMPLoss = d * lossweight
        else:
            CHAMPLoss = torch.tensor(0)


        if ("CHORDAL" in self.loss):
            # Adding Chordal Distance
            # ChordalDistance = ||R1 - R2||F
            chordalDist = torch.empty((transformationMat.shape[0])).cuda()
            for batch in range(transformationMat.shape[0]):
                chordalDist[batch] = torch.linalg.matrix_norm(transformationMat[batch,:3,:3] - gtTR[batch,:3,:3],'fro')
            
            lossweight = self.lossWeight[self.loss.index("CHORDAL")]

            chordaLoss = lossweight * chordalDist.mean()
        else:
            chordaLoss = torch.tensor(0)
            
        if ("GEODESIC" in self.loss):
            eps = 1e-7
            R_diffs = rot @ gtTR[:,:3,:3].permute(0, 2, 1)

            # See: https://github.com/pytorch/pytorch/issues/7500#issuecomment-502122839.

            traces = R_diffs.diagonal(dim1=-2, dim2=-1).sum(-1)
            dists = torch.acos(torch.clamp((traces - 1) / 2, -1 + eps, 1 - eps))
            dists = dists.sum()
            lossweight = self.lossWeight[self.loss.index("GEODESIC")]
            geodesicLoss = dists * lossweight
        else:
            geodesicLoss = torch.tensor(0)
            

        if ("EUCTR" in self.loss):
            eucledianMatDist = torch.linalg.norm(transformationMat[:,:3,3] - gtTR[:,:3,3],2,dim=1)
            lossweight = self.lossWeight[self.loss.index("EUCTR")]
            transfomTranslationLoss = lossweight * eucledianMatDist.mean()
        else:
            transfomTranslationLoss = torch.tensor(0)

        ## Implement KL divergence
        '''
        lidarImgGT = lidarImgGT.to("cpu")
        transformedPoints = transformedPoints.to("cpu")

        for batch in range(lidarImgGT.shape[0]):
            breakpoint
            gridNos = 50
            pointsgt = lidarImgGT[batch,:,:,:].reshape(-1,3)
            pointspred = transformedPoints[batch,:,:,:].reshape(-1,3)
            grid_x, grid_y, grid_z = torch.meshgrid(torch.linspace(float(torch.min(torch.min(pointsgt[:,0]),torch.min(pointspred[:,0]))),
                                                 float(torch.max(torch.max(pointsgt[:,0]),torch.max(pointspred[:,0]))),gridNos,dtype=torch.float32),
                                  torch.linspace(float(torch.min(torch.min(pointsgt[:,1]),torch.min(pointspred[:,1]))),
                                                 float(torch.max(torch.max(pointsgt[:,1]),torch.max(pointspred[:,1]))),gridNos,dtype=torch.float32),
                                  torch.linspace(float(torch.min(torch.min(pointsgt[:,2]),torch.min(pointspred[:,2]))),
                                                 float(torch.max(torch.max(pointsgt[:,2]),torch.max(pointspred[:,2]))),gridNos,dtype=torch.float32))
            
            grid = grid_points = torch.stack([grid_x.flatten(), grid_y.flatten(), grid_z.flatten()], dim=-1).to(pointsgt.device)
            ptKDEPred = self.kde(pointspred,0.1,grid)
            print("Breakpoint")
        '''
            
        minCords = torch.min(torch.cat([lidarImgGT.reshape((lidarImgGT.shape[0],lidarImgGT.shape[1]*lidarImgGT.shape[2],lidarImgGT.shape[3])),
                                       transformedPoints.reshape((lidarImgGT.shape[0],lidarImgGT.shape[1]*lidarImgGT.shape[2],lidarImgGT.shape[3]))],dim=1),dim=1).values
        maxCords = torch.max(torch.cat([lidarImgGT.reshape((lidarImgGT.shape[0],lidarImgGT.shape[1]*lidarImgGT.shape[2],lidarImgGT.shape[3])),
                                       transformedPoints.reshape((lidarImgGT.shape[0],lidarImgGT.shape[1]*lidarImgGT.shape[2],lidarImgGT.shape[3]))],dim=1),dim=1).values
        
        gridSize = 32
        
        '''
        # Test Grid
        # Generate synthetic point cloud data
        np.random.seed(0)
        point_cloud1 = np.random.multivariate_normal([0, 0, 0], np.eye(3), 1000)
        point_cloud2 = np.random.multivariate_normal([1, 1, 1], np.eye(3), 1000)

        # Convert to PyTorch tensors
        point_cloud1 = torch.tensor(point_cloud1, dtype=torch.float32)
        point_cloud2 = torch.tensor(point_cloud2, dtype=torch.float32)
        
        min_coords = torch.min(torch.cat([point_cloud1, point_cloud2]), dim=0).values
        max_coords = torch.max(torch.cat([point_cloud1, point_cloud2]), dim=0).values
        '''
        
        voxel_grid1 = self.ptCld2VoxelGrid(lidarImgGT.reshape((lidarImgGT.shape[0],lidarImgGT.shape[1]*lidarImgGT.shape[2],lidarImgGT.shape[3])),
                                           minCords, maxCords, gridSize)
        voxel_grid2 = self.ptCld2VoxelGrid(transformedPoints.reshape((lidarImgGT.shape[0],lidarImgGT.shape[1]*lidarImgGT.shape[2],lidarImgGT.shape[3])),
                                           minCords, maxCords, gridSize)
        
        kL_distance = self.kl_divergence(voxel_grid1,voxel_grid2)


        totalLoss = WEUCLoss + EMDLoss +\
                    CHAMPLoss + EUCLoss +\
                    chordaLoss + transfomTranslationLoss +\
                    MANLoss + geodesicLoss
        
        return(totalLoss)
        
        