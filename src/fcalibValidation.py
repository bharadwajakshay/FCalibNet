import torch
from common import tensorTools
from scipy.spatial.transform import Rotation as R

import numpy as np
from tqdm import tqdm
import config
from model.matchingLoss import matchingLoss

def valitation(model, dataLoader, device, showProgress=True):
    # The loader drops the last incomplete batch, so every batch has dataLoader.batch_size samples
    nSamples = len(dataLoader)*dataLoader.batch_size
    simpleDistanceSE3 = np.empty((nSamples,3))
    eucledianDistance = np.empty((nSamples,3))
    translation = np.empty((nSamples,3))
    eulerAngle = np.empty((nSamples,3))
    translationGT = np.empty((nSamples,3))
    eulerAngleGT = np.empty((nSamples,3))
    # Flow end-point error (feature cells) of the attention's matching, per sample
    flowEPE = np.empty(nSamples)
    epeOnly = matchingLoss(**{**config.matchingSupervision, 'attentionWeight': 0})

    for dataBatch, data in tqdm(enumerate(dataLoader,0),total=len(dataLoader),disable=not showProgress):
        
        colorImage, depthImage, lidarPoints, gtTransfrom, initAlignTransform, projectionMat, flowImage = data
        colorImage = colorImage.to(device)
        depthImage = depthImage.to(device)
        lidarPoints = lidarPoints.to(device)
        projectionMat = projectionMat.to(device)
        gtTransfrom = gtTransfrom.to(device)
        initAlignTransform = initAlignTransform.to(device)
        [predRot, predTrans, matching] = model(colorImage, depthImage, returnMatching=True)
        batchSlice = slice(dataBatch*colorImage.shape[0], (dataBatch+1)*colorImage.shape[0])
        if matching is not None:
            _, stats = epeOnly(matching, flowImage.to(device))
            flowEPE[batchSlice] = stats['epe'].cpu().numpy()
        else:   # cost volume: no attention matching to evaluate
            flowEPE[batchSlice] = np.nan

   
        # Ground-truth aligned points and the de-calibrated points the network sees (camera frame, metres)
        gtLidarImage = tensorTools.applyTransformationOnTensor(lidarPoints,initAlignTransform)
        deCalibPoints = tensorTools.applyTransformationOnTensor(lidarPoints, torch.bmm(gtTransfrom, initAlignTransform))
        
        predRotMat = tensorTools.quaternion_to_matrix(predRot)
        
        predictedTR = tensorTools.convSO3NTToSE3(predRotMat,predTrans)
        
        RtR = torch.bmm(tensorTools.calculateInvRTTensorWhole(predictedTR),gtTransfrom.to(predictedTR.device))
        I = torch.eye(RtR.shape[1]).unsqueeze(0).to(RtR.device)
        I = I.repeat((RtR.shape[0],1,1))
        
        # Eucledian distance
        invTransformMat = tensorTools.calculateInvRTTensorWhole(predictedTR)
        transformedPoints = tensorTools.applyTransformationOnTensor(deCalibPoints, invTransformMat)
        eucledeanDist = torch.norm(gtLidarImage-transformedPoints,2,dim=2)
        
        # get angular error 
        

        for idx in range(0, RtR.shape[0]):
            globalIdx = dataBatch*RtR.shape[0] + idx
            simpleDistanceSE3[globalIdx] = torch.norm((RtR[idx,:,:] - I[idx,:,:]),'fro').cpu().detach().numpy()
            
            # Eucledean Distance
            eucledianDistance[globalIdx] =  torch.mean(eucledeanDist[idx,:]).detach().cpu().numpy()
            
            # Rotation
            rPred = R.from_matrix(predictedTR[idx,:3,:3].cpu().detach().numpy())
            eulerAngle[globalIdx,:] = rPred.as_euler('zxy', degrees=True)

            # Get GT rotation
            rGT = R.from_matrix(gtTransfrom[idx,:3,:3].cpu().detach().numpy())
            eulerAngleGT[globalIdx,:] = rGT.as_euler('zxy', degrees=True)

            # Translation
            translation[globalIdx,:] = predictedTR[idx,:3,3].cpu().detach().numpy()

            # GT Translation
            translationGT[globalIdx,:] = gtTransfrom[idx,:3,3].cpu().detach().numpy()
            

        
    absoluteAngularError = np.abs(eulerAngleGT - eulerAngle)
    absoluteTranslationError = np.abs(translationGT - translation)
        
    return(simpleDistanceSE3,eucledianDistance, translation, eulerAngle, absoluteAngularError, absoluteTranslationError,
           flowEPE)    
        