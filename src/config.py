import os
# Token cross-attention with 2D positional encoding and match offsets (model/crossAttention.py).
# Checkpoints of the earlier FCalib_w_RESNET_n_Crossattention runs do not load into this architecture.
name = "FCalib_w_RESNET_n_PosCrossAttention"
mode = "Train" # Train / # Evaluate
# Index built by src/dataprep/src/dataindex.py (default output: <repo>/data/dataIndex.json)
datasetFile = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'dataIndex.json')
# Validation index built by src/dataprep/src/valset.py: KITTI image_3 frames from the sequences not in the
# training split. When the file is missing, validation falls back to the 'val' split of datasetFile.
valDatasetFile = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'valIndex.json')
checkpointDir = os.path.join(os.getcwd(), 'checkpoints')
logDir = os.path.join(os.getcwd(),'logs')
DDPT = True # Distributed Data Parallel Training: one process per GPU when more than one GPU is visible
syncBatchNorm = True # With DDP: BatchNorm statistics over the whole batch instead of each GPU's share
DPT = False # Data Parallel Training
modelParallel = False # Need this for Unet3D
optimizer = "Adam" # 'Adam'/"SGD"
run_profiler = False
use_TestData = False
overfitData = False
# Network input: camera image and the projected LiDAR depth image share this size
imageHeight = 224
imageWidth = 740
# Points nearer than this (camera z, metres) are left out of the depth image
minDepth = 1.0
# LiDAR points per sample given to the loss / validation (sampled from points visible in the image)
lossPoints = 10000
# Scheduler  deteails 
# ROP = Reduce on Platue
scheduler = dict(
    name='MLR', # 'ROP'/'MLR'
    mode = 'min', # 'max'/'max'
    patience = 4, # integer values
    step = [30,40]
) 
training = dict(
    batchSize = 66, # global batch: split across GPUs with DDP
    epoch = 50,
    learningRate = 0.001,
    beta0 = 0.9,
    beta1 = 0.999,
    eps = 1e-08,
    decayRate = 1e-4,
    loadFromCheckpoint = False,
    momentum = 0.9
)
# Pretrained camera backbone (ResNet50): frozen at first, trained from this epoch on (None = always frozen),
# with its own learning rate. Its BatchNorm statistics stay fixed throughout.
unfreezeImageEpoch = 25
imageBackboneLR = 1e-4
# Matching supervision (model/matchingLoss.py): the ground-truth calibration tells, for every LiDAR token,
# which camera tokens hold the same points. Trains the cross-attention to find them directly:
#   flowWeight       weight of the offset loss (SmoothL1, feature cells)        0 = off
#   attentionWeight  weight of the attention cross-entropy                       0 = off
#   supervisedHeads  heads supervised in each attention layer (the rest stay free for context)
#   minPixels        depth-image pixels a LiDAR token needs to be supervised
#   featureStride    input pixels per backbone feature cell (ResNet: 32)
# Added to the pose loss. Validation logs the flow end-point error (cells) either way.
matchingSupervision = dict(flowWeight=1.0, attentionWeight=1.0, supervisedHeads=4, minPixels=3, featureStride=32)
if matchingSupervision['flowWeight'] or matchingSupervision['attentionWeight']:
    # Its own run: checkpoints and FCALIB_RESUME=latest stay apart from the unsupervised run
    name += "_FlowSup"
# DataLoader worker processes, used for both the training and the validation loader
numWorkers = 12
chkPointFileName = '2024_2_3_21:18_ED_2.0538178968429563.pth'
'''
    # Possible value are 
    "EUC" = Euclidean distance between points
    "WEUC" = Weighted Euclidean distance between points
    "CHAMP" = Champher distance between points
    "EMD" = Earthmovers distance between points
    "CHORDAL" = Chordal distance between the predicted and the target SO(3) rotations
    "EUCTR" = Euclidean distance between the translation of the predicated transform and the ground truth
    "MANHATTAN" = Manhattan distance or the L1 norm between the points
    "GEODESIC" = Geodesic distance between the predicted and the target SO(3) rotations
'''

loss = ["MANHATTAN","GEODESIC","EUCTR"]

# Loss weight needs to be the same size as loss 
lossWeight = [0.5,2,1]

