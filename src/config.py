import os
# Token cross-attention with 2D positional encoding and match offsets (model/crossAttention.py).
# Checkpoints of the earlier FCalib_w_RESNET_n_Crossattention runs do not load into this architecture.
name = "FCalib_w_RESNET_n_PosCrossAttention"
# Multi-scale tokens (model/multiScale.py): layer2 (stride 8) and layer3 (stride 16) features of each
# ResNet, brought onto the stride-32 grid by strided convs, are added to the cross-attention tokens of
# both branches, so the matching sees finer detail along with the full backbone features. The
# embedding starts as a no-op (zero-initialized output). detailChannels: width of the per-level
# detail encoders. Off: FCALIB_MULTISCALE=0 (checkpoints of one do not load into the other).
multiScaleTokens = dict(enabled=os.environ.get('FCALIB_MULTISCALE', '1').strip().lower() not in ('0', 'false', 'no', 'off'),
                        detailChannels=256)
if multiScaleTokens['enabled']:
    name += "_MultiScale"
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
# De-calibration of the training samples (the network's target): each Euler angle uniform in +-rotationDeg,
# each translation axis uniform in +-translationM.
#   resample  True: a fresh random de-calibration every time a training sample is loaded, so no epoch sees
#             the same perturbation twice (against memorizing the index's fixed ones). False: use the
#             index's deAlignTransMat.
# Validation always uses the fixed de-calibrations stored in its index: build valIndex.json with the same
# limits (src/dataprep/src/valset.py -a 20 -l 1.0).
decalibration = dict(rotationDeg=20.0, translationM=1.0, resample=True)
# Translation regressor output: tanh x translationScale metres; above translationM so targets at the edge
# of the range are reachable without saturating the tanh
translationScale = 1.25 * decalibration['translationM']
# Stop training when the validation distance (ED) has not improved for `patience` epochs, but not before
# minEpochs (lets the warm-up and the camera-backbone unfreeze settle). patience None = never stop early.
earlyStopping = dict(patience=6, minEpochs=15)
# Pretrained camera backbone (ResNet50): frozen at first, trained from this epoch on (None = always frozen),
# with its own learning rate. Its BatchNorm statistics stay fixed throughout.
unfreezeImageEpoch = 5
imageBackboneLR = 1e-4
# Linear learning-rate warm-up, per iteration, on top of the scheduler:
#   networkEpochs   the network's lr ramps from startFactor x to 1x over the first networkEpochs epochs
#   backboneEpochs  the camera backbone's lr ramps likewise over the backboneEpochs epochs after it is
#                   unfrozen, so the young heads' noisy gradients and Adam's empty moment estimates
#                   do not wipe out the pretrained features
#   0 = no warm-up
warmup = dict(networkEpochs=2, backboneEpochs=3, startFactor=0.01)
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
if decalibration['resample']:
    name += f"_Resample{decalibration['rotationDeg']:g}deg{decalibration['translationM']:g}m"
# KITTI colour cameras used for training: every time a training sample is loaded it takes one of these at
# random, with its projection matrix from the sequence's calib.txt (P2 / P3; the ground-truth Tr is the
# same for both). Trained on image_2 alone, the network learned that camera's LiDAR-camera geometry and
# read image_3 (54 cm to the right) as a constant -36 cm lateral de-calibration. Both cameras keep it
# from tying the result to one baseline. Validation keeps its index's camera.
# Override: FCALIB_TRAIN_CAMERAS=image_2 (the index's camera only).
trainCameras = [c.strip() for c in os.environ.get('FCALIB_TRAIN_CAMERAS', 'image_2,image_3').split(',') if c.strip()]
if not trainCameras or set(trainCameras) - {'image_2', 'image_3'}:
    raise ValueError(f"FCALIB_TRAIN_CAMERAS must list image_2 and / or image_3, got {trainCameras}")
if len(trainCameras) > 1:
    name += "_2Cams"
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

# Warm start: initialize from a trained checkpoint (FCALIB_INIT=<path>, e.g. the stride-32 epoch-40 model)
# instead of from scratch, and fine-tune. Weights with the same name and shape are loaded; the others
# (e.g. the multi-scale embedding) start fresh. Each part trains with its own learning rate:
#   newLR       the parts not in the checkpoint (they start from scratch)
#   networkLR   the loaded network (already converged: adapt, do not relearn)
#   backboneLR  the camera backbone, trained from the first epoch (it was in the loaded run)
# with the usual warm-up, and a shorter schedule: `epochs`, learning rates x0.1 at `steps`, early
# stopping not before minEpochs. A run with FCALIB_RESUME resumes its own checkpoints first; the warm
# start only initializes a new run. Run name gets _WarmStart.
warmStart = dict(checkpoint=os.environ.get('FCALIB_INIT', '').strip() or None,
                 newLR=1e-3, networkLR=1e-4, backboneLR=1e-5, epochs=20, steps=[12, 17], minEpochs=8)
if warmStart['checkpoint']:
    name += "_WarmStart"
    training['epoch'] = warmStart['epochs']
    training['learningRate'] = warmStart['networkLR']
    scheduler['step'] = warmStart['steps']
    unfreezeImageEpoch = 0
    imageBackboneLR = warmStart['backboneLR']
    earlyStopping['minEpochs'] = warmStart['minEpochs']
