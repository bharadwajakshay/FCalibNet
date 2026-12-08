'''
Train FCalibNet.

    python src/fcalibnet.py                      single process; spawns one DDP process per GPU
                                                 when config.DDPT is set and more than one GPU is visible
    torchrun --nproc_per_node=4 src/fcalibnet.py DDP launched by torchrun (also multi-node / Slurm)

Pick GPUs with CUDA_VISIBLE_DEVICES. config.training['batchSize'] is the global batch size:
with DDP each GPU gets batchSize // world size samples per step.
'''
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import time
import numpy as np
from tqdm import tqdm
import os
import socket
import glob
from model.model import fCalibNet
from dataLoader import dataLoader
from datetime import datetime
from common.tensorTools import saveCheckPoint

from fcalibValidation import valitation

import config
import logging
import csv

from model.loss import getLoss
from model.matchingLoss import matchingLoss

# Optimization and debug parameters

# torch.autograd.set_detect_anomaly(True)
# Makes optimized training by finding the best algorithm
# torch.backends.cudnn.benchmark = True
# torch.cuda.set_sync_debug_mode('warn')

_profile = config.run_profiler
_testdata = config.use_TestData


def runName(startTime):
    return '-'.join((config.name, str(startTime.date()), str(startTime.hour), str(startTime.minute)))


def setupLogging(rank, startTime):
    # Only rank 0 writes the log file; other ranks report warnings and errors to stderr
    if rank == 0:
        logfileDir = os.path.join(config.logDir, config.mode)
        os.makedirs(logfileDir, exist_ok=True)
        logging.basicConfig(filename=os.path.join(logfileDir, runName(startTime) + '.log'),
                            filemode='w',
                            format='%(asctime)s:%(name)s - %(levelname)s %(message)s',
                            datefmt='%H:%M:%S',
                            level=logging.DEBUG,
                            force=True)     # replace any handler an imported module already installed
    else:
        logging.basicConfig(format=f'[rank {rank}] %(asctime)s - %(levelname)s %(message)s',
                            datefmt='%H:%M:%S',
                            level=logging.WARNING,
                            force=True)


def resumeCheckpointPath():
    '''
    Checkpoint to resume from, or None.
      FCALIB_RESUME=latest   newest <config.name>-*Progressive.pth in config.checkpointDir (none yet: start
                             fresh). Lets a chain of time-limited jobs continue one run; checkpoints of
                             runs with another name (another architecture) are not picked up.
      FCALIB_RESUME=<path>   that file (relative paths are taken from config.checkpointDir)
      unset                  config.training['loadFromCheckpoint'] / config.chkPointFileName
    '''
    resume = os.environ.get('FCALIB_RESUME', '').strip()
    if resume.lower() == 'latest':
        candidates = glob.glob(os.path.join(config.checkpointDir, f'{config.name}-*Progressive.pth'))
        return max(candidates, key=os.path.getmtime) if candidates else None
    if resume:
        return resume if os.path.isabs(resume) else os.path.join(config.checkpointDir, resume)
    if config.training['loadFromCheckpoint']:
        return os.path.join(config.checkpointDir, config.chkPointFileName)
    return None


def bestSavedDistance():
    # Inference checkpoints are named ...-ED-<mean euclidean distance>-Inference.pth
    best = 10000000
    for path in glob.glob(os.path.join(config.checkpointDir, f'{config.name}-*-ED-*-Inference.pth')):
        try:
            best = min(best, float(os.path.basename(path).rsplit('-ED-', 1)[1].split('-Inference')[0]))
        except ValueError:
            pass
    return best


def bestSavedEpoch():
    # Epoch of the best (lowest ED) inference checkpoint of this run name, -1 if none
    best, bestEpoch = None, -1
    for path in glob.glob(os.path.join(config.checkpointDir, f'{config.name}-*-ED-*-Inference.pth')):
        try:
            stem = os.path.basename(path)
            ed = float(stem.rsplit('-ED-', 1)[1].split('-Inference')[0])
            epoch = int(stem.rsplit('-Epoch-', 1)[1].split('-')[0])
        except (ValueError, IndexError):
            continue
        if best is None or ed < best:
            best, bestEpoch = ed, epoch
    return bestEpoch


def earlyStop(epoch, bestEpoch):
    # True when training should stop after `epoch` (see config.earlyStopping)
    patience = config.earlyStopping['patience']
    return (patience is not None and epoch + 1 >= config.earlyStopping['minEpochs']
            and epoch - bestEpoch >= patience)


def imageBackboneTrainable(epoch):
    # The pretrained camera backbone is trained from config.unfreezeImageEpoch on (None: never)
    return config.unfreezeImageEpoch is not None and epoch >= config.unfreezeImageEpoch


def setImageBackboneTrainable(rawModel, optimizer, trainable):
    for params in rawModel.colorEfficientNet.parameters():
        params.requires_grad = trainable
    if optimizer is not None:
        for group in optimizer.param_groups:
            if group.get('name') == 'imageBackbone':
                group['lr'] = config.imageBackboneLR if trainable else 0.0


def warmupFactor(progress, epochs):
    # Linear warm-up: config.warmup['startFactor'] at progress 0 (in epochs) up to 1 at progress `epochs`
    if not epochs or progress >= epochs:
        return 1.0
    start = config.warmup['startFactor']
    return start + (1.0 - start) * max(progress, 0.0) / epochs


def groupWarmupFactor(group, progress):
    # The network warms up from epoch 0, the camera backbone from the epoch it is unfrozen
    if group.get('name') == 'imageBackbone':
        if config.unfreezeImageEpoch is None:
            return 1.0
        return warmupFactor(progress - config.unfreezeImageEpoch, config.warmup['backboneEpochs'])
    return warmupFactor(progress, config.warmup['networkEpochs'])


def numWorkersPerProcess(worldSize):
    # Cap config.numWorkers so all processes' workers fit on the CPUs this job was given (Slurm -c)
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count() or 1
    return max(0, min(config.numWorkers, cpus // worldSize - 1))


def freePort():
    with socket.socket() as s:
        s.bind(('', 0))
        return s.getsockname()[1]


def gatherArrays(arrays, distributed):
    # Concatenate each validation array across ranks so every rank sees the full validation set
    if not distributed:
        return arrays
    gathered = [None]*dist.get_world_size()
    dist.all_gather_object(gathered, arrays)
    return tuple(np.concatenate([g[i] for g in gathered]) for i in range(len(arrays)))


def main():
    if 'LOCAL_RANK' in os.environ:
        # Launched by torchrun: one process per GPU, rendezvous settings come from the environment
        train(int(os.environ['LOCAL_RANK']), int(os.environ['RANK']), int(os.environ['WORLD_SIZE']),
              startTime=datetime.now())
        return

    nGPUs = torch.cuda.device_count()
    if config.DDPT and nGPUs > 1:
        # Spawn one process per visible GPU on this machine
        os.environ.setdefault('MASTER_ADDR', 'localhost')
        os.environ.setdefault('MASTER_PORT', str(freePort()))
        print(f"{nGPUs} GPUs found. Starting Distributed Data Parallel training with {nGPUs} processes.")
        startTime = datetime.now()
        mp.spawn(spawnedWorker, args=(nGPUs, startTime), nprocs=nGPUs, join=True)
    else:
        train(0, 0, 1, startTime=datetime.now())


def spawnedWorker(localRank, worldSize, startTime):
    train(localRank, localRank, worldSize, startTime)


def train(localRank, rank, worldSize, startTime):
    distributed = worldSize > 1
    isMain = rank == 0
    setupLogging(rank, startTime)

    if distributed:
        torch.cuda.set_device(localRank)
        dist.init_process_group(backend='nccl', rank=rank, world_size=worldSize)

    try:
        runTraining(localRank, rank, worldSize, startTime, distributed, isMain)
    finally:
        if distributed:
            dist.destroy_process_group()


def runTraining(localRank, rank, worldSize, startTime, distributed, isMain):

    logging.info(f"Training network {config.name}.")

    lossLogDir = os.path.join(config.logDir, 'loss', runName(startTime))
    if isMain:
        os.makedirs(lossLogDir, exist_ok=True)
        if not os.path.exists(config.checkpointDir):
            logging.info("Checkpoint directory not found. Creating checkpoint directory.")
            os.makedirs(config.checkpointDir)

    torch.cuda.empty_cache()

    if torch.cuda.is_available():
        device = torch.device('cuda', localRank)
    else:
        logging.info("Using default CPU for training")
        device = torch.device('cpu')

    # define your model here. Rank 0 builds it first so only one process downloads the pretrained weights
    if distributed and not isMain:
        dist.barrier()
    model = fCalibNet()
    if distributed and isMain:
        dist.barrier()

    # Freeze the color backbone (pretrained weights) until config.unfreezeImageEpoch. This has to be set
    # before DDP wraps the model: DDP only synchronizes the parameters that require gradients when it is
    # created, so unfreezing later re-creates the DDP wrapper (see the epoch loop).
    setImageBackboneTrainable(model, None, False)

    # Load the checkpoint into the plain model, before any wrapping, so the state-dict keys match
    logging.info("Checking if training needs to resume from checkpoint")
    startEpoch = 0
    checkpoint = None
    chkPointPath = resumeCheckpointPath()
    if chkPointPath is not None:
        logging.info(f"Resuming from checkpoint is enabled. Trying to load checkpoint {chkPointPath}.")
        if os.path.exists(chkPointPath):
            logging.info("Found Checkpoint.. Loading the model weights")
            checkpoint = torch.load(chkPointPath, map_location='cpu')
            model.load_state_dict(checkpoint['model_state_dict'])
            # The checkpoint stores the last completed epoch
            startEpoch = checkpoint['epoch'] + 1
            logging.debug(f"Successfully loaded {chkPointPath}, resuming at epoch {startEpoch}")
        else:
            logging.error("Unable to find checkpoint. Proceeding without loading the weights. Training from epoch 0 ")
    else:
        logging.info("No checkpoint to resume from. Training from scratch.")

    # Warm start (config.warmStart): the parameters the init checkpoint lacks form their own optimizer
    # group, also when resuming (the optimizer state needs the same groups); the weights are loaded only
    # when the run starts fresh
    newParamNames = set()
    if config.warmStart['checkpoint']:
        initPath = config.warmStart['checkpoint']
        if not os.path.isabs(initPath) and not os.path.exists(initPath):
            initPath = os.path.join(config.checkpointDir, initPath)
        initState = torch.load(initPath, map_location='cpu', weights_only=False)['model_state_dict']
        newParamNames = {n for n, _ in model.named_parameters() if n not in initState}
        if checkpoint is None:
            missing, unexpected = model.load_state_dict(initState, strict=False)
            logging.info(f"Warm start from {initPath}: {len(initState) - len(unexpected)} tensors loaded, "
                         f"{len(missing)} new ({len(newParamNames)} parameters, lr {config.warmStart['newLR']}), "
                         f"{len(unexpected)} not used")
            if unexpected:
                logging.info(f"Warm start: checkpoint tensors not in this model: {unexpected[:10]}")
        del initState

    if imageBackboneTrainable(startEpoch):
        # Resuming past the unfreeze epoch: the backbone is trained from the start of this run
        setImageBackboneTrainable(model, None, True)
        logging.info(f"Epoch {startEpoch} >= {config.unfreezeImageEpoch}: training the camera backbone")

    if startEpoch >= config.training['epoch']:
        logging.info(f"Checkpoint is already at the last epoch ({config.training['epoch']}). Nothing to train.")
        if isMain:
            print(f"Training already complete ({config.training['epoch']} epochs). Nothing to do.")
        return

    if distributed:
        if config.syncBatchNorm:
            # BatchNorm statistics over the global batch instead of each GPU's share of it
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = model.to(device)
        model = DDP(model, device_ids=[localRank], output_device=localRank)
        logging.info(f"Distributed Data Parallel training on {worldSize} GPUs "
                     f"(SyncBatchNorm {'on' if config.syncBatchNorm else 'off'})")
    elif device.type == 'cuda' and torch.cuda.device_count() > 1 and config.DPT:
        logging.info('Multiple GPUs found. Moving to Dataparallel approach')
        model = torch.nn.DataParallel(model).to(device)
    else:
        logging.info('Training on a single GPU' if device.type == 'cuda' else 'Training on the CPU')
        model = model.to(device)

    # The network without the DDP / DataParallel wrapper (for sub-modules and checkpoints)
    rawModel = model.module if isinstance(model, (DDP, torch.nn.DataParallel)) else model

    if config.modelParallel:
        if not torch.cuda.device_count()>1:
            logging.error("Only a single GPU is found. Cant train with model parallel mode. Exiting")
            exit(-1)
        else:
            logging.info(f"{torch.cuda.device_count()} GPUS found. Enabling Model parallel training")

    loss = getLoss(device=device).to(device)
    # Supervision of the attention's matching with the ground-truth calibration flow (config.matchingSupervision)
    supervision = config.matchingSupervision
    matchLoss = matchingLoss(**supervision) if (supervision['flowWeight'] or supervision['attentionWeight']) else None
    logging.info(f"Matching supervision: {supervision if matchLoss is not None else 'off'}")

    # Two parameter groups: the network, and the pretrained camera backbone with its own learning rate.
    # The backbone is in the optimizer from the start with lr 0 while frozen (no gradients, so no
    # updates), which keeps the optimizer and scheduler state the same before and after unfreezing.
    backboneIds = {id(p) for p in rawModel.colorEfficientNet.parameters()}
    backboneLR = config.imageBackboneLR if imageBackboneTrainable(startEpoch) else 0.0
    named = list(rawModel.named_parameters())
    trainableParams = [
        {'params': [(n, p) for n, p in named if id(p) not in backboneIds and n not in newParamNames],
         'name': 'network'},
        {'params': [(n, p) for n, p in named if id(p) in backboneIds], 'name': 'imageBackbone', 'lr': backboneLR},
    ]
    if newParamNames:
        # Warm start: the parts the init checkpoint lacks (never in the camera backbone, which is pretrained)
        trainableParams.append({'params': [(n, p) for n, p in named if n in newParamNames and id(p) not in backboneIds],
                                'name': 'new', 'lr': config.warmStart['newLR']})
    # No weight decay on the zero-gated multi-scale embedding (model/multiScale.py): while its gate is 0
    # its convs get no gradient, and Adam's (normalized) L2 decay alone would drive them to 0 within a
    # few hundred steps, after which the gate gets no gradient either and the path stays dead. Each such
    # group is split into a decayed and an undecayed ('...NoDecay') part with the same learning rate.
    noDecay = {n for n, _ in named if 'MultiScale.' in n}
    splitParams = []
    for group in trainableParams:
        decayed = [p for n, p in group['params'] if n not in noDecay]
        undecayed = [p for n, p in group['params'] if n in noDecay]
        if decayed or not undecayed:
            splitParams.append(dict(group, params=decayed))
        if undecayed:
            splitParams.append(dict(group, params=undecayed, name=group['name'] + 'NoDecay', weight_decay=0.0))
    trainableParams = splitParams
    logging.info("Optimizer groups: " + ', '.join(
        f"{g['name']} ({sum(p.numel() for p in g['params'])/1e6:.2f} M, weight decay "
        f"{g.get('weight_decay', config.training['decayRate'])})" for g in trainableParams))

    # Setup optimizer
    if config.optimizer == 'Adam':
        logging.info(f"Setting up optimizer.\n Adam Optimizer:\n Parameters:\n \
                \t Learning Rate: {config.training['learningRate']}\n \
                \t Betas: {config.training['beta0']} - {config.training['beta1']}\n \
                \t Weight Decay: {config.training['decayRate']}")

        optimizer = torch.optim.Adam(
            params = trainableParams,
            lr = config.training['learningRate'],
            betas = (config.training['beta0'], config.training['beta1']),
            weight_decay = config.training['decayRate'])

    elif config.optimizer == 'SGD':
        logging.info(f"Setting up optimizer. Selecting SGD Optimizer:\n  Parameters:\n \
                \t Learning Rate: {config.training['learningRate']}\n \
                \t Weight Decay: {config.training['decayRate']}\n \
                \t Momentum: {config.training['momentum']}")

        optimizer = torch.optim.SGD(
            params = trainableParams,
            lr = config.training['learningRate'],
            weight_decay = config.training['decayRate'],
            momentum = config.training['momentum'])

    else:
        logging.error("Current optimizer setting is not supported. Exititng.")
        exit(-1)

    if config.scheduler['name'] == 'ROP':
        logging.info(f"Setting up scheduler. Selected scheduler is Reduce LR on Plateau.\n \
                     Scheduler parameters: \n \
                     \t Mode : {config.scheduler['mode']} \n \
                     \t Patience : {config.scheduler['patience']}")
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,
                                                               mode=config.scheduler['mode'],
                                                               patience= config.scheduler['patience'])
    elif config.scheduler['name'] == 'MLR':
        logging.info(f"Setting up scheduler. Selected scheduler is Multistep LR.\n \
                     Scheduler parameters: \n \
                     \t Steps : {config.scheduler['step']}")
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer,
                                                        milestones=config.scheduler['step'])

    else:
        logging.error("Current scheduler setting is not supported. Exititng.")
        exit(-1)

    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        logging.debug("Successfully loaded optimizer and scheduler parameters")

    # config.training['batchSize'] is the global batch: each process loads its share
    perGPUBatch = config.training['batchSize'] // worldSize
    if perGPUBatch < 1:
        logging.error(f"Batch size {config.training['batchSize']} is smaller than the number of GPUs ({worldSize}). Exiting")
        exit(-1)
    if perGPUBatch*worldSize != config.training['batchSize']:
        logging.warning(f"Batch size {config.training['batchSize']} does not split evenly over {worldSize} GPUs: "
                        f"using {perGPUBatch} per GPU ({perGPUBatch*worldSize} in total)")

    workers = numWorkersPerProcess(worldSize)
    logging.info(f"Data loader workers per process: {workers}")

    logging.info(f"Loading dataloader. Datafile: {config.datasetFile}")
    trainingData = dataLoader(config.datasetFile, mode='train', reducedList=True if _testdata else False, overfit=True if config.overfitData else False)
    valFile = config.valDatasetFile if os.path.isfile(config.valDatasetFile) else config.datasetFile
    logging.info(f"Validation datafile: {valFile}")
    validationData = dataLoader(valFile, mode='val', reducedList=True if _testdata else False, overfit=True if config.overfitData else False)

    # Each process sees a different shard of the data; the sampler does the shuffling
    trainSampler = DistributedSampler(trainingData, shuffle=True, drop_last=True) if distributed else None
    valSampler = DistributedSampler(validationData, shuffle=False, drop_last=True) if distributed else None

    trainingDataLoader = torch.utils.data.DataLoader(trainingData,
                                                     batch_size=perGPUBatch,
                                                     shuffle=trainSampler is None,
                                                     sampler=trainSampler,
                                                     num_workers=workers,
                                                     drop_last=True,
                                                     pin_memory=True)

    validatingDataLoader = torch.utils.data.DataLoader(validationData,
                                                     batch_size=perGPUBatch,
                                                     shuffle=False,
                                                     sampler=valSampler,
                                                     num_workers=workers,
                                                     drop_last=True,
                                                     pin_memory=True)

    # Best validation distance so far: when resuming, continue from the best saved *Inference.pth
    monitorDist = bestSavedDistance() if checkpoint is not None else 10000000
    # Early stopping: the epoch of the best validation distance (restored from the checkpoints on resume)
    bestEpoch = bestSavedEpoch() if checkpoint is not None else -1
    logging.info(f"Best validation distance so far: {monitorDist} (epoch {bestEpoch}). "
                 f"Early stopping: {config.earlyStopping}")
    previousfilePath = None
    logging.info("Starting to train the network")

    if _profile:
        # Start profiling
        prof = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False)

    meanLossArray = []
    if checkpoint is not None and earlyStop(startEpoch - 1, bestEpoch):
        # A chained job resuming a run that already stopped early: nothing left to train
        logging.info(f"Run already stopped early at epoch {startEpoch - 1} (best epoch {bestEpoch}). Nothing to do.")
        return
    for epochs in range(startEpoch,config.training['epoch']):
        epochStartTime = time.time()

        if imageBackboneTrainable(epochs) and not imageBackboneTrainable(epochs - 1) and epochs > startEpoch:
            # Unfreeze the camera backbone to learn alignment features. Its parameters did not require
            # gradients when DDP was created, so DDP would not average their gradients across GPUs:
            # wrap the model again (this also re-broadcasts the weights from rank 0, all still identical).
            setImageBackboneTrainable(rawModel, optimizer, True)
            if distributed:
                # Release the old wrapper (and its gradient hooks) before wrapping again
                del model
                model = DDP(rawModel, device_ids=[localRank], output_device=localRank)
            msg = f"Epoch {epochs}: unfreezing the camera backbone (learning rate {config.imageBackboneLR})"
            logging.info(msg)
            if isMain:
                print(msg)

        lrs = ', '.join(f"{g.get('name', i)} {g['lr']:g}" for i, g in enumerate(optimizer.param_groups))
        logging.info(f"Training details:\n \
                     \t Epoch: {epochs}\n \
                     \t Batch Size: {perGPUBatch*worldSize} ({perGPUBatch} per GPU x {worldSize})\n \
                     \t Learning Rate: {lrs}\n \
                     \t Camera backbone: {'training' if imageBackboneTrainable(epochs) else 'frozen'}")

        if trainSampler is not None:
            # Different shuffle every epoch, identical on all ranks
            trainSampler.set_epoch(epochs)

        # put model in training mode
        model.train()
        # Keep the pretrained color backbone's BatchNorm statistics fixed (eval mode), also once its
        # weights are trained: they come from ImageNet and the per-GPU batches are small
        rawModel.colorEfficientNet.eval()

        if _profile:
            prof.start()
        #  get your data
        lossValueArray = []
        # Matching-loss terms and flow end-point error per batch (averaged over GPUs), for the log
        matchStats = {'flow': [], 'attention': [], 'epe': []}
        # The scheduler owns these learning rates; the warm-up scales them per iteration and they are
        # restored after the epoch, before the scheduler steps (and before checkpointing)
        scheduledLRs = [group['lr'] for group in optimizer.param_groups]
        warmupLogged = False
        for dataBatch, data in tqdm(enumerate(trainingDataLoader,0),total=len(trainingDataLoader), disable=not isMain):
            optimizer.zero_grad(set_to_none=True)

            progress = epochs + dataBatch / len(trainingDataLoader)
            factors = [groupWarmupFactor(group, progress) for group in optimizer.param_groups]
            for group, lr, factor in zip(optimizer.param_groups, scheduledLRs, factors):
                group['lr'] = lr * factor
            if not warmupLogged and any(f < 1.0 for f in factors):
                warmupLogged = True
                logging.info("Warm-up at the start of the epoch: " + ', '.join(
                    f"{g.get('name', i)} {g['lr']:g}" for i, g in enumerate(optimizer.param_groups)))

            colorImage, depthImage, lidarPoints, gtTransfrom, initAlignTransform, projectionMat, flowImage = data

            colorImage = colorImage.to(device, non_blocking=True)
            depthImage = depthImage.to(device, non_blocking=True)
            initAlignTransform = initAlignTransform.to(device, non_blocking=True)
            gtTransfrom = gtTransfrom.to(device, non_blocking=True)
            lidarPoints = lidarPoints.to(device, non_blocking=True)

            if matchLoss is not None:
                [predRot, predTrans, matching] = model(colorImage, depthImage, returnMatching=True)
            else:
                [predRot, predTrans] = model(colorImage, depthImage)

            lossVal = loss([predRot, predTrans], colorImage, depthImage, lidarPoints,
                           gtTransfrom, initAlignTransform, projectionMat)

            if matchLoss is not None:
                matchVal, stats = matchLoss(matching, flowImage.to(device, non_blocking=True))
                lossVal = lossVal + matchVal
                batchStats = torch.stack((stats['flow'], stats['attention'], torch.nanmean(stats['epe'])))
                if distributed:
                    dist.all_reduce(batchStats, op=dist.ReduceOp.AVG)
                for key, value in zip(('flow', 'attention', 'epe'), batchStats.tolist()):
                    matchStats[key].append(value)

            lossVal.backward()

            optimizer.step()

            # Log the loss averaged over all GPUs
            lossReport = lossVal.detach().clone()
            if distributed:
                dist.all_reduce(lossReport, op=dist.ReduceOp.AVG)
            lossValueArray.append(float(lossReport.cpu()))

        for group, lr in zip(optimizer.param_groups, scheduledLRs):
            group['lr'] = lr

        # Keep track of mean loss
        meanLossArray.append(sum(lossValueArray)/len(lossValueArray))
        if matchStats['flow'] and isMain:
            msg = (f"Matching (training): flow loss {np.mean(matchStats['flow']):.4f}, attention loss "
                   f"{np.mean(matchStats['attention']):.4f}, flow end-point error {np.nanmean(matchStats['epe']):.3f} cells")
            print(msg)
            logging.info(msg)

        if isMain:
            # Write losses to csv
            with open(os.path.join(lossLogDir,f"loss_Epoch_{epochs}.csv"),'w') as f:
                writer = csv.writer(f)
                writer.writerows(map(lambda x: [x], lossValueArray))

        if _profile:
            prof.stop()
            if isMain:
                print(prof.key_averages(group_by_input_shape=True).table(sort_by="cpu_time_total", row_limit=10))

        epochEndTime = time.time()
        logging.info(f"Epoch training elapsed time:{(epochEndTime - epochStartTime)/60.0:3f} mins")
        logging.info("Validating the model")
        # Validation: every rank evaluates its shard, the results are gathered on all ranks
        with torch.no_grad():
            validationStartTime = time.time()
            logging.info("Setting model to evaluation mode.")
            model.eval()
            SE3Dist, eucledianDist, translation, eulerAngle, absEulerAngleErr, absTranslationErr, flowEPE = gatherArrays(
                valitation(model, validatingDataLoader, device, showProgress=isMain), distributed)
            validationEndTime = time.time()
            logging.info(f"Validation elapsed time: {(validationEndTime - validationStartTime)/60.0:3f} mins")

        # Scheduler step (same metric on every rank, so the learning rates stay in step)
        logging.info("Stepping thru scheduler")

        if config.scheduler['name'] == 'ROP':
            scheduler.step(np.mean(eucledianDist))
        else:
            scheduler.step()

        # Same on every rank: the validation arrays are gathered on all of them
        improved = monitorDist > np.mean(eucledianDist)
        if improved:
            monitorDist = np.mean(eucledianDist)
            bestEpoch = epochs

        if isMain:
            print(f"Mean loss value = {meanLossArray[-1]}")
            logging.info((f"Mean loss value = {meanLossArray[-1]}"))
            print(f"Epoch: {epochs}\t Mean SE3 Dist = {np.mean(SE3Dist):3f} \t Mean Eucledian Distance = {np.mean(eucledianDist):3f}")
            logging.info((f"Epoch: {epochs}\t Mean SE3 Dist = {np.mean(SE3Dist):3f} \t Mean Eucledian Distance = {np.mean(eucledianDist):3f}"))
            # Mean over samples (axis 0). Euler angles are computed in 'zxy' order, so columns are z, x, y
            meanAngErr = np.mean(absEulerAngleErr, 0)
            meanTransErr = np.mean(absTranslationErr, 0)
            errMsg = (f"Mean Absolute Errors: Euler angles: z={meanAngErr[0]:3f}°, x={meanAngErr[1]:3f}°, y={meanAngErr[2]:3f}°"
                      f"\t Translation: x={meanTransErr[0]:3f}m, y={meanTransErr[1]:3f}m, z={meanTransErr[2]:3f}m")
            print(errMsg)
            logging.info(errMsg)
            epeMsg = f"Validation flow end-point error: {np.nanmean(flowEPE):.3f} feature cells (attention matching)"
            print(epeMsg)
            logging.info(epeMsg)

            # Checkpoints hold the unwrapped model, so they load with or without DDP
            if improved:
                os.makedirs(config.checkpointDir, exist_ok=True)
                timeStamp = datetime.now()
                checkPointFileName = '-'.join((config.name, str(timeStamp.date()),
                                        str(timeStamp.hour), str(timeStamp.minute),
                                        'Epoch',f"{epochs}","ED",f"{np.mean(eucledianDist):3f}","Inference.pth"))

                checkpointPath = os.path.join(config.checkpointDir,checkPointFileName)

                saveCheckPoint(rawModel, optimizer, epochs, meanLossArray[-1], scheduler, checkpointPath)
                logging.info(f"Milestone Achieved. Saving checkpoint\n \
                     \tEpoch :{epochs}\n \
                     \tLoss: {meanLossArray[-1]}\n \
                     \tCheckpoint Path: {checkpointPath}\n \
                     \tMonitoring Metric:{monitorDist} " )

            os.makedirs(config.checkpointDir, exist_ok=True)
            timeStamp = datetime.now()
            progressiveCheckPointFileName = '-'.join((config.name, str(timeStamp.date()),
                                            str(timeStamp.hour), str(timeStamp.minute),
                                            'Epoch',f"{epochs}","ED",f"{np.mean(eucledianDist):3f}","Progressive.pth"))

            checkPointFilePath = os.path.join(config.checkpointDir,progressiveCheckPointFileName)
            saveCheckPoint(rawModel, optimizer, epochs, meanLossArray[-1], scheduler, checkPointFilePath)
            if not previousfilePath == None:
                os.remove(previousfilePath)
            previousfilePath = checkPointFilePath

        if earlyStop(epochs, bestEpoch):
            msg = (f"Early stopping at epoch {epochs}: validation distance has not improved for {epochs - bestEpoch} "
                   f"epochs (best {monitorDist:.6f} at epoch {bestEpoch})")
            logging.info(msg)
            if isMain:
                print(msg)
            break

    if isMain:
        # Write losses to csv
        with open(os.path.join(lossLogDir,f"Mean_Loss_all_epochs.csv"),'w') as f:
            writer = csv.writer(f)
            writer.writerows(map(lambda x: [x], meanLossArray))



if __name__ == '__main__':
    main()
