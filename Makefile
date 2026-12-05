# Host folder holding the datasets, mounted at /datasets (relative paths are from where make runs):
#   make train DATASET_ROOT=/mnt/data      or      make index DATASET_ROOT=../datasets ARGS="-d kitti -p kitti"
DATASET_ROOT ?= /mnt/data
# Separate variable: a DATASET_ROOT given on the make command line can't be reassigned here
DATASET_DIR := $(abspath $(DATASET_ROOT))

COMPOSE = HOST_UID=$(shell id -u) HOST_GID=$(shell id -g) DATASET_ROOT=$(DATASET_DIR) docker compose -f docker/docker-compose.yml
RUN     = $(COMPOSE) run --rm fcalibnet

.PHONY: build train shell index verify validate ablation clean

build:
	$(COMPOSE) build

train:
	$(RUN) python src/fcalibnet.py

shell:
	$(RUN) bash

# make index ARGS="-d kitti -p kitti -d nuscenes -p nuscenes"   (-p is relative to DATASET_ROOT)
index:
	$(RUN) python src/dataprep/src/dataindex.py $(ARGS)

# make verify ARGS="-n 3 --decalib"
verify:
	$(RUN) python src/dataprep/tests/verifyIndex.py $(ARGS)

# make validate ARGS="--passes 3 --checkpoint checkpoints/arc/<name>.pth --num-vis 10"   (default: best *Inference.pth, 3 passes)
validate:
	$(RUN) python validation/validate.py $(ARGS)

# make ablation ARGS="--modes none shuffle zero --max-samples 1000"   (camera-image ablation, one pass per mode)
ablation:
	$(RUN) python validation/ablation.py $(ARGS)

clean:
	$(COMPOSE) down --remove-orphans
