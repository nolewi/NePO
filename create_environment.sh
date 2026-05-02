#!/bin/bash

#git submodule update --init --recursive --jobs 0


source $(conda info --base)/etc/profile.d/conda.sh

conda update -n base -c defaults conda

conda create -y -n nepo python=3.10  # need python 3.10 for torch installation
conda activate nepo
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu130

#conda install -y cuda -c nvidia/label/cuda-13.2.0
#conda install -y -c conda-forge cudnn=8.9.2
conda install -y -c conda-forge cmake=3.26.1
conda install -y protobuf=3.13.0.1 -c conda-forge
conda install -y mkl mkl-include
