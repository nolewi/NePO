#!/bin/bash
source $(conda info --base)/etc/profile.d/conda.sh

conda activate nepo

CONDA=${CONDA_PREFIX:-"$(dirname $(which conda))/../"}

mkdir External/
cd External/


wget https://download.pytorch.org/libtorch/cu130/libtorch-shared-with-deps-2.10.0%2Bcu130.zip -O  libtorch.zip
unzip libtorch.zip -d .


cp -rv libtorch/ $CONDA/lib/python3.9/site-packages/torch/