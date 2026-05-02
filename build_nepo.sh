#!/bin/bash

#git submodule update --init --recursive --jobs 0
source $(conda info --base)/etc/profile.d/conda.sh
conda activate nepo



if command -v g++-11 &> /dev/null
then
    export CC=gcc-11
    export CXX=g++-11
    export CUDAHOSTCXX=g++-11
    echo "Using g++-11"
else
    echo "No suitable compiler found. Install g++-11"
    exit
fi

unset CUDA_HOME

export CONDA=${CONDA_PREFIX:-"$(dirname $(which conda))/../"}
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$CONDA/lib
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug -DCMAKE_PREFIX_PATH="${CONDA}/lib/python3.10/site-packages/torch;${CONDA}" \
    -DCMAKE_CXX_STANDARD=17 -DCMAKE_CUDA_STANDARD=17
cmake --build build -j
