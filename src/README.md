# Compiling NePO

### 1. Prerequisites

Supported Operating System
 * Ubuntu 24.04

Supported Compiler 
 * g++-11

Required Software
 * Anaconda
 * CUDA 13

Basic Setup
```shell
git clone git@github.com:darglein/NePO.git
cd NePO
git submodule update --init --recursive --jobs 0
```

If you want the `nepo_viewer` to work:
```shell
sudo apt install xorg-dev
```

### 2. Setup Environment
 
```shell
cd NePO
./create_environment.sh
```

### 3. Install Pytorch from Source
 
 * We need a source build because the packaged pytorch was build using the old C++ ABI. 
 
 ```shell
cd NePO
./install_pytorch_precompiled.sh
```

### 4. Build NePO 

```shell
conda activate nepo
git clone git@github.com:darglein/NePO.git
cd NePO
git submodule update --init --recursive --jobs 0

# Set this to 11
export CC=gcc-11
export CXX=g++-11
export CUDAHOSTCXX=g++-11

mkdir build
cd build
export CONDA=${CONDA_PREFIX:-"$(dirname $(which conda))/../"}
cmake -DCMAKE_PREFIX_PATH="${CONDA}/lib/python3.9/site-packages/torch/;${CONDA}" ..
make -j10

```


### Headless Build

 * On remote servers without Xorg we recommend the headless build.
 * Add the following flag to the `cmake` command of NePO:
 * `-DNEPO_HEADLESS=ON`
 * Note, `nepo_viewer` can not be build headless.

### Troubleshooting

 * `libNVxxxx.so` not found when launching an executable
   * Add the `lib/` directory of the conda environment to `LD_LIBRARY_PATH`
   * Example: `export LD_LIBRARY_PATH="${LD_LIBRARY_PATH}:~/anaconda3/envs/nepo/lib`