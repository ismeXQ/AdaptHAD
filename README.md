## AdaptHAD

This is the official repository for  [“AdaptHAD: Adaptive One-step Hybrid Network for Hyperspectral Anomaly Detection”](https://ieeexplore.ieee.org/abstract/document/11217155). 



## Abstract

Deep learning for anomaly detection is one of the current hot topics in remote sensing. However, most deep learning-based methods require retraining or parameter finetuning when detecting different hyperspectral images, which increases the complexity of model usage and wastes computing resources. Although a few one-step detection methods exist, they are generally constrained by fixed spatial and spectral dimensions, limiting their flexibility in handling different hyperspectral images. More importantly, this constraint often disrupts the subtle and critical relationships between spectral bands, affecting the comprehensiveness and accuracy of image analysis. To overcome these issues, we propose an adaptive one-step hybrid network for hyperspectral anomaly detection (denoted as AdaptHAD). First, an adaptive sparsity module is constructed to assist in dividing samples in the training phase by utilizing the sparsity property of anomalies in hyperspectral images. Second, a data augmentation method that combines spectral information erasure with random noise is proposed to address the small sample problem. Third, a convolutional attention hybrid network with a transformer and convolutional neural network dual branches is designed to extract global and local features simultaneously to strengthen the model to identify anomalies and backgrounds. Extensive experiments on real-world hyperspectral images demonstrate the effectiveness of the proposed method.



## Getting Started


## Data Preparation

1. Download and unzip  [HAD100dataset]( https://zhaoxuli123.github.io/HAD100/).  

2. Put the generated `HAD100Dataset/test/aviris_ng` folder into `./datasets/HAD100`

3. Put the data to be detected in the `./datasets` directory.



## Train

Execute the following command to start the training process and generate model parameters:

`python train.py`



## Inference

Run the following command to obtain detection results:

`python detect.py`