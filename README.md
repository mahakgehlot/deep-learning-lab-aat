# Deep Learning & Advanced Analytical Techniques (AAT) Laboratory

## Comprehensive Implementation Repository

This repository presents a comprehensive collection of implementations developed as part of the **Deep Learning Laboratory and Advanced Analytical Techniques (AAT) curriculum**. It consists of 10 carefully structured programs covering fundamental to advanced concepts in deep learning, neural network architectures, optimization techniques, sequence modeling, attention mechanisms, and Transformer-based architectures.

The implementations emphasize both theoretical understanding and practical experimentation, incorporating algorithms developed from scratch using **NumPy** and advanced deep learning models implemented using **PyTorch**.

---

## Table of Contents & Program Overview

### Program 1: Artificial Neuron and Activation Functions

- **Objectives:** Implement a configurable artificial neuron and visualize commonly used activation functions, including Sigmoid, Tanh, ReLU, Leaky ReLU, GELU, and SiLU, along with their mathematical derivatives.
- **Gradient Analysis:** Investigate gradient propagation across 15 consecutive neural network layers to demonstrate the vanishing gradient problem and compare gradient stability across activation functions.

### Program 2: Multilayer Perceptron (MLP) with Backpropagation

- **Objectives:** Demonstrate the limitations of a Single-Layer Perceptron (SLP) in solving non-linearly separable problems such as XOR and implement a two-layer MLP from scratch using NumPy.
- **Gradient Verification:** Validate analytical backpropagation gradients using finite-difference numerical gradient checking with a tolerance of less than \(10^{-7}\).
- **Comparative Analysis:** Evaluate Zero, Random, Xavier, and He weight initialization strategies using a subset of the Fashion-MNIST dataset.

### Program 3: Optimization Techniques, Regularization, and Residual MLPs

- **Objectives:** Compare Batch Gradient Descent, Stochastic Gradient Descent (SGD), and Mini-Batch Gradient Descent in terms of convergence behavior and computational efficiency.
- **Optimization Algorithms:** Implement and evaluate Momentum, RMSProp, and Adam optimizers using constant and cosine-annealing learning rate schedules.
- **Regularization:** Conduct comparative experiments involving Dropout, L2 Weight Decay, Data Augmentation, and Early Stopping to investigate their effectiveness in reducing overfitting.
- **Architecture Comparison:** Benchmark conventional MLP architectures against Residual MLPs incorporating skip connections.

### Program 4: Hugging Face Hub, NumPy Convolution and Pooling, and CIFAR-10 CNN

- **Objectives:** Retrieve pretrained model metadata from the Hugging Face Hub using ResNet-18 and implement two-dimensional convolution and max-pooling operations from scratch using NumPy.
- **Deep Learning Application:** Design, implement, and train a three-stage Convolutional Neural Network (CNN) using PyTorch for image classification on the CIFAR-10 dataset.

### Program 5: Residual CNNs, Transfer Learning, and Grad-CAM Interpretability

- **Architecture Comparison:** Compare conventional CNN architectures with Residual CNNs incorporating Batch Normalization and Data Augmentation.
- **Transfer Learning:** Evaluate pretrained ResNet-18 through two approaches: Frozen Feature Extraction and Partial Fine-Tuning of Layer 4.
- **Model Interpretability:** Visualize intermediate feature maps and implement Gradient-weighted Class Activation Mapping (Grad-CAM) to generate class-specific visual explanations of model predictions.

### Program 6: Multi-Kernel 1D CNN for AG News Text Classification

- **Objectives:** Establish a Bag-of-Words embedding baseline and compare its performance with a one-dimensional CNN employing parallel convolutional filters of different kernel sizes (2, 3, and 4).
- **Robustness Evaluation:** Implement character-level and word-level feature fusion to improve text representation.
- **Ablation Study:** Evaluate classification robustness under clean-text and artificially typo-injected conditions.

### Program 7: Vanilla RNN and Backpropagation Through Time (BPTT) Using NumPy

- **Objectives:** Implement a vectorized Vanilla Recurrent Neural Network (RNN) and Backpropagation Through Time (BPTT) algorithm from scratch using NumPy.
- **Gradient Verification:** Validate analytically computed gradients of the hidden-to-hidden weight matrix (\(W_{hh}\)) using finite-difference numerical gradient checking.
- **Practical Application:** Apply the implemented RNN to spoken-digit classification using MFCC acoustic features and visualize hidden-state trajectories.

### Program 8: SimpleRNN, LSTM, and GRU – Sequence Modeling and Gradient Analysis

- **Objectives:** Compare SimpleRNN, Long Short-Term Memory (LSTM), and Gated Recurrent Unit (GRU) architectures on a long-range sequence memory task involving 35 time steps.
- **Gradient Analysis:** Demonstrate the exploding gradient problem and investigate its mitigation using L2-norm-based gradient clipping.
- **Advanced NLP Application:** Develop a stacked bidirectional recurrent neural network for sequence classification using masking and `pack_padded_sequence` to efficiently process variable-length inputs.

### Program 9: Learned Attention Pooling and CNN-GRU Hybrid for Image-Patch Sequences

- **Objectives:** Represent \(28 \times 28\) images as sequences of local spatial patches of size \(4 \times 4\) to enable sequential modeling of image features.
- **Attention Mechanisms:** Compare Mean Pooling, Learned Additive Attention Pooling, and Gated Attention Pooling using Bidirectional GRU (BiGRU) networks.
- **Visualization:** Generate two-dimensional attention heatmaps to visualize the spatial importance assigned to different image regions by the learned attention mechanisms.

### Program 10: Transformer Architecture from Scratch and Baseline Performance Comparison

- **Objectives:** Implement the fundamental components of the Transformer architecture from scratch, including Scaled Dot-Product Attention, Multi-Head Self-Attention (MHA), Sinusoidal Positional Encoding, and Transformer Encoder Blocks.
- **Architectural Enhancements:** Incorporate Pre-Layer Normalization (Pre-LN), a Classification (CLS) Token, and a Cosine Learning Rate Scheduler with a warmup phase.
- **Performance Benchmarking:** Conduct a comparative evaluation of CNN, RNN, and custom Vision Transformer architectures using Accuracy, Macro-F1 Score, Parameter Count, Training Time, and Peak GPU Memory Consumption.

---

## Environment Configuration and System Requirements

The implementations are designed to support flexible execution across CPU and GPU environments.

- **Hardware Acceleration:** Automatically detect the availability of CUDA-compatible GPUs and utilize GPU acceleration when supported, with seamless fallback to CPU execution otherwise.
- **Reproducibility:** Ensure consistent experimental results through centralized random seed configuration using `seed_everything(42)`.
- **Frameworks and Libraries:** Utilize Python, NumPy, PyTorch, Matplotlib, Pandas, Scikit-learn, and other relevant libraries for model development, experimentation, evaluation, and visualization.
