# Covertype Data Classification using PyTorch

This repository contains a Python implementation of a Deep Neural Network designed to classify forest cover types based on the **Covertype dataset**. The project is built using the **PyTorch** framework and includes advanced training techniques such as Early Stopping and Hyperparameter Tuning.

## Project Overview
The goal of this project is to predict seven different forest cover types using cartographic variables. The solution involves:
- Multi-layer Perceptron (MLP) architecture.
- Data preprocessing and tensor conversion.
- Training with Cross-Entropy Loss and Adam optimizer.
- Implementation of an Early Stopping mechanism to prevent overfitting.
- Systematic Hyperparameter optimization.

## Model Architecture
The neural network (`CovertypeClassifier`) consists of:
- **Input Layer**: 54 neurons (matching the dataset features).
- **Hidden Layers**: Multiple fully connected layers (64 -> 128 -> 128 -> 64) with **ReLU** activation functions.
- **Regularization**: **Dropout** layers (p=0.2) to enhance generalization.
- **Output Layer**: 7 neurons (representing the 7 cover type classes).

## Key Features
- **Early Stopping**: The training process monitors validation loss and stops if the performance doesn't improve for 3 consecutive check intervals (patience = 2).
- **Hyperparameter Tuning**: The script explores various combinations of:
    - Learning Rates (e.g., 0.01, 0.2)
    - Hidden Layer Sizes
    - Dropout Rates
- **Performance Metrics**: Accuracy and Recall (Macro/Micro) are calculated before and after training to evaluate model effectiveness.

## Requirements
To run this project, you need the following libraries:
- `torch`
- `numpy`
- `scikit-learn`

## Usage
1. Clone the repository:
   ```bash
   git clone [https://github.com/your-username/Covertype-Classification-PyTorch.git](https://github.com/your-username/Covertype-Classification-PyTorch.git)
