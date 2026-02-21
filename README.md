# Neural Network from Scratch

> **This was a short learning project.** Built mainly to understand the fundamentals of how neural networks actually work under the hood — no TensorFlow, no PyTorch, just NumPy and math.

## What this is

A fully connected neural network built from scratch to classify handwritten digits (MNIST) using only NumPy. The whole point was to implement everything manually — forward pass, backprop, optimizer, the works — to really get how it all fits together.

## Architecture

```
Input (784) → Hidden (512, ReLU) → Hidden (256, ReLU) → Output (10, Softmax)
```

## What's implemented

- **He weight initialization** — proper scaling for ReLU layers
- **Numerically stable softmax** — subtracts max before exp to prevent overflow
- **Adam optimizer** — with bias correction, way faster convergence than vanilla SGD
- **Dropout** — randomly drops neurons during training to reduce overfitting
- **L2 regularization** — weight decay to keep weights small and improve generalization
- **Learning rate decay** — gradually reduces LR over training for finer convergence
- **GPU support** — auto-detects CuPy and uses GPU if available, falls back to NumPy

## Results

- **Training accuracy:** 100%
- **Validation accuracy:** ~97.9%
- Trained on 41,000 samples, validated on 1,000

## Dataset

Kaggle MNIST (`train.csv` / `test.csv`) — 28x28 grayscale digit images flattened to 784 pixels.

## How to run

1. Make sure you have `numpy`, `pandas`, and `matplotlib` installed
2. (Optional) Install `cupy` for GPU acceleration
3. Place `train.csv` and `test.csv` in the same directory
4. Open `main.ipynb` and run all cells
