# handwritten-digit-recognition
Handwritten digit recognition using PyTorch and a neural network, achieving 93.89% test accuracy.


# Handwritten Digit Recognition

This is a small deep learning project I built using Python and PyTorch. The goal was to train a neural network to recognize handwritten digits from 0 to 9.

I used the Digits dataset from Scikit-learn, which contains 1,797 handwritten digit images. Each image is 8×8 pixels.

## What I learned
- Loading and preparing a dataset
- Splitting data into training and testing sets
- Working with PyTorch tensors
- Building a neural network
- Training a model using backpropagation
- Evaluating model performance

## Technologies Used
- Python
- PyTorch
- Scikit-learn

## Model Architecture
- Input layer: 64 neurons
- Hidden layer: 128 neurons with ReLU activation
- Output layer: 10 neurons

## Results

The model achieved approximately **93.89% test accuracy** after 50 training epochs.

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python 25_digit_recognition.py
```

## Author

Obaid
