# Image Classification using OpenCV and SVM

## Objective
To build a simple image classification system using OpenCV for preprocessing and a machine learning model (SVM) for classification.

## Dataset
CIFAR-10 dataset containing 10 object classes.

## Preprocessing
- Converted images to grayscale
- Resized to 32x32
- Normalized pixel values
- Applied brightness, contrast, and Gaussian blur enhancements

## Model
- Support Vector Machine (SVM)
- Linear kernel
- Train/Test split: 80/20

## Evaluation
- Accuracy Score
- Confusion Matrix
- Visualization of predicted vs actual labels

## Results
The model achieved reasonable accuracy given simple preprocessing and a classical ML model.

## How to Run
```bash
pip install -r requirements.txt
python main.py
