# Wine Quality Classification using KNN

## Project Overview
This project uses K-Nearest Neighbors (KNN) to classify wine quality based on chemical properties.

## Dataset
Columns:
- fixed acidity, volatile acidity, citric acid, residual sugar, chlorides
- free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, alcohol
- quality (target)

Target: `quality` (categorical)

## Data Preparation
- Encode categorical variables if any
- Scale numerical features using StandardScaler
- Handle missing values/outliers if present

## Train-Test Split
Split dataset into training and testing sets (e.g., 80-20 split)

## Algorithm
K-Nearest Neighbors Classification
- Predicts class based on majority of nearest neighbors
- Distance metrics: Euclidean or Manhattan
- Hyperparameters: n_neighbors, weights

## Model Evaluation
- Evaluated using **accuracy_score** on training and testing sets only

## Model Saving and Inference
- Trained model is saved using joblib
- Saved model can be loaded later to make predictions on new input data

## Conclusion
This project demonstrates classification of wine quality using KNN.
Accuracy_score is used to measure model performance.
Saved model allows inference on new samples.
