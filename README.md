# CNN-Based Object Detection with Bounding Box Prediction
A PyTorch-based convolutional neural network trained to predict bounding boxes on unseen images under limited-data constraints.

**Note:** This project was developed as part of an in-class machine learning assignment and later published to GitHub for portfolio and documentation purposes.

## Overview
This project implements a convolutional neural network (CNN) using PyTorch to perform object detection by predicting bounding boxes around objects in images. The model was trained on a limited dataset of labeled images and evaluated on unseen test data.

## Problem Statement and Constraints
The objective was to train a CNN to localize objects by predicting bounding boxes using only 100 labeled training images, with performance evaluated on 100 unseen test images.
Key constraints included limited training data, fixed evaluation criteria, and time-bounded development within an academic setting.

## Approach
The project was structured into three main components:
- Data handling: preprocessing and loading image-label pairs for training and evaluation
- Model design: implementing a CNN architecture to learn spatial features and regress bounding box coordinates
- Training and evaluation: defining custom loss functions, training loops, and evaluation metrics to track model performance
The training process included monitoring loss trends and average precision (AP) to assess convergence and generalization.

## Evaluation and Results
Model performance was evaluated using training loss trends and Average Precision (AP) on the test dataset.
Visualization tools were implemented to display bounding box predictions alongside ground truth labels, enabling qualitative assessment of localization accuracy.
The resulting AP rounds out to be 30%, a viable contender for CNNs with such limited learning capabilities

## What I Learned
Key takeaways from this project include:
- Understanding the challenges of training CNNs with limited labeled data
- Learning how loss function design impacts bounding box regression
- Gaining experience debugging training instability and convergence issues
- Interpreting both quantitative metrics and qualitative visual results

## How to Run
pip install -r requirements.txt
py train.py
py test.py
