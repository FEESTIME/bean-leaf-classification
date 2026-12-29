# Bean Leaf Classification — Project Report

## Objective
Classify bean leaf images into angular leaf spot, bean rust or healthy categories.

## Data
The supplied dataset contains 1,034 training images, 133 validation images and 128 test images. No images were skipped. Exact file hashes were checked for duplicates within and across splits.

## Method
Images were converted to RGB, fitted to 96 × 96 pixels and scaled to [0,1]. A CNN with three convolutional blocks, batch normalization, pooling and a classification head was trained using AdamW and cross-entropy. Horizontal flips were applied randomly during training. The best validation accuracy determined the saved checkpoint.

## Results
Best validation accuracy was 87.2%. On the held-out test split, accuracy was 80.5% and macro F1 was 0.796. The results directory contains the confusion matrix, per-class report and training curves.

## Limitations
The test set is small. Near-duplicate images and changes in lighting, background or growing conditions can affect generalization. This is an educational classifier and should be validated on independent field images before practical use.
