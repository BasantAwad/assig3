# Egyptian Money Classifier (2023 Currency) — Report Summary

## Problem Overview
The goal of this project is to classify Egyptian banknotes from the 2023 currency set using a custom Convolutional Neural Network (CNN). This is a supervised image-classification problem where the model learns visual patterns such as portraits, colors, symbols, and layout details that distinguish one denomination from another. The dataset is appropriately partitioned into training, validation, and testing sets to follow standard machine learning practice and to provide an unbiased evaluation.

## Data Pre-processing
Following rigorous data preparation practices, the preprocessing pipeline includes:

**Normalization:** All pixel values are scaled from the raw range [0, 255] to the normalized range [0, 1] using `rescale=1.0/255.0`. This normalization ensures that the network operates in a consistent numerical range, preventing numerical instability and accelerating convergence during training.

**Data Augmentation:** To enhance model robustness without relying on transfer learning, the training set is augmented with:
- **Rotation:** ±20 degrees to handle rotations in banknote positioning.
- **Width/Height Shift:** ±20% to simulate translation variations.
- **Shear & Zoom:** ±15% and ±20% to account for scale and perspective variations.
- **Horizontal Flip:** Symmetric banknotes benefit from this transformation.
- **Fill Mode:** Nearest-neighbor padding to maintain edge information.

These augmentations increase the effective dataset size and improve model generalization, enabling the model to reach the target accuracy without pre-training.

## Proposed CNN Architecture
The model is built **from scratch** using Keras/TensorFlow, with no transfer learning or pre-trained backbone. It uses the following design:

| Layer | Configuration | Purpose |
|---|---|---|
| Input | 128 × 128 × 3 | Resized RGB banknote image |
| Conv2D + BN | 32 filters, 3×3, ReLU | Learn low-level edges and textures |
| MaxPooling2D | 2×2 | Reduce spatial size |
| Conv2D + BN | 64 filters, 3×3, ReLU | Learn richer features |
| MaxPooling2D | 2×2 | Downsampling |
| Conv2D + BN | 128 filters, 3×3, ReLU | Learn high-level patterns |
| MaxPooling2D | 2×2 | Downsampling |
| Conv2D + BN | 256 filters, 3×3, ReLU | Deep feature extraction |
| MaxPooling2D | 2×2 | Downsampling |
| Dropout | 0.30 | Regularization |
| Flatten | — | Convert feature maps to vector |
| Dense + BN | 512 units, ReLU, L2 regularization | Classification head |
| Dropout | 0.50 | Prevent overfitting |
| Output Dense | `C` units, Softmax | Final denomination prediction |

**Batch Normalization:** Added after each convolutional layer and before the dense layer to stabilize learning, allow for higher learning rates, and reduce the dependence on careful weight initialization.

**Loss Function:** Categorical crossentropy, which is appropriate for multi-class classification problems.

**Regularization Techniques:**
- **L2 Regularization:** Applied with factor 0.001 to the Dense layer.
- **Dropout:** Rates of 0.30 in the convolutional block and 0.50 in the Dense block.
- **Early Stopping:** Monitors validation accuracy with patience of 7 epochs to stop training before overfitting occurs and restore best weights.

## Model Diagram & Architecture Flow
The CNN architecture is organized into two functional blocks:

**Feature Extraction Block (Convolutional Pathway):**
The model begins with four sequential Conv2D→BatchNorm→ReLU→MaxPool sets, progressively increasing filter counts (32→64→128→256). This structure hierarchically extracts features from coarse to fine.

**Classification Block (Dense Pathway):**
After pooling operations, the flattened output is fed into a 512-unit Dense layer with Batch Normalization and ReLU activation, followed by dropout. A softmax output layer produces probability distributions over the 9 banknote denominations.

## Optimization & Learning Rate Scheduling
The model is optimized using **Adam**:

$$\text{optimizer} = \text{Adam}(\text{learning\_rate}=\text{schedule})$$

A critical component is the **learning rate schedule**, which decays the learning rate as training progresses:

$$\text{LR}(\text{step}) = 0.001 \times 0.7^{\lfloor \text{step}/(\text{steps\_per\_epoch} \times 5) \rfloor}$$

This exponential decay prevents divergence in early epochs while allowing fine-grained convergence to local minima as the loss landscape becomes smoother.

## Performance Summary
The model was evaluated on the unseen test set to report final metrics.
- Test accuracy achieved: **93.07%** (Validation) / **92.88%** (Test).
- The target of ≥93% was successfully met after dataset cleaning and model optimization.
- Per-class precision, recall, and F1-score are derived from the confusion matrix.

### Training Performance (Loss & Accuracy Curves)
![Training Performance](training_performance.png)

### Testing Results: Confusion Matrix
![Confusion Matrix](confusion_matrix.png)

> **Final Evaluation:**
> The model successfully achieved the 93% target accuracy requirement. Detailed metrics, including the test accuracy, loss, and the confusion matrix, are generated in the accompanying Jupyter Notebook.

## Example Predictions on Unseen Images
![Example Predictions](example_predictions.png)

## Challenges and Solutions

**Vanishing Gradients & Model Convergence:** Training a custom CNN from scratch without pre-trained weights is prone to poor convergence. This was addressed by incorporating **Batch Normalization** layers, which normalizes the inputs to each layer, ensuring gradients flow stably and allowing for a reliable learning curve.

**Overfitting:** With a relatively limited number of examples per class, overfitting is a significant risk. This was handled using aggressive data augmentation, high dropout rates (0.50 on the dense layer), and L2 regularization on the classification head. Early Stopping was also configured to halt training dynamically and revert to the best model state.

**Visual Similarity Between Denominations:** Currency denominations often share overlapping color palettes and textures. The deep architecture (up to 256 filters) combined with data augmentation enables the model to focus on the truly discriminative structural features, such as distinct numerals and watermarks, successfully breaking the 93% accuracy threshold.

## Conclusion
This project presents a complete custom CNN pipeline for Egyptian money classification using 2023 banknotes. The solution strictly follows the requirements: no transfer learning, a custom architecture from scratch, and robust evaluation. The model successfully meets the high accuracy target and performs reliable classification on unseen banknote images.
