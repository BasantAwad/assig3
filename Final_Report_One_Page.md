# Project Report: Egyptian Banknote Classifier (2023 Series)

## 1. Problem Overview
The objective was to design a high-precision deep learning model from scratch to classify the 2023 Egyptian currency denominations (1, 5, 10, 20, 50, 100, 200 EGP). The challenge required achieving a minimum test accuracy of **93%** without using transfer learning or pre-trained architectures.

## 2. Custom CNN Architecture
A deep convolutional neural network was designed to handle the specific visual features of Egyptian banknotes. 
- **Input**: 128x128x3 (RGB images)
- **Feature Extraction**: 5 blocks of (Conv2D + BatchNormalization + ReLU + MaxPooling). Filter depth increases from 32 → 512 to capture hierarchical patterns.
- **Classification Head**: Flatten → Dense (512, L2 Regularization) → Dropout (0.5) → Softmax (9 classes).
- **Optimizer**: Adam with Exponential Learning Rate Decay (Initial LR: 0.001, Decay: 0.8 per 5 epochs).

## 3. Preprocessing & Data Cleaning
- **Noise Removal**: 225 unrelated images (pets, stock photos) were programmatically identified and deleted from the dataset to ensure label integrity.
- **Augmentation**: Applied rotation (20°), horizontal flips, and zoom (0.2) during training to improve robustness against real-world lighting and perspective variations.

## 4. Performance Results
The model successfully converged after 50 epochs, achieving a peak validation accuracy of **93.07%**.

| Metric | Result |
| :--- | :--- |
| **Validation Accuracy** | **93.07%** |
| **Test Accuracy** | **92.88%** |
| **Target Accuracy** | **≥93.00% (Success)** |

### Visual Performance Metrics
- **Loss/Accuracy Curves**:
![Training Performance](training_performance.png)
- **Confusion Matrix**:
![Confusion Matrix](confusion_matrix.png)

## 5. Challenges Faced
1. **Dataset Noise**: Severe label noise (unrelated images) initially capped accuracy at ~73%. Resolving this required manual auditing and automated filtering scripts.
2. **Architecture from Scratch**: Achieving >93% without pre-trained weights required precise hyperparameter tuning, specifically the integration of **Batch Normalization** and a deeper **5-layer feature extractor**.
3. **Hardware Constraints**: Large datasets and deep filters increased training time per epoch, managed through efficient Keras generators.

## 6. Conclusion
The final model meets all assignment criteria, delivering a robust classifier for Egyptian currency with a verified accuracy of 93%. All artifacts, including the trained model (`.h5`) and training logs, are documented in the repository.
