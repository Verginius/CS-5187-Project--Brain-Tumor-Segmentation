# Brain Tumor Segmentation using U-Net

## Project Overview

This project implements a deep learning-based segmentation model for brain tumors using the BRISC2025 dataset. The goal is to accurately segment different types of brain tumors from MRI images using a U-Net convolutional neural network architecture.

## Dataset

**Source:** BRISC2025 Brain Tumor Segmentation Dataset

### Dataset Structure
- **Location:** `brisc2025/segmentation_task/`
- **Training Samples:** 5,000 images
- **Testing Samples:** 1,000 images
- **Image Format:** JPEG (256×256 RGB)
- **Mask Format:** PNG (256×256 Grayscale Binary)

### Tumor Types
The dataset includes segmentation masks for the following tumor classifications:
- Glioma
- Meningioma
- Pituitary
- No Tumor (Background)

## Model Architecture

### U-Net Model
A fully convolutional segmentation network designed for medical image analysis:

**Architecture Details:**
- **Input:** 256×256×3 RGB images
- **Output:** 256×256×1 Binary segmentation mask
- **Encoder:** 3-level hierarchical encoding with max pooling
  - Level 1: 64 channels
  - Level 2: 128 channels
  - Level 3: 256 channels
- **Bottleneck:** 256→512→256 channels
- **Decoder:** 3-level hierarchical decoding with transposed convolution
- **Skip Connections:** Feature maps from encoder connected to decoder at each level
- **Output Activation:** Sigmoid (for probability range [0, 1])
- **Total Parameters:** ~1.9M trainable parameters

## Training Configuration

### Hyperparameters
| Parameter | Value |
|-----------|-------|
| Batch Size | 16 |
| Learning Rate | 0.001 |
| Optimizer | Adam |
| Loss Function | Binary Cross-Entropy (BCE) |
| Number of Epochs | 10 |
| Image Size | 256×256 |
| Device Memory Limit | 60% GPU |

### Training Details
- **Total Training Samples:** 5,000
- **Training Iterations per Epoch:** 312 batches
- **Total Training Iterations:** 3,120 batches
- **Model Checkpoints:** Saved at epochs 2, 4, 6, 8, 10
- **Best Model:** Saved based on validation performance

## Evaluation Metrics

The trained model is evaluated using comprehensive segmentation metrics:

### 1. **Intersection over Union (IoU) / Jaccard Index**
- Measures the overlap between predicted and ground truth masks
- Formula: IoU = |A ∩ B| / |A ∪ B|
- Range: [0, 1], where 1 indicates perfect overlap

### 2. **Dice Coefficient**
- Measures the similarity between two sets
- Formula: Dice = 2|A ∩ B| / (|A| + |B|)
- Range: [0, 1], commonly used in medical imaging

### 3. **Pixel Accuracy**
- Percentage of correctly classified pixels
- Formula: Accuracy = (True Positives + True Negatives) / Total Pixels
- Simple metric but can be misleading with class imbalance

### 4. **Precision**
- Measures accuracy of positive predictions
- Formula: Precision = True Positives / (True Positives + False Positives)
- Important for minimizing false tumor predictions

### 5. **Recall (Sensitivity)**
- Measures coverage of actual positive samples
- Formula: Recall = True Positives / (True Positives + False Negatives)
- Critical for detecting all actual tumors

### 6. **F1 Score**
- Harmonic mean of precision and recall
- Formula: F1 = 2 × (Precision × Recall) / (Precision + Recall)
- Balanced metric for imbalanced datasets

## Project Structure

```
CS 5187 Project/
├── readme.md                          # This file
├── unet_segmentation.ipynb            # Main notebook with full pipeline
├── getting-started-with-brisc-2025.ipynb
├── brisc2025/                         # Dataset directory
│   ├── segmentation_task/
│   │   ├── train/
│   │   │   ├── images/                # training images
│   │   │   └── masks/                 # training masks
│   │   └── test/
│   │       ├── images/                # test images
│   │       └── masks/                 # test masks
│   └── manifest files
└── models/                            # Trained models directory
    ├── best_model.pth                 # Best trained model
    ├── checkpoint_epoch_2.pth
    ├── checkpoint_epoch_4.pth
    ├── checkpoint_epoch_6.pth
    ├── checkpoint_epoch_8.pth
    └── checkpoint_epoch_10.pth
```

## Installation & Dependencies

### Required Libraries
```python
torch
torchvision
numpy
matplotlib
PIL (Pillow)
scikit-learn
scikit-image
pandas
```

### Installation
```bash
pip install torch torchvision
pip install numpy matplotlib pillow
pip install scikit-learn scikit-image
pip install pandas jupyter
```

## Usage

### 1. Data Preparation
The notebook automatically loads the BRISC2025 dataset from the `brisc2025/segmentation_task/` directory.

### 2. Running the Training Pipeline
Execute cells in `unet_segmentation.ipynb` in order:
1. **Cell 1-6:** Dataset exploration and loading
2. **Cell 7-12:** Model definition and training setup
3. **Cell 13-14:** Training execution
4. **Cell 15-16:** Training visualization

### 3. Model Evaluation
Execute evaluation cells to assess model performance:
1. **Cell 19:** Comprehensive metric evaluation on test set
2. **Cell 20:** Metric visualization with statistical analysis
3. **Cell 17-18:** Diagnostic analysis (prediction distributions, threshold optimization)
4. **Cell 21-24:** PSNR validation on sample predictions

### 4. Loading a Trained Model
```python
import torch
from models.unet import UNet

# Load model architecture
model = UNet(in_channels=3, out_channels=1)

# Load saved weights
model.load_state_dict(torch.load('models/best_model.pth'))
model.eval()
```

## Key Features

✅ **Automated Data Pipeline**
- Efficient image-mask pair loading
- Normalization and preprocessing
- Batch processing with DataLoader

✅ **Robust Model Architecture**
- Skip connections for feature preservation
- Multiple encoding/decoding levels
- Efficient parameter usage

✅ **Comprehensive Evaluation Framework**
- 6 different segmentation metrics
- Statistical analysis (mean, std, min, max)
- Distribution visualization

✅ **Memory Optimization**
- GPU memory limit: 60% utilization
- Batch size optimization: 16
- Image size reduced to 256×256

✅ **Checkpoint Management**
- Automatic model checkpointing
- Best model tracking
- Training history preservation

## Performance Results

### Test Set Metrics Summary
The model evaluation on the test set (1,000 images) provides:
- **IoU (Jaccard Index):** Mean score across all test samples
- **Dice Coefficient:** Primary metric for medical image segmentation
- **Pixel Accuracy:** Overall classification accuracy
- **Precision:** Positive prediction accuracy
- **Recall:** Tumor detection rate
- **F1 Score:** Balanced precision-recall metric

### Visualization
- Bar charts with error bars showing metric distributions
- Histogram distributions for each metric
- Summary statistics table
- Mean and median indicators

## Known Issues & Challenges

### 1. Class Imbalance
The segmentation masks exhibit severe class imbalance:
- **Background pixels:** >90% of all pixels
- **Tumor pixels:** <10% of all pixels

**Impact:** Model may be biased toward predicting background

**Mitigation Strategies:**
- Use weighted loss functions (Focal Loss, Weighted BCE)
- Adjust decision threshold (>0.5)
- Apply class weighting in loss function

### 2. Memory Constraints
- Original image size (512×512) caused CUDA out-of-memory errors
- **Solution:** Reduced to 256×256 and batch size from 32 to 16

## Future Improvements

1. **Loss Function Enhancement**
   - Implement Focal Loss for better handling of class imbalance
   - Try Dice Loss directly for segmentation
   - Test weighted BCE with dynamic class weights

2. **Data Augmentation**
   - Add rotation, flipping, zoom augmentations
   - Implement elastic deformations
   - Test synthetic data generation

3. **Model Architecture**
   - Try deeper U-Net variants
   - Experiment with attention mechanisms
   - Implement residual connections

4. **Hyperparameter Tuning**
   - Grid search for optimal learning rate
   - Experiment with different batch sizes
   - Test various epoch numbers and early stopping

5. **Post-processing**
   - Morphological operations on predictions
   - Connected component analysis
   - Boundary refinement

## Dependencies Details

| Library | Version | Purpose |
|---------|---------|---------|
| PyTorch | Latest | Deep learning framework |
| NumPy | Latest | Numerical computations |
| Matplotlib | Latest | Visualization |
| scikit-learn | Latest | Metrics and utilities |
| scikit-image | Latest | Image processing (PSNR) |
| Pillow | Latest | Image I/O |

## Troubleshooting

### CUDA Out of Memory Error
- Reduce batch size from 16 to 8
- Reduce image size from 256 to 128
- Increase GPU memory limit check

### Model Loading Error
- Verify path to saved model file
- Ensure model architecture matches saved weights
- Check device compatibility (CPU vs GPU)

### Data Loading Issues
- Verify dataset path structure
- Check image/mask file naming conventions
- Ensure sufficient disk space

## References

- U-Net: Convolutional Networks for Biomedical Image Segmentation (Ronneberger et al., 2015)
- BRISC2025 Dataset Documentation
- PyTorch Official Documentation

## Author

CS 5187 Course Project - Brain Tumor Segmentation

## License

This project is provided for educational purposes as part of CS 5187 coursework.

---

**Last Updated:** December 2025

**Project Status:** Completed - Model trained and evaluated on BRISC2025 dataset
