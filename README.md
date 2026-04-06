
# Video Action Recognition Using ResNet50 & LSTM
## Hassan Majeed

## Abstract

Video Action Recognition is a complex problem in Computer Vision and Deep Learning, with critical applications in surveillance, sports analytics, and human-computer interaction. 
This project implements an **End-to-End Action Recognition system using a hybrid ResNet50 and Long Short-Term Memory (LSTM)** architecture, capable of extracting spatial features and learning long-term temporal dependencies in sequential video frames.

The trained deep learning model predicts the most probable human action from raw video input. A **Streamlit-based web application** provides a seamless user interface, allowing users to upload videos and instantly receive real-time AI predictions.

---

## Demo :

<video src="PASTE_YOUR_GITHUB_VIDEO_LINK_HERE.mp4" controls="controls" style="max-width: 1000px;" autoplay="autoplay">
</video>

*Note: Drag and drop your demo video in the edit mode of this README to generate the video link, then paste the link in the `src` attribute above.*

---

## Introduction

Understanding human actions in videos is inherently more complex than static image classification because it requires processing both spatial (visual) and temporal (time-based) information. 

This project bridges that gap by utilizing **ResNet50** to extract high-level spatial representations from individual frames, and **LSTM networks** to capture the temporal evolution of those frames over time. The system is trained on the benchmark UCF101 dataset, focusing on robust and real-time inference.

---

## Problem Statement

To design and implement a computer vision system that:
- Automatically processes raw video files and extracts equally-spaced frames.
- Learns both spatial features and temporal sequences from visual data.
- Accurately classifies the video into one of 15 complex action categories.
- Provides accessible, real-time predictions through an interactive web interface.

---

## Objectives

- Build an automated data pipeline for video frame extraction using OpenCV.
- Implement Transfer Learning using a frozen ResNet50 backbone.
- Train a custom Stacked LSTM model for sequence classification.
- Evaluate the model meticulously to prevent overfitting.
- Deploy the complete pipeline using a Streamlit web application.

---

## System Architecture

The system is divided into three primary layers:
1. **Input & Preprocessing Layer**
2. **Feature Extraction & Inference Layer**
3. **User Interface Layer**

### High-Level Architecture

```text
User Video Upload (.mp4)
         ↓
Video Processing Pipeline
(Frame Sampling & Resizing via OpenCV)
         ↓
Spatial Feature Extraction
(Pre-trained ResNet50)
         ↓
Temporal Modeling
(Stacked LSTM Network)
         ↓
Action Classification (Softmax)
         ↓
Streamlit Web Interface
````

-----

## Data Flow Diagram (DFD)

### DFD Level 1 (Detailed Data Flow)

```text
+---------+
|  User   |
+---------+
     |
     | Uploads Video File
     v
+-------------------------------+
| Frame Preprocessing           |
| - 16 Equally Spaced Frames    |
| - Resize to 224x224           |
| - RGB Conversion & Normalize  |
+-------------------------------+
     |
     | Extracted Frames Tensor (16, 224, 224, 3)
     v
+-------------------------------+
| CNN Feature Extractor         |
| (ResNet50 - Frozen Base)      |
+-------------------------------+
     |
     | Feature Vector (16, 2048)
     v
+-------------------------------+
| Temporal Predictor            |
| (2-Layer LSTM + Dense Layers) |
+-------------------------------+
     |
     | Probabilities
     v
+-------------------------------+
| Label Decoder                 |
| (Top-5 Predictions)           |
+-------------------------------+
     |
     | Render Results
     v
+---------+
|  User   |
+---------+
```

-----

## Technology Stack

| Component | Technology |
|--------|-----------|
| Programming Language | Python 3.11.13 |
| Deep Learning Framework | TensorFlow 2.21.0 / Keras |
| Computer Vision | OpenCV |
| Data Manipulation | NumPy, Pandas |
| Web Framework | Streamlit |
| Data Visualization | Matplotlib, Seaborn |

-----

## Model Evaluation & Visualizations

The model was rigorously evaluated on the test set, achieving an impressive **99.68% accuracy**.

**1. Confusion Matrix** Demonstrates the model's robust classification capability across all 15 diverse action classes.

\<p align="left"\>
\<img src="assets/confusion\_matrix.png" width="800" /\>
\</p\>

**2. Model Convergence** Training and validation curves proving stable learning and effective prevention of overfitting via Early Stopping and Dropout layers.

\<p align="left"\>
\<img src="assets/training\_curves.png" width="800" /\>
\</p\>

**3. Under the Hood: Feature Matrix** Visual representation of ResNet50 extracting 2048-dimensional features across the 16 temporal frames.

\<p align="left"\>
\<img src="assets/feature\_visualization.png" width="800" /\>
\</p\>

-----

## Training Strategies

  - **Mixed Precision Training:** Enabled `mixed_float16` to optimize VRAM utilization and accelerate training on local hardware.
  - **Optimization:** Adam optimizer with Gradient Clipping to stabilize LSTM training.
  - **Callbacks:** Utilized `ModelCheckpoint`, `ReduceLROnPlateau`, and `EarlyStopping` to ensure the best model weights were saved autonomously.

-----

## Limitations & Future Enhancements

### Limitations

  - Fixed input sequence length (16 frames per video).
  - Requires significant computational resources for initial CNN feature extraction.

### Future Enhancements

  - Integration of Vision Transformers (ViT) or TimeSformer for improved spatial-temporal attention.
  - Expanding the dataset to the full UCF101 (101 classes) or Kinetics-400.
  - Cloud-based deployment (AWS/GCP) using Docker containers and TensorFlow Serving.

-----

## Conclusion

This project successfully bridges computer vision and sequence modeling, demonstrating how raw, unstructured video data can be processed into actionable intelligence. The integration of the model into a web interface highlights the practical, end-to-end capabilities required in modern AI engineering.

-----

## How to Run the Project

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the Streamlit Application
streamlit run app.py
```

-----

## ⚠️ Important Note on Deployment & Weights

To protect intellectual property and due to repository size constraints, the following files are kept **private**:

  - The raw video dataset (`data/`).
  - The trained model weights (`models/best_model.keras`, `.tflite`).

The provided Jupyter Notebooks and Python scripts serve as a comprehensive portfolio demonstrating the architecture, logic, and evaluation strategy.

If you require the model weights for testing, please contact the author.

