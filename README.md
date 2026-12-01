# Real-Time Face Anti-Spoofing Using Multi-Cue Fusion and Lightweight Deep Learning

A lightweight, offline face liveness detection system combining deep learning and handcrafted visual cues.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Detection Methodology](#detection-methodology)
- [Technology Stack](#technology-stack)
- [Dataset and Training](#dataset-and-training)
- [Experimental Results](#experimental-results)
- [Real-Time Demonstration](#real-time-demonstration)
- [Project Structure](#project-structure)
- [Installation and Execution](#installation-and-execution)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Research Contribution](#research-contribution)
- [Authors](#authors)
- [Publication](#publication)

## Overview

Face recognition systems can be vulnerable to presentation attacks, in which an individual attempts to impersonate a genuine user using printed photographs, video replays, or other presentation media.

This project presents a **real-time face anti-spoofing system** designed to distinguish genuine faces from potential spoof attempts using a standard webcam.

The proposed approach combines three complementary cues:

- **MobileNetV2:** Deep-learning-based face classification.
- **Laplacian Variance:** Texture analysis to examine facial surface details.
- **Glare Detection:** Overexposed-pixel analysis to identify possible screen reflections.

The system uses an OpenCV DNN face detector and a rule-based fusion mechanism. It is designed to operate locally on standard CPU hardware without requiring cloud services or an internet connection during inference.

A Flask-based web interface provides live camera visualization, classification status, confidence information, and user-facing suggestions.

## Key Features

- Real-time face detection using OpenCV DNN and ResNet-10 SSD.
- Lightweight MobileNetV2-based classification.
- Laplacian variance-based texture analysis.
- Glare detection using overexposed-pixel percentage.
- Multi-cue decision fusion.
- Temporal prediction smoothing and majority voting.
- Live webcam interface using Flask.
- Interpretable detection cues and user guidance.
- Offline, CPU-oriented processing.

## System Architecture

```mermaid
flowchart TD
    A[Webcam Input] --> B[Frame Acquisition]
    B --> C[OpenCV DNN Face Detection]
    C --> D[Face Region Extraction]

    D --> E[MobileNetV2 Classifier]
    D --> F[Texture Analysis]
    D --> G[Glare Detection]

    F --> H[Laplacian Variance]
    G --> I[Overexposed Pixel Percentage]

    E --> J[Temporal Probability Averaging]
    J --> K[Multi-Cue Fusion]
    H --> K
    I --> K

    K --> L[Majority Voting]
    L --> M[REAL / SPOOF Classification]
    M --> N[Flask Web Interface]
```

## Detection Methodology

### 1. Face Detection

The system uses OpenCV's DNN module with a pre-trained ResNet-10 SSD face detector.

The webcam frame is processed to identify the face region, which is cropped and passed to the subsequent analysis stages.

### 2. MobileNetV2 Classification

MobileNetV2 is used as the lightweight deep-learning architecture for binary face classification.

The model is fine-tuned using the LCC-FASD dataset to predict whether the detected face is REAL or SPOOF.

### 3. Texture Analysis

Facial texture is examined using Laplacian variance.

The face region is converted to grayscale, resized to 200 × 200 pixels, and processed using the Laplacian operator. The variance of the resulting image provides a measure of local texture detail.

### 4. Glare Detection

Glare detection calculates the percentage of overexposed pixels in the face region.

This cue helps identify reflection patterns that may occur when a photograph or video is displayed on a screen.

### 5. Multi-Cue Fusion

The system combines the MobileNetV2 prediction with texture and glare measurements using a rule-based decision mechanism.

A face is classified as REAL only when all three conditions are satisfied:

| Condition | Threshold |
|---|---|
| Smoothed model probability | Greater than 0.5 |
| Texture score | Greater than 15 |
| Glare percentage | Below 3% |

Otherwise, the system produces a SPOOF decision.

### 6. Temporal Stabilisation

Two temporal techniques are used to reduce frame-to-frame prediction fluctuations:

- Averaging the latest 15 model probabilities.
- Majority voting over the latest 5 fusion decisions.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras, MobileNetV2 |
| Computer Vision | OpenCV, NumPy |
| Face Detection | OpenCV DNN, ResNet-10 SSD |
| Image Analysis | Laplacian Variance, Glare Detection |
| Web Framework | Flask |
| Frontend | HTML, CSS, JavaScript |
| Dataset | LCC-FASD |

## Dataset and Training

The deep-learning model is trained and validated using the LCC-FASD dataset.

The research paper reports the following dataset distribution:

| Dataset Category | Images |
|---|---:|
| Real | 8,434 |
| Spoof | 8,434 |
| **Total** | **16,868** |

The MobileNetV2 model is trained for 20 epochs using image augmentation techniques such as rotation, width and height shifting, zooming, and horizontal flipping.

The trained model is saved as `model.h5` for application inference.

### Training Configuration

| Parameter | Configuration |
|---|---|
| Architecture | MobileNetV2 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Binary Cross-Entropy |
| Batch Size | 32 |
| Epochs | 20 |

## Experimental Results

The following results are reported in the accompanying research paper.

| Evaluation Metric | Reported Result |
|---|---:|
| MobileNetV2 Validation Accuracy | 81.2% |
| Training Accuracy | 97.1% |
| Multi-Cue Fusion Accuracy | **90%** |
| False Acceptance Rate (FAR) | 8% |
| False Rejection Rate (FRR) | 12% |
| Average Processing Time | Approximately 50 ms/frame |
| Approximate Processing Speed | 20 FPS |
| Interface Status Refresh | 500 ms |

### Evaluation Setup

- Separate test set containing 100 unseen samples.
- 50 genuine samples and 50 spoof samples.
- Processing evaluated on a standard laptop CPU.
- Reported hardware: Intel Core i5 and 8 GB RAM.
- No dedicated GPU required for the reported inference setup.

### Research Note

The evaluation set is limited to 100 images. These results are preliminary and require validation on larger benchmark datasets and more varied capture conditions.

The reported figures are from the research paper and should not be interpreted as independently reproduced results from this repository.

## Real-Time Demonstration

The application provides real-time face detection and anti-spoofing analysis through a webcam interface.

### Genuine Face Detection

Shows the system's response when a genuine face is presented to the webcam.

![Real Face Detection](docs/images/img2.jpeg)

### Spoof Detection

Demonstrates the system's response when a photograph or screen-based face is presented.

![Spoof Detection](docs/images/img3.jpeg)

### Multiple Face Detection

Shows the application's face detection output when multiple faces are present in the camera frame.

![Multiple Face Detection](docs/images/img4.jpeg)

## Project Structure

```text
face-spoof-detection/
│
├── app.py
├── extract_frames.py
├── requirements.txt
├── .gitignore
│
├── face_detection_files/
│   ├── deploy.prototxt
│   └── res10_300x300_ssd_iter_140000.caffemodel
│
├── model/
│   └── model.h5
│
├── training/
│   └── train_model.py
│
├── templates/
│   └── index.html
│
├── static/
│   ├── style.css
│   └── script.js
│
└── docs/
    └── images/
        ├── img2.jpeg
        ├── img3.jpeg
        └── img4.jpeg
```

*The structure above describes the intended application layout. Verify the actual repository files and model availability before relying on every listed path.*

## Installation and Execution

### Prerequisites

- Python 3.10
- Webcam
- Git
- Trained model file (`model.h5`)

### 1. Clone the Repository

```bash
git clone https://github.com/Nivya-V-git/face-spoof-detection.git
cd face-spoof-detection
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the Trained Model

Place the trained model file at:

```text
model/model.h5
```

The trained model weights are not included in the current uploaded project archive. They must be obtained separately or generated by training the model.

### 5. Run the Application

```bash
python app.py
```

Open the following address in your browser:

```text
http://127.0.0.1:5000
```

Allow access to the webcam where required.

## Limitations

- The evaluation uses a relatively small test set.
- Performance may vary with lighting, camera quality, and face positioning.
- Reflections from eyeglasses may affect glare detection.
- Faces positioned too far from the camera may produce low texture scores.
- Simple texture and glare cues may not reliably detect sophisticated presentation attacks.
- The system has not been established as resistant to 3D masks or advanced replay attacks.
- Larger and more diverse datasets are required to assess generalisation.

## Future Improvements

- Introduce a third suspicious or uncertain classification for borderline cases.
- Improve texture and glare thresholds using adaptive scene analysis.
- Explore more robust facial motion and eye-blink analysis.
- Upgrade face detection for improved speed and off-angle performance.
- Explore TensorFlow Lite for mobile deployment.
- Evaluate using larger benchmark datasets and varied spoof materials.
- Improve inference efficiency and real-time monitoring.
- Add comprehensive automated testing and evaluation reports.

## Research Contribution

This work explores the combination of lightweight deep learning and handcrafted visual cues for offline face anti-spoofing.

The proposed system emphasizes:

- Multi-cue decision fusion.
- CPU-oriented inference.
- Offline processing.
- Interpretable detection decisions.
- User-facing feedback through a web interface.

## Authors

**Research Team**

Rathisha K, Nivya V, Shazia S, and Harini Atchaya S S

Department of Computer Science and Engineering  
Avinashilingam Institute for Home Science and Higher Education for Women  
Coimbatore, Tamil Nadu, India

**Project Guide:** Asst. Prof. Praveena R

## Publication

Presented at the **National Conference on AI, Machine Learning and Modern Computing (NCAMMC 2026)** and published in the *International Journal of Computers, Electrical and Advanced Communications Engineering (IJCEACE)*, June 2026, pages 36–43.

## Disclaimer

This project is developed for academic research and educational purposes. It is an experimental face anti-spoofing prototype and should not be used as the sole basis for security-sensitive biometric authentication.

---

**Academic Research | Computer Vision | Deep Learning | Face Anti-Spoofing**
