# 🛡️ SentinelAI: Intelligent Violence Detection System

> **Forensic Analysis Tool with Real-Time Architecture** > *Deep Learning Project - Tafila Technical University (TTU) - 2025*

## 📌 Project Overview
**SentinelAI** is a deep learning-based system designed to automate the detection of violent activities in video footage. Unlike traditional passive surveillance, SentinelAI acts as an active forensic tool that rapidly analyzes video streams to flag violent incidents (e.g., fighting, assaults) with high precision.

The system is built upon a **Hybrid Architecture** combining **EfficientNetB0** (for spatial feature extraction) and **Bi-directional LSTM** (for temporal sequence modeling), achieving an optimal balance between speed and accuracy.

## 🚀 Key Features
* **Hybrid Deep Learning Model:** Combines CNN (EfficientNetB0) and RNN (LSTM) to understand "Action Dynamics".
* **High Performance:** Achieved **~98.3% Validation Accuracy**.
* **Resource Optimized:** Utilizes **Mixed Precision (Float16)** and **Lazy Loading Generators** to run efficiently on limited hardware.
* **Forensic Dashboard:** A user-friendly web interface (Flask-based) with a Cyberpunk-themed UI for video analysis.
* **False Positive Reduction:** Implements a strict confidence threshold (0.8) and regex logic to minimize false alarms.

## 🛠️ Tech Stack
* **Language:** Python 3.8+
* **Deep Learning:** TensorFlow 2.x, Keras
* **Computer Vision:** OpenCV
* **Web Framework:** Flask
* **Data Handling:** NumPy, Pandas

## 🧠 Model Architecture
We evaluated three architectures before selecting the champion model:
1.  **MobileNetV2 + LSTM:** Fast but suffered from severe overfitting (95% training vs. poor real-world performance).
2.  **ResNet50 + LSTM:** Computationally heavy and slow (78% accuracy).
3.  **EfficientNetB0 + LSTM (Selected):** The perfect balance of speed and generalization.
    * *Spatial:* EfficientNetB0 (Pre-trained on ImageNet).
    * *Temporal:* Bidirectional LSTM (64 units).
    * *Optimizer:* Adam with Learning Rate Scheduler.

## 📊 Dataset
We utilized the **"Real Life Violence Situations Dataset"**, comprising:
* **2,000 Videos:** Split evenly (1,000 Violence / 1,000 Non-Violence).
* **Preprocessing:** Frame extraction (20 frames/video), Resizing to 128x128, and Normalization.