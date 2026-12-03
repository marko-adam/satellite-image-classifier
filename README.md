# 🛰️ Satellite Image Classifier (PyTorch + Shiny)

A deep learning web application that classifies satellite imagery into 10 distinct land-use and land-cover categories. Built with a custom Convolutional Neural Network (CNN) in **PyTorch** achieving **98% accuracy**, evaluated with a **Confusion Matrix**, and deployed as an interactive web interface using **Shiny for Python**.

![App Demo](assets/demo_screenshot.png)

## ✨ Features
- **High-Accuracy Classification:** Trained on 10 satellite land-cover classes with balanced class weights.
- **Interactive Web UI:** Upload any satellite image to get real-time predictions and a full probability breakdown across all classes.
- **Model Evaluation:** Comprehensive error analysis using a **Confusion Matrix** and visualizations in Matplotlib.
- **Ready-to-Test:** Includes sample satellite images in `sample_images/` for immediate testing.

## 🛠️ Tech Stack
- **Deep Learning:** PyTorch, Torchvision
- **Data & Evaluation:** NumPy, Pandas, Scikit-learn (Confusion Matrix), Matplotlib
- **Web Application:** Shiny for Python

## 🧠 Model & Training Details
- **Architecture:** 10-class Convolutional Neural Network (CNN)
- **Optimization:** `AdamW` optimizer with `CosineAnnealingLR` learning rate scheduler
- **Loss Handling:** Balanced class weights to ensure consistent performance across all categories
- **Performance:** ~98% accuracy on the test set, verified via Confusion Matrix analysis

### Supported Classes
`AnnualCrop` • `Forest` • `HerbaceousVegetation` • `Highway` • `Industrial` • `Pasture` • `PermanentCrop` • `Residential` • `River` • `SeaLake`

## 📁 Project Structure
```text
├── app/
│   ├── app.py              # Shiny for Python web application
│   └── best_model.pth      # Trained PyTorch model weights
├── sample_images/          # Sample satellite images for testing
├── assets/
│   └── demo_screenshot.jpg # UI preview
├── train_cnn.ipynb         # Full training, evaluation & confusion matrix pipeline
├── requirements.txt        # Python dependencies
└── README.md
