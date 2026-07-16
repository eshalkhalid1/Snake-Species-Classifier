---
title: Snake Species Classifier
emoji: 🐍
colorFrom: green
colorTo: yellow
sdk: streamlit
sdk_version: 1.35.0
app_file: app.py
pinned: false
---

# 🐍 Snake Species Classifier

A deep learning app that classifies snake species from photos.

## Model
- **Architecture**: EfficientNetB3 (pretrained on ImageNet, fine-tuned)
- **Training**: Two-phase transfer learning
- **Input**: 224×224 RGB image

## How to use
1. Upload a photo of a snake (JPG, PNG, WEBP)
2. The model returns the top 3 predicted species with confidence scores
3. Batch mode: upload multiple images at once

## Project Structure
```
app.py                          ← Streamlit app (this file runs on HF Spaces)
data_preprocessing.py           ← Dataset cleaning, splitting, tf.data pipelines
train_model.py                  ← Model definition and two-phase training
evaluate_model.py               ← Metrics, confusion matrix, history plots
train_in_colab.ipynb            ← Colab notebook to train end-to-end
requirements.txt                ← Python dependencies
snake_model_final.keras         ← Trained model weights  ← YOU MUST UPLOAD THIS
snake_model_final_classes.json  ← Class names            ← YOU MUST UPLOAD THIS
```

## Deployment Steps
1. Train the model using `train_in_colab.ipynb`
2. Download `snake_model_final.keras` and `snake_model_final_classes.json`
3. Create a new Space on Hugging Face (SDK: Streamlit)
4. Upload all project files including the model and classes JSON
5. The app will start automatically
