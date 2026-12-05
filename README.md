# Crop Disease Detector 🌿

An AI web app that identifies plant diseases from a leaf photo.
Upload a leaf image and the app shows the disease name with a confidence score.

## Live Demo
https://bhuvanaaganesan07-rgb-crop-disease-detector-app-paw1rj.streamlit.app/

## What it does
- The user uploads a leaf photo (JPG or PNG)
- The image is converted to RGB, resized to 224 x 224 and scaled
- A CNN predicts one of 38 classes (healthy or diseased leaves)
- The app shows the top prediction and the confidence percentage

## Model
- Dataset: PlantVillage (38 classes, over 50,000 leaf images)
- Architecture: 3 x Conv2D (32, 64, 128) with MaxPooling, Flatten, Dense 512, Dropout 0.5, Dense 38 (softmax)
- Training: 15 epochs, Adam optimizer, Google Colab T4 GPU
- Accuracy: 95.06% training, 94.44% validation

## Tech Stack
Python, TensorFlow/Keras, Streamlit, Google Colab, GitHub, Hugging Face Hub, Streamlit Cloud

## Project Files
- app.py : Streamlit web app
- class_names.json : names of the 38 classes
- requirements.txt : Python packages
- The model file (508 MB) is hosted on Hugging Face and loaded when the app starts

## Run locally
1. Install Python 3.11
2. Run: pip install -r requirements.txt
3. Run: streamlit run app.py

## Limitations
- The dataset has clean lab-style photos, so accuracy on real farm photos may be lower
- It detects only the 38 trained classes

## Future Work
- Tamil language output and treatment advice
- Live camera capture
- Transfer learning for higher accuracy
- Testing with real farm photos

## Author
Bhuvaneswari G, III Year B.Tech IT (AI and ML), PSNACET, Dindigul
