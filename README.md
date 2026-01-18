# AI Image Classifier

A web-based image classification application built with Streamlit, TensorFlow (Keras), and MobileNetV2.
The app allows users to upload an image and receive the top 3 predicted labels with confidence scores using a pre-trained ImageNet model.

## 🚀 Features

📤 Upload images (.png, .jpeg)

🤖 Image classification using MobileNetV2

🧠 Pre-trained on ImageNet

📊 Displays top 3 predictions with confidence scores

⚡ Fast inference with cached model loading

🌐 Simple and interactive Streamlit UI

## 🧠 How It Works

The app loads a pre-trained MobileNetV2 model.

The uploaded image is:

Converted to a NumPy array

Resized to model input size

Preprocessed for MobileNetV2

The model predicts the image class.

Predictions are decoded into human-readable labels.

The top 3 predictions are displayed with confidence percentages.

## 🛠️ Technologies Used

Python

Streamlit

TensorFlow / Keras

MobileNetV2

OpenCV

NumPy

Pillow (PIL)
