# Deep Learning Image Segmentation Application

## Overview
A Flask web application that deploys a deep learning image segmentation model using TensorFlow/Keras and the segmentation_models library.

## Project Structure
```
.
├── main.py                 # Flask backend with model loading and prediction endpoint
├── templates/
│   └── index.html          # Modern responsive frontend interface
├── static/                 # Static assets (currently empty)
├── submission_model.h5     # User's trained model (to be provided)
└── replit.md               # Project documentation
```

## Features
- Flask backend with `/predict` POST endpoint for image segmentation
- Keras model with MobileNetV2 backbone from segmentation_models library
- Image preprocessing: resize to 128x128, MobileNetV2-specific normalization
- Binary mask output: converts probability values (0-1) to visible binary (0-255)
- Base64 encoded response for easy frontend integration
- Modern drag-and-drop interface with loading states
- Side-by-side display of original image and predicted mask

## Backend Details
- **Model**: U-Net with MobileNetV2 encoder
- **Input**: 128x128 RGB images
- **Output**: Binary segmentation mask
- **Preprocessing**: Uses `segmentation_models.get_preprocessing('mobilenetv2')`

## Usage
1. Upload `submission_model.h5` to the project root
2. The server will load the model on startup
3. Upload images through the web interface
4. View segmentation results side-by-side

## Note
If `submission_model.h5` is not present, the application uses default ImageNet weights for demonstration purposes.

## Dependencies
- Flask
- TensorFlow
- segmentation-models
- NumPy
- Pillow
- OpenCV (headless)
