# WaterAI - Satellite Water Detection

## Overview
A professional Flask web application for AI-powered water detection from satellite imagery using deep learning. Features both single image analysis and bulk processing capabilities.

## Project Structure
```
.
├── main.py                 # Flask backend with single and bulk prediction endpoints
├── templates/
│   └── index.html          # Professional landing page frontend
├── static/
│   ├── style.css           # Science/Tech themed responsive styling
│   └── script.js           # Frontend logic for uploads and API calls
├── submission_model.h5     # User's trained U-Net model (to be provided)
└── replit.md               # Project documentation
```

## Features
- **Single Image Analysis**: Upload satellite images for instant water body detection
- **Bulk Processing**: Upload ZIP files containing multiple images for batch processing
- **Professional Landing Page**: Modern science/tech themed design with navbar, hero, about, and demo sections
- **Responsive Design**: Fully mobile-friendly interface
- **Drag & Drop Upload**: Easy file upload with preview

## API Endpoints
- `GET /` - Serves the main landing page
- `POST /predict` - Single image prediction (returns Base64 mask)
- `POST /process_bulk` - Bulk ZIP processing (returns ZIP of masks)
- `GET /health` - Health check endpoint

## Backend Details
- **Model**: U-Net with MobileNetV2 encoder (segmentation_models library)
- **Input**: 128x128 RGB images
- **Output**: Binary segmentation mask (white=water, black=land)
- **Preprocessing**: Uses `segmentation_models.get_preprocessing('mobilenetv2')`
- **Threshold**: 0.5 for binary classification

## Bulk Processing
1. Upload a ZIP file containing satellite images
2. Backend extracts and processes each image
3. Generates `_mask.png` for each input image
4. Returns a downloadable `segmentation_results.zip`
5. Automatic cleanup of temporary files

## Usage
1. Upload `submission_model.h5` to the project root
2. The server will load the model on startup
3. Use single image demo for quick analysis
4. Use bulk processing for multiple images

## Note
If `submission_model.h5` is not present, the application uses default ImageNet weights for demonstration.

## Dependencies
- Flask
- TensorFlow
- segmentation-models
- NumPy
- Pillow
- zipfile (standard library)

## Theme
- Color palette: Deep Blue (#0a192f), White, Cyan accents (#64ffda)
- Font: Inter
- Style: Science/Tech professional
