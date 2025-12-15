# AI Imaging - Medical & Satellite Image Segmentation

## Overview
A professional Flask web application for AI-powered image segmentation using deep learning. Features both MRI tumor detection and satellite water body detection with single image analysis and bulk processing capabilities.

## Project Structure
```
.
├── main.py                 # Flask backend with water and tumor prediction endpoints
├── templates/
│   └── index.html          # Professional landing page with mode selector
├── static/
│   ├── style.css           # Science/Tech themed responsive styling
│   └── script.js           # Frontend logic for mode switching and API calls
├── submission_model.h5     # User's trained water detection model (to be provided)
├── best_unet_model.pth     # User's trained tumor segmentation model (to be provided)
└── replit.md               # Project documentation
```

## Features
- **Dual Analysis Modes**: Switch between MRI Tumor Detection and Satellite Water Detection
- **MRI Tumor Segmentation**: Upload brain MRI scans to detect and segment tumors with detailed metrics
- **Water Detection**: Upload satellite images for water body detection
- **Bulk Processing**: Upload ZIP files containing multiple satellite images for batch processing
- **Professional Landing Page**: Modern science/tech themed design
- **Responsive Design**: Fully mobile-friendly interface
- **Drag & Drop Upload**: Easy file upload with preview

## API Endpoints
- `GET /` - Serves the main landing page
- `POST /predict` - Single image water detection (returns Base64 mask)
- `POST /predict_tumor` - MRI tumor segmentation (returns original, mask, overlay, and metrics)
- `POST /process_bulk` - Bulk ZIP processing for water detection (returns ZIP of masks)
- `GET /health` - Health check endpoint

## Tumor Segmentation
- **Model**: PyTorch U-Net architecture
- **Input**: Grayscale MRI images (256x256 processed)
- **Output**: Binary segmentation mask + colored overlay + metrics
- **Metrics**: Tumor percentage, pixel count, region count, max tumor area
- **Alert**: Warns if tumor percentage > 1%

## Water Detection
- **Model**: U-Net with MobileNetV2 encoder (TensorFlow/segmentation_models)
- **Input**: 128x128 RGB images
- **Output**: Binary segmentation mask (white=water, black=land)
- **Threshold**: 0.5 for binary classification

## Bulk Processing
1. Upload a ZIP file containing satellite images
2. Backend extracts and processes each image
3. Generates `_mask.png` for each input image
4. Returns a downloadable `segmentation_results.zip`
5. Automatic cleanup of temporary files

## Usage
1. Upload model files to the project root:
   - `submission_model.h5` for water detection
   - `best_unet_model.pth` for tumor segmentation
2. The server will load models on startup
3. Select mode (Tumor or Water) in the demo section
4. Use single image demo for quick analysis
5. Use bulk processing for multiple satellite images

## Note
- If `submission_model.h5` is not present, water detection uses default ImageNet weights
- If `best_unet_model.pth` is not present, tumor model runs untrained (for demo only)

## Dependencies
- Flask, Flask-CORS
- TensorFlow, segmentation-models
- PyTorch
- OpenCV (opencv-python-headless)
- NumPy, Pillow

## Theme
- Color palette: Deep Blue (#0a192f), White, Cyan accents (#64ffda)
- Font: Inter
- Style: Science/Tech professional
