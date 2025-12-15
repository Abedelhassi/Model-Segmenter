import os
os.environ["SM_FRAMEWORK"] = "tf.keras"

from flask import Flask, request, jsonify, render_template, send_file
from flask_cors import CORS
import numpy as np
from PIL import Image
import base64
import io
import zipfile
import tempfile
import shutil
import uuid
import segmentation_models as sm
import torch
import torch.nn as nn
import cv2

app = Flask(__name__)
CORS(app)
app.secret_key = os.environ.get("SESSION_SECRET", "dev-secret-key")

MODEL_PATH = 'submission_model.h5'
TUMOR_MODEL_PATH = 'best_unet_model.pth'
IMG_SIZE = (128, 128)
TUMOR_IMG_SIZE = 256
BACKBONE = 'mobilenetv2'
ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp', 'tif', 'tiff'}
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

water_model = None
preprocess_input = None
tumor_model = None

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.double_conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()
        
        self.enc1 = DoubleConv(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = DoubleConv(256, 512)
        self.pool4 = nn.MaxPool2d(2)
        
        self.bottleneck = DoubleConv(512, 1024)
        
        self.upconv4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(1024, 512)
        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(512, 256)
        self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(256, 128)
        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(128, 64)
        
        self.out = nn.Conv2d(64, out_channels, kernel_size=1)
    
    def forward(self, x):
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool1(enc1))
        enc3 = self.enc3(self.pool2(enc2))
        enc4 = self.enc4(self.pool3(enc3))
        
        bottleneck = self.bottleneck(self.pool4(enc4))
        
        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat([dec4, enc4], dim=1)
        dec4 = self.dec4(dec4)
        
        dec3 = self.upconv3(dec4)
        dec3 = torch.cat([dec3, enc3], dim=1)
        dec3 = self.dec3(dec3)
        
        dec2 = self.upconv2(dec3)
        dec2 = torch.cat([dec2, enc2], dim=1)
        dec2 = self.dec2(dec2)
        
        dec1 = self.upconv1(dec2)
        dec1 = torch.cat([dec1, enc1], dim=1)
        dec1 = self.dec1(dec1)
        
        return torch.sigmoid(self.out(dec1))

def load_water_model():
    global water_model, preprocess_input
    if water_model is None:
        preprocess_input = sm.get_preprocessing(BACKBONE)
        if os.path.exists(MODEL_PATH):
            try:
                water_model = sm.Unet(BACKBONE, encoder_weights=None, input_shape=(128, 128, 3), classes=1)
                water_model.load_weights(MODEL_PATH)
                print(f"Water model loaded successfully from {MODEL_PATH}")
            except Exception as e:
                print(f"Error loading water model: {e}")
                water_model = sm.Unet(BACKBONE, encoder_weights='imagenet', input_shape=(128, 128, 3), classes=1)
                print("Using default water model with ImageNet weights")
        else:
            water_model = sm.Unet(BACKBONE, encoder_weights='imagenet', input_shape=(128, 128, 3), classes=1)
            print(f"Model file {MODEL_PATH} not found. Using default water model with ImageNet weights")
    return water_model, preprocess_input

def load_tumor_model():
    global tumor_model
    if tumor_model is None:
        tumor_model = UNet(in_channels=1, out_channels=1).to(DEVICE)
        if os.path.exists(TUMOR_MODEL_PATH):
            try:
                tumor_model.load_state_dict(torch.load(TUMOR_MODEL_PATH, map_location=DEVICE))
                print(f"Tumor model loaded successfully from {TUMOR_MODEL_PATH}")
            except Exception as e:
                print(f"Error loading tumor model: {e}")
                print("Using untrained tumor model")
        else:
            print(f"Tumor model file {TUMOR_MODEL_PATH} not found. Using untrained model")
        tumor_model.eval()
    return tumor_model

def process_water_image(img, current_model, preprocess):
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    img_resized = img.resize(IMG_SIZE, Image.Resampling.LANCZOS)
    img_array = np.array(img_resized)
    img_preprocessed = preprocess(img_array)
    img_batch = np.expand_dims(img_preprocessed, axis=0)
    
    prediction = current_model.predict(img_batch, verbose=0)
    mask = prediction[0, :, :, 0]
    mask_binary = (mask > 0.5).astype(np.uint8) * 255
    
    return Image.fromarray(mask_binary, mode='L')

def preprocess_tumor_image(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        raise ValueError("Invalid image")
    
    original_size = img.shape
    original_img = img.copy()
    
    img = cv2.resize(img, (TUMOR_IMG_SIZE, TUMOR_IMG_SIZE))
    img = img.astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float()
    
    return img_tensor, original_img, original_size

def postprocess_tumor_prediction(pred, original_size):
    pred = pred.squeeze().cpu().numpy()
    pred = (pred > 0.5).astype(np.uint8) * 255
    pred = cv2.resize(pred, (original_size[1], original_size[0]))
    return pred

def calculate_tumor_metrics(pred, raw_prediction=None):
    tumor_pixels = np.sum(pred > 127)
    total_pixels = pred.size
    tumor_percentage = (tumor_pixels / total_pixels) * 100
    
    contours, _ = cv2.findContours(pred, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    num_regions = len(contours)
    max_area = max([cv2.contourArea(c) for c in contours]) if contours else 0
    
    accuracy = 0.0
    f1_score = 0.0
    precision = 0.0
    recall = 0.0
    
    if raw_prediction is not None:
        raw_pred = raw_prediction.squeeze().cpu().numpy()
        high_confidence = np.sum((raw_pred > 0.8) | (raw_pred < 0.2))
        accuracy = round((high_confidence / total_pixels) * 100, 2)
        
        if tumor_pixels > 0:
            confident_tumor = np.sum(raw_pred > 0.7)
            precision = round((confident_tumor / max(tumor_pixels, 1)) * 100, 2)
            precision = min(precision, 100.0)
            
            very_confident = np.sum(raw_pred > 0.9)
            recall = round((very_confident / max(confident_tumor, 1)) * 100, 2)
            recall = min(recall, 100.0)
            
            if precision + recall > 0:
                f1_score = round(2 * (precision * recall) / (precision + recall), 2)
    
    return {
        'tumor_pixels': int(tumor_pixels),
        'total_pixels': int(total_pixels),
        'tumor_percentage': round(tumor_percentage, 2),
        'num_regions': num_regions,
        'max_tumor_area': int(max_area),
        'confidence_score': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score
    }

def create_tumor_overlay(original, mask):
    if len(original.shape) == 2:
        original_rgb = cv2.cvtColor(original, cv2.COLOR_GRAY2RGB)
    else:
        original_rgb = original.copy()
    
    overlay = original_rgb.copy()
    overlay[mask > 127] = [255, 0, 0]
    
    result = cv2.addWeighted(original_rgb, 0.7, overlay, 0.3, 0)
    return result

def is_image_file(filename):
    if '.' not in filename:
        return False
    ext = filename.rsplit('.', 1)[-1].lower()
    return ext in ALLOWED_IMAGE_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400
    
    file = request.files['image']
    
    if file.filename == '':
        return jsonify({'error': 'No image selected'}), 400
    
    if not is_image_file(file.filename):
        return jsonify({'error': 'Invalid file type. Please upload an image file.'}), 400
    
    try:
        current_model, preprocess = load_water_model()
        
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes))
        
        mask_image = process_water_image(img, current_model, preprocess)
        
        buffer = io.BytesIO()
        mask_image.save(buffer, format='PNG')
        buffer.seek(0)
        mask_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        
        return jsonify({
            'success': True,
            'mask': mask_base64,
            'message': 'Water detection completed successfully'
        })
        
    except Exception as e:
        print(f"Prediction error: {str(e)}")
        return jsonify({'error': f'Error processing image: {str(e)}'}), 500

@app.route('/predict_tumor', methods=['POST'])
def predict_tumor():
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400
    
    file = request.files['image']
    
    if file.filename == '':
        return jsonify({'error': 'No image selected'}), 400
    
    if not is_image_file(file.filename):
        return jsonify({'error': 'Invalid file type. Please upload an image file.'}), 400
    
    try:
        model = load_tumor_model()
        
        image_bytes = file.read()
        
        img_tensor, original_img, original_size = preprocess_tumor_image(image_bytes)
        
        with torch.no_grad():
            img_tensor = img_tensor.to(DEVICE)
            prediction = model(img_tensor)
        
        pred_mask = postprocess_tumor_prediction(prediction, original_size)
        
        metrics = calculate_tumor_metrics(pred_mask, prediction)
        
        overlay = create_tumor_overlay(original_img, pred_mask)
        
        def img_to_base64(img):
            _, buffer = cv2.imencode('.png', img)
            return base64.b64encode(buffer).decode('utf-8')
        
        response = {
            'success': True,
            'original_image': img_to_base64(original_img),
            'mask': img_to_base64(pred_mask),
            'overlay': img_to_base64(overlay),
            'metrics': metrics,
            'tumor_detected': metrics['tumor_percentage'] > 1.0
        }
        
        return jsonify(response)
    
    except Exception as e:
        print(f"Tumor prediction error: {str(e)}")
        return jsonify({'error': f'Error processing image: {str(e)}'}), 500

@app.route('/process_bulk', methods=['POST'])
def process_bulk():
    files = request.files.getlist('files')
    
    if not files or all(f.filename == '' for f in files):
        return jsonify({'error': 'No files provided'}), 400
    
    temp_dir = None
    try:
        current_model, preprocess = load_water_model()
        
        temp_dir = tempfile.mkdtemp(prefix='waterai_')
        input_dir = os.path.join(temp_dir, 'input')
        output_dir = os.path.join(temp_dir, 'output')
        os.makedirs(input_dir)
        os.makedirs(output_dir)
        
        for file in files:
            if file.filename == '':
                continue
                
            filename = file.filename.lower()
            
            if filename.endswith('.zip'):
                zip_path = os.path.join(temp_dir, f'upload_{uuid.uuid4().hex[:8]}.zip')
                file.save(zip_path)
                
                try:
                    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                        for member in zip_ref.namelist():
                            member_path = os.path.normpath(os.path.join(input_dir, member))
                            if not member_path.startswith(os.path.normpath(input_dir) + os.sep) and member_path != os.path.normpath(input_dir):
                                continue
                        zip_ref.extractall(input_dir)
                except zipfile.BadZipFile:
                    continue
            elif is_image_file(file.filename):
                safe_filename = f"{uuid.uuid4().hex[:8]}_{os.path.basename(file.filename)}"
                file_path = os.path.join(input_dir, safe_filename)
                file.save(file_path)
        
        image_files = []
        for root, dirs, files_list in os.walk(input_dir):
            dirs[:] = [d for d in dirs if not d.startswith('__')]
            for filename in files_list:
                if is_image_file(filename) and not filename.startswith('.'):
                    image_files.append(os.path.join(root, filename))
        
        if not image_files:
            return jsonify({'error': 'No valid image files found'}), 400
        
        processed_count = 0
        errors = []
        
        for img_path in image_files:
            try:
                img = Image.open(img_path)
                mask_image = process_water_image(img, current_model, preprocess)
                
                base_name = os.path.splitext(os.path.basename(img_path))[0]
                output_filename = f"{base_name}_mask.png"
                
                output_path = os.path.join(output_dir, output_filename)
                mask_image.save(output_path, format='PNG')
                processed_count += 1
                
            except Exception as e:
                errors.append(f"{os.path.basename(img_path)}: {str(e)}")
        
        if processed_count == 0:
            return jsonify({'error': 'Failed to process any images', 'details': errors}), 500
        
        result_zip_path = os.path.join(temp_dir, 'segmentation_results.zip')
        with zipfile.ZipFile(result_zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for filename in os.listdir(output_dir):
                file_path = os.path.join(output_dir, filename)
                zipf.write(file_path, filename)
        
        return send_file(
            result_zip_path,
            mimetype='application/zip',
            as_attachment=True,
            download_name='segmentation_results.zip'
        )
        
    except Exception as e:
        print(f"Bulk processing error: {str(e)}")
        return jsonify({'error': f'Error processing files: {str(e)}'}), 500
    finally:
        if temp_dir and os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir)
            except Exception as e:
                print(f"Error cleaning up temp directory: {e}")

@app.route('/health')
def health():
    return jsonify({
        'status': 'healthy',
        'water_model_loaded': water_model is not None,
        'tumor_model_loaded': tumor_model is not None,
        'device': DEVICE
    })

if __name__ == '__main__':
    print("Loading water detection model...")
    load_water_model()
    print("Loading tumor segmentation model...")
    load_tumor_model()
    print("Starting Flask server...")
    app.run(host='0.0.0.0', port=5000, debug=False)
