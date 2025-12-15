import os
os.environ["SM_FRAMEWORK"] = "tf.keras"

from flask import Flask, request, jsonify, render_template
import numpy as np
from PIL import Image
import cv2
import base64
import io
import segmentation_models as sm

app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", "dev-secret-key")

MODEL_PATH = 'submission_model.h5'
IMG_SIZE = (128, 128)
BACKBONE = 'mobilenetv2'

model = None
preprocess_input = None

def load_model():
    global model, preprocess_input
    if model is None:
        preprocess_input = sm.get_preprocessing(BACKBONE)
        if os.path.exists(MODEL_PATH):
            try:
                model = sm.Unet(BACKBONE, encoder_weights=None, input_shape=(128, 128, 3), classes=1)
                model.load_weights(MODEL_PATH)
                print(f"Model loaded successfully from {MODEL_PATH}")
            except Exception as e:
                print(f"Error loading model: {e}")
                model = sm.Unet(BACKBONE, encoder_weights='imagenet', input_shape=(128, 128, 3), classes=1)
                print("Using default model with ImageNet weights")
        else:
            model = sm.Unet(BACKBONE, encoder_weights='imagenet', input_shape=(128, 128, 3), classes=1)
            print(f"Model file {MODEL_PATH} not found. Using default model with ImageNet weights")
    return model, preprocess_input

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
    
    allowed_extensions = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}
    file_ext = file.filename.rsplit('.', 1)[-1].lower() if '.' in file.filename else ''
    if file_ext not in allowed_extensions:
        return jsonify({'error': 'Invalid file type. Please upload an image (PNG, JPG, JPEG, GIF, BMP, WEBP)'}), 400
    
    try:
        current_model, preprocess = load_model()
        
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes))
        
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        img_resized = img.resize(IMG_SIZE, Image.Resampling.LANCZOS)
        
        img_array = np.array(img_resized)
        
        img_preprocessed = preprocess(img_array)
        
        img_batch = np.expand_dims(img_preprocessed, axis=0)
        
        prediction = current_model.predict(img_batch, verbose=0)
        
        mask = prediction[0, :, :, 0]
        
        mask_binary = (mask > 0.5).astype(np.uint8) * 255
        
        mask_image = Image.fromarray(mask_binary, mode='L')
        
        buffer = io.BytesIO()
        mask_image.save(buffer, format='PNG')
        buffer.seek(0)
        mask_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        
        return jsonify({
            'success': True,
            'mask': mask_base64,
            'message': 'Segmentation completed successfully'
        })
        
    except Exception as e:
        print(f"Prediction error: {str(e)}")
        return jsonify({'error': f'Error processing image: {str(e)}'}), 500

@app.route('/health')
def health():
    return jsonify({'status': 'healthy', 'model_loaded': model is not None})

if __name__ == '__main__':
    print("Loading segmentation model...")
    load_model()
    print("Starting Flask server...")
    app.run(host='0.0.0.0', port=5000, debug=False)
