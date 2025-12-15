import os
os.environ["SM_FRAMEWORK"] = "tf.keras"

from flask import Flask, request, jsonify, render_template, send_file
import numpy as np
from PIL import Image
import base64
import io
import zipfile
import tempfile
import shutil
import uuid
import segmentation_models as sm

app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", "dev-secret-key")

MODEL_PATH = 'submission_model.h5'
IMG_SIZE = (128, 128)
BACKBONE = 'mobilenetv2'
ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp', 'tif', 'tiff'}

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

def process_single_image(img, current_model, preprocess):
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
        current_model, preprocess = load_model()
        
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes))
        
        mask_image = process_single_image(img, current_model, preprocess)
        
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

@app.route('/process_bulk', methods=['POST'])
def process_bulk():
    files = request.files.getlist('files')
    
    if not files or all(f.filename == '' for f in files):
        return jsonify({'error': 'No files provided'}), 400
    
    temp_dir = None
    try:
        current_model, preprocess = load_model()
        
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
                mask_image = process_single_image(img, current_model, preprocess)
                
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
    return jsonify({'status': 'healthy', 'model_loaded': model is not None})

if __name__ == '__main__':
    print("Loading water detection model...")
    load_model()
    print("Starting Flask server...")
    app.run(host='0.0.0.0', port=5000, debug=False)
