"""
Application Web de Segmentation de Tumeurs IRM
Utilise Flask pour créer une API REST et servir une interface web
"""

# ============================================
# PARTIE 1 : BACKEND API (Flask)
# Fichier : app.py
# ============================================

from flask import Flask, request, jsonify, render_template, send_file
from flask_cors import CORS
import torch
import torch.nn as nn
import cv2
import numpy as np
import base64
from io import BytesIO
from PIL import Image
import os

# Importer l'architecture U-Net (copier depuis le script précédent)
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
        
        # Encodeur
        self.enc1 = DoubleConv(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = DoubleConv(256, 512)
        self.pool4 = nn.MaxPool2d(2)
        
        # Bottleneck
        self.bottleneck = DoubleConv(512, 1024)
        
        # Décodeur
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

# Configuration de l'application Flask
app = Flask(__name__)
CORS(app)  # Permet les requêtes cross-origin

# Configuration
CONFIG = {
    'MODEL_PATH': 'best_unet_model.pth',
    'IMG_SIZE': 256,
    'DEVICE': 'cuda' if torch.cuda.is_available() else 'cpu',
    'UPLOAD_FOLDER': 'uploads',
    'RESULTS_FOLDER': 'results'
}

# Créer les dossiers nécessaires
os.makedirs(CONFIG['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(CONFIG['RESULTS_FOLDER'], exist_ok=True)

# Charger le modèle au démarrage
print("🔄 Chargement du modèle...")
model = UNet(in_channels=1, out_channels=1).to(CONFIG['DEVICE'])
model.load_state_dict(torch.load(CONFIG['MODEL_PATH'], map_location=CONFIG['DEVICE']))
model.eval()
print("✅ Modèle chargé avec succès!")

def preprocess_image(image_bytes):
    """Prétraite l'image pour l'inférence"""
    # Convertir bytes en array numpy
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        raise ValueError("Image invalide")
    
    # Sauvegarder l'image originale et sa taille
    original_size = img.shape
    original_img = img.copy()
    
    # Redimensionner
    img = cv2.resize(img, (CONFIG['IMG_SIZE'], CONFIG['IMG_SIZE']))
    
    # Normaliser
    img = img.astype(np.float32) / 255.0
    
    # Convertir en tenseur [1, 1, H, W]
    img_tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float()
    
    return img_tensor, original_img, original_size

def postprocess_prediction(pred, original_size):
    """Post-traite la prédiction"""
    # Convertir en numpy
    pred = pred.squeeze().cpu().numpy()
    
    # Binarisation
    pred = (pred > 0.5).astype(np.uint8) * 255
    
    # Redimensionner à la taille originale
    pred = cv2.resize(pred, (original_size[1], original_size[0]))
    
    return pred

def calculate_metrics(pred):
    """Calcule des métriques sur la prédiction"""
    tumor_pixels = np.sum(pred > 127)
    total_pixels = pred.size
    tumor_percentage = (tumor_pixels / total_pixels) * 100
    
    # Trouver le contour
    contours, _ = cv2.findContours(pred, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    num_regions = len(contours)
    max_area = max([cv2.contourArea(c) for c in contours]) if contours else 0
    
    return {
        'tumor_pixels': int(tumor_pixels),
        'total_pixels': int(total_pixels),
        'tumor_percentage': round(tumor_percentage, 2),
        'num_regions': num_regions,
        'max_tumor_area': int(max_area)
    }

def create_overlay(original, mask):
    """Crée une superposition colorée"""
    # Convertir en RGB
    if len(original.shape) == 2:
        original_rgb = cv2.cvtColor(original, cv2.COLOR_GRAY2RGB)
    else:
        original_rgb = original.copy()
    
    # Créer un masque rouge semi-transparent
    overlay = original_rgb.copy()
    overlay[mask > 127] = [255, 0, 0]  # Rouge pour les tumeurs
    
    # Mélanger
    result = cv2.addWeighted(original_rgb, 0.7, overlay, 0.3, 0)
    
    return result

@app.route('/')
def index():
    """Page d'accueil"""
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    """Endpoint de prédiction"""
    try:
        # Vérifier si un fichier est présent
        if 'image' not in request.files:
            return jsonify({'error': 'Aucune image fournie'}), 400
        
        file = request.files['image']
        
        if file.filename == '':
            return jsonify({'error': 'Fichier vide'}), 400
        
        # Lire l'image
        image_bytes = file.read()
        
        # Prétraiter
        img_tensor, original_img, original_size = preprocess_image(image_bytes)
        
        # Prédiction
        with torch.no_grad():
            img_tensor = img_tensor.to(CONFIG['DEVICE'])
            prediction = model(img_tensor)
        
        # Post-traiter
        pred_mask = postprocess_prediction(prediction, original_size)
        
        # Calculer les métriques
        metrics = calculate_metrics(pred_mask)
        
        # Créer la superposition
        overlay = create_overlay(original_img, pred_mask)
        
        # Convertir les images en base64
        def img_to_base64(img):
            _, buffer = cv2.imencode('.png', img)
            return base64.b64encode(buffer).decode('utf-8')
        
        response = {
            'success': True,
            'original_image': img_to_base64(original_img),
            'mask': img_to_base64(pred_mask),
            'overlay': img_to_base64(overlay),
            'metrics': metrics,
            'tumor_detected': metrics['tumor_percentage'] > 1.0  # Seuil 1%
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health():
    """Vérifie l'état du serveur"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': True,
        'device': CONFIG['DEVICE']
    })

if __name__ == '__main__':
    print("🚀 Serveur démarré sur http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)


# ============================================
# PARTIE 2 : FRONTEND HTML
# Fichier : templates/index.html
# ============================================

HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Segmentation de Tumeurs IRM</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }

        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            overflow: hidden;
        }

        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            text-align: center;
        }

        .header h1 {
            font-size: 2.5rem;
            margin-bottom: 10px;
        }

        .header p {
            font-size: 1.1rem;
            opacity: 0.9;
        }

        .content {
            padding: 40px;
        }

        .upload-section {
            text-align: center;
            margin-bottom: 40px;
        }

        .upload-box {
            border: 3px dashed #667eea;
            border-radius: 15px;
            padding: 50px;
            background: #f8f9ff;
            cursor: pointer;
            transition: all 0.3s;
        }

        .upload-box:hover {
            border-color: #764ba2;
            background: #f0f2ff;
            transform: scale(1.02);
        }

        .upload-box.dragover {
            border-color: #764ba2;
            background: #e8ebff;
        }

        .upload-icon {
            font-size: 4rem;
            margin-bottom: 20px;
        }

        .btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 15px 40px;
            border-radius: 30px;
            font-size: 1.1rem;
            cursor: pointer;
            transition: transform 0.2s;
            margin-top: 20px;
        }

        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 20px rgba(102, 126, 234, 0.4);
        }

        .btn:disabled {
            background: #ccc;
            cursor: not-allowed;
        }

        .results-section {
            display: none;
            margin-top: 40px;
        }

        .results-section.active {
            display: block;
        }

        .results-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
            margin-top: 30px;
        }

        .result-card {
            background: #f8f9ff;
            border-radius: 15px;
            padding: 20px;
            text-align: center;
        }

        .result-card h3 {
            color: #667eea;
            margin-bottom: 15px;
        }

        .result-card img {
            width: 100%;
            border-radius: 10px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        }

        .metrics {
            background: #f8f9ff;
            border-radius: 15px;
            padding: 30px;
            margin-top: 30px;
        }

        .metrics h3 {
            color: #667eea;
            margin-bottom: 20px;
            text-align: center;
        }

        .metric-item {
            display: flex;
            justify-content: space-between;
            padding: 15px;
            background: white;
            border-radius: 10px;
            margin-bottom: 10px;
        }

        .metric-label {
            font-weight: bold;
            color: #555;
        }

        .metric-value {
            color: #667eea;
            font-weight: bold;
        }

        .alert {
            padding: 20px;
            border-radius: 10px;
            margin-top: 20px;
            text-align: center;
            font-weight: bold;
        }

        .alert-danger {
            background: #fee;
            color: #c33;
            border: 2px solid #fcc;
        }

        .alert-success {
            background: #efe;
            color: #3c3;
            border: 2px solid #cfc;
        }

        .alert-warning {
            background: #ffc;
            color: #c90;
            border: 2px solid #ffa;
        }

        .loader {
            display: none;
            border: 5px solid #f3f3f3;
            border-top: 5px solid #667eea;
            border-radius: 50%;
            width: 60px;
            height: 60px;
            animation: spin 1s linear infinite;
            margin: 20px auto;
        }

        .loader.active {
            display: block;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        .file-name {
            margin-top: 15px;
            font-weight: bold;
            color: #667eea;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🧠 Segmentation de Tumeurs IRM</h1>
            <p>Intelligence Artificielle pour le diagnostic médical</p>
        </div>

        <div class="content">
            <div class="upload-section">
                <div class="upload-box" id="uploadBox">
                    <div class="upload-icon">📁</div>
                    <h2>Glissez une image IRM ici</h2>
                    <p>ou cliquez pour sélectionner un fichier</p>
                    <input type="file" id="fileInput" accept="image/*" style="display: none;">
                    <div class="file-name" id="fileName"></div>
                </div>
                
                <button class="btn" id="analyzeBtn" disabled>🔍 Analyser l'image</button>
                
                <div class="loader" id="loader"></div>
            </div>

            <div class="results-section" id="resultsSection">
                <h2 style="text-align: center; color: #667eea; margin-bottom: 20px;">
                    📊 Résultats de l'Analyse
                </h2>

                <div id="alertBox"></div>

                <div class="results-grid">
                    <div class="result-card">
                        <h3>Image Originale</h3>
                        <img id="originalImg" src="" alt="Original">
                    </div>

                    <div class="result-card">
                        <h3>Masque de Segmentation</h3>
                        <img id="maskImg" src="" alt="Mask">
                    </div>

                    <div class="result-card">
                        <h3>Superposition</h3>
                        <img id="overlayImg" src="" alt="Overlay">
                    </div>
                </div>

                <div class="metrics">
                    <h3>📈 Métriques d'Analyse</h3>
                    <div id="metricsContainer"></div>
                </div>
            </div>
        </div>
    </div>

    <script>
        const uploadBox = document.getElementById('uploadBox');
        const fileInput = document.getElementById('fileInput');
        const fileName = document.getElementById('fileName');
        const analyzeBtn = document.getElementById('analyzeBtn');
        const loader = document.getElementById('loader');
        const resultsSection = document.getElementById('resultsSection');
        const alertBox = document.getElementById('alertBox');
        
        let selectedFile = null;

        // Gestion du clic sur la zone d'upload
        uploadBox.addEventListener('click', () => fileInput.click());

        // Gestion de la sélection de fichier
        fileInput.addEventListener('change', (e) => {
            handleFile(e.target.files[0]);
        });

        // Drag & Drop
        uploadBox.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadBox.classList.add('dragover');
        });

        uploadBox.addEventListener('dragleave', () => {
            uploadBox.classList.remove('dragover');
        });

        uploadBox.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadBox.classList.remove('dragover');
            handleFile(e.dataTransfer.files[0]);
        });

        function handleFile(file) {
            if (!file) return;
            
            if (!file.type.startsWith('image/')) {
                alert('Veuillez sélectionner une image');
                return;
            }

            selectedFile = file;
            fileName.textContent = `📄 ${file.name}`;
            analyzeBtn.disabled = false;
        }

        // Analyse de l'image
        analyzeBtn.addEventListener('click', async () => {
            if (!selectedFile) return;

            analyzeBtn.disabled = true;
            loader.classList.add('active');
            resultsSection.classList.remove('active');
            alertBox.innerHTML = '';

            const formData = new FormData();
            formData.append('image', selectedFile);

            try {
                const response = await fetch('/api/predict', {
                    method: 'POST',
                    body: formData
                });

                const data = await response.json();

                if (data.success) {
                    displayResults(data);
                } else {
                    showAlert('Erreur: ' + data.error, 'danger');
                }
            } catch (error) {
                showAlert('Erreur de connexion: ' + error.message, 'danger');
            } finally {
                loader.classList.remove('active');
                analyzeBtn.disabled = false;
            }
        });

        function displayResults(data) {
            // Afficher les images
            document.getElementById('originalImg').src = 'data:image/png;base64,' + data.original_image;
            document.getElementById('maskImg').src = 'data:image/png;base64,' + data.mask;
            document.getElementById('overlayImg').src = 'data:image/png;base64,' + data.overlay;

            // Afficher les métriques
            const metrics = data.metrics;
            const metricsHTML = `
                <div class="metric-item">
                    <span class="metric-label">Pourcentage tumoral</span>
                    <span class="metric-value">${metrics.tumor_percentage}%</span>
                </div>
                <div class="metric-item">
                    <span class="metric-label">Pixels tumoraux</span>
                    <span class="metric-value">${metrics.tumor_pixels.toLocaleString()}</span>
                </div>
                <div class="metric-item">
                    <span class="metric-label">Nombre de régions</span>
                    <span class="metric-value">${metrics.num_regions}</span>
                </div>
                <div class="metric-item">
                    <span class="metric-label">Surface maximale</span>
                    <span class="metric-value">${metrics.max_tumor_area.toLocaleString()} px²</span>
                </div>
            `;
            document.getElementById('metricsContainer').innerHTML = metricsHTML;

            // Afficher l'alerte
            if (data.tumor_detected) {
                showAlert('⚠️ Tumeur détectée - Consultez un médecin', 'warning');
            } else {
                showAlert('✅ Aucune tumeur significative détectée', 'success');
            }

            resultsSection.classList.add('active');
        }

        function showAlert(message, type) {
            alertBox.innerHTML = `<div class="alert alert-${type}">${message}</div>`;
        }
    </script>
</body>
</html>
'''

# Sauvegarder le template HTML
os.makedirs('templates', exist_ok=True)
with open('templates/index.html', 'w', encoding='utf-8') as f:
    f.write(HTML_TEMPLATE)

print("\n✅ Fichiers créés:")
print("   - app.py (serveur Flask)")
print("   - templates/index.html (interface web)")
print("\n🚀 Pour lancer l'application:")
print("   1. Installer Flask: pip install flask flask-cors")
print("   2. Lancer le serveur: python app.py")
print("   3. Ouvrir http://localhost:5000 dans le navigateur")
