document.addEventListener('DOMContentLoaded', function() {
    const uploadZone = document.getElementById('uploadZone');
    const fileInput = document.getElementById('fileInput');
    const inputImage = document.getElementById('inputImage');
    const outputImage = document.getElementById('outputImage');
    const inputPlaceholder = document.getElementById('inputPlaceholder');
    const outputPlaceholder = document.getElementById('outputPlaceholder');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const errorMessage = document.getElementById('errorMessage');
    const loadingOverlay = document.getElementById('loadingOverlay');

    const bulkUploadZone = document.getElementById('bulkUploadZone');
    const bulkFileInput = document.getElementById('bulkFileInput');
    const bulkInfo = document.getElementById('bulkInfo');
    const filesList = document.getElementById('filesList');
    const clearFilesBtn = document.getElementById('clearFilesBtn');
    const bulkAnalyzeBtn = document.getElementById('bulkAnalyzeBtn');
    const bulkProgress = document.getElementById('bulkProgress');
    const bulkResult = document.getElementById('bulkResult');
    const bulkResultMessage = document.getElementById('bulkResultMessage');
    const downloadBtn = document.getElementById('downloadBtn');
    const bulkErrorMessage = document.getElementById('bulkErrorMessage');

    const mobileMenuBtn = document.getElementById('mobileMenuBtn');
    const navLinks = document.querySelector('.nav-links');

    let selectedFile = null;
    let selectedBulkFiles = [];

    mobileMenuBtn.addEventListener('click', function() {
        navLinks.classList.toggle('active');
    });

    document.querySelectorAll('.nav-links a').forEach(link => {
        link.addEventListener('click', () => {
            navLinks.classList.remove('active');
        });
    });

    uploadZone.addEventListener('click', () => fileInput.click());
    
    uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadZone.classList.add('dragover');
    });

    uploadZone.addEventListener('dragleave', () => {
        uploadZone.classList.remove('dragover');
    });

    uploadZone.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadZone.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) {
            handleImageFile(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener('change', () => {
        if (fileInput.files.length > 0) {
            handleImageFile(fileInput.files[0]);
        }
    });

    function handleImageFile(file) {
        if (!file.type.startsWith('image/')) {
            showError(errorMessage, 'Please upload a valid image file.');
            return;
        }

        selectedFile = file;
        hideError(errorMessage);
        
        const reader = new FileReader();
        reader.onload = (e) => {
            inputImage.src = e.target.result;
            inputImage.style.display = 'block';
            inputPlaceholder.style.display = 'none';
            
            outputImage.style.display = 'none';
            outputPlaceholder.style.display = 'flex';
            outputPlaceholder.innerHTML = '<span>&#127754;</span><p>Ready to analyze</p>';
        };
        reader.readAsDataURL(file);

        analyzeBtn.disabled = false;
    }

    analyzeBtn.addEventListener('click', async () => {
        if (!selectedFile) return;

        const btnText = analyzeBtn.querySelector('.btn-text');
        const btnLoader = analyzeBtn.querySelector('.btn-loader');
        
        btnText.textContent = 'Analyzing...';
        btnLoader.style.display = 'block';
        analyzeBtn.disabled = true;
        loadingOverlay.classList.add('visible');

        const formData = new FormData();
        formData.append('image', selectedFile);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (data.error) {
                showError(errorMessage, data.error);
            } else if (data.success && data.mask) {
                outputImage.src = 'data:image/png;base64,' + data.mask;
                outputImage.style.display = 'block';
                outputPlaceholder.style.display = 'none';
            }
        } catch (error) {
            showError(errorMessage, 'Error connecting to server. Please try again.');
            console.error('Error:', error);
        } finally {
            btnText.textContent = 'Analyze Image';
            btnLoader.style.display = 'none';
            analyzeBtn.disabled = false;
            loadingOverlay.classList.remove('visible');
        }
    });

    bulkUploadZone.addEventListener('click', () => bulkFileInput.click());
    
    bulkUploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        bulkUploadZone.classList.add('dragover');
    });

    bulkUploadZone.addEventListener('dragleave', () => {
        bulkUploadZone.classList.remove('dragover');
    });

    bulkUploadZone.addEventListener('drop', (e) => {
        e.preventDefault();
        bulkUploadZone.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) {
            handleBulkFiles(e.dataTransfer.files);
        }
    });

    bulkFileInput.addEventListener('change', () => {
        if (bulkFileInput.files.length > 0) {
            handleBulkFiles(bulkFileInput.files);
        }
    });

    function isValidFile(file) {
        const isImage = file.type.startsWith('image/');
        const isZip = file.name.toLowerCase().endsWith('.zip');
        return isImage || isZip;
    }

    function handleBulkFiles(files) {
        hideError(bulkErrorMessage);
        
        for (let i = 0; i < files.length; i++) {
            const file = files[i];
            if (isValidFile(file)) {
                const exists = selectedBulkFiles.some(f => f.name === file.name && f.size === file.size);
                if (!exists) {
                    selectedBulkFiles.push(file);
                }
            }
        }

        if (selectedBulkFiles.length === 0) {
            showError(bulkErrorMessage, 'Please upload valid image files or ZIP files.');
            return;
        }

        updateFilesList();
        bulkUploadZone.style.display = 'none';
        bulkInfo.style.display = 'block';
        bulkResult.style.display = 'none';
        bulkAnalyzeBtn.disabled = false;
    }

    function updateFilesList() {
        filesList.innerHTML = '';
        
        selectedBulkFiles.forEach((file, index) => {
            const tag = document.createElement('div');
            tag.className = 'file-tag';
            
            const icon = file.name.toLowerCase().endsWith('.zip') ? '&#128230;' : '&#128444;';
            
            tag.innerHTML = `
                <span class="file-icon">${icon}</span>
                <span class="file-name">${file.name}</span>
                <button class="remove-file" data-index="${index}">&times;</button>
            `;
            
            filesList.appendChild(tag);
        });

        filesList.querySelectorAll('.remove-file').forEach(btn => {
            btn.addEventListener('click', (e) => {
                const index = parseInt(e.target.dataset.index);
                selectedBulkFiles.splice(index, 1);
                
                if (selectedBulkFiles.length === 0) {
                    clearAllFiles();
                } else {
                    updateFilesList();
                }
            });
        });
    }

    function clearAllFiles() {
        selectedBulkFiles = [];
        bulkFileInput.value = '';
        bulkUploadZone.style.display = 'block';
        bulkInfo.style.display = 'none';
        bulkAnalyzeBtn.disabled = true;
        bulkResult.style.display = 'none';
        hideError(bulkErrorMessage);
    }

    clearFilesBtn.addEventListener('click', clearAllFiles);

    bulkAnalyzeBtn.addEventListener('click', async () => {
        if (selectedBulkFiles.length === 0) return;

        const btnText = bulkAnalyzeBtn.querySelector('.btn-text');
        const btnLoader = bulkAnalyzeBtn.querySelector('.btn-loader');
        
        btnText.textContent = 'Processing...';
        btnLoader.style.display = 'block';
        bulkAnalyzeBtn.disabled = true;
        bulkProgress.style.display = 'block';
        bulkResult.style.display = 'none';
        hideError(bulkErrorMessage);

        const formData = new FormData();
        selectedBulkFiles.forEach(file => {
            formData.append('files', file);
        });

        try {
            const response = await fetch('/process_bulk', {
                method: 'POST',
                body: formData
            });

            if (response.ok) {
                const blob = await response.blob();
                const url = window.URL.createObjectURL(blob);
                
                downloadBtn.href = url;
                bulkResultMessage.textContent = `Successfully processed ${selectedBulkFiles.length} file(s). Your segmentation masks are ready for download.`;
                bulkResult.style.display = 'block';
                bulkProgress.style.display = 'none';
            } else {
                const data = await response.json();
                showError(bulkErrorMessage, data.error || 'Error processing files.');
                bulkProgress.style.display = 'none';
            }
        } catch (error) {
            showError(bulkErrorMessage, 'Error connecting to server. Please try again.');
            console.error('Error:', error);
            bulkProgress.style.display = 'none';
        } finally {
            btnText.textContent = 'Analyze All Images';
            btnLoader.style.display = 'none';
            bulkAnalyzeBtn.disabled = false;
        }
    });

    function showError(element, message) {
        element.textContent = message;
        element.classList.add('visible');
    }

    function hideError(element) {
        element.classList.remove('visible');
    }
});
