// Get DOM elements
const uploadBox = document.getElementById('uploadBox');
const fileInput = document.getElementById('fileInput');
const imagePreview = document.getElementById('imagePreview');
const previewImage = document.getElementById('previewImage');
const predictBtn = document.getElementById('predictBtn');
const resultSection = document.getElementById('resultSection');

// Animal emoji mapping
const animalEmojis = {
    'butterfly': '🦋',
    'cat': '🐱',
    'dog': '🐕',
    'elephant': '🐘',
    'horse': '🐎'
};

// Event listeners
uploadBox.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', handleFileSelect);
predictBtn.addEventListener('click', predictAnimal);

function handleFileSelect(event) {
    const file = event.target.files[0];
    if (file) {
        const reader = new FileReader();
        reader.onload = function(e) {
            previewImage.src = e.target.result;
            imagePreview.style.display = 'block';
            predictBtn.disabled = false;
            resultSection.style.display = 'none';
        };
        reader.readAsDataURL(file);
    }
}

async function predictAnimal() {
    const file = fileInput.files[0];
    if (!file) return;

    // Show loading state
    predictBtn.disabled = true;
    predictBtn.textContent = 'Detecting...';

    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });

        const result = await response.json();

        if (result.error) {
            alert('Error: ' + result.error);
        } else {
            displayResult(result);
        }
    } catch (error) {
        alert('Prediction failed: ' + error.message);
    } finally {
        predictBtn.disabled = false;
        predictBtn.textContent = 'Detect Animal';
    }
}

function displayResult(result) {
    // Show result section
    resultSection.style.display = 'block';

    // Update main prediction
    const animalEmoji = animalEmojis[result.prediction] || '❓';
    document.getElementById('predictionAnimal').textContent = animalEmoji;
    document.getElementById('predictionText').textContent = 
        result.prediction.charAt(0).toUpperCase() + result.prediction.slice(1);
    document.getElementById('confidenceText').textContent = 
        `Confidence: ${(result.confidence * 100).toFixed(2)}%`;

    // Update confidence bars
    const confidenceBars = document.getElementById('confidenceBars');
    confidenceBars.innerHTML = '';

    Object.entries(result.all_predictions)
        .sort(([, a], [, b]) => b - a)
        .forEach(([animal, confidence]) => {
            const barContainer = document.createElement('div');
            barContainer.className = 'confidence-bar';

            const barLabel = document.createElement('div');
            barLabel.className = 'bar-label';
            barLabel.innerHTML = `
                <span>${animalEmojis[animal]} ${animal.charAt(0).toUpperCase() + animal.slice(1)}</span>
                <span>${(confidence * 100).toFixed(1)}%</span>
            `;

            const barFillContainer = document.createElement('div');
            barFillContainer.className = 'bar-container';

            const barFill = document.createElement('div');
            barFill.className = 'bar-fill';
            barFill.style.width = `${confidence * 100}%`;

            barFillContainer.appendChild(barFill);
            barContainer.appendChild(barLabel);
            barContainer.appendChild(barFillContainer);
            confidenceBars.appendChild(barContainer);
        });

    // Scroll to results
    resultSection.scrollIntoView({ behavior: 'smooth' });
}