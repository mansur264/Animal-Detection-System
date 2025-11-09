import os
import tensorflow as tf
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import numpy as np
from PIL import Image

app = Flask(__name__)

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

IMG_HEIGHT = 224
IMG_WIDTH = 224
ANIMAL_CLASSES = ['butterfly', 'cat', 'dog', 'elephant', 'horse']
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# Load the trained model
model = None
def load_model():
    global model
    try:
        model_path = os.path.join(MODELS_DIR, 'animal_detector.h5')
        if os.path.exists(model_path):
            model = tf.keras.models.load_model(model_path)
            print("✅ Model loaded successfully!")
        else:
            print("❌ Model not found at:", model_path)
    except Exception as e:
        print(f"❌ Error loading model: {e}")

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_path):
    """Preprocess image for prediction"""
    img = tf.keras.preprocessing.image.load_img(
        image_path, target_size=(IMG_HEIGHT, IMG_WIDTH)
    )
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)
    img_array /= 255.0
    return img_array

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'})
    
    if file and allowed_file(file.filename):
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            # Preprocess and predict
            processed_image = preprocess_image(filepath)
            predictions = model.predict(processed_image, verbose=0)
            predicted_class_idx = np.argmax(predictions[0])
            confidence = np.max(predictions[0])
            
            # Get class name
            predicted_class = ANIMAL_CLASSES[predicted_class_idx]
            
            # Get all probabilities
            all_predictions = {
                ANIMAL_CLASSES[i]: float(predictions[0][i]) 
                for i in range(len(ANIMAL_CLASSES))
            }
            
            # Clean up
            if os.path.exists(filepath):
                os.remove(filepath)
            
            return jsonify({
                'success': True,
                'prediction': predicted_class,
                'confidence': float(confidence),
                'all_predictions': all_predictions
            })
            
        except Exception as e:
            # Clean up on error
            if os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({'error': f'Prediction failed: {str(e)}'})
    
    return jsonify({'error': 'Invalid file type. Please upload JPG, PNG, or JPEG.'})

if __name__ == '__main__':
    # Create uploads directory if it doesn't exist
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    
    # Load model
    load_model()
    
    if model is not None:
        print("🚀 Starting Animal Detection Web App...")
        print("📍 Local: http://localhost:5000")
        print("🌐 Network: http://0.0.0.0:5000")
        print("🛑 Press CTRL+C to stop the server")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("❌ Failed to load model. Please check if the model files exist.")