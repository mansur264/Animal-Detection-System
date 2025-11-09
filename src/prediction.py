import tensorflow as tf
import numpy as np
from PIL import Image
import config

class AnimalPredictor:
    def __init__(self, model_path=None):
        """
        Initialize the animal predictor
        """
        if model_path is None:
            model_path = os.path.join(config.MODELS_DIR, 'animal_detector.h5')
        
        self.model = tf.keras.models.load_model(model_path)
        self.class_names = config.ANIMAL_CLASSES
    
    def predict_image(self, image_path):
        """
        Predict animal class for a single image
        """
        # Preprocess image
        img = tf.keras.preprocessing.image.load_img(
            image_path, target_size=(config.IMG_HEIGHT, config.IMG_WIDTH)
        )
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        img_array = tf.expand_dims(img_array, 0)
        img_array /= 255.0
        
        # Make prediction
        predictions = self.model.predict(img_array)
        predicted_class = np.argmax(predictions[0])
        confidence = np.max(predictions[0])
        
        return {
            'class': self.class_names[predicted_class],
            'confidence': float(confidence),
            'all_predictions': {
                self.class_names[i]: float(predictions[0][i]) 
                for i in range(len(self.class_names))
            }
        }
    
    def predict_image_from_upload(self, image_file):
        """
        Predict animal class from uploaded file
        """
        # Save uploaded file temporarily
        temp_path = os.path.join(config.UPLOAD_FOLDER, 'temp_image.jpg')
        image_file.save(temp_path)
        
        # Make prediction
        result = self.predict_image(temp_path)
        
        # Clean up
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        return result