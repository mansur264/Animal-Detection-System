import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# Configuration
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32
EPOCHS = 15
NUM_CLASSES = 5

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_DIR = os.path.join(BASE_DIR, 'data', 'raw')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
ANIMAL_CLASSES = ['butterfly', 'cat', 'dog', 'elephant', 'horse']

def create_data_generators():
    """
    Create data generators for training and validation
    """
    print("📊 Creating data generators...")
    
    # Data augmentation for training
    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        validation_split=0.2  # 80% train, 20% validation
    )
    
    # Training generator
    train_generator = train_datagen.flow_from_directory(
        RAW_DATA_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        classes=ANIMAL_CLASSES
    )
    
    # Validation generator
    validation_generator = train_datagen.flow_from_directory(
        RAW_DATA_DIR,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        classes=ANIMAL_CLASSES
    )
    
    return train_generator, validation_generator

def create_model():
    """
    Create a CNN model using transfer learning
    """
    print("🧠 Creating model...")
    
    # Using pre-trained MobileNetV2 (lighter and faster)
    base_model = tf.keras.applications.MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)
    )
    
    # Freeze the base model
    base_model.trainable = False
    
    # Add custom classification head
    model = tf.keras.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    
    return model

def plot_training_history(history):
    """
    Plot training history
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    
    # Plot loss
    ax2.plot(history.history['loss'], label='Training Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()

def perform_dimensionality_analysis(model, train_generator):
    """
    Perform dimensionality reduction analysis as per PDF requirements
    """
    print("\n🔬 Performing Dimensionality Reduction Analysis...")
    
    from src.dimensionality_reduction import DimensionalityReducer, analyze_feature_importance
    
    # Extract features from the base model
    feature_extractor = tf.keras.Model(
        inputs=model.layers[0].input,
        outputs=model.layers[0].output
    )
    
    # Get a batch of data for analysis
    sample_images, sample_labels = next(train_generator)
    sample_labels = np.argmax(sample_labels, axis=1)
    
    # Extract features
    features = feature_extractor.predict(sample_images, verbose=0)
    features_flat = features.reshape(features.shape[0], -1)
    
    print(f"📈 Original feature dimension: {features_flat.shape[1]}")
    
    # Initialize dimensionality reducer
    reducer = DimensionalityReducer()
    
    # 1. Remove low-variance features
    features_low_var = reducer.remove_low_variance_features(features_flat)
    
    # 2. Apply PCA
    features_pca = reducer.apply_pca(features_flat, n_components=0.95)
    
    # 3. Apply t-SNE for visualization
    features_tsne = reducer.apply_tsne(features_flat)
    
    # 4. Visualize results
    reducer.visualize_reduction(features_pca, sample_labels, "PCA")
    reducer.visualize_reduction(features_tsne, sample_labels[:len(features_tsne)], "t-SNE")
    
    # 5. Feature importance analysis
    feature_importance = analyze_feature_importance(model, ANIMAL_CLASSES)
    
    print("✅ Dimensionality reduction analysis completed!")

def train_model():
    """
    Main training function with dimensionality reduction integration
    """
    print("🚀 Starting Animal Detection Model Training...")
    print(f"📁 Using data from: {RAW_DATA_DIR}")
    
    # Create models directory
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Create data generators
    train_generator, validation_generator = create_data_generators()
    
    # Print class indices
    print("🏷️ Class indices:", train_generator.class_indices)
    
    # Create model
    model = create_model()
    
    # Compile model
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Print model summary
    model.summary()
    
    # Callbacks for better training
    callbacks = [
        keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(factor=0.2, patience=3),
        keras.callbacks.ModelCheckpoint(
            os.path.join(MODELS_DIR, 'best_model.h5'),
            save_best_only=True,
            monitor='val_accuracy',
            verbose=1
        )
    ]
    
    # Train model
    print("🎯 Training model...")
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=validation_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    # Plot training history
    plot_training_history(history)
    
    # Perform dimensionality reduction analysis
    perform_dimensionality_analysis(model, train_generator)
    
    # Save final model
    model.save(os.path.join(MODELS_DIR, 'animal_detector.h5'))
    print("💾 Model saved successfully!")
    
    # Evaluate model
    print("📈 Evaluating model...")
    train_loss, train_accuracy = model.evaluate(train_generator)
    val_loss, val_accuracy = model.evaluate(validation_generator)
    
    print(f"✅ Training Accuracy: {train_accuracy:.4f}")
    print(f"✅ Validation Accuracy: {val_accuracy:.4f}")
    print(f"✅ Training Loss: {train_loss:.4f}")
    print(f"✅ Validation Loss: {val_loss:.4f}")
    
    return model, history

if __name__ == "__main__":
    # Train the model
    model, history = train_model()