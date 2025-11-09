import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import config

def create_data_generators():
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        validation_split=0.2
    )
    
    train_generator = train_datagen.flow_from_directory(
        config.RAW_DATA_DIR,
        target_size=(config.IMG_HEIGHT, config.IMG_WIDTH),
        batch_size=config.BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        classes=config.ANIMAL_CLASSES
    )
    
    validation_generator = train_datagen.flow_from_directory(
        config.RAW_DATA_DIR,
        target_size=(config.IMG_HEIGHT, config.IMG_WIDTH),
        batch_size=config.BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        classes=config.ANIMAL_CLASSES
    )
    
    return train_generator, validation_generator

def get_class_distribution():
    class_counts = {}
    for animal_class in config.ANIMAL_CLASSES:
        class_path = os.path.join(config.RAW_DATA_DIR, animal_class)
        if os.path.exists(class_path):
            num_images = len([f for f in os.listdir(class_path) 
                            if f.lower().endswith(('png', 'jpg', 'jpeg'))])
            class_counts[animal_class] = num_images
    return class_counts