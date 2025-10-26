import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

def train_simple_baseline():
    """Your working 53.65% model - kept as reference"""
    print("🧪 SIMPLE BASELINE MODEL (53.65% Accuracy)")
    
    train_dir = "data/Data/train"
    valid_dir = "data/Data/valid" 
    test_dir = "data/Data/test"
    
    IMG_SIZE = (128, 128)
    BATCH_SIZE = 16
    
    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
    val_test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
    
    train_generator = train_datagen.flow_from_directory(train_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE)
    test_generator = val_test_datagen.flow_from_directory(test_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE)
    
    # Simple model
    model = keras.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(4, activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    print("Training simple baseline...")
    model.fit(train_generator, epochs=5, validation_data=test_generator)
    
    test_loss, test_accuracy = model.evaluate(test_generator)
    print(f"Baseline Accuracy: {test_accuracy:.4f}")
    model.save('models/simple_baseline.h5')

if __name__ == "__main__":
    train_simple_baseline()
