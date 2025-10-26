import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

def create_custom_model(input_shape, num_classes):
    """Create a custom CNN model optimized for CT scans"""
    print("🔄 Creating custom CNN architecture...")
    
    model = keras.Sequential([
        # Input layer - handle grayscale properly
        layers.Input(shape=input_shape),
        
        # First Conv Block
        layers.Conv2D(32, (7, 7), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(32, (7, 7), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),
        
        # Second Conv Block
        layers.Conv2D(64, (5, 5), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (5, 5), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),
        
        # Third Conv Block
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.3),
        
        # Fourth Conv Block
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.3),
        
        # Fifth Conv Block
        layers.Conv2D(512, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(512, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.4),
        
        # Classifier
        layers.Flatten(),
        layers.Dense(1024, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

def train_custom_model():
    print("🏆 CUSTOM CNN FOR CHEST CT SCANS")
    print("🎯 Target: 75-85% Accuracy")
    print("⏰ Estimated: 3-5 hours")
    print("=" * 60)
    
    # Paths
    train_dir = "data/Data/train"
    valid_dir = "data/Data/valid" 
    test_dir = "data/Data/test"
    
    # Verify paths exist
    print("🔍 Verifying paths...")
    for path in [train_dir, valid_dir, test_dir]:
        if not os.path.exists(path):
            print(f"❌ Missing: {path}")
            return False
        else:
            print(f"✅ Found: {path}")
    
    # Check image format
    print("\n🔍 Checking image format...")
    sample_class = os.listdir(train_dir)[0]
    sample_image_path = os.path.join(train_dir, sample_class, os.listdir(os.path.join(train_dir, sample_class))[0])
    
    sample_img = tf.keras.utils.load_img(sample_image_path, color_mode='grayscale')
    sample_array = tf.keras.utils.img_to_array(sample_img)
    print(f"📊 Sample image shape: {sample_array.shape}")
    
    # Use smaller size for faster training and compatibility
    IMG_SIZE = (128, 128)  # Reduced for stability
    BATCH_SIZE = 16  # Increased for efficiency
    CHANNELS = 1  # Grayscale CT scans
    
    print(f"\n📊 Loading data with image size: {IMG_SIZE}, channels: {CHANNELS}")
    
    # Enhanced Data Augmentation for medical images
    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.15,
        brightness_range=[0.9, 1.1],
        fill_mode='constant',
        cval=0  # Fill with black for medical images
    )
    
    val_test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
    
    # Data generators - use grayscale
    print("🔄 Creating data generators...")
    train_generator = train_datagen.flow_from_directory(
        train_dir, 
        target_size=IMG_SIZE, 
        batch_size=BATCH_SIZE, 
        class_mode='categorical',
        shuffle=True,
        color_mode='grayscale'  # Important: Use grayscale
    )
    
    validation_generator = val_test_datagen.flow_from_directory(
        valid_dir, 
        target_size=IMG_SIZE, 
        batch_size=BATCH_SIZE, 
        class_mode='categorical',
        shuffle=False,
        color_mode='grayscale'  # Important: Use grayscale
    )
    
    test_generator = val_test_datagen.flow_from_directory(
        test_dir, 
        target_size=IMG_SIZE, 
        batch_size=BATCH_SIZE, 
        class_mode='categorical',
        shuffle=False,
        color_mode='grayscale'  # Important: Use grayscale
    )
    
    print(f"\n📈 Dataset Summary:")
    print(f"   Training images: {train_generator.samples}")
    print(f"   Validation images: {validation_generator.samples}")
    print(f"   Test images: {test_generator.samples}")
    print(f"   Classes: {list(train_generator.class_indices.keys())}")
    
    # Create custom model
    input_shape = (*IMG_SIZE, CHANNELS)
    num_classes = 4
    
    model = create_custom_model(input_shape, num_classes)
    
    # Simple optimizer - compatible with all versions
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
    
    # Compile model with basic metrics
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']  # Only accuracy for compatibility
    )
    
    print("\n📋 Custom Model Architecture Summary:")
    model.summary()
    
    # Basic callbacks for compatibility
    callbacks = [
        # Early stopping
        tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=15,
            restore_best_weights=True,
            mode='max',
            verbose=1
        ),
        
        # Learning rate reduction
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=8,
            min_lr=1e-7,
            verbose=1
        ),
        
        # Model checkpoint
        tf.keras.callbacks.ModelCheckpoint(
            'models/best_custom_model.h5',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        )
    ]
    
    # EXTENDED TRAINING - SIMPLE VERSION
    print("\n" + "🚀" * 30)
    print("🚀 STARTING CUSTOM MODEL TRAINING")
    print("🚀" * 30)
    print("⏰ This will take 2-4 hours - please be patient!")
    
    epochs = 80  # Will stop early due to callbacks
    
    # SIMPLE fit() call - no extra parameters
    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=validation_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    # Load best model
    model.load_weights('models/best_custom_model.h5')
    
    # COMPREHENSIVE EVALUATION
    print("\n" + "📊" * 30)
    print("COMPREHENSIVE MODEL EVALUATION")
    print("📊" * 30)
    
    # Test evaluation
    print("🧪 Evaluating on test set...")
    test_loss, test_accuracy = model.evaluate(test_generator)
    
    print(f"\n🎯 FINAL TEST RESULTS:")
    print(f"   📈 Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print(f"   📉 Loss:     {test_loss:.4f}")
    
    # Detailed predictions
    print("\n🔍 Generating detailed predictions...")
    y_pred = model.predict(test_generator)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true = test_generator.classes
    
    # Classification report
    class_names = list(test_generator.class_indices.keys())
    print("\n📈 DETAILED CLASSIFICATION REPORT:")
    print(classification_report(y_true, y_pred_classes, target_names=class_names, digits=4))
    
    # Confusion matrix
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(y_true, y_pred_classes)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix - Custom CNN Model', fontsize=16, pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig('results/custom_model_confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("✅ Confusion matrix saved!")
    
    # Training history visualization
    plt.figure(figsize=(12, 4))
    
    # Plot accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss', linewidth=2)
    plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/custom_model_training_history.png', dpi=300, bbox_inches='tight')
    print("✅ Training history plot saved!")
    
    # Save final model
    model.save('models/final_custom_cnn_model.h5')
    print("✅ Final custom model saved!")
    
    # FINAL PERFORMANCE SUMMARY
    print("\n" + "🎯" * 50)
    print("🏆 CUSTOM CNN - FINAL RESULTS 🏆")
    print("🎯" * 50)
    
    baseline_accuracy = 0.5365  # Your previous model
    improvement = test_accuracy - baseline_accuracy
    improvement_percent = improvement * 100
    
    print(f"📊 BASELINE (Your Simple Model): {baseline_accuracy*100:.2f}%")
    print(f"📊 CUSTOM CNN MODEL:            {test_accuracy*100:.2f}%")
    print(f"📈 IMPROVEMENT:                  +{improvement_percent:.2f}%")
    
    if test_accuracy >= 0.75:
        print("\n🎉 EXCELLENT! >75% Accuracy Achieved! 🎉")
        print("💪 Custom model works perfectly for CT scans!")
    elif test_accuracy >= 0.65:
        print("\n✅ VERY GOOD! >65% Accuracy Achieved!")
        print("📈 Solid performance for medical imaging!")
    elif test_accuracy >= 0.55:
        print("\n👍 GOOD! Improvement over baseline!")
    else:
        print("\n⚠️  Needs further optimization")
    
    print(f"\n⏰ Total Training Epochs: {len(history.history['accuracy'])}")
    print("🚀 Custom CNN Training Completed Successfully!")
    
    return test_accuracy

if __name__ == "__main__":
    train_custom_model()