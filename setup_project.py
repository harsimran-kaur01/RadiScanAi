import os
import shutil
import zipfile

def setup_perfect_structure():
    print("🧹 SETTING UP PERFECT PROJECT STRUCTURE")
    print("=" * 50)
    
    # Define all paths
    project_root = "."  # Current directory (chest_ct_project)
    directories = [
        "scripts",
        "models", 
        "results",
        "data",
        "logs"
    ]
    
    # Files to create in scripts folder
    script_files = [
        "data_preparation.py",
        "transfer_learning_model.py",  # 🏆 MAIN MODEL
        "predict.py",
        "verify_data.py",
        "simple_baseline.py"
    ]
    
    # 1. CLEANUP - Remove problematic files
    print("\n1. 🗑️  Cleaning up problematic files...")
    
    files_to_remove = [
        "scripts/improved_training.py",      # ❌ Failed model
        "scripts/full_training.py",          # ✅ But we'll recreate better version
        "scripts/smart_improved.py",         # Not needed if transfer learning works
        "scripts/high_accuracy_model.py",    # Too complex
        "models/improved_chest_ct_model.h5", # ❌ Failed model
        "results/improved_training_history.png"
    ]
    
    for file_path in files_to_remove:
        if os.path.exists(file_path):
            os.remove(file_path)
            print(f"   ✅ Removed: {file_path}")
        else:
            print(f"   ℹ️  Not found: {file_path}")
    
    # 2. CREATE DIRECTORY STRUCTURE
    print("\n2. 📁 Creating directory structure...")
    for directory in directories:
        dir_path = os.path.join(project_root, directory)
        if os.path.exists(dir_path):
            print(f"   ✅ Already exists: {directory}/")
        else:
            os.makedirs(dir_path)
            print(f"   📁 Created: {directory}/")
    
    # 3. EXTRACT DATA IF NEEDED
    print("\n3. 📦 Checking data extraction...")
    zip_path = "archive.zip"
    data_path = "data/Data"
    
    if os.path.exists(zip_path) and not os.path.exists(data_path):
        print("   🔄 Extracting archive.zip...")
        try:
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall("data")
            print("   ✅ Data extracted successfully!")
        except Exception as e:
            print(f"   ❌ Extraction failed: {e}")
    elif os.path.exists(data_path):
        print("   ✅ Data already extracted")
    else:
        print("   ❌ archive.zip not found - please place it in project root")
    
    # 4. CREATE OPTIMAL SCRIPTS
    print("\n4. 🔧 Creating optimized scripts...")
    
    # Data Preparation Script
    data_prep_code = '''import os
import zipfile

def extract_and_setup_data():
    """Extract dataset and verify structure"""
    zip_path = "archive.zip"
    extract_path = "data"
    
    if not os.path.exists(zip_path):
        print("❌ archive.zip not found in project root!")
        return False
    
    print("📦 Extracting dataset...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_path)
    
    print("✅ Extraction complete!")
    print("📁 Folder structure:")
    print("chest_ct_project/")
    print("├── archive.zip")
    print("├── scripts/")
    print("├── models/") 
    print("├── results/")
    print("└── data/")
    print("    └── Data/")
    print("        ├── train/")
    print("        ├── valid/")
    print("        └── test/")
    
    return True

if __name__ == "__main__":
    extract_and_setup_data()
'''
    
    # 🏆 TRANSFER LEARNING MODEL (MAIN SCRIPT)
    transfer_learning_code = '''import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

def train_transfer_model():
    print("🏆 TRANSFER LEARNING FOR CHEST CT SCANS")
    print("🎯 Target: 80-90% Accuracy")
    print("⏰ Estimated: 2-4 hours")
    
    # Paths
    train_dir = "data/Data/train"
    valid_dir = "data/Data/valid" 
    test_dir = "data/Data/test"
    
    # Verify paths exist
    for path in [train_dir, valid_dir, test_dir]:
        if not os.path.exists(path):
            print(f"❌ Missing: {path}")
            return
    
    # Model parameters
    IMG_SIZE = (300, 300)
    BATCH_SIZE = 8
    
    # Data augmentation
    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        fill_mode='nearest'
    )
    
    val_test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
    
    # Data generators
    train_generator = train_datagen.flow_from_directory(
        train_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical'
    )
    validation_generator = val_test_datagen.flow_from_directory(
        valid_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical'
    )
    test_generator = val_test_datagen.flow_from_directory(
        test_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical'
    )
    
    print(f"📊 Training images: {train_generator.samples}")
    print(f"📊 Validation images: {validation_generator.samples}")
    print(f"📊 Test images: {test_generator.samples}")
    
    # Load pre-trained EfficientNet
    base_model = tf.keras.applications.EfficientNetB3(
        include_top=False,
        weights='imagenet',
        input_shape=(*IMG_SIZE, 3)
    )
    base_model.trainable = False
    
    # Build model
    model = tf.keras.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(4, activation='softmax')
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("🚀 Starting Phase 1 training...")
    history1 = model.fit(
        train_generator,
        epochs=20,
        validation_data=validation_generator,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
            tf.keras.callbacks.ModelCheckpoint('models/best_transfer_phase1.h5', save_best_only=True)
        ]
    )
    
    # Fine-tuning
    print("🚀 Starting Phase 2 fine-tuning...")
    base_model.trainable = True
    for layer in base_model.layers[:-30]:  # Freeze first layers
        layer.trainable = False
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001/10),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    history2 = model.fit(
        train_generator,
        epochs=30,
        validation_data=validation_generator,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
            tf.keras.callbacks.ModelCheckpoint('models/best_transfer_final.h5', save_best_only=True)
        ]
    )
    
    # Evaluation
    model.load_weights('models/best_transfer_final.h5')
    test_loss, test_accuracy = model.evaluate(test_generator)
    
    print(f"🎯 FINAL TEST ACCURACY: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    model.save('models/final_transfer_model.h5')
    print("✅ Model saved successfully!")

if __name__ == "__main__":
    train_transfer_model()
'''
    
    # Prediction Script
    predict_code = '''import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os

def predict_ct_scan():
    """Test the trained model on sample images"""
    model_path = "models/final_transfer_model.h5"
    
    if not os.path.exists(model_path):
        print("❌ Model not found! Train the model first.")
        return
    
    print("🔮 Loading trained model...")
    model = tf.keras.models.load_model(model_path)
    
    class_names = ['adenocarcinoma', 'large.cell.carcinoma', 'normal', 'squamous.cell.carcinoma']
    
    # Test on a sample from test set
    test_dir = "data/Data/test"
    for class_name in class_names:
        class_path = os.path.join(test_dir, class_name)
        if os.path.exists(class_path):
            images = os.listdir(class_path)
            if images:
                sample_image = os.path.join(class_path, images[0])
                print(f"🧪 Testing with: {class_name}")
                
                # Load and predict
                img = tf.keras.utils.load_img(sample_image, target_size=(300, 300))
                img_array = tf.keras.utils.img_to_array(img)
                img_array = tf.expand_dims(img_array, 0)
                img_array /= 255.0
                
                predictions = model.predict(img_array)
                predicted_class = class_names[np.argmax(predictions[0])]
                confidence = np.max(predictions[0])
                
                print(f"   ✅ Predicted: {predicted_class} ({confidence:.2%} confidence)")
                if predicted_class == class_name:
                    print("   🎯 CORRECT!")
                else:
                    print("   ❌ WRONG!")
                print()

if __name__ == "__main__":
    predict_ct_scan()
'''
    
    # Verify Data Script
    verify_code = '''import os

def verify_structure():
    print("🔍 VERIFYING PROJECT STRUCTURE")
    print("=" * 40)
    
    required_paths = {
        "Project Root": ".",
        "Scripts": "scripts",
        "Models": "models", 
        "Results": "results",
        "Data": "data",
        "Dataset": "data/Data",
        "Train": "data/Data/train",
        "Valid": "data/Data/valid",
        "Test": "data/Data/test",
        "Archive": "archive.zip"
    }
    
    all_good = True
    for name, path in required_paths.items():
        exists = os.path.exists(path)
        status = "✅" if exists else "❌"
        print(f"{status} {name}: {path}")
        if not exists:
            all_good = False
    
    print("\\n" + "=" * 40)
    if all_good:
        print("🎉 ALL PATHS VERIFIED - READY FOR TRAINING!")
    else:
        print("⚠️  Some paths missing - check setup")
    
    return all_good

if __name__ == "__main__":
    verify_structure()
'''
    
    # Simple Baseline (Your working model)
    baseline_code = '''import tensorflow as tf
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
'''
    
    # Create script files
    scripts_content = {
        "data_preparation.py": data_prep_code,
        "transfer_learning_model.py": transfer_learning_code,
        "predict.py": predict_code, 
        "verify_data.py": verify_code,
        "simple_baseline.py": baseline_code
    }
    
    for script_name, script_content in scripts_content.items():
        script_path = os.path.join("scripts", script_name)
        with open(script_path, 'w', encoding='utf-8') as f:
            f.write(script_content)
        print(f"   📄 Created: {script_path}")
    
    # 5. CREATE REQUIREMENTS FILE
    print("\n5. 📋 Creating requirements file...")
    requirements = '''tensorflow>=2.12.0
matplotlib>=3.7.0
numpy>=1.24.0
scikit-learn>=1.2.0
seaborn>=0.12.0
opencv-python>=4.7.0
'''
    
    with open("requirements.txt", "w") as f:
        f.write(requirements)
    print("   ✅ Created: requirements.txt")
    
    # 6. FINAL INSTRUCTIONS
    print("\n" + "🎯" * 50)
    print("🚀 SETUP COMPLETE! NEXT STEPS:")
    print("🎯" * 50)
    print("1. 📦 Verify data:    python scripts/verify_data.py")
    print("2. 🏆 Train model:    python scripts/transfer_learning_model.py")
    print("3. 🔮 Test predictions: python scripts/predict.py")
    print("\\n💡 Run 'pip install -r requirements.txt' if packages missing")
    print("=" * 50)

if __name__ == "__main__":
    setup_perfect_structure()