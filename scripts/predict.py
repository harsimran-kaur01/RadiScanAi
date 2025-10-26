import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os
import random

def predict_ct_scan():
    """Test the trained model on sample images"""
    model_path = "models/final_custom_cnn_model.h5"  # Fixed path
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found at: {model_path}")
        print("Available models:")
        for file in os.listdir("models"):
            if file.endswith('.h5'):
                print(f"  - {file}")
        return
    
    print("🔮 Loading trained model...")
    model = tf.keras.models.load_model(model_path)
    
    class_names = ['adenocarcinoma', 'large.cell.carcinoma', 'normal', 'squamous.cell.carcinoma']
    
    print("🧪 Testing predictions on sample images...")
    
    # Test on multiple samples from test set
    test_dir = "data/Data/test"
    correct_predictions = 0
    total_tests = 0
    
    for class_name in class_names:
        class_path = os.path.join(test_dir, class_name)
        if os.path.exists(class_path):
            images = os.listdir(class_path)
            if images:
                # Test 2 samples per class
                for i in range(min(2, len(images))):
                    sample_image = os.path.join(class_path, images[i])
                    print(f"\n--- Testing: {class_name} ---")
                    
                    # Load and predict
                    img = tf.keras.utils.load_img(sample_image, target_size=(128, 128), color_mode='grayscale')
                    img_array = tf.keras.utils.img_to_array(img)
                    img_array = tf.expand_dims(img_array, 0)
                    img_array /= 255.0
                    
                    predictions = model.predict(img_array, verbose=0)
                    predicted_class_idx = np.argmax(predictions[0])
                    confidence = np.max(predictions[0])
                    
                    predicted_class = class_names[predicted_class_idx]
                    
                    print(f"📊 Predicted: {predicted_class}")
                    print(f"🎯 Confidence: {confidence:.4f} ({confidence*100:.2f}%)")
                    print(f"✅ True Label: {class_name}")
                    
                    if predicted_class == class_name:
                        print("🎉 CORRECT PREDICTION!")
                        correct_predictions += 1
                    else:
                        print("❌ WRONG PREDICTION")
                    
                    total_tests += 1
    
    print(f"\n" + "="*50)
    print(f"📈 QUICK TEST SUMMARY:")
    print(f"   Correct: {correct_predictions}/{total_tests}")
    print(f"   Accuracy: {(correct_predictions/total_tests)*100:.2f}%")
    print("="*50)
    
    # Show one sample prediction with image
    print(f"\n🔍 Detailed sample prediction:")
    sample_class = random.choice(class_names)
    class_path = os.path.join(test_dir, sample_class)
    if os.path.exists(class_path):
        images = os.listdir(class_path)
        if images:
            sample_image = os.path.join(class_path, images[0])
            
            img = tf.keras.utils.load_img(sample_image, target_size=(128, 128), color_mode='grayscale')
            img_array = tf.keras.utils.img_to_array(img)
            img_array = tf.expand_dims(img_array, 0)
            img_array /= 255.0
            
            predictions = model.predict(img_array, verbose=0)
            predicted_class_idx = np.argmax(predictions[0])
            confidence = np.max(predictions[0])
            
            predicted_class = class_names[predicted_class_idx]
            
            # Display image with prediction
            plt.figure(figsize=(8, 6))
            plt.imshow(img, cmap='gray')
            plt.title(f"True: {sample_class}\nPredicted: {predicted_class}\nConfidence: {confidence:.2%}", 
                     fontsize=14, pad=20)
            plt.axis('off')
            plt.tight_layout()
            plt.savefig('results/sample_prediction_demo.png', dpi=300, bbox_inches='tight')
            print("✅ Sample prediction visualization saved to 'results/sample_prediction_demo.png'")
            
            print(f"\n📋 Prediction Details:")
            print(f"   Image: {sample_class}")
            print(f"   Predicted: {predicted_class}")
            print(f"   Confidence: {confidence:.2%}")
            print(f"   Correct: {predicted_class == sample_class}")

if __name__ == "__main__":
    predict_ct_scan()