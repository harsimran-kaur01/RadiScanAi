from flask import Flask, request, jsonify, render_template
import tensorflow as tf
import numpy as np
import os
from PIL import Image
import io
import base64
import uuid
from datetime import datetime
import glob
import json

# Import decentralized database with fallback
DECENTRALIZED_DB_AVAILABLE = False
BLOCKCHAIN_STORAGE_AVAILABLE = False

try:
    from scripts.decentralized_db import medical_db
    DECENTRALIZED_DB_AVAILABLE = True
    print("✅ Decentralized Database module loaded")
except ImportError as e:
    print(f"⚠️ Decentralized Database not available: {e}")
    # Create a dummy class for fallback
    class DummyDB:
        def store_medical_image(self, *args, **kwargs):
            return {"success": False, "error": "Database not available"}
        def retrieve_patient_data(self, *args, **kwargs):
            return []
        def verify_data_integrity(self, *args, **kwargs):
            return {"verified": False, "error": "Database not available"}
        def get_storage_stats(self, *args, **kwargs):
            return {"error": "Database not available"}
    medical_db = DummyDB()

# Import blockchain-style storage with fallback
try:
    from decentralized_logic.storage_handler import decentralized_storage
    BLOCKCHAIN_STORAGE_AVAILABLE = True
    print("✅ Blockchain Storage module loaded")
except ImportError as e:
    print(f"⚠️ Blockchain Storage not available: {e}")
    # Create a dummy class for fallback
    class DummyBlockchain:
        def store_medical_record(self, *args, **kwargs):
            return {"success": False, "error": "Blockchain not available"}
        def verify_data_integrity(self, *args, **kwargs):
            return {"verified": False, "error": "Blockchain not available"}
        def get_blockchain_stats(self, *args, **kwargs):
            return {"error": "Blockchain not available"}
    decentralized_storage = DummyBlockchain()

app = Flask(__name__)

# Global variable to store the trained model
model = None

def load_model():
    """Load the trained lung cancer classification model"""
    global model
    try:
        model = tf.keras.models.load_model('models/final_custom_cnn_model.h5')
        print("✅ Lung Cancer Model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        model = None

def validate_ct_scan(image_array):
    """
    Enhanced CT scan validation with multiple checks
    Returns: (is_valid, message)
    """
    try:
        # Basic statistics
        mean_intensity = np.mean(image_array)
        std_intensity = np.std(image_array)
        
        # Histogram analysis
        hist, bins = np.histogram(image_array, bins=10, range=(0, 1))
        hist_normalized = hist / np.sum(hist)
        
        # CT scan characteristics:
        # - Moderate standard deviation (not too uniform, not too noisy)
        # - Not too bright overall (CT scans are often dark)
        # - Should have some texture/variation
        
        is_uniform = std_intensity < 0.08  # Too uniform - probably not CT
        is_too_bright = mean_intensity > 0.8  # CT scans are usually darker
        is_too_dark = mean_intensity < 0.05  # Almost completely black
        is_noisy = std_intensity > 0.4  # Too much variation
        
        # Check for specific CT scan patterns
        dark_pixels_ratio = np.sum(image_array < 0.2) / image_array.size
        medium_pixels_ratio = np.sum((image_array >= 0.2) & (image_array <= 0.8)) / image_array.size
        bright_pixels_ratio = np.sum(image_array > 0.8) / image_array.size
        
        print(f"CT Validation - Mean: {mean_intensity:.3f}, Std: {std_intensity:.3f}")
        print(f"Pixel Distribution - Dark: {dark_pixels_ratio:.3f}, Medium: {medium_pixels_ratio:.3f}, Bright: {bright_pixels_ratio:.3f}")
        
        # Validation rules
        if is_uniform:
            return False, "Image appears too uniform. CT scans typically show anatomical structures with variations in intensity."
        
        if is_too_bright:
            return False, "Image is too bright. CT scans usually have dark backgrounds with bright anatomical features."
        
        if is_too_dark:
            return False, "Image is too dark. Proper CT scans should show visible anatomical structures."
        
        if is_noisy:
            return False, "Image appears too noisy. CT scans have structured anatomical patterns."
        
        # Check for reasonable pixel distribution (CT scans have balanced distribution)
        if dark_pixels_ratio > 0.9 or bright_pixels_ratio > 0.5:
            return False, "Unusual intensity distribution. CT scans typically show balanced dark and bright areas."
        
        # If all checks pass
        return True, "Valid CT scan image"
        
    except Exception as e:
        print(f"CT validation error: {e}")
        return True, "Validation skipped"  # Default to True if validation fails

# Lung cancer class information
CLASS_NAMES = ['adenocarcinoma', 'large.cell.carcinoma', 'normal', 'squamous.cell.carcinoma']

# Medical information for each lung condition
MEDICAL_INFO = {
    'adenocarcinoma': {
        'description': 'Most common type of lung cancer, often found in non-smokers',
        'severity': 'HIGH - Malignant cancer requiring immediate treatment',
        'recommendations': [
            'Consult oncologist within 1 week',
            'Consider biopsy confirmation',
            'PET scan for staging',
            'Surgical consultation'
        ],
        'urgency': 'High'
    },
    'large.cell.carcinoma': {
        'description': 'Fast-growing lung cancer, often diagnosed at later stages',
        'severity': 'VERY HIGH - Aggressive malignant cancer',
        'recommendations': [
            'Immediate oncology referral',
            'Urgent biopsy required',
            'CT-guided biopsy recommended',
            'Consider clinical trials'
        ],
        'urgency': 'Very High'
    },
    'squamous.cell.carcinoma': {
        'description': 'Linked to smoking, often found in central airways',
        'severity': 'HIGH - Malignant cancer',
        'recommendations': [
            'Oncology referral within 1 week',
            'Bronchoscopy with biopsy',
            'Sputum cytology',
            'Surgical evaluation'
        ],
        'urgency': 'High'
    },
    'normal': {
        'description': 'No evidence of lung cancer or significant abnormalities',
        'severity': 'NORMAL - No immediate concern',
        'recommendations': [
            'Continue routine health maintenance',
            'Annual screening for high-risk patients',
            'Smoking cessation if applicable',
            'Regular exercise and healthy diet'
        ],
        'urgency': 'Routine'
    }
}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded. Please train the model first.'}), 500
    
    try:
        # Get image from request
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Check file type
        if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff', '.bmp')):
            return jsonify({'error': 'Invalid file type. Please upload an image (PNG, JPG, JPEG, TIFF, BMP).'}), 400
        
        # Save temporary file for decentralized storage
        temp_filename = f"temp_{uuid.uuid4().hex}_{file.filename}"
        temp_path = os.path.join('temp_uploads', temp_filename)
        os.makedirs('temp_uploads', exist_ok=True)
        file.save(temp_path)
        
        # Preprocess image
        image = Image.open(temp_path).convert('L')  # Convert to grayscale
        original_size = image.size
        image = image.resize((128, 128))  # Match training size
        image_array = np.array(image) / 255.0  # Normalize
        
        # VALIDATE: Check if image resembles CT scan
        is_valid, validation_message = validate_ct_scan(image_array)
        if not is_valid:
            # Clean up temp file
            if os.path.exists(temp_path):
                os.remove(temp_path)
            return jsonify({
                'error': 'Invalid CT Scan Image',
                'message': validation_message,
                'advice': 'Please upload a proper chest CT scan image showing lung anatomy.'
            }), 400
        
        image_array = np.expand_dims(image_array, axis=0)  # Add batch dimension
        image_array = np.expand_dims(image_array, axis=-1)  # Add channel dimension
        
        # Make prediction
        predictions = model.predict(image_array, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(np.max(predictions[0]))
        predicted_class = CLASS_NAMES[predicted_class_idx]
        
        # ADD CONFIDENCE THRESHOLD - Reject low confidence predictions
        if confidence < 0.7:  # Increased threshold for more reliability
            # Clean up temp file
            if os.path.exists(temp_path):
                os.remove(temp_path)
            return jsonify({
                'warning': 'Low Confidence Prediction',
                'predicted_class': predicted_class,
                'confidence': confidence,
                'confidence_percentage': confidence * 100,
                'message': 'The AI model has low confidence in this prediction. This may not be a valid CT scan or the image quality may be poor.',
                'advice': 'Please upload a clear chest CT scan image or consult a radiologist for accurate diagnosis.'
            })
        
        # Get medical information
        medical_data = MEDICAL_INFO[predicted_class]
        
        # Prepare all predictions
        all_predictions = {
            CLASS_NAMES[i]: {
                'probability': float(predictions[0][i]),
                'percentage': float(predictions[0][i] * 100)
            } for i in range(len(CLASS_NAMES))
        }
        
        # STORE IN DECENTRALIZED DATABASE
        storage_result = None
        if DECENTRALIZED_DB_AVAILABLE:
            try:
                # Prepare patient info for storage
                patient_info = {
                    'patient_id': f"PAT_{uuid.uuid4().hex[:8].upper()}",
                    'age': request.form.get('age', 'Unknown'),
                    'gender': request.form.get('gender', 'Unknown'),
                    'scan_date': datetime.now().isoformat(),
                    'ai_prediction': predicted_class,
                    'confidence': confidence,
                    'all_predictions': all_predictions,
                    'validation_result': validation_message
                }
                
                # Store in decentralized database
                storage_result = medical_db.store_medical_image(temp_path, patient_info)
                print(f"📦 Stored in decentralized DB: {storage_result.get('success', False)}")
                
            except Exception as e:
                print(f"⚠️ Failed to store in decentralized DB: {e}")
                storage_result = {'success': False, 'error': str(e)}
        
        # STORE IN BLOCKCHAIN-STYLE SYSTEM
        blockchain_result = None
        if BLOCKCHAIN_STORAGE_AVAILABLE:
            try:
                # Prepare patient info for blockchain
                patient_info = {
                    'patient_id': f"PAT_{uuid.uuid4().hex[:8].upper()}",
                    'age': request.form.get('age', 'Unknown'),
                    'gender': request.form.get('gender', 'Unknown')
                }
                
                prediction_data = {
                    'predicted_class': predicted_class,
                    'confidence': confidence,
                    'validation': validation_message,
                    'all_predictions': all_predictions
                }
                
                # Store in blockchain system
                blockchain_result = decentralized_storage.store_medical_record(
                    patient_info, image_array, prediction_data
                )
                print(f"⛓️  Stored in blockchain: {blockchain_result.get('success', False)}")
                
            except Exception as e:
                print(f"⚠️ Failed to store in blockchain: {e}")
                blockchain_result = {'success': False, 'error': str(e)}
        
        # Clean up temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        # Prepare response
        response_data = {
            'predicted_class': predicted_class,
            'confidence': confidence,
            'medical_info': medical_data,
            'all_predictions': all_predictions,
            'confidence_percentage': confidence * 100,
            'validation': validation_message,
            'original_image_size': f"{original_size[0]}x{original_size[1]}",
            'decentralized_storage': {
                'available': DECENTRALIZED_DB_AVAILABLE,
                'success': storage_result.get('success', False) if storage_result else False,
                'patient_id': storage_result.get('patient_id') if storage_result else None,
                'record_id': storage_result.get('record_id') if storage_result else None
            },
            'blockchain_storage': {
                'available': BLOCKCHAIN_STORAGE_AVAILABLE,
                'success': blockchain_result.get('success', False) if blockchain_result else False,
                'storage_info': blockchain_result.get('storage_info') if blockchain_result else None
            }
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        # Clean up temp file if it exists
        temp_path_pattern = os.path.join('temp_uploads', f"temp_*_{file.filename}")
        for temp_file in glob.glob(temp_path_pattern):
            try:
                os.remove(temp_file)
            except:
                pass
                
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

# NEW ROUTES FOR DECENTRALIZED DATABASE
@app.route('/upload_medical', methods=['POST'])
def upload_medical_data():
    """Endpoint to upload medical data to decentralized storage"""
    if not DECENTRALIZED_DB_AVAILABLE:
        return jsonify({'error': 'Decentralized database not available'}), 500
        
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
            
        file = request.files['file']
        patient_info = request.form.to_dict()
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
            
        # Generate unique patient ID if not provided
        if not patient_info.get('patient_id'):
            patient_info['patient_id'] = f"PAT_{uuid.uuid4().hex[:8].upper()}"
            
        # Save temporary file
        temp_path = f"temp_uploads/{uuid.uuid4().hex}_{file.filename}"
        os.makedirs('temp_uploads', exist_ok=True)
        file.save(temp_path)
        
        # Store in decentralized database
        result = medical_db.store_medical_image(temp_path, patient_info)
        
        # Clean up temp file
        os.remove(temp_path)
        
        if result['success']:
            return jsonify({
                'success': True,
                'patient_id': patient_info['patient_id'],
                'storage_info': result
            })
        else:
            return jsonify({'error': result['error']}), 500
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/patient/<patient_id>')
def get_patient_data(patient_id):
    """Retrieve patient data from decentralized storage"""
    if not DECENTRALIZED_DB_AVAILABLE:
        return jsonify({'error': 'Decentralized database not available'}), 500
        
    try:
        patient_data = medical_db.retrieve_patient_data(patient_id)
        return jsonify({
            'patient_id': patient_id,
            'records': patient_data,
            'record_count': len(patient_data)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/verify/<metadata_file>/<image_file>')
def verify_data(metadata_file, image_file):
    """Verify data integrity"""
    if not DECENTRALIZED_DB_AVAILABLE:
        return jsonify({'error': 'Decentralized database not available'}), 500
        
    try:
        result = medical_db.verify_data_integrity(metadata_file, image_file)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# NEW ROUTES FOR BLOCKCHAIN STORAGE
@app.route('/blockchain/stats')
def blockchain_stats():
    """Get blockchain statistics"""
    if not BLOCKCHAIN_STORAGE_AVAILABLE:
        return jsonify({'error': 'Blockchain storage not available'}), 500
        
    try:
        stats = decentralized_storage.get_blockchain_stats()
        return jsonify(stats)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/blockchain/verify/<patient_id>/<record_id>')
def verify_blockchain(patient_id, record_id):
    """Verify blockchain data integrity"""
    if not BLOCKCHAIN_STORAGE_AVAILABLE:
        return jsonify({'error': 'Blockchain storage not available'}), 500
        
    try:
        result = decentralized_storage.verify_data_integrity(patient_id, record_id)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/blockchain/records')
def blockchain_records():
    """Get all blockchain records (for debugging)"""
    if not BLOCKCHAIN_STORAGE_AVAILABLE:
        return jsonify({'error': 'Blockchain storage not available'}), 500
        
    try:
        with open('decentralized_logic/blockchain_log.json', 'r') as f:
            blockchain = json.load(f)
        return jsonify(blockchain)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/db_status')
def db_status():
    """Check decentralized database status"""
    status = {
        'decentralized_db_available': DECENTRALIZED_DB_AVAILABLE,
        'blockchain_storage_available': BLOCKCHAIN_STORAGE_AVAILABLE,
        'local_encryption': True,
        'data_integrity_verification': True
    }
    
    if DECENTRALIZED_DB_AVAILABLE:
        # Get actual storage stats
        try:
            stats = medical_db.get_storage_stats()
            status.update({
                'storage_stats': stats,
                'total_records': stats.get('total_records', 0),
                'unique_patients': stats.get('unique_patients', 0)
            })
        except Exception as e:
            status['storage_stats_error'] = str(e)
    
    if BLOCKCHAIN_STORAGE_AVAILABLE:
        # Get blockchain stats
        try:
            blockchain_stats = decentralized_storage.get_blockchain_stats()
            status.update({
                'blockchain_stats': blockchain_stats,
                'total_blocks': blockchain_stats.get('total_blocks', 0),
                'blockchain_size_kb': blockchain_stats.get('blockchain_size_kb', 0)
            })
        except Exception as e:
            status['blockchain_stats_error'] = str(e)
    
    return jsonify(status)

@app.route('/model_status')
def model_status():
    """Check if model is loaded and available"""
    model_exists = os.path.exists('models/final_custom_cnn_model.h5')
    
    status_data = {
        'model_loaded': model is not None,
        'model_exists': model_exists,
        'model_path': 'models/final_custom_cnn_model.h5',
        'classes': CLASS_NAMES,
        'medical_conditions_supported': list(MEDICAL_INFO.keys()),
        'confidence_threshold': 0.7,
        'validation_enabled': True,
        'decentralized_storage': DECENTRALIZED_DB_AVAILABLE,
        'blockchain_storage': BLOCKCHAIN_STORAGE_AVAILABLE
    }
    
    if DECENTRALIZED_DB_AVAILABLE:
        status_data.update({
            'db_encryption': 'Enabled',
            'data_integrity_verification': 'Available',
            'local_storage': 'Active'
        })
    
    if BLOCKCHAIN_STORAGE_AVAILABLE:
        status_data.update({
            'blockchain_hashing': 'SHA-256',
            'archive_confidence_boosting': 'Enabled',
            'anonymized_metadata': 'Enabled',
            'ipfs_simulation': 'Active'
        })
    
    return jsonify(status_data)

@app.route('/medical_info')
def medical_info():
    """Get medical information for all conditions"""
    return jsonify(MEDICAL_INFO)

# NEW: Route to get storage statistics
@app.route('/storage_stats')
def storage_stats():
    """Get decentralized storage statistics"""
    if not DECENTRALIZED_DB_AVAILABLE:
        return jsonify({'error': 'Decentralized database not available'}), 500
        
    try:
        stats = medical_db.get_storage_stats()
        return jsonify(stats)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Create necessary directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    os.makedirs('temp_uploads', exist_ok=True)
    os.makedirs('data/decentralized_db/metadata', exist_ok=True)
    os.makedirs('data/decentralized_db/encrypted', exist_ok=True)
    os.makedirs('decentralized_logic', exist_ok=True)  # For blockchain storage
    
    # Load model on startup
    load_model()
    
    print("🏥 Lung Cancer CT Scan Classification App")
    print("🔗 Starting server at http://localhost:5000")
    print("📁 Model path: models/final_custom_cnn_model.h5")
    print("🎯 Confidence threshold: 70%")
    print("🔍 CT scan validation: ENABLED")
    
    if DECENTRALIZED_DB_AVAILABLE:
        print("🗃️  Decentralized Database: ENABLED")
        print("   🔐 Data Encryption: ACTIVE")
        print("   💾 Local Storage: ACTIVE")
        print("   🔍 Data Integrity: ENABLED")
    else:
        print("🗃️  Decentralized Database: DISABLED")
    
    if BLOCKCHAIN_STORAGE_AVAILABLE:
        print("⛓️  Blockchain Storage: ENABLED")
        print("   🔗 SHA-256 Hashing: ACTIVE")
        print("   📊 Archive Confidence: ENABLED")
        print("   🕵️ Anonymized Data: ACTIVE")
        print("   🌐 IPFS Simulation: RUNNING")
    else:
        print("⛓️  Blockchain Storage: DISABLED")
    
    app.run(debug=True, host='0.0.0.0', port=5000)