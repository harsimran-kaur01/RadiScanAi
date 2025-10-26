import os
import json
import hashlib
import uuid
from datetime import datetime
from cryptography.fernet import Fernet
import base64

class MedicalDatabase:
    def __init__(self):
        self.base_dir = "data/decentralized_db"
        self.metadata_dir = os.path.join(self.base_dir, "metadata")
        self.encrypted_dir = os.path.join(self.base_dir, "encrypted")
        
        # Create directories
        os.makedirs(self.metadata_dir, exist_ok=True)
        os.makedirs(self.encrypted_dir, exist_ok=True)
        
        # Load or create encryption key
        self.encryption_key = self.load_or_create_key()
        self.cipher_suite = Fernet(self.encryption_key)
    
    def load_or_create_key(self):
        """Load or create encryption key"""
        key_file = os.path.join(self.base_dir, "database.key")
        if os.path.exists(key_file):
            with open(key_file, 'rb') as f:
                key = f.read()
                # Validate key
                if len(key) == 44:  # Proper Fernet key length
                    return key
        
        # Generate new key
        key = Fernet.generate_key()
        with open(key_file, 'wb') as f:
            f.write(key)
        print("🔑 New database encryption key generated")
        return key
    
    def store_medical_image(self, image_path, patient_info):
        """Store medical image with patient information"""
        try:
            # Generate unique IDs
            record_id = str(uuid.uuid4())
            patient_id = patient_info.get('patient_id', f"PAT_{uuid.uuid4().hex[:8].upper()}")
            
            # Read image data
            with open(image_path, 'rb') as f:
                image_data = f.read()
            
            # Create metadata
            metadata = {
                'record_id': record_id,
                'patient_id': patient_id,
                'timestamp': datetime.now().isoformat(),
                'original_filename': os.path.basename(image_path),
                'file_size': len(image_data),
                'file_hash': hashlib.sha256(image_data).hexdigest(),
                'patient_info': patient_info
            }
            
            # Save metadata
            metadata_file = os.path.join(self.metadata_dir, f"{record_id}.json")
            with open(metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            # Encrypt and save image
            encrypted_data = self.cipher_suite.encrypt(image_data)
            encrypted_file = os.path.join(self.encrypted_dir, f"{record_id}.enc")
            with open(encrypted_file, 'wb') as f:
                f.write(encrypted_data)
            
            print(f"📁 Stored record: {record_id} for patient: {patient_id}")
            
            return {
                'success': True,
                'patient_id': patient_id,
                'record_id': record_id,
                'metadata_file': metadata_file,
                'encrypted_file': encrypted_file,
                'file_hash': metadata['file_hash']
            }
            
        except Exception as e:
            print(f"❌ Storage error: {e}")
            return {'success': False, 'error': str(e)}
    
    def retrieve_patient_data(self, patient_id):
        """Retrieve all records for a patient"""
        records = []
        try:
            for filename in os.listdir(self.metadata_dir):
                if filename.endswith('.json'):
                    with open(os.path.join(self.metadata_dir, filename), 'r') as f:
                        metadata = json.load(f)
                        if metadata.get('patient_id') == patient_id:
                            records.append(metadata)
            print(f"📊 Retrieved {len(records)} records for patient: {patient_id}")
        except Exception as e:
            print(f"❌ Retrieval error: {e}")
        
        return records
    
    def verify_data_integrity(self, metadata_file, image_file):
        """Verify data integrity using hashes"""
        try:
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
            
            with open(image_file, 'rb') as f:
                image_data = f.read()
            
            current_hash = hashlib.sha256(image_data).hexdigest()
            stored_hash = metadata.get('file_hash')
            
            verified = current_hash == stored_hash
            
            print(f"🔍 Integrity check: {verified}")
            
            return {
                'verified': verified,
                'current_hash': current_hash,
                'stored_hash': stored_hash,
                'match': verified
            }
        except Exception as e:
            print(f"❌ Verification error: {e}")
            return {'verified': False, 'error': str(e)}
    
    def get_storage_stats(self):
        """Get storage statistics"""
        try:
            metadata_files = [f for f in os.listdir(self.metadata_dir) if f.endswith('.json')]
            encrypted_files = [f for f in os.listdir(self.encrypted_dir) if f.endswith('.enc')]
            
            # Count unique patients
            patients = set()
            total_size = 0
            
            for filename in metadata_files:
                filepath = os.path.join(self.metadata_dir, filename)
                total_size += os.path.getsize(filepath)
                with open(filepath, 'r') as f:
                    metadata = json.load(f)
                    patients.add(metadata.get('patient_id'))
            
            for filename in encrypted_files:
                filepath = os.path.join(self.encrypted_dir, filename)
                total_size += os.path.getsize(filepath)
            
            stats = {
                'total_records': len(metadata_files),
                'unique_patients': len(patients),
                'metadata_files': len(metadata_files),
                'encrypted_files': len(encrypted_files),
                'total_size_kb': round(total_size / 1024, 2),
                'storage_location': self.base_dir
            }
            
            print(f"📈 Storage stats: {stats}")
            
            return stats
        except Exception as e:
            print(f"❌ Stats error: {e}")
            return {'error': str(e)}

# Global instance
medical_db = MedicalDatabase()