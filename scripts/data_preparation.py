import os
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
