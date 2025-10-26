import os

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
    
    print("\n" + "=" * 40)
    if all_good:
        print("🎉 ALL PATHS VERIFIED - READY FOR TRAINING!")
    else:
        print("⚠️  Some paths missing - check setup")
    
    return all_good

if __name__ == "__main__":
    verify_structure()
