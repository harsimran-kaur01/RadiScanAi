import os

def check_current_structure():
    print("Checking current directory structure...")
    print(f"Current working directory: {os.getcwd()}")
    
    print("\nContents of current directory:")
    for item in os.listdir("."):
        print(f"  {item}")
    
    print("\nChecking parent directory:")
    parent_dir = ".."
    if os.path.exists(parent_dir):
        for item in os.listdir(parent_dir):
            item_path = os.path.join(parent_dir, item)
            if os.path.isfile(item_path):
                print(f"  📄 {item}")
            else:
                print(f"  📁 {item}/")
    
    # Check if archive.zip exists
    print("\nLooking for archive.zip:")
    possible_locations = [
        "../archive.zip",  # In main project folder
        "archive.zip",     # In scripts folder
        "../../archive.zip" # One level up
    ]
    
    for location in possible_locations:
        exists = os.path.exists(location)
        print(f"  {location}: {'✅ FOUND' if exists else '❌ NOT FOUND'}")

if __name__ == "__main__":
    check_current_structure()