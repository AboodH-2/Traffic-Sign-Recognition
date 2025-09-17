"""
Setup script for Traffic Sign Recognition project
"""

import os
import subprocess
import sys

def install_requirements():
    """Install required packages"""
    print("Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Requirements installed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing requirements: {e}")
        return False
    return True

def create_directories():
    """Create necessary directories"""
    print("Creating project directories...")
    directories = [
        "data/raw",
        "data/processed", 
        "data/augmented",
        "models",
        "results"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        # Create .gitkeep files
        with open(os.path.join(directory, ".gitkeep"), "w") as f:
            f.write("")
    
    print("✅ Directories created successfully!")

def check_dataset():
    """Check if GTSRB dataset is present"""
    dataset_path = "data/GTSRB-Data"
    if os.path.exists(dataset_path):
        print("✅ GTSRB dataset found!")
        return True
    else:
        print("❌ GTSRB dataset not found!")
        print("Please download the dataset from:")
        print("https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign")
        print("And extract it to data/GTSRB-Data/")
        return False

def main():
    """Main setup function"""
    print("🚦 Traffic Sign Recognition - Setup")
    print("=" * 40)
    
    # Install requirements
    if not install_requirements():
        print("Setup failed at requirements installation.")
        return
    
    # Create directories
    create_directories()
    
    # Check dataset
    dataset_ok = check_dataset()
    
    print("\n" + "=" * 40)
    if dataset_ok:
        print("🎉 Setup completed successfully!")
        print("\nNext steps:")
        print("1. Run: python src/train.py --mode single --model_type cnn_lightweight")
        print("2. Or explore: jupyter notebook notebooks/01_data_exploration.ipynb")
    else:
        print("⚠️  Setup completed with warnings!")
        print("Please download the GTSRB dataset to continue.")

if __name__ == "__main__":
    main()
