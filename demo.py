"""
Demo script for Traffic Sign Recognition project
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

def load_sample_data():
    """Load a small sample of data for demo"""
    print("Loading sample data...")
    
    # Check if dataset exists
    if not os.path.exists("data/GTSRB-Data/Train.csv"):
        print("❌ GTSRB dataset not found!")
        print("Please download from: https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign")
        return None, None, None, None
    
    # Load a small sample
    import pandas as pd
    train_df = pd.read_csv("data/GTSRB-Data/Train.csv")
    
    # Take only first 3 classes for demo
    demo_df = train_df[train_df['ClassId'].isin([0, 1, 2])].head(1000)
    
    print(f"Demo dataset: {len(demo_df)} samples, 3 classes")
    return demo_df, None, None, None

def create_demo_model():
    """Create a simple demo model"""
    print("Creating demo model...")
    
    # Generate synthetic data for demo
    np.random.seed(42)
    X = np.random.rand(100, 10)  # 100 samples, 10 features
    y = np.random.randint(0, 3, 100)  # 3 classes
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train simple model
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Demo model accuracy: {accuracy:.2f}")
    return model, accuracy

def main():
    """Main demo function"""
    print("🚦 Traffic Sign Recognition - Demo")
    print("=" * 40)
    
    # Check if we have real data
    if os.path.exists("data/GTSRB-Data/Train.csv"):
        print("✅ Real dataset found! Running with real data...")
        # This would load real data and train a model
        print("To train with real data, run:")
        print("python src/train.py --mode single --model_type cnn_lightweight")
    else:
        print("⚠️  No dataset found. Running synthetic demo...")
        model, accuracy = create_demo_model()
        print(f"Demo completed with {accuracy:.2f} accuracy")
    
    print("\n" + "=" * 40)
    print("🎉 Demo completed!")
    print("\nTo get started:")
    print("1. Download GTSRB dataset from Kaggle")
    print("2. Extract to data/GTSRB-Data/")
    print("3. Run: python src/train.py --mode single --model_type cnn_lightweight")

if __name__ == "__main__":
    main()
