"""
Main training script for traffic sign recognition
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_preprocessing import load_data, preprocess_data, split_data, create_data_generators
from model_cnn import create_and_train_cnn
from model_transfer import create_and_train_transfer_model
from evaluate import evaluate_model, plot_confusion_matrix, plot_training_history, compare_models
from utils.config import *

# Ensure TensorFlow uses GPU if available
import tensorflow as tf
print(f"TensorFlow version: {tf.__version__}")
print(f"GPU Available: {tf.config.list_physical_devices('GPU')}")
if tf.config.list_physical_devices('GPU'):
    print("GPU will be used for training")
else:
    print("CPU will be used for training")


def train_all_models():
    """
    Train all models and compare their performance
    """
    print("=" * 60)
    print("TRAFFIC SIGN RECOGNITION - MODEL TRAINING")
    print("=" * 60)
    
    # Create results directory if it doesn't exist
    os.makedirs(RESULTS_PATH, exist_ok=True)
    os.makedirs(MODELS_PATH, exist_ok=True)
    
    # Load and preprocess data
    print("\n1. Loading and preprocessing data...")
    X_train, y_train, X_test, y_test = load_data()
    X_train, y_train_cat, X_test, y_test_cat = preprocess_data(X_train, y_train, X_test, y_test)
    
    # Split training data
    X_train_split, X_val_split, y_train_split, y_val_split = split_data(X_train, y_train_cat)
    
    # Create data generators
    train_gen, val_gen = create_data_generators(X_train_split, y_train_split, X_val_split, y_val_split)
    
    # Store results for comparison
    all_results = []
    model_names = []
    
    # Train Custom CNN (Lightweight version for limited resources)
    print("\n2. Training Custom CNN (Lightweight)...")
    cnn_model, cnn_history = create_and_train_cnn(
        train_gen, val_gen, 
        model_type='lightweight', 
        epochs=30  # Reduced epochs for limited resources
    )
    
    # Evaluate CNN
    cnn_results = evaluate_model(cnn_model, X_test, y_test_cat, model_name='CNN_Lightweight')
    all_results.append(cnn_results)
    model_names.append('CNN_Lightweight')
    
    # Plot CNN results
    plot_training_history(cnn_history, 'CNN_Lightweight')
    plot_confusion_matrix(cnn_results['confusion_matrix'], model_name='CNN_Lightweight')
    
    # Train MobileNet (Frozen)
    print("\n3. Training MobileNet (Frozen)...")
    mobilenet_model, mobilenet_history = create_and_train_transfer_model(
        train_gen, val_gen,
        model_type='mobilenet',
        freeze_base=True,
        epochs=20  # Fewer epochs for frozen model
    )
    
    # Evaluate MobileNet
    mobilenet_results = evaluate_model(mobilenet_model, X_test, y_test_cat, model_name='MobileNet_Frozen')
    all_results.append(mobilenet_results)
    model_names.append('MobileNet_Frozen')
    
    # Plot MobileNet results
    plot_training_history(mobilenet_history, 'MobileNet_Frozen')
    plot_confusion_matrix(mobilenet_results['confusion_matrix'], model_name='MobileNet_Frozen')
    
    # Compare all models
    print("\n4. Comparing all models...")
    compare_models(all_results, model_names)
    
    # Print final comparison
    print("\n" + "=" * 60)
    print("FINAL RESULTS COMPARISON")
    print("=" * 60)
    
    for i, (results, name) in enumerate(zip(all_results, model_names)):
        print(f"\n{name}:")
        print(f"  Accuracy:  {results['accuracy']:.4f}")
        print(f"  Precision: {results['precision']:.4f}")
        print(f"  Recall:    {results['recall']:.4f}")
        print(f"  F1-Score:  {results['f1_score']:.4f}")
    
    print("\nTraining completed! Check the 'results' folder for visualizations.")
    
    return all_results, model_names


def train_single_model(model_type='cnn_lightweight'):
    """
    Train a single model type
    
    Args:
        model_type: Type of model to train ('cnn_lightweight', 'mobilenet_frozen', 'mobilenet_finetuned')
    """
    print(f"Training {model_type} model...")
    
    # Create results directory if it doesn't exist
    os.makedirs(RESULTS_PATH, exist_ok=True)
    os.makedirs(MODELS_PATH, exist_ok=True)
    
    # Load and preprocess data
    X_train, y_train, X_test, y_test = load_data()
    X_train, y_train_cat, X_test, y_test_cat = preprocess_data(X_train, y_train, X_test, y_test)
    
    # Split training data
    X_train_split, X_val_split, y_train_split, y_val_split = split_data(X_train, y_train_cat)
    
    # Create data generators
    train_gen, val_gen = create_data_generators(X_train_split, y_train_split, X_val_split, y_val_split)
    
    # Train model based on type
    if model_type == 'cnn_lightweight':
        model, history = create_and_train_cnn(train_gen, val_gen, model_type='lightweight', epochs=30)
        model_name = 'CNN_Lightweight'
    elif model_type == 'mobilenet_frozen':
        model, history = create_and_train_transfer_model(
            train_gen, val_gen, model_type='mobilenet', freeze_base=True, epochs=20
        )
        model_name = 'MobileNet_Frozen'
    elif model_type == 'mobilenet_finetuned':
        model, history = create_and_train_transfer_model(
            train_gen, val_gen, model_type='mobilenet', freeze_base=False, epochs=15
        )
        model_name = 'MobileNet_Finetuned'
    else:
        raise ValueError("Invalid model_type. Choose from: 'cnn_lightweight', 'mobilenet_frozen', 'mobilenet_finetuned'")
    
    # Evaluate model
    results = evaluate_model(model, X_test, y_test_cat, model_name=model_name)
    
    # Plot results
    plot_training_history(history, model_name)
    plot_confusion_matrix(results['confusion_matrix'], model_name=model_name)
    
    print(f"\n{model_name} training completed!")
    print(f"Test Accuracy: {results['accuracy']:.4f}")
    
    return model, history, results


def quick_test():
    """
    Quick test with minimal training for debugging
    """
    print("Running quick test...")
    
    # Load and preprocess data
    X_train, y_train, X_test, y_test = load_data()
    X_train, y_train_cat, X_test, y_test_cat = preprocess_data(X_train, y_train, X_test, y_test)
    
    # Use only a subset for quick testing
    X_train_subset = X_train[:1000]
    y_train_subset = y_train_cat[:1000]
    X_test_subset = X_test[:200]
    y_test_subset = y_test_cat[:200]
    
    # Split data
    X_train_split, X_val_split, y_train_split, y_val_split = split_data(X_train_subset, y_train_subset)
    
    # Create data generators
    train_gen, val_gen = create_data_generators(X_train_split, y_train_split, X_val_split, y_val_split)
    
    # Train lightweight CNN
    model, history = create_and_train_cnn(train_gen, val_gen, model_type='lightweight', epochs=5)
    
    # Evaluate
    results = evaluate_model(model, X_test_subset, y_test_subset, model_name='Quick_Test')
    
    print(f"Quick test completed! Accuracy: {results['accuracy']:.4f}")
    
    return model, results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train traffic sign recognition models')
    parser.add_argument('--mode', choices=['all', 'single', 'quick'], default='all',
                       help='Training mode: all models, single model, or quick test')
    parser.add_argument('--model_type', choices=['cnn_lightweight', 'mobilenet_frozen', 'mobilenet_finetuned'],
                       default='cnn_lightweight', help='Model type for single mode')
    
    args = parser.parse_args()
    
    if args.mode == 'all':
        train_all_models()
    elif args.mode == 'single':
        train_single_model(args.model_type)
    elif args.mode == 'quick':
        quick_test()
