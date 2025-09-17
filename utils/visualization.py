"""
Visualization utilities for traffic sign recognition
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix
import os
from utils.config import *


def plot_data_distribution(y_train, y_test, class_names=CLASS_NAMES, save_path=None):
    """
    Plot the distribution of classes in the dataset
    
    Args:
        y_train: Training labels
        y_test: Test labels
        class_names: List of class names
        save_path: Path to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    
    # Training data distribution
    unique_train, counts_train = np.unique(y_train, return_counts=True)
    bars1 = ax1.bar(unique_train, counts_train, alpha=0.7, color='skyblue')
    ax1.set_title('Training Data Distribution', fontsize=16, fontweight='bold')
    ax1.set_xlabel('Class ID', fontsize=12)
    ax1.set_ylabel('Number of Samples', fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, count in zip(bars1, counts_train):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                str(count), ha='center', va='bottom', fontsize=8)
    
    # Test data distribution
    unique_test, counts_test = np.unique(y_test, return_counts=True)
    bars2 = ax2.bar(unique_test, counts_test, alpha=0.7, color='lightcoral')
    ax2.set_title('Test Data Distribution', fontsize=16, fontweight='bold')
    ax2.set_xlabel('Class ID', fontsize=12)
    ax2.set_ylabel('Number of Samples', fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, count in zip(bars2, counts_test):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                str(count), ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.savefig(f'{RESULTS_PATH}/data_distribution.png', dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_sample_images(X, y, class_names=CLASS_NAMES, num_samples=16, save_path=None):
    """
    Plot sample images from the dataset
    
    Args:
        X: Input images
        y: Labels
        class_names: List of class names
        num_samples: Number of samples to display
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(4, 4, figsize=(16, 16))
    axes = axes.ravel()
    
    # Get random samples
    indices = np.random.choice(len(X), num_samples, replace=False)
    
    for i, idx in enumerate(indices):
        axes[i].imshow(X[idx])
        axes[i].set_title(f'Class {y[idx]}: {class_names[y[idx]]}', 
                         fontsize=10, fontweight='bold')
        axes[i].axis('off')
    
    plt.suptitle('Sample Traffic Sign Images', fontsize=20, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.savefig(f'{RESULTS_PATH}/sample_images.png', dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_training_curves(history, model_name='Model', save_path=None):
    """
    Plot training and validation curves
    
    Args:
        history: Training history object
        model_name: Name of the model
        save_path: Path to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    ax1.set_title(f'{model_name} - Accuracy', fontsize=16, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.legend(fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    # Plot loss
    ax2.plot(history.history['loss'], label='Training Loss', linewidth=2)
    ax2.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    ax2.set_title(f'{model_name} - Loss', fontsize=16, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.legend(fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.savefig(f'{RESULTS_PATH}/training_curves_{model_name}.png', dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_confusion_matrix_enhanced(cm, class_names=CLASS_NAMES, model_name='Model', 
                                 figsize=(20, 16), save_path=None):
    """
    Plot enhanced confusion matrix with better visualization
    
    Args:
        cm: Confusion matrix
        class_names: List of class names
        model_name: Name of the model
        figsize: Figure size
        save_path: Path to save the plot
    """
    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create heatmap
    im = ax.imshow(cm_normalized, interpolation='nearest', cmap='Blues')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Normalized Count', rotation=270, labelpad=20)
    
    # Set ticks and labels
    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.set_yticklabels(class_names)
    
    # Add text annotations
    thresh = cm_normalized.max() / 2.
    for i in range(cm_normalized.shape[0]):
        for j in range(cm_normalized.shape[1]):
            ax.text(j, i, f'{cm_normalized[i, j]:.2f}',
                   ha="center", va="center",
                   color="white" if cm_normalized[i, j] > thresh else "black",
                   fontsize=8)
    
    ax.set_title(f'Confusion Matrix - {model_name}', fontsize=20, fontweight='bold')
    ax.set_xlabel('Predicted Class', fontsize=14)
    ax.set_ylabel('True Class', fontsize=14)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.savefig(f'{RESULTS_PATH}/confusion_matrix_{model_name}.png', dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_class_accuracy(cm, class_names=CLASS_NAMES, model_name='Model', 
                       top_n=15, save_path=None):
    """
    Plot per-class accuracy
    
    Args:
        cm: Confusion matrix
        class_names: List of class names
        model_name: Name of the model
        top_n: Number of top classes to show
        save_path: Path to save the plot
    """
    # Calculate per-class accuracy
    class_accuracy = cm.diagonal() / cm.sum(axis=1)
    
    # Sort by accuracy
    sorted_indices = np.argsort(class_accuracy)[::-1]
    
    # Get top N classes
    top_indices = sorted_indices[:top_n]
    top_accuracy = class_accuracy[top_indices]
    top_names = [class_names[i] for i in top_indices]
    
    # Create plot
    plt.figure(figsize=(15, 8))
    bars = plt.bar(range(len(top_accuracy)), top_accuracy, 
                   color=plt.cm.viridis(np.linspace(0, 1, len(top_accuracy))))
    
    plt.xlabel('Class', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.title(f'Top {top_n} Class Accuracies - {model_name}', fontsize=16, fontweight='bold')
    plt.xticks(range(len(top_names)), top_names, rotation=45, ha='right')
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, acc in zip(bars, top_accuracy):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.savefig(f'{RESULTS_PATH}/class_accuracy_{model_name}.png', dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_model_comparison(results_list, model_names, save_path=None):
    """
    Plot comparison of multiple models
    
    Args:
        results_list: List of evaluation results dictionaries
        model_names: List of model names
        save_path: Path to save the plot
    """
    # Extract metrics
    accuracies = [results['accuracy'] for results in results_list]
    precisions = [results['precision'] for results in results_list]
    recalls = [results['recall'] for results in results_list]
    f1_scores = [results['f1_score'] for results in results_list]
    
    # Create comparison plot
    fig, ax = plt.subplots(figsize=(14, 8))
    
    x = np.arange(len(model_names))
    width = 0.2
    
    bars1 = ax.bar(x - 1.5*width, accuracies, width, label='Accuracy', alpha=0.8, color='skyblue')
    bars2 = ax.bar(x - 0.5*width, precisions, width, label='Precision', alpha=0.8, color='lightgreen')
    bars3 = ax.bar(x + 0.5*width, recalls, width, label='Recall', alpha=0.8, color='lightcoral')
    bars4 = ax.bar(x + 1.5*width, f1_scores, width, label='F1-Score', alpha=0.8, color='gold')
    
    ax.set_xlabel('Models', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=45, ha='right')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 1)
    
    # Add value labels
    for bars in [bars1, bars2, bars3, bars4]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, height + 0.01,
                   f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.savefig(f'{RESULTS_PATH}/model_comparison.png', dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_prediction_examples(model, X_test, y_test, class_names=CLASS_NAMES, 
                           num_examples=16, save_path=None):
    """
    Plot examples of correct and incorrect predictions
    
    Args:
        model: Trained model
        X_test: Test images
        y_test: Test labels (categorical)
        class_names: List of class names
        num_examples: Number of examples to show
        save_path: Path to save the plot
    """
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)
    
    # Find correct and incorrect predictions
    correct_mask = y_pred_classes == y_true_classes
    incorrect_mask = ~correct_mask
    
    correct_indices = np.where(correct_mask)[0]
    incorrect_indices = np.where(incorrect_mask)[0]
    
    # Create subplots
    fig, axes = plt.subplots(4, 4, figsize=(16, 16))
    axes = axes.ravel()
    
    # Show correct predictions
    for i in range(min(8, len(correct_indices))):
        idx = correct_indices[i]
        axes[i].imshow(X_test[idx])
        axes[i].set_title(f'✓ {class_names[y_true_classes[idx]]}\n'
                         f'Conf: {y_pred[idx][y_pred_classes[idx]]:.2f}', 
                         color='green', fontsize=10)
        axes[i].axis('off')
    
    # Show incorrect predictions
    for i in range(min(8, len(incorrect_indices))):
        idx = incorrect_indices[i]
        axes[i+8].imshow(X_test[idx])
        axes[i+8].set_title(f'✗ True: {class_names[y_true_classes[idx]]}\n'
                           f'Pred: {class_names[y_pred_classes[idx]]}\n'
                           f'Conf: {y_pred[idx][y_pred_classes[idx]]:.2f}', 
                           color='red', fontsize=10)
        axes[i+8].axis('off')
    
    plt.suptitle('Prediction Examples (Top: Correct, Bottom: Incorrect)', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.savefig(f'{RESULTS_PATH}/prediction_examples.png', dpi=300, bbox_inches='tight')
    
    plt.show()


if __name__ == "__main__":
    print("Visualization utilities loaded successfully!")

