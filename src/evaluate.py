"""
Evaluation functions for traffic sign recognition models
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import precision_recall_fscore_support
import os
from utils.config import *


def evaluate_model(model, X_test, y_test, class_names=CLASS_NAMES, model_name='model'):
    """
    Evaluate model performance on test data
    
    Args:
        model: Trained Keras model
        X_test: Test images
        y_test: Test labels (categorical)
        class_names: List of class names
        model_name: Name of the model for saving results
        
    Returns:
        dict: Evaluation metrics
    """
    print(f"Evaluating {model_name}...")
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)
    
    # Calculate metrics
    accuracy = accuracy_score(y_true_classes, y_pred_classes)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_classes, y_pred_classes, average='weighted'
    )
    
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    # Generate classification report
    report = classification_report(
        y_true_classes, y_pred_classes,
        target_names=class_names,
        output_dict=True
    )
    
    # Create confusion matrix
    cm = confusion_matrix(y_true_classes, y_pred_classes)
    
    # Save results
    results = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'classification_report': report,
        'confusion_matrix': cm,
        'y_true': y_true_classes,
        'y_pred': y_pred_classes
    }
    
    return results


def plot_confusion_matrix(cm, class_names=CLASS_NAMES, model_name='model', figsize=(15, 12)):
    """
    Plot and save confusion matrix
    
    Args:
        cm: Confusion matrix
        class_names: List of class names
        model_name: Name of the model
        figsize: Figure size
    """
    plt.figure(figsize=figsize)
    
    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Create heatmap
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt='.2f',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Normalized Count'}
    )
    
    plt.title(f'Confusion Matrix - {model_name}')
    plt.xlabel('Predicted Class')
    plt.ylabel('True Class')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    # Save plot
    plt.savefig(f'{RESULTS_PATH}/confusion_matrix_{model_name}.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_training_history(history, model_name='model'):
    """
    Plot training history (loss and accuracy)
    
    Args:
        history: Training history object
        model_name: Name of the model
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot training & validation accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title(f'{model_name} - Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Plot training & validation loss
    ax2.plot(history.history['loss'], label='Training Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title(f'{model_name} - Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(f'{RESULTS_PATH}/training_history_{model_name}.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_class_accuracy(results, class_names=CLASS_NAMES, model_name='model', top_n=10):
    """
    Plot accuracy for each class
    
    Args:
        results: Evaluation results dictionary
        class_names: List of class names
        model_name: Name of the model
        top_n: Number of top classes to show
    """
    cm = results['confusion_matrix']
    
    # Calculate per-class accuracy
    class_accuracy = cm.diagonal() / cm.sum(axis=1)
    
    # Sort by accuracy
    sorted_indices = np.argsort(class_accuracy)[::-1]
    
    # Plot top N classes
    plt.figure(figsize=(12, 8))
    top_indices = sorted_indices[:top_n]
    top_accuracy = class_accuracy[top_indices]
    top_names = [class_names[i] for i in top_indices]
    
    bars = plt.bar(range(len(top_accuracy)), top_accuracy)
    plt.xlabel('Class')
    plt.ylabel('Accuracy')
    plt.title(f'Top {top_n} Class Accuracies - {model_name}')
    plt.xticks(range(len(top_names)), top_names, rotation=45, ha='right')
    plt.ylim(0, 1)
    
    # Add value labels on bars
    for bar, acc in zip(bars, top_accuracy):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(f'{RESULTS_PATH}/class_accuracy_{model_name}.png', dpi=300, bbox_inches='tight')
    plt.show()


def compare_models(model_results, model_names):
    """
    Compare performance of multiple models
    
    Args:
        model_results: List of evaluation results dictionaries
        model_names: List of model names
    """
    # Extract metrics
    accuracies = [results['accuracy'] for results in model_results]
    precisions = [results['precision'] for results in model_results]
    recalls = [results['recall'] for results in model_results]
    f1_scores = [results['f1_score'] for results in model_results]
    
    # Create comparison plot
    fig, ax = plt.subplots(figsize=(12, 8))
    
    x = np.arange(len(model_names))
    width = 0.2
    
    ax.bar(x - 1.5*width, accuracies, width, label='Accuracy', alpha=0.8)
    ax.bar(x - 0.5*width, precisions, width, label='Precision', alpha=0.8)
    ax.bar(x + 0.5*width, recalls, width, label='Recall', alpha=0.8)
    ax.bar(x + 1.5*width, f1_scores, width, label='F1-Score', alpha=0.8)
    
    ax.set_xlabel('Models')
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add value labels
    for i, (acc, prec, rec, f1) in enumerate(zip(accuracies, precisions, recalls, f1_scores)):
        ax.text(i - 1.5*width, acc + 0.01, f'{acc:.3f}', ha='center', va='bottom')
        ax.text(i - 0.5*width, prec + 0.01, f'{prec:.3f}', ha='center', va='bottom')
        ax.text(i + 0.5*width, rec + 0.01, f'{rec:.3f}', ha='center', va='bottom')
        ax.text(i + 1.5*width, f1 + 0.01, f'{f1:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(f'{RESULTS_PATH}/model_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()


def save_evaluation_report(results, model_name='model'):
    """
    Save detailed evaluation report to file
    
    Args:
        results: Evaluation results dictionary
        model_name: Name of the model
    """
    report_path = f'{RESULTS_PATH}/evaluation_report_{model_name}.txt'
    
    with open(report_path, 'w') as f:
        f.write(f"Evaluation Report for {model_name}\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"Overall Accuracy: {results['accuracy']:.4f}\n")
        f.write(f"Precision: {results['precision']:.4f}\n")
        f.write(f"Recall: {results['recall']:.4f}\n")
        f.write(f"F1-Score: {results['f1_score']:.4f}\n\n")
        
        f.write("Per-Class Metrics:\n")
        f.write("-" * 30 + "\n")
        
        report = results['classification_report']
        for class_name, metrics in report.items():
            if isinstance(metrics, dict):
                f.write(f"\n{class_name}:\n")
                f.write(f"  Precision: {metrics['precision']:.4f}\n")
                f.write(f"  Recall: {metrics['recall']:.4f}\n")
                f.write(f"  F1-Score: {metrics['f1-score']:.4f}\n")
                f.write(f"  Support: {metrics['support']}\n")
    
    print(f"Evaluation report saved to {report_path}")


if __name__ == "__main__":
    print("Evaluation module loaded successfully!")

