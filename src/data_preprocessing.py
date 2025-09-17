"""
Data preprocessing functions for GTSRB dataset
"""

import os
import pandas as pd
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
try:
    from tensorflow.keras.utils import to_categorical
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
except ImportError:
    try:
        from keras.utils import to_categorical
        from keras.preprocessing.image import ImageDataGenerator
    except ImportError:
        # Fallback to manual implementation
        def to_categorical(y, num_classes=None):
            import numpy as np
            y = np.array(y, dtype='int')
            input_shape = y.shape
            if input_shape and input_shape[-1] == 1 and len(input_shape) > 1:
                input_shape = tuple(input_shape[:-1])
            y = y.ravel()
            if not num_classes:
                num_classes = np.max(y) + 1
            n = y.shape[0]
            categorical = np.zeros((n, num_classes))
            categorical[np.arange(n), y] = 1
            output_shape = input_shape + (num_classes,)
            categorical = np.reshape(categorical, output_shape)
            return categorical
        
        class ImageDataGenerator:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
            
            def flow(self, x, y, batch_size=32, shuffle=True):
                return DataGenerator(x, y, batch_size, shuffle, **self.kwargs)

class DataGenerator:
    def __init__(self, x, y, batch_size=32, shuffle=True, **kwargs):
        self.x = x
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.kwargs = kwargs
        self.indices = np.arange(len(x))
        if shuffle:
            np.random.shuffle(self.indices)
        self.current_index = 0
    
    def __iter__(self):
        return self
    
    def __next__(self):
        if self.current_index >= len(self.x):
            if self.shuffle:
                np.random.shuffle(self.indices)
            self.current_index = 0
            raise StopIteration
        
        batch_indices = self.indices[self.current_index:self.current_index + self.batch_size]
        batch_x = self.x[batch_indices]
        batch_y = self.y[batch_indices]
        
        self.current_index += self.batch_size
        return batch_x, batch_y
import matplotlib.pyplot as plt
from utils.config import *


def load_data(data_path=DATA_PATH):
    """
    Load GTSRB dataset from the specified path
    
    Args:
        data_path (str): Path to the GTSRB dataset
        
    Returns:
        tuple: (X_train, y_train, X_test, y_test, class_names)
    """
    print("Loading GTSRB dataset...")
    
    # Load training data
    train_df = pd.read_csv(os.path.join(data_path, 'Train.csv'))
    test_df = pd.read_csv(os.path.join(data_path, 'Test.csv'))
    
    print(f"Training samples: {len(train_df)}")
    print(f"Test samples: {len(test_df)}")
    
    # Load training images
    X_train = []
    y_train = []
    
    for idx, row in train_df.iterrows():
        img_path = os.path.join(data_path, row['Path'])
        if os.path.exists(img_path):
            # Load image
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Resize image
            img = cv2.resize(img, IMAGE_SIZE)
            
            X_train.append(img)
            y_train.append(row['ClassId'])
    
    # Load test images
    X_test = []
    y_test = []
    
    for idx, row in test_df.iterrows():
        img_path = os.path.join(data_path, row['Path'])
        if os.path.exists(img_path):
            # Load image
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Resize image
            img = cv2.resize(img, IMAGE_SIZE)
            
            X_test.append(img)
            y_test.append(row['ClassId'])
    
    # Convert to numpy arrays
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    X_test = np.array(X_test)
    y_test = np.array(y_test)
    
    print(f"Loaded {len(X_train)} training images and {len(X_test)} test images")
    print(f"Image shape: {X_train[0].shape}")
    print(f"Number of classes: {len(np.unique(y_train))}")
    
    return X_train, y_train, X_test, y_test


def preprocess_data(X_train, y_train, X_test, y_test):
    """
    Preprocess the data: normalize and encode labels
    
    Args:
        X_train, y_train: Training data and labels
        X_test, y_test: Test data and labels
        
    Returns:
        tuple: Preprocessed data
    """
    print("Preprocessing data...")
    
    # Normalize pixel values to [0, 1]
    X_train = X_train.astype('float32') / 255.0
    X_test = X_test.astype('float32') / 255.0
    
    # One-hot encode labels
    y_train_categorical = to_categorical(y_train, NUM_CLASSES)
    y_test_categorical = to_categorical(y_test, NUM_CLASSES)
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Training labels shape: {y_train_categorical.shape}")
    print(f"Test data shape: {X_test.shape}")
    print(f"Test labels shape: {y_test_categorical.shape}")
    
    return X_train, y_train_categorical, X_test, y_test_categorical


def create_data_generators(X_train, y_train, X_val, y_val):
    """
    Create data generators with augmentation for training
    
    Args:
        X_train, y_train: Training data and labels
        X_val, y_val: Validation data and labels
        
    Returns:
        tuple: (train_generator, validation_generator)
    """
    print("Creating data generators...")
    
    # Training data generator with augmentation
    train_datagen = ImageDataGenerator(
        rotation_range=ROTATION_RANGE,
        zoom_range=ZOOM_RANGE,
        width_shift_range=WIDTH_SHIFT_RANGE,
        height_shift_range=HEIGHT_SHIFT_RANGE,
        horizontal_flip=HORIZONTAL_FLIP,
        fill_mode='nearest'
    )
    
    # Validation data generator (no augmentation)
    val_datagen = ImageDataGenerator()
    
    # Create generators
    train_generator = train_datagen.flow(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    
    val_generator = val_datagen.flow(
        X_val, y_val,
        batch_size=BATCH_SIZE,
        shuffle=False
    )
    
    return train_generator, val_generator


def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split data into training and validation sets
    
    Args:
        X: Input data
        y: Labels
        test_size: Fraction of data to use for validation
        random_state: Random seed
        
    Returns:
        tuple: (X_train, X_val, y_train, y_val)
    """
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    
    return X_train, X_val, y_train, y_val


def visualize_data_distribution(y_train, y_test, class_names=CLASS_NAMES):
    """
    Visualize the distribution of classes in the dataset
    
    Args:
        y_train: Training labels
        y_test: Test labels
        class_names: List of class names
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Training data distribution
    unique_train, counts_train = np.unique(y_train, return_counts=True)
    ax1.bar(unique_train, counts_train)
    ax1.set_title('Training Data Distribution')
    ax1.set_xlabel('Class ID')
    ax1.set_ylabel('Number of Samples')
    
    # Test data distribution
    unique_test, counts_test = np.unique(y_test, return_counts=True)
    ax2.bar(unique_test, counts_test)
    ax2.set_title('Test Data Distribution')
    ax2.set_xlabel('Class ID')
    ax2.set_ylabel('Number of Samples')
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_PATH, 'data_distribution.png'))
    plt.show()


def visualize_sample_images(X, y, class_names=CLASS_NAMES, num_samples=16):
    """
    Visualize sample images from the dataset
    
    Args:
        X: Input images
        y: Labels
        class_names: List of class names
        num_samples: Number of samples to display
    """
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    axes = axes.ravel()
    
    for i in range(num_samples):
        idx = np.random.randint(0, len(X))
        axes[i].imshow(X[idx])
        axes[i].set_title(f'Class {y[idx]}: {class_names[y[idx]]}')
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_PATH, 'sample_images.png'))
    plt.show()


if __name__ == "__main__":
    # Test the data loading and preprocessing
    X_train, y_train, X_test, y_test = load_data()
    X_train, y_train_cat, X_test, y_test_cat = preprocess_data(X_train, y_train, X_test, y_test)
    
    # Split training data into train/validation
    X_train_split, X_val_split, y_train_split, y_val_split = split_data(X_train, y_train_cat)
    
    # Create data generators
    train_gen, val_gen = create_data_generators(X_train_split, y_train_split, X_val_split, y_val_split)
    
    print("Data preprocessing completed successfully!")
