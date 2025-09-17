"""
Custom CNN model for traffic sign recognition
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Flatten, Dense, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from utils.config import *


def create_cnn_model(input_shape=(32, 32, 3), num_classes=43):
    """
    Create a custom CNN model for traffic sign classification
    
    Args:
        input_shape: Shape of input images
        num_classes: Number of traffic sign classes
        
    Returns:
        model: Compiled Keras model
    """
    model = Sequential([
        # First Convolutional Block
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape, padding='same'),
        BatchNormalization(),
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Second Convolutional Block
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Third Convolutional Block
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Fourth Convolutional Block
        Conv2D(256, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(256, (3, 3), activation='relu', padding='same'),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Dense Layers
        Flatten(),
        Dense(512, activation='relu'),
        BatchNormalization(),
        Dropout(DROPOUT_RATE),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(DROPOUT_RATE),
        Dense(num_classes, activation='softmax')
    ])
    
    return model


def create_lightweight_cnn(input_shape=(32, 32, 3), num_classes=43):
    """
    Create a lightweight CNN model for resource-constrained environments
    
    Args:
        input_shape: Shape of input images
        num_classes: Number of traffic sign classes
        
    Returns:
        model: Compiled Keras model
    """
    model = Sequential([
        # First Convolutional Block
        Conv2D(16, (3, 3), activation='relu', input_shape=input_shape, padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Second Convolutional Block
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Third Convolutional Block
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        # Dense Layers
        Flatten(),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    
    return model


def compile_model(model, learning_rate=LEARNING_RATE):
    """
    Compile the model with optimizer, loss, and metrics
    
    Args:
        model: Keras model
        learning_rate: Learning rate for optimizer
        
    Returns:
        model: Compiled model
    """
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def get_callbacks(model_name='cnn_model'):
    """
    Get training callbacks
    
    Args:
        model_name: Name for saving the model
        
    Returns:
        list: List of callbacks
    """
    callbacks = [
        EarlyStopping(
            monitor='val_accuracy',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=f'models/{model_name}_best.h5',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]
    
    return callbacks


def train_model(model, train_generator, val_generator, epochs=EPOCHS, model_name='cnn_model'):
    """
    Train the CNN model
    
    Args:
        model: Compiled Keras model
        train_generator: Training data generator
        val_generator: Validation data generator
        epochs: Number of training epochs
        model_name: Name for saving the model
        
    Returns:
        history: Training history
    """
    print(f"Training {model_name}...")
    print(f"Model summary:")
    model.summary()
    
    callbacks = get_callbacks(model_name)
    
    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save the final model
    model.save(f'models/{model_name}_final.h5')
    print(f"Model saved as models/{model_name}_final.h5")
    
    return history


def create_and_train_cnn(train_generator, val_generator, model_type='full', epochs=EPOCHS):
    """
    Create and train a CNN model
    
    Args:
        train_generator: Training data generator
        val_generator: Validation data generator
        model_type: 'full' or 'lightweight'
        epochs: Number of training epochs
        
    Returns:
        tuple: (model, history)
    """
    if model_type == 'full':
        model = create_cnn_model()
        model_name = 'cnn_full'
    else:
        model = create_lightweight_cnn()
        model_name = 'cnn_lightweight'
    
    model = compile_model(model)
    history = train_model(model, train_generator, val_generator, epochs, model_name)
    
    return model, history


if __name__ == "__main__":
    # Test model creation
    model = create_cnn_model()
    model = compile_model(model)
    print("CNN model created successfully!")
    print(f"Total parameters: {model.count_params():,}")
