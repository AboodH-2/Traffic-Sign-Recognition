"""
Transfer learning models for traffic sign recognition
"""

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2, VGG16, ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from utils.config import *


def create_mobilenet_model(input_shape=(32, 32, 3), num_classes=43, freeze_base=True):
    """
    Create MobileNetV2 model for transfer learning
    
    Args:
        input_shape: Shape of input images
        num_classes: Number of traffic sign classes
        freeze_base: Whether to freeze base model weights
        
    Returns:
        model: Compiled Keras model
    """
    # Load pre-trained MobileNetV2
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    
    # Freeze base model if specified
    if freeze_base:
        base_model.trainable = False
    else:
        # Fine-tune from this layer onwards
        fine_tune_at = len(base_model.layers) - 20
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False
    
    # Add custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    # Create the model
    model = Model(inputs=base_model.input, outputs=predictions)
    
    return model


def create_vgg16_model(input_shape=(32, 32, 3), num_classes=43, freeze_base=True):
    """
    Create VGG16 model for transfer learning
    
    Args:
        input_shape: Shape of input images
        num_classes: Number of traffic sign classes
        freeze_base: Whether to freeze base model weights
        
    Returns:
        model: Compiled Keras model
    """
    # Load pre-trained VGG16
    base_model = VGG16(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    
    # Freeze base model if specified
    if freeze_base:
        base_model.trainable = False
    else:
        # Fine-tune from this layer onwards
        fine_tune_at = len(base_model.layers) - 10
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False
    
    # Add custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    # Create the model
    model = Model(inputs=base_model.input, outputs=predictions)
    
    return model


def create_resnet50_model(input_shape=(32, 32, 3), num_classes=43, freeze_base=True):
    """
    Create ResNet50 model for transfer learning
    
    Args:
        input_shape: Shape of input images
        num_classes: Number of traffic sign classes
        freeze_base: Whether to freeze base model weights
        
    Returns:
        model: Compiled Keras model
    """
    # Load pre-trained ResNet50
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    
    # Freeze base model if specified
    if freeze_base:
        base_model.trainable = False
    else:
        # Fine-tune from this layer onwards
        fine_tune_at = len(base_model.layers) - 20
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False
    
    # Add custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    # Create the model
    model = Model(inputs=base_model.input, outputs=predictions)
    
    return model


def compile_transfer_model(model, learning_rate=LEARNING_RATE):
    """
    Compile the transfer learning model
    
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


def get_transfer_callbacks(model_name='transfer_model'):
    """
    Get training callbacks for transfer learning
    
    Args:
        model_name: Name for saving the model
        
    Returns:
        list: List of callbacks
    """
    callbacks = [
        EarlyStopping(
            monitor='val_accuracy',
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.3,
            patience=8,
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


def train_transfer_model(model, train_generator, val_generator, epochs=EPOCHS, model_name='transfer_model'):
    """
    Train the transfer learning model
    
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
    
    callbacks = get_transfer_callbacks(model_name)
    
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


def create_and_train_transfer_model(train_generator, val_generator, model_type='mobilenet', 
                                   freeze_base=True, epochs=EPOCHS):
    """
    Create and train a transfer learning model
    
    Args:
        train_generator: Training data generator
        val_generator: Validation data generator
        model_type: 'mobilenet', 'vgg16', or 'resnet50'
        freeze_base: Whether to freeze base model weights
        epochs: Number of training epochs
        
    Returns:
        tuple: (model, history)
    """
    if model_type == 'mobilenet':
        model = create_mobilenet_model(freeze_base=freeze_base)
        model_name = f'mobilenet_{"frozen" if freeze_base else "fine_tuned"}'
    elif model_type == 'vgg16':
        model = create_vgg16_model(freeze_base=freeze_base)
        model_name = f'vgg16_{"frozen" if freeze_base else "fine_tuned"}'
    elif model_type == 'resnet50':
        model = create_resnet50_model(freeze_base=freeze_base)
        model_name = f'resnet50_{"frozen" if freeze_base else "fine_tuned"}'
    else:
        raise ValueError("model_type must be 'mobilenet', 'vgg16', or 'resnet50'")
    
    model = compile_transfer_model(model)
    history = train_transfer_model(model, train_generator, val_generator, epochs, model_name)
    
    return model, history


def fine_tune_model(model, train_generator, val_generator, epochs=10, model_name='fine_tuned_model'):
    """
    Fine-tune a pre-trained model by unfreezing some layers
    
    Args:
        model: Pre-trained model
        train_generator: Training data generator
        val_generator: Validation data generator
        epochs: Number of fine-tuning epochs
        model_name: Name for saving the model
        
    Returns:
        history: Fine-tuning history
    """
    print("Fine-tuning model...")
    
    # Unfreeze some layers for fine-tuning
    for layer in model.layers[-20:]:
        layer.trainable = True
    
    # Recompile with lower learning rate
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE * 0.1),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    callbacks = get_transfer_callbacks(model_name)
    
    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save the fine-tuned model
    model.save(f'models/{model_name}_fine_tuned.h5')
    print(f"Fine-tuned model saved as models/{model_name}_fine_tuned.h5")
    
    return history


if __name__ == "__main__":
    # Test model creation
    model = create_mobilenet_model()
    model = compile_transfer_model(model)
    print("MobileNet transfer learning model created successfully!")
    print(f"Total parameters: {model.count_params():,}")
    try:
        print(f"Trainable parameters: {sum([tf.keras.backend.count_params(w) for w in model.trainable_weights]):,}")
    except:
        print(f"Trainable parameters: {sum([w.size for w in model.trainable_weights]):,}")
