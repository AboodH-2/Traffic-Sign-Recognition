"""
Configuration file for Traffic Sign Recognition project
"""

# Image preprocessing parameters
IMAGE_SIZE = (32, 32)  # Standard size for GTSRB dataset
CHANNELS = 3  # RGB images
NUM_CLASSES = 43  # GTSRB has 43 traffic sign classes

# Training parameters
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2

# Data augmentation parameters
ROTATION_RANGE = 15
ZOOM_RANGE = 0.1
WIDTH_SHIFT_RANGE = 0.1
HEIGHT_SHIFT_RANGE = 0.1
HORIZONTAL_FLIP = False  # Traffic signs shouldn't be flipped horizontally

# Model parameters
DROPOUT_RATE = 0.5
DENSE_UNITS = 128

# Paths
DATA_PATH = "data/GTSRB-Data"
RAW_DATA_PATH = "data/raw"
PROCESSED_DATA_PATH = "data/processed"
AUGMENTED_DATA_PATH = "data/augmented"
MODELS_PATH = "models"
RESULTS_PATH = "results"

# Class names for GTSRB dataset (43 classes)
CLASS_NAMES = [
    'Speed limit (20km/h)', 'Speed limit (30km/h)', 'Speed limit (50km/h)', 
    'Speed limit (60km/h)', 'Speed limit (70km/h)', 'Speed limit (80km/h)',
    'End of speed limit (80km/h)', 'Speed limit (100km/h)', 'Speed limit (120km/h)',
    'No passing', 'No passing for vehicles over 3.5 metric tons',
    'Right-of-way at the next intersection', 'Priority road', 'Yield',
    'Stop', 'No vehicles', 'Vehicles over 3.5 metric tons prohibited',
    'No entry', 'General caution', 'Dangerous curve to the left',
    'Dangerous curve to the right', 'Double curve', 'Bumpy road',
    'Slippery road', 'Road narrows on the right', 'Road work',
    'Traffic signals', 'Pedestrians', 'Children crossing',
    'Bicycles crossing', 'Beware of ice/snow', 'Wild animals crossing',
    'End of all speed and passing limits', 'Turn right ahead',
    'Turn left ahead', 'Ahead only', 'Go straight or right',
    'Go straight or left', 'Keep right', 'Keep left',
    'Roundabout mandatory', 'End of no passing', 'End of no passing by vehicles over 3.5 metric tons'
]

