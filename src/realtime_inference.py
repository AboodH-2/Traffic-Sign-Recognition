"""
Real-time traffic sign recognition using OpenCV
"""

import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os
from utils.config import *


class TrafficSignDetector:
    """
    Real-time traffic sign detection and classification
    """
    
    def __init__(self, model_path, class_names=CLASS_NAMES, confidence_threshold=0.5):
        """
        Initialize the traffic sign detector
        
        Args:
            model_path: Path to the trained model
            class_names: List of class names
            confidence_threshold: Minimum confidence for predictions
        """
        self.model = load_model(model_path)
        self.class_names = class_names
        self.confidence_threshold = confidence_threshold
        self.input_size = IMAGE_SIZE
        
        print(f"Model loaded from {model_path}")
        print(f"Input size: {self.input_size}")
        print(f"Number of classes: {len(self.class_names)}")
    
    def preprocess_image(self, image):
        """
        Preprocess image for model input
        
        Args:
            image: Input image (BGR format from OpenCV)
            
        Returns:
            Preprocessed image ready for model
        """
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize to model input size
        image_resized = cv2.resize(image_rgb, self.input_size)
        
        # Normalize pixel values
        image_normalized = image_resized.astype('float32') / 255.0
        
        # Add batch dimension
        image_batch = np.expand_dims(image_normalized, axis=0)
        
        return image_batch
    
    def predict(self, image):
        """
        Predict traffic sign class from image
        
        Args:
            image: Input image
            
        Returns:
            tuple: (predicted_class, confidence, class_name)
        """
        # Preprocess image
        processed_image = self.preprocess_image(image)
        
        # Make prediction
        predictions = self.model.predict(processed_image, verbose=0)
        
        # Get predicted class and confidence
        predicted_class = np.argmax(predictions[0])
        confidence = np.max(predictions[0])
        class_name = self.class_names[predicted_class]
        
        return predicted_class, confidence, class_name
    
    def detect_and_classify(self, image):
        """
        Detect and classify traffic signs in an image
        
        Args:
            image: Input image
            
        Returns:
            tuple: (image_with_annotations, predictions)
        """
        # Make prediction
        predicted_class, confidence, class_name = self.predict(image)
        
        # Create annotated image
        annotated_image = image.copy()
        
        # Add prediction text
        if confidence >= self.confidence_threshold:
            text = f"{class_name} ({confidence:.2f})"
            color = (0, 255, 0)  # Green for high confidence
        else:
            text = f"Low confidence: {class_name} ({confidence:.2f})"
            color = (0, 0, 255)  # Red for low confidence
        
        # Add text to image
        cv2.putText(annotated_image, text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        return annotated_image, (predicted_class, confidence, class_name)
    
    def run_webcam_detection(self, camera_index=0):
        """
        Run real-time detection using webcam
        
        Args:
            camera_index: Camera index (usually 0 for default camera)
        """
        # Initialize camera
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            print(f"Error: Could not open camera {camera_index}")
            return
        
        print("Starting real-time traffic sign detection...")
        print("Press 'q' to quit, 's' to save current frame")
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame from camera")
                break
            
            # Process every 5th frame to improve performance
            if frame_count % 5 == 0:
                annotated_frame, prediction = self.detect_and_classify(frame)
            else:
                annotated_frame = frame
            
            # Display frame
            cv2.imshow('Traffic Sign Detection', annotated_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save current frame
                filename = f"captured_frame_{frame_count}.jpg"
                cv2.imwrite(filename, annotated_frame)
                print(f"Frame saved as {filename}")
            
            frame_count += 1
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("Detection stopped.")
    
    def run_video_detection(self, video_path, output_path=None):
        """
        Run detection on video file
        
        Args:
            video_path: Path to input video file
            output_path: Path to save output video (optional)
        """
        # Open video file
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Error: Could not open video file {video_path}")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Setup video writer if output path is provided
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        print(f"Processing video: {video_path}")
        print(f"FPS: {fps}, Resolution: {width}x{height}")
        
        frame_count = 0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process every 3rd frame to improve performance
            if frame_count % 3 == 0:
                annotated_frame, prediction = self.detect_and_classify(frame)
            else:
                annotated_frame = frame
            
            # Write frame to output video
            if output_path:
                out.write(annotated_frame)
            
            # Display progress
            if frame_count % 30 == 0:
                progress = (frame_count / total_frames) * 100
                print(f"Progress: {progress:.1f}% ({frame_count}/{total_frames})")
            
            frame_count += 1
        
        # Cleanup
        cap.release()
        if output_path:
            out.release()
            print(f"Output video saved as {output_path}")
        
        print("Video processing completed.")


def test_single_image(model_path, image_path, class_names=CLASS_NAMES):
    """
    Test detection on a single image
    
    Args:
        model_path: Path to the trained model
        image_path: Path to the test image
        class_names: List of class names
    """
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image {image_path}")
        return
    
    # Create detector
    detector = TrafficSignDetector(model_path, class_names)
    
    # Detect and classify
    annotated_image, prediction = detector.detect_and_classify(image)
    
    # Display results
    predicted_class, confidence, class_name = prediction
    print(f"Predicted Class: {predicted_class}")
    print(f"Class Name: {class_name}")
    print(f"Confidence: {confidence:.4f}")
    
    # Display image
    cv2.imshow('Traffic Sign Detection', annotated_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def create_demo_video(model_path, output_path="demo_output.avi"):
    """
    Create a demo video with traffic sign detection
    
    Args:
        model_path: Path to the trained model
        output_path: Path to save the demo video
    """
    # Create detector
    detector = TrafficSignDetector(model_path)
    
    # Run webcam detection and save to video
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    # Get camera properties
    fps = 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print("Creating demo video... Press 'q' to stop recording")
    
    frame_count = 0
    max_frames = 300  # 10 seconds at 30 FPS
    
    while frame_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect and classify
        annotated_frame, _ = detector.detect_and_classify(frame)
        
        # Write frame
        out.write(annotated_frame)
        
        # Display frame
        cv2.imshow('Demo Recording', annotated_frame)
        
        # Check for quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        frame_count += 1
    
    # Cleanup
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    print(f"Demo video saved as {output_path}")


if __name__ == "__main__":
    # Example usage
    model_path = "models/cnn_model_best.h5"
    
    if os.path.exists(model_path):
        print("Testing real-time detection...")
        detector = TrafficSignDetector(model_path)
        detector.run_webcam_detection()
    else:
        print(f"Model file {model_path} not found. Please train a model first.")
