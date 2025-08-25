"""
Quick Test Script for Microexpression Analysis

A simplified version for testing the camera and basic functionality.
"""

import cv2
import numpy as np
import time
from datetime import datetime

def test_camera():
    """Test camera functionality"""
    print("Testing camera connection...")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open camera")
        return False
    
    print("Camera opened successfully!")
    print("Press 'q' to quit camera test")
    
    start_time = time.time()
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error reading frame")
            break
        
        frame_count += 1
        current_time = time.time()
        fps = frame_count / (current_time - start_time)
        
        # Add simple annotations
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Frame: {frame_count}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, "Press 'q' to quit", (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow('Camera Test', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print(f"Camera test completed. Processed {frame_count} frames at {fps:.1f} FPS")
    return True

def quick_satisfaction_demo():
    """Quick demo of satisfaction prediction without complex ML"""
    print("Starting Quick Satisfaction Demo...")
    print("This demo shows a simple satisfaction meter based on basic face detection")
    
    # Load face detector
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open camera")
        return
    
    print("Demo started. Press 'q' to quit")
    
    frame_count = 0
    satisfaction_history = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        # Simple satisfaction calculation based on face detection
        if len(faces) > 0:
            # Use face stability and size as basic satisfaction indicators
            face = faces[0]  # Use first detected face
            x, y, w, h = face
            
            # Draw face rectangle
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            
            # Simple satisfaction metric based on face size and position
            face_area = w * h
            frame_area = frame.shape[0] * frame.shape[1]
            face_ratio = face_area / frame_area
            
            # Calculate satisfaction (0-1) based on face being well-positioned
            satisfaction = min(1.0, face_ratio * 20)  # Normalize
            satisfaction = max(0.1, satisfaction)  # Minimum threshold
            
            # Add some randomness to simulate microexpression changes
            satisfaction += 0.1 * np.sin(frame_count * 0.1)
            satisfaction = max(0.0, min(1.0, satisfaction))
            
        else:
            satisfaction = 0.0
        
        satisfaction_history.append(satisfaction)
        if len(satisfaction_history) > 30:
            satisfaction_history.pop(0)
        
        # Draw satisfaction meter
        bar_width = 200
        bar_height = 20
        bar_x = 10
        bar_y = 30
        
        # Background
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (100, 100, 100), -1)
        
        # Satisfaction level
        fill_width = int(satisfaction * bar_width)
        if satisfaction < 0.3:
            color = (0, 0, 255)  # Red
        elif satisfaction < 0.7:
            color = (0, 255, 255)  # Yellow
        else:
            color = (0, 255, 0)  # Green
        
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_width, bar_y + bar_height), color, -1)
        
        # Text
        cv2.putText(frame, f"Satisfaction: {satisfaction:.2f}", (bar_x, bar_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Faces: {len(faces)}", (bar_x, bar_y + bar_height + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Average satisfaction
        if satisfaction_history:
            avg_satisfaction = np.mean(satisfaction_history)
            cv2.putText(frame, f"Avg: {avg_satisfaction:.2f}", (bar_x, bar_y + bar_height + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow('Quick Satisfaction Demo', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    if satisfaction_history:
        print(f"Demo completed. Average satisfaction: {np.mean(satisfaction_history):.3f}")

def main():
    """Main function for quick testing"""
    print("Microexpression Analysis - Quick Test")
    print("=" * 40)
    print("1. Camera Test")
    print("2. Quick Satisfaction Demo")
    print("3. Exit")
    
    while True:
        choice = input("\nEnter your choice (1-3): ").strip()
        
        if choice == '1':
            test_camera()
        elif choice == '2':
            quick_satisfaction_demo()
        elif choice == '3':
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please enter 1, 2, or 3.")

if __name__ == "__main__":
    main()
