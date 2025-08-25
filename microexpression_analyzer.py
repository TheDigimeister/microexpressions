"""
Facial Microexpression Analysis for Satisfaction Prediction

This script analyzes live camera feed to detect facial microexpressions
and predict satisfaction levels in real-time.
"""

import cv2
import numpy as np
import time
from datetime import datetime
import json
import os
from typing import Dict, List, Tuple, Optional
import threading
import queue

# Import required libraries for facial analysis
try:
    import mediapipe as mp
    import tensorflow as tf
    from sklearn.preprocessing import StandardScaler
    import pandas as pd
except ImportError as e:
    print(f"Missing required library: {e}")
    print("Please install required packages using: pip install -r requirements.txt")
    exit(1)


class FacialLandmarkExtractor:
    """Extract facial landmarks using MediaPipe"""
    
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Key facial landmark indices for microexpression analysis
        self.key_landmarks = {
            'left_eye': [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
            'right_eye': [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398],
            'eyebrows': [70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 124, 35, 31, 228, 229, 230, 231, 232, 233, 244, 245, 122, 6, 202, 214, 234],
            'mouth': [61, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308],
            'nose': [1, 2, 5, 6, 19, 20, 94, 125, 141, 235, 236, 237, 238, 239, 240, 241, 242],
            'jaw': [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323]
        }
    
    def extract_landmarks(self, image: np.ndarray) -> Optional[Dict]:
        """Extract facial landmarks from image"""
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_image)
        
        if not results.multi_face_landmarks:
            return None
        
        landmarks = results.multi_face_landmarks[0]
        h, w = image.shape[:2]
        
        # Convert normalized coordinates to pixel coordinates
        landmark_points = {}
        for region, indices in self.key_landmarks.items():
            points = []
            for idx in indices:
                if idx < len(landmarks.landmark):
                    x = int(landmarks.landmark[idx].x * w)
                    y = int(landmarks.landmark[idx].y * h)
                    points.append([x, y])
            landmark_points[region] = np.array(points)
        
        return landmark_points
    
    def calculate_distances(self, landmarks: Dict) -> np.ndarray:
        """Calculate key distances for microexpression analysis"""
        features = []
        
        if not landmarks:
            return np.array([])
        
        try:
            # Eye aspect ratios
            left_eye = landmarks.get('left_eye', [])
            right_eye = landmarks.get('right_eye', [])
            
            if len(left_eye) >= 6 and len(right_eye) >= 6:
                left_ear = self._eye_aspect_ratio(left_eye)
                right_ear = self._eye_aspect_ratio(right_eye)
                features.extend([left_ear, right_ear])
            
            # Mouth features
            mouth = landmarks.get('mouth', [])
            if len(mouth) >= 20:
                mouth_features = self._mouth_features(mouth)
                features.extend(mouth_features)
            
            # Eyebrow position
            eyebrows = landmarks.get('eyebrows', [])
            if len(eyebrows) >= 10:
                eyebrow_features = self._eyebrow_features(eyebrows)
                features.extend(eyebrow_features)
            
            # Symmetry features
            if len(left_eye) >= 6 and len(right_eye) >= 6:
                symmetry = self._facial_symmetry(landmarks)
                features.extend(symmetry)
            
        except Exception as e:
            print(f"Error calculating features: {e}")
            return np.array([])
        
        return np.array(features)
    
    def _eye_aspect_ratio(self, eye_points: np.ndarray) -> float:
        """Calculate eye aspect ratio"""
        if len(eye_points) < 6:
            return 0.0
        
        # Vertical eye landmarks
        A = np.linalg.norm(eye_points[1] - eye_points[5])
        B = np.linalg.norm(eye_points[2] - eye_points[4])
        # Horizontal eye landmark
        C = np.linalg.norm(eye_points[0] - eye_points[3])
        
        return (A + B) / (2.0 * C) if C > 0 else 0.0
    
    def _mouth_features(self, mouth_points: np.ndarray) -> List[float]:
        """Calculate mouth-related features with enhanced smile detection"""
        if len(mouth_points) < 20:
            return [0.0] * 6
        
        # Basic mouth dimensions
        mouth_width = np.linalg.norm(mouth_points[0] - mouth_points[6])
        mouth_height = np.linalg.norm(mouth_points[3] - mouth_points[9])
        
        # Mouth aspect ratio
        mouth_ratio = mouth_height / mouth_width if mouth_width > 0 else 0.0
        
        # Lip corner movements (key for smile detection)
        left_corner = mouth_points[0]
        right_corner = mouth_points[6]
        center_top = mouth_points[3]
        center_bottom = mouth_points[9]
        
        # Calculate mouth center
        mouth_center = (center_top + center_bottom) / 2
        
        # Corner distance from center
        corner_distance = np.linalg.norm(left_corner - right_corner)
        
        # Smile curvature detection
        # Calculate if corners are raised relative to center
        left_corner_height = left_corner[1] - mouth_center[1]
        right_corner_height = right_corner[1] - mouth_center[1]
        corner_elevation = -(left_corner_height + right_corner_height) / 2  # Negative because Y increases downward
        
        # Mouth curve analysis (approximate smile curve)
        mouth_curve = 0.0
        if len(mouth_points) >= 12:
            # Sample points along the mouth to detect curvature
            upper_lip_points = mouth_points[3:9] if len(mouth_points) > 9 else mouth_points[:6]
            if len(upper_lip_points) >= 3:
                # Fit a polynomial to detect curvature
                x_coords = [p[0] for p in upper_lip_points]
                y_coords = [p[1] for p in upper_lip_points]
                if len(set(x_coords)) > 2:  # Need distinct x coordinates
                    try:
                        # Fit second-order polynomial
                        coeffs = np.polyfit(x_coords, y_coords, 2)
                        mouth_curve = coeffs[0]  # Second-order coefficient indicates curvature
                    except:
                        mouth_curve = 0.0
        
        return [mouth_width, mouth_height, mouth_ratio, corner_distance, corner_elevation, mouth_curve]
    
    def _eyebrow_features(self, eyebrow_points: np.ndarray) -> List[float]:
        """Calculate eyebrow-related features"""
        if len(eyebrow_points) < 10:
            return [0.0] * 2
        
        # Eyebrow height variations
        left_eyebrow = eyebrow_points[:len(eyebrow_points)//2]
        right_eyebrow = eyebrow_points[len(eyebrow_points)//2:]
        
        left_height = np.std(left_eyebrow[:, 1]) if len(left_eyebrow) > 0 else 0.0
        right_height = np.std(right_eyebrow[:, 1]) if len(right_eyebrow) > 0 else 0.0
        
        return [left_height, right_height]
    
    def _facial_symmetry(self, landmarks: Dict) -> List[float]:
        """Calculate facial symmetry features"""
        try:
            left_eye = landmarks.get('left_eye', [])
            right_eye = landmarks.get('right_eye', [])
            
            if len(left_eye) == 0 or len(right_eye) == 0:
                return [0.0]
            
            left_center = np.mean(left_eye, axis=0)
            right_center = np.mean(right_eye, axis=0)
            
            # Calculate symmetry based on eye positions
            face_center = (left_center + right_center) / 2
            left_distance = np.linalg.norm(left_center - face_center)
            right_distance = np.linalg.norm(right_center - face_center)
            
            symmetry_ratio = min(left_distance, right_distance) / max(left_distance, right_distance) if max(left_distance, right_distance) > 0 else 1.0
            
            return [symmetry_ratio]
        except:
            return [0.0]


class SatisfactionPredictor:
    """Predict satisfaction levels from facial features"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_history = []
        self.satisfaction_history = []
        self.window_size = 30  # frames to consider for temporal analysis
        
        # Baseline feature values for normalization
        self.baseline_features = None
        self.baseline_established = False
        self.baseline_frames = 0
        self.calibration_period = 60  # frames to establish baseline
        
        # Initialize with updated satisfaction mapping - emphasize mouth and penalize easily
        self.satisfaction_weights = {
            'eye_openness': 0.20,        # Moderate weight for eye squinting
            'mouth_curvature': 0.40,     # Higher weight for mouth (most reliable)
            'eyebrow_position': 0.25,    # Higher weight for eyebrows (good negative indicator)
            'facial_symmetry': 0.10,     # Lower weight for symmetry
            'micro_movements': 0.05      # Lower weight for movements (can be noise)
        }
    
    def predict_satisfaction(self, features: np.ndarray) -> float:
        """Predict satisfaction level from facial features"""
        if len(features) == 0:
            return 0.5  # neutral satisfaction
        
        # Store features for temporal analysis
        self.feature_history.append(features)
        if len(self.feature_history) > self.window_size:
            self.feature_history.pop(0)
        
        # Establish baseline during initial frames
        if not self.baseline_established:
            self._update_baseline(features)
            if self.baseline_frames < self.calibration_period:
                return 0.4  # Return pessimistic baseline during calibration
        
        try:
            # Calculate satisfaction using improved algorithm
            satisfaction_score = self._calculate_enhanced_satisfaction(features)
            
            # Add temporal component if we have enough history
            if len(self.feature_history) >= 5:
                temporal_score = self._calculate_temporal_satisfaction()
                satisfaction_score = 0.5 * satisfaction_score + 0.5 * temporal_score  # Equal weighting
            
            # Apply more aggressive smoothing to reduce jitter
            if self.satisfaction_history:
                prev_score = self.satisfaction_history[-1]
                satisfaction_score = 0.6 * satisfaction_score + 0.4 * prev_score  # More smoothing
            
            # Apply stricter normalization - but soften the high-end compression
            if satisfaction_score > 0.65:
                # Make high satisfaction achievable but not too easy - softer compression
                satisfaction_score = 0.65 + (satisfaction_score - 0.65) * 0.7  # Increased from 0.5
            elif satisfaction_score < 0.4:
                # Make low satisfaction easier - expand lower range  
                satisfaction_score = satisfaction_score * 1.2
            
            # Final clamp to 0-1 range
            satisfaction_score = max(0.0, min(1.0, satisfaction_score))
            
            self.satisfaction_history.append(satisfaction_score)
            if len(self.satisfaction_history) > self.window_size:
                self.satisfaction_history.pop(0)
            
            return satisfaction_score
            
        except Exception as e:
            print(f"Error predicting satisfaction: {e}")
            return 0.5
    
    def _update_baseline(self, features: np.ndarray):
        """Update baseline features for normalization"""
        if self.baseline_features is None:
            self.baseline_features = features.copy()
        else:
            # Running average of baseline features
            alpha = 0.1
            self.baseline_features = (1 - alpha) * self.baseline_features + alpha * features
        
        self.baseline_frames += 1
        if self.baseline_frames >= self.calibration_period:
            self.baseline_established = True
            print(f"Baseline established after {self.baseline_frames} frames")
    
    def _calculate_enhanced_satisfaction(self, features: np.ndarray) -> float:
        """Enhanced satisfaction calculation with stricter high satisfaction and easier low satisfaction"""
        if len(features) < 8 or self.baseline_features is None:
            return 0.4  # baseline slightly below neutral (more pessimistic)
        
        score = 0.4  # Start with slightly pessimistic baseline
        negative_indicators = 0  # Count negative satisfaction indicators
        positive_indicators = 0  # Count positive satisfaction indicators
        
        try:
            # Eye analysis (features 0-1: left_ear, right_ear)
            if len(features) >= 2:
                left_ear = features[0]
                right_ear = features[1]
                avg_ear = (left_ear + right_ear) / 2
                baseline_ear = (self.baseline_features[0] + self.baseline_features[1]) / 2
                
                # Detect eye squinting (often associated with genuine smiles) - relaxed
                ear_ratio = avg_ear / baseline_ear if baseline_ear > 0 else 1.0
                if 0.65 <= ear_ratio <= 0.88:  # Moderate squinting - relaxed range
                    score += 0.12  # Increased bonus
                    positive_indicators += 1
                elif ear_ratio < 0.65:  # Strong squinting (big smile) - relaxed threshold
                    score += 0.18  # Increased from 0.15
                    positive_indicators += 2
                elif ear_ratio > 1.25:  # Wide eyes (surprise/interest) - relaxed threshold
                    score += 0.08  # Increased bonus
                    positive_indicators += 1
                elif ear_ratio > 1.5:  # Overly wide eyes (stress/fear)
                    score -= 0.1
                    negative_indicators += 1
            
            # Mouth analysis (features 2-7: width, height, ratio, corner_distance, corner_elevation, mouth_curve)
            if len(features) >= 8:
                mouth_width = features[2]
                mouth_height = features[3]
                mouth_ratio = features[4]
                corner_distance = features[5]
                corner_elevation = features[6]
                mouth_curve = features[7]
                
                baseline_width = self.baseline_features[2]
                baseline_height = self.baseline_features[3]
                baseline_elevation = self.baseline_features[6]
                baseline_curve = self.baseline_features[7]
                
                # Smile detection - moderately strict requirements
                width_ratio = mouth_width / baseline_width if baseline_width > 0 else 1.0
                if width_ratio > 1.15:  # Mouth moderately wider (relaxed from 1.2)
                    bonus = 0.18 * min(1.0, (width_ratio - 1.15) * 6)  # Increased bonus and relaxed scaling
                    score += bonus
                    positive_indicators += 1
                elif width_ratio < 0.9:  # Mouth narrower (potential frown)
                    score -= 0.15
                    negative_indicators += 2
                
                # Corner elevation (key smile indicator) - relaxed thresholds
                elevation_change = corner_elevation - baseline_elevation
                if elevation_change > 2.5:  # Corners raised significantly (relaxed from 3.0)
                    score += 0.25  # Increased from 0.2
                    positive_indicators += 2
                elif elevation_change > 1.2:  # Moderate corner raise (relaxed from 1.5)
                    score += 0.12  # Increased from 0.08
                    positive_indicators += 1
                elif elevation_change < -1.5:  # Corners lowered (frown)
                    score -= 0.25
                    negative_indicators += 3
                elif elevation_change < -0.5:  # Slight corner lowering
                    score -= 0.1
                    negative_indicators += 1
                
                # Mouth curvature (upward curve indicates smile) - relaxed
                curve_change = mouth_curve - baseline_curve
                if curve_change < -0.0015:  # Relaxed negative curve requirement (from -0.002)
                    bonus = 0.18 * min(1.0, abs(curve_change) * 600)  # Increased bonus and relaxed scaling
                    score += bonus
                    positive_indicators += 1
                elif curve_change > 0.001:  # Downward curve (frown)
                    score -= 0.2
                    negative_indicators += 2
                
                # Mouth openness - more nuanced
                height_ratio = mouth_height / baseline_height if baseline_height > 0 else 1.0
                if 1.5 <= height_ratio <= 2.5:  # Moderate opening (stricter range)
                    score += 0.05  # Reduced from 0.1
                    positive_indicators += 1
                elif height_ratio > 3.0:  # Large opening (laughter) - stricter
                    score += 0.1  # Reduced from 0.15
                    positive_indicators += 1
                elif height_ratio < 0.8:  # Tight-lipped (potentially negative)
                    score -= 0.1
                    negative_indicators += 1
            
            # Eyebrow analysis (features 8-9: left_height, right_height)
            if len(features) >= 10:
                left_eyebrow = features[8]
                right_eyebrow = features[9]
                
                baseline_left_eyebrow = self.baseline_features[8]
                baseline_right_eyebrow = self.baseline_features[9]
                
                # Eyebrow analysis - more nuanced
                left_ratio = left_eyebrow / baseline_left_eyebrow if baseline_left_eyebrow > 0 else 1.0
                right_ratio = right_eyebrow / baseline_right_eyebrow if baseline_right_eyebrow > 0 else 1.0
                avg_eyebrow_ratio = (left_ratio + right_ratio) / 2
                
                if avg_eyebrow_ratio > 1.3:  # Raised eyebrows (stricter from 1.2)
                    score += 0.05  # Reduced from 0.1
                    positive_indicators += 1
                elif avg_eyebrow_ratio < 0.7:  # Lowered eyebrows (frowning, stricter from 0.8)
                    score -= 0.2  # Increased penalty from 0.15
                    negative_indicators += 2
                elif avg_eyebrow_ratio < 0.85:  # Slightly lowered (mild concern)
                    score -= 0.08
                    negative_indicators += 1
            
            # Facial symmetry (last feature) - stricter requirements
            if len(features) >= 11:
                symmetry = features[-1]
                baseline_symmetry = self.baseline_features[-1]
                
                symmetry_ratio = symmetry / baseline_symmetry if baseline_symmetry > 0 else 1.0
                if symmetry_ratio > 1.1:  # Higher symmetry requirement (from 1.05)
                    score += 0.03  # Reduced from 0.05
                elif symmetry_ratio < 0.9:  # Asymmetry penalty (stricter from 0.95)
                    score -= 0.08  # Increased penalty from 0.05
                    negative_indicators += 1
            
            # Expression intensity analysis - penalize lack of expression
            total_change = 0
            for i in range(min(len(features), len(self.baseline_features))):
                if self.baseline_features[i] > 0:
                    change = abs(features[i] - self.baseline_features[i]) / self.baseline_features[i]
                    total_change += change
            
            # Penalize flat/unexpressive faces more
            if total_change < 0.05:  # Very little expression
                score -= 0.15  # Penalty for lack of expression
                negative_indicators += 2
            elif 0.05 <= total_change <= 0.15:  # Moderate changes indicate active expressions
                score += 0.05  # Reduced from 0.1
                positive_indicators += 1
            elif total_change > 0.8:  # Very large changes might be artifacts or stress
                score -= 0.1
                negative_indicators += 1
            
            # Apply satisfaction thresholds - relaxed requirements for high satisfaction
            # Require positive indicators for high satisfaction but make it more achievable
            if positive_indicators >= 3 and negative_indicators <= 1:
                # High satisfaction with good evidence - small bonus
                score += 0.05
            elif positive_indicators >= 2 and negative_indicators <= 2:
                # Moderate positive
                pass
            elif negative_indicators >= 2:
                # Amplify negative satisfaction
                score -= 0.1 * negative_indicators
            elif positive_indicators == 0 and negative_indicators == 0:
                # No clear expression - slightly negative
                score -= 0.05
            
        except Exception as e:
            print(f"Error in enhanced satisfaction calculation: {e}")
        
        return score
    
    def _calculate_temporal_satisfaction(self) -> float:
        """Calculate satisfaction based on temporal changes - stricter for high satisfaction"""
        if len(self.feature_history) < 5:
            return 0.4  # Slightly pessimistic baseline
        
        try:
            recent_features = np.array(self.feature_history[-5:])
            
            # Start with slightly pessimistic score
            score = 0.4
            positive_patterns = 0
            negative_patterns = 0
            
            # Look for positive patterns in mouth movement (smiling)
            if recent_features.shape[1] >= 8:
                mouth_widths = recent_features[:, 2]  # mouth width over time
                corner_elevations = recent_features[:, 6]  # corner elevation over time
                mouth_curves = recent_features[:, 7]  # mouth curvature over time
                
                # Mouth width trend (smile formation) - relaxed
                mouth_trend = np.polyfit(range(len(mouth_widths)), mouth_widths, 1)[0]
                if mouth_trend > 0.3:  # Relaxed requirement for width increase (from 0.5)
                    score += 0.18  # Increased from 0.15
                    positive_patterns += 1
                elif mouth_trend < -0.3:  # Mouth getting narrower (frown)
                    score -= 0.2
                    negative_patterns += 2
                
                # Corner elevation trend (most reliable smile indicator) - relaxed
                if len(corner_elevations) > 1:
                    elevation_trend = np.polyfit(range(len(corner_elevations)), corner_elevations, 1)[0]
                    if elevation_trend > 0.2:  # Relaxed requirement for corner rise (from 0.3)
                        score += 0.22  # Increased from 0.2
                        positive_patterns += 2
                    elif elevation_trend < -0.2:  # Corners dropping (frown forming)
                        score -= 0.25
                        negative_patterns += 3
                
                # Curvature trend (smile curve developing) - stricter
                if len(mouth_curves) > 1:
                    curve_trend = np.polyfit(range(len(mouth_curves)), mouth_curves, 1)[0]
                    if curve_trend < -0.0005:  # Much stricter requirement for positive curve
                        score += 0.1  # Reduced from 0.15
                        positive_patterns += 1
                    elif curve_trend > 0.0003:  # Curve becoming negative (frown)
                        score -= 0.15
                        negative_patterns += 2
                
                # Check for stability patterns
                mouth_std = np.std(mouth_widths)
                elevation_std = np.std(corner_elevations)
                
                # Sustained smile (stricter requirements)
                if mouth_std < np.mean(mouth_widths) * 0.05 and elevation_std < 0.5:  # Very stable
                    if np.mean(corner_elevations) > np.mean(corner_elevations[:2]) + 1.0:  # And elevated
                        score += 0.08  # Reduced from 0.1
                        positive_patterns += 1
                
                # Sustained negative expression
                if elevation_std < 0.5:  # Stable
                    if np.mean(corner_elevations) < np.mean(corner_elevations[:2]) - 0.5:  # And lowered
                        score -= 0.15
                        negative_patterns += 2
            
            # Eye squinting patterns (Duchenne smile indicator) - stricter
            if recent_features.shape[1] >= 2:
                eye_aspects = np.mean(recent_features[:, :2], axis=1)
                eye_trend = np.polyfit(range(len(eye_aspects)), eye_aspects, 1)[0]
                
                if eye_trend < -0.005:  # Much stricter requirement for eye squinting
                    score += 0.1  # Reduced from 0.15
                    positive_patterns += 1
                elif eye_trend > 0.008:  # Eyes opening wider (potential stress)
                    score -= 0.1
                    negative_patterns += 1
            
            # Movement consistency analysis
            feature_changes = np.diff(recent_features, axis=0)
            movement_intensity = np.mean(np.abs(feature_changes))
            
            if 0.005 <= movement_intensity <= 0.08:  # Natural, moderate movement (stricter)
                score += 0.05  # Reduced from 0.1
            elif movement_intensity > 0.2:  # Too much movement (stress/noise)
                score -= 0.15  # Increased penalty from 0.1
                negative_patterns += 1
            elif movement_intensity < 0.002:  # Too little movement (flat affect)
                score -= 0.1
                negative_patterns += 1
            
            # Apply pattern-based adjustments - more generous for positive patterns
            # High satisfaction requires multiple positive patterns but is more achievable
            if positive_patterns >= 2 and negative_patterns == 0:
                score += 0.08  # Increased bonus for multiple positive patterns
            elif negative_patterns >= 2:
                score -= 0.1 * negative_patterns  # Amplify negative patterns
            elif positive_patterns == 0 and negative_patterns == 0:
                score -= 0.05  # Penalty for no clear patterns
            
            return score
            
        except Exception as e:
            print(f"Error in temporal satisfaction calculation: {e}")
            return 0.4
    
    def _get_baseline_mouth_width(self) -> List[float]:
        """Get baseline mouth width measurements"""
        if not self.feature_history:
            return [20.0]  # default baseline
        
        mouth_widths = []
        for features in self.feature_history:
            if len(features) >= 3:
                mouth_widths.append(features[2])
        
        return mouth_widths if mouth_widths else [20.0]
    
    def get_satisfaction_trend(self) -> str:
        """Get the trend of satisfaction over time - updated for stricter scale"""
        if len(self.satisfaction_history) < 5:
            return "neutral"
        
        recent = self.satisfaction_history[-5:]
        if len(recent) < 2:
            return "neutral"
        
        trend = np.polyfit(range(len(recent)), recent, 1)[0]
        
        # More sensitive trend detection for the stricter scale
        if trend > 0.008:  # Smaller threshold for increasing (was 0.01)
            return "increasing"
        elif trend < -0.008:  # Smaller threshold for decreasing (was -0.01)
            return "decreasing"
        else:
            return "stable"


class MicroexpressionAnalyzer:
    """Main class for real-time microexpression analysis"""
    
    def __init__(self):
        self.landmark_extractor = FacialLandmarkExtractor()
        self.satisfaction_predictor = SatisfactionPredictor()
        self.cap = None
        self.is_running = False
        self.frame_count = 0
        
        # Results storage
        self.results = []
        self.results_queue = queue.Queue()
        
        # Display settings
        self.show_landmarks = True
        self.show_satisfaction = True
        
    def start_camera(self, camera_index: int = 0) -> bool:
        """Initialize camera capture"""
        try:
            self.cap = cv2.VideoCapture(camera_index)
            if not self.cap.isOpened():
                print(f"Error: Could not open camera {camera_index}")
                return False
            
            # Set camera properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            print("Camera initialized successfully")
            return True
            
        except Exception as e:
            print(f"Error initializing camera: {e}")
            return False
    
    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, float, Dict]:
        """Process a single frame for microexpression analysis"""
        self.frame_count += 1
        
        # Extract landmarks
        landmarks = self.landmark_extractor.extract_landmarks(frame)
        
        # Calculate features
        features = self.landmark_extractor.calculate_distances(landmarks)
        
        # Predict satisfaction
        satisfaction = self.satisfaction_predictor.predict_satisfaction(features)
        
        # Get trend
        trend = self.satisfaction_predictor.get_satisfaction_trend()
        
        # Create result
        result = {
            'timestamp': datetime.now().isoformat(),
            'frame_number': self.frame_count,
            'satisfaction_score': satisfaction,
            'satisfaction_trend': trend,
            'features_detected': len(features) > 0,
            'num_features': len(features),
            'features': features.tolist() if len(features) > 0 else []
        }
        
        # Store result
        self.results.append(result)
        self.results_queue.put(result)
        
        # Draw annotations on frame
        annotated_frame = self._annotate_frame(frame, landmarks, satisfaction, trend)
        
        return annotated_frame, satisfaction, result
    
    def _annotate_frame(self, frame: np.ndarray, landmarks: Dict, satisfaction: float, trend: str) -> np.ndarray:
        """Add annotations to the frame"""
        annotated_frame = frame.copy()
        
        # Draw landmarks if available
        if landmarks and self.show_landmarks:
            for region, points in landmarks.items():
                for point in points:
                    cv2.circle(annotated_frame, tuple(point.astype(int)), 1, (0, 255, 0), -1)
        
        # Draw satisfaction information
        if self.show_satisfaction:
            # Satisfaction bar
            bar_width = 200
            bar_height = 20
            bar_x = 10
            bar_y = 30
            
            # Background bar
            cv2.rectangle(annotated_frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (100, 100, 100), -1)
            
            # Satisfaction level bar
            fill_width = int(satisfaction * bar_width)
            color = self._get_satisfaction_color(satisfaction)
            cv2.rectangle(annotated_frame, (bar_x, bar_y), (bar_x + fill_width, bar_y + bar_height), color, -1)
            
            # Text annotations
            satisfaction_text = f"Satisfaction: {satisfaction:.2f}"
            cv2.putText(annotated_frame, satisfaction_text, (bar_x, bar_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            trend_text = f"Trend: {trend}"
            cv2.putText(annotated_frame, trend_text, (bar_x, bar_y + bar_height + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Frame counter
            frame_text = f"Frame: {self.frame_count}"
            cv2.putText(annotated_frame, frame_text, (bar_x, bar_y + bar_height + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        return annotated_frame
    
    def _get_satisfaction_color(self, satisfaction: float) -> Tuple[int, int, int]:
        """Get color based on satisfaction level - adjusted for more achievable green"""
        if satisfaction < 0.2:
            return (0, 0, 255)  # Red (very low satisfaction)
        elif satisfaction < 0.35:
            return (0, 100, 255)  # Orange-Red (low satisfaction)
        elif satisfaction < 0.5:
            return (0, 165, 255)  # Orange (below neutral)
        elif satisfaction < 0.65:
            return (0, 255, 255)  # Yellow (neutral to moderate)
        elif satisfaction < 0.75:  # Lowered from 0.8 to make green more accessible
            return (50, 255, 50)  # Light Green (good satisfaction)
        else:
            return (0, 255, 0)  # Green (high satisfaction - more achievable)
    
    def run_analysis(self, duration: Optional[int] = None, save_results: bool = True):
        """Run real-time microexpression analysis"""
        if not self.start_camera():
            return
        
        self.is_running = True
        start_time = time.time()
        
        print("Starting microexpression analysis. Press 'q' to quit.")
        print("Press 's' to toggle satisfaction display.")
        print("Press 'l' to toggle landmark display.")
        
        try:
            while self.is_running:
                ret, frame = self.cap.read()
                if not ret:
                    print("Error reading frame")
                    break
                
                # Process frame
                annotated_frame, satisfaction, result = self.process_frame(frame)
                
                # Display frame
                cv2.imshow('Microexpression Analysis', annotated_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    self.show_satisfaction = not self.show_satisfaction
                    print(f"Satisfaction display: {'ON' if self.show_satisfaction else 'OFF'}")
                elif key == ord('l'):
                    self.show_landmarks = not self.show_landmarks
                    print(f"Landmark display: {'ON' if self.show_landmarks else 'OFF'}")
                
                # Check duration limit
                if duration and (time.time() - start_time) > duration:
                    break
                
                # Print periodic updates with more detail
                if self.frame_count % 30 == 0:  # Every ~1 second at 30fps
                    feature_info = ""
                    if result['features'] and len(result['features']) >= 8:
                        features_list = result['features']
                        feature_info = f" (mouth_w:{features_list[2]:.2f}, corners:{features_list[6]:.2f}, curve:{features_list[7]:.4f})"
                    
                    print(f"Frame {self.frame_count}: Satisfaction = {satisfaction:.3f}, Trend = {result['satisfaction_trend']}{feature_info}")
                    
                    # Show baseline establishment progress
                    if not self.satisfaction_predictor.baseline_established:
                        print(f"  Establishing baseline... {self.satisfaction_predictor.baseline_frames}/{self.satisfaction_predictor.calibration_period}")
                    elif hasattr(self.satisfaction_predictor, 'baseline_features') and self.satisfaction_predictor.baseline_features is not None and len(self.satisfaction_predictor.baseline_features) >= 8:
                        baseline = self.satisfaction_predictor.baseline_features
                        print(f"  Baseline: mouth_w={baseline[2]:.2f}, corners={baseline[6]:.2f}")
                    else:
                        print("  Baseline not yet established")
                    
        except KeyboardInterrupt:
            print("\nAnalysis interrupted by user")
        except Exception as e:
            print(f"Error during analysis: {e}")
        finally:
            self.stop_analysis()
            
            if save_results:
                self.save_results()
    
    def stop_analysis(self):
        """Stop the analysis and clean up resources"""
        self.is_running = False
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        print("Analysis stopped and resources cleaned up")
    
    def save_results(self, filename: Optional[str] = None):
        """Save analysis results to file"""
        if not self.results:
            print("No results to save")
            return
        
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"satisfaction_analysis_{timestamp}.json"
        
        try:
            # Calculate summary statistics
            satisfactions = [r['satisfaction_score'] for r in self.results]
            summary = {
                'total_frames': len(self.results),
                'average_satisfaction': np.mean(satisfactions),
                'min_satisfaction': np.min(satisfactions),
                'max_satisfaction': np.max(satisfactions),
                'satisfaction_std': np.std(satisfactions),
                'analysis_duration': self.results[-1]['timestamp'] if self.results else None
            }
            
            # Prepare data for saving
            save_data = {
                'summary': summary,
                'detailed_results': self.results
            }
            
            # Save to JSON file
            with open(filename, 'w') as f:
                json.dump(save_data, f, indent=2)
            
            print(f"Results saved to {filename}")
            print(f"Summary: Avg satisfaction = {summary['average_satisfaction']:.3f}, "
                  f"Frames analyzed = {summary['total_frames']}")
            
        except Exception as e:
            print(f"Error saving results: {e}")


def main():
    """Main function to run the microexpression analyzer"""
    print("Facial Microexpression Analysis for Satisfaction Prediction")
    print("=" * 60)
    
    analyzer = MicroexpressionAnalyzer()
    
    try:
        # Run analysis (press 'q' to quit)
        analyzer.run_analysis(save_results=True)
        
    except Exception as e:
        print(f"Error in main execution: {e}")
    finally:
        analyzer.stop_analysis()


if __name__ == "__main__":
    main()
