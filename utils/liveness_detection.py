"""
Liveness Detection Module
Detects if a face is from a live person or a photo/video (anti-spoofing)
"""
import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging
import mediapipe as mp
from collections import deque
import time

logger = logging.getLogger(__name__)

class LivenessDetector:
    """Advanced liveness detection system"""
    
    def __init__(self):
        # Initialize MediaPipe
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Blink detection parameters
        self.EAR_THRESHOLD = 0.25  # Eye Aspect Ratio threshold
        self.BLINK_CONSECUTIVE_FRAMES = 3
        self.blink_counter = 0
        self.total_blinks = 0
        self.ear_history = deque(maxlen=10)
        
        # Movement detection
        self.face_positions = deque(maxlen=10)
        self.movement_threshold = 5.0
        
        # Texture analysis
        self.texture_analyzer = TextureAnalyzer()
        
        # Lighting analysis
        self.lighting_analyzer = LightingAnalyzer()
        
        # Active liveness challenges
        self.current_challenge = None
        self.challenge_start_time = None
        self.challenge_timeout = 10.0  # seconds
    
    def detect_liveness(self, image: np.ndarray, sequence_id: Optional[str] = None) -> Dict:
        """
        Comprehensive liveness detection
        
        Args:
            image: Input image (RGB format)
            sequence_id: Optional sequence ID for multi-frame analysis
            
        Returns:
            Dict with liveness detection results
        """
        try:
            results = {
                'is_live': False,
                'confidence': 0.0,
                'details': {},
                'timestamp': time.time()
            }
            
            # Convert to RGB for MediaPipe
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if len(image.shape) == 3 else image
            
            # Get face landmarks
            mp_results = self.face_mesh.process(rgb_image)
            
            if not mp_results.multi_face_landmarks:
                results['details']['error'] = 'No face detected'
                return results
            
            face_landmarks = mp_results.multi_face_landmarks[0]
            
            # 1. Blink detection
            blink_score = self._detect_blinks(face_landmarks, image.shape)
            
            # 2. Head movement detection
            movement_score = self._detect_head_movement(face_landmarks, image.shape)
            
            # 3. Texture analysis (detect printed photos)
            texture_score = self.texture_analyzer.analyze_texture(image)
            
            # 4. Lighting analysis (detect screen reflections)
            lighting_score = self.lighting_analyzer.analyze_lighting(image)
            
            # 5. 3D structure analysis
            depth_score = self._analyze_3d_structure(face_landmarks, image.shape)
            
            # 6. Color analysis
            color_score = self._analyze_color_distribution(image)
            
            # Combine all scores
            scores = {
                'blink_score': blink_score,
                'movement_score': movement_score,
                'texture_score': texture_score,
                'lighting_score': lighting_score,
                'depth_score': depth_score,
                'color_score': color_score
            }
            
            # Calculate overall liveness score
            overall_score = self._calculate_liveness_score(scores)
            
            results['confidence'] = overall_score
            results['is_live'] = overall_score >= 0.7
            results['details'] = scores
            results['details']['blink_count'] = self.total_blinks
            
            return results
            
        except Exception as e:
            logger.error(f"Error in liveness detection: {str(e)}")
            return {
                'is_live': False,
                'confidence': 0.0,
                'details': {'error': str(e)},
                'timestamp': time.time()
            }
    
    def _detect_blinks(self, face_landmarks, image_shape) -> float:
        """Detect eye blinks using Eye Aspect Ratio (EAR)"""
        try:
            # Get eye landmarks (MediaPipe 468 landmarks)
            left_eye_indices = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
            right_eye_indices = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
            
            # Extract eye coordinates
            h, w = image_shape[:2]
            
            left_eye_points = []
            right_eye_points = []
            
            for idx in left_eye_indices[:6]:  # Use first 6 points for EAR calculation
                landmark = face_landmarks.landmark[idx]
                left_eye_points.append([landmark.x * w, landmark.y * h])
            
            for idx in right_eye_indices[:6]:
                landmark = face_landmarks.landmark[idx]
                right_eye_points.append([landmark.x * w, landmark.y * h])
            
            # Calculate EAR for both eyes
            left_ear = self._calculate_ear(left_eye_points)
            right_ear = self._calculate_ear(right_eye_points)
            
            # Average EAR
            ear = (left_ear + right_ear) / 2.0
            self.ear_history.append(ear)
            
            # Detect blink
            if ear < self.EAR_THRESHOLD:
                self.blink_counter += 1
            else:
                if self.blink_counter >= self.BLINK_CONSECUTIVE_FRAMES:
                    self.total_blinks += 1
                self.blink_counter = 0
            
            # Calculate blink score based on natural blink rate
            # Normal blink rate: 15-20 blinks per minute
            if len(self.ear_history) >= 5:
                ear_variance = np.var(list(self.ear_history))
                blink_score = min(1.0, ear_variance * 50)  # Scale variance
            else:
                blink_score = 0.3  # Default score for insufficient data
            
            return float(blink_score)
            
        except Exception as e:
            logger.warning(f"Error in blink detection: {str(e)}")
            return 0.0
    
    def _calculate_ear(self, eye_points) -> float:
        """Calculate Eye Aspect Ratio"""
        if len(eye_points) < 6:
            return 0.0
        
        # Convert to numpy array
        points = np.array(eye_points)
        
        # Calculate distances
        # Vertical distances
        A = np.linalg.norm(points[1] - points[5])
        B = np.linalg.norm(points[2] - points[4])
        
        # Horizontal distance
        C = np.linalg.norm(points[0] - points[3])
        
        # EAR formula
        ear = (A + B) / (2.0 * C)
        return ear
    
    def _detect_head_movement(self, face_landmarks, image_shape) -> float:
        """Detect head movement patterns"""
        try:
            h, w = image_shape[:2]
            
            # Get face center using nose tip
            nose_tip = face_landmarks.landmark[1]  # Nose tip landmark
            face_center = [nose_tip.x * w, nose_tip.y * h]
            
            self.face_positions.append(face_center)
            
            if len(self.face_positions) < 3:
                return 0.3  # Not enough data
            
            # Calculate movement variance
            positions = np.array(list(self.face_positions))
            movement_variance = np.var(positions, axis=0)
            total_movement = np.sum(movement_variance)
            
            # Normalize movement score
            movement_score = min(1.0, total_movement / 100.0)
            
            return float(movement_score)
            
        except Exception as e:
            logger.warning(f"Error in movement detection: {str(e)}")
            return 0.0
    
    def _analyze_3d_structure(self, face_landmarks, image_shape) -> float:
        """Analyze 3D facial structure (depth estimation)"""
        try:
            h, w = image_shape[:2]
            
            # Get key facial points for 3D analysis
            nose_tip = face_landmarks.landmark[1]
            left_cheek = face_landmarks.landmark[234]
            right_cheek = face_landmarks.landmark[454]
            chin = face_landmarks.landmark[18]
            forehead = face_landmarks.landmark[10]
            
            # Convert to pixel coordinates
            points_3d = []
            for landmark in [nose_tip, left_cheek, right_cheek, chin, forehead]:
                points_3d.append([
                    landmark.x * w,
                    landmark.y * h,
                    landmark.z * w  # Z coordinate (depth)
                ])
            
            points_3d = np.array(points_3d)
            
            # Calculate depth variance (3D faces have more depth variation)
            depth_variance = np.var(points_3d[:, 2])
            
            # Normalize depth score
            depth_score = min(1.0, depth_variance / 10.0)
            
            return float(depth_score)
            
        except Exception as e:
            logger.warning(f"Error in 3D analysis: {str(e)}")
            return 0.5
    
    def _analyze_color_distribution(self, image: np.ndarray) -> float:
        """Analyze color distribution to detect printed photos"""
        try:
            # Convert to different color spaces
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            
            # Calculate color variance in different channels
            hsv_variance = np.var(hsv.reshape(-1, 3), axis=0)
            lab_variance = np.var(lab.reshape(-1, 3), axis=0)
            
            # Real faces have more color variation than printed photos
            total_variance = np.sum(hsv_variance) + np.sum(lab_variance)
            
            # Normalize score
            color_score = min(1.0, total_variance / 10000.0)
            
            return float(color_score)
            
        except Exception as e:
            logger.warning(f"Error in color analysis: {str(e)}")
            return 0.5
    
    def _calculate_liveness_score(self, scores: Dict) -> float:
        """Calculate overall liveness score from individual scores"""
        # Weight different components
        weights = {
            'blink_score': 0.25,
            'movement_score': 0.20,
            'texture_score': 0.20,
            'lighting_score': 0.15,
            'depth_score': 0.15,
            'color_score': 0.05
        }
        
        total_score = 0.0
        total_weight = 0.0
        
        for score_name, weight in weights.items():
            if score_name in scores:
                total_score += scores[score_name] * weight
                total_weight += weight
        
        if total_weight > 0:
            return total_score / total_weight
        else:
            return 0.0
    
    def reset_detection_state(self):
        """Reset detection state for new session"""
        self.blink_counter = 0
        self.total_blinks = 0
        self.ear_history.clear()
        self.face_positions.clear()
        self.current_challenge = None
        self.challenge_start_time = None

class TextureAnalyzer:
    """Analyzes image texture to detect printed photos"""
    
    def analyze_texture(self, image: np.ndarray) -> float:
        """Analyze texture patterns"""
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            
            # Calculate Local Binary Pattern (LBP)
            from skimage.feature import local_binary_pattern
            
            radius = 3
            n_points = 8 * radius
            lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
            
            # Calculate LBP histogram
            hist, _ = np.histogram(lbp.ravel(), bins=n_points + 2, range=(0, n_points + 2))
            hist = hist.astype(float)
            hist /= (hist.sum() + 1e-7)
            
            # Real faces have more uniform LBP distribution than printed photos
            entropy = -np.sum(hist * np.log(hist + 1e-7))
            
            # Normalize entropy score
            texture_score = min(1.0, entropy / 3.0)
            
            return float(texture_score)
            
        except Exception as e:
            logger.warning(f"Error in texture analysis: {str(e)}")
            return 0.5

class LightingAnalyzer:
    """Analyzes lighting patterns to detect screen reflections"""
    
    def analyze_lighting(self, image: np.ndarray) -> float:
        """Analyze lighting consistency"""
        try:
            # Convert to HSV for better lighting analysis
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            v_channel = hsv[:, :, 2]  # Value channel
            
            # Divide image into regions and analyze lighting consistency
            h, w = v_channel.shape
            regions = [
                v_channel[:h//2, :w//2],      # Top-left
                v_channel[:h//2, w//2:],      # Top-right
                v_channel[h//2:, :w//2],      # Bottom-left
                v_channel[h//2:, w//2:]       # Bottom-right
            ]
            
            # Calculate mean brightness for each region
            region_means = [np.mean(region) for region in regions]
            
            # Real faces have more consistent lighting than screens
            lighting_variance = np.var(region_means)
            
            # Lower variance = more consistent lighting = higher score
            lighting_score = max(0.0, 1.0 - (lighting_variance / 1000.0))
            
            return float(lighting_score)
            
        except Exception as e:
            logger.warning(f"Error in lighting analysis: {str(e)}")
            return 0.5

class ActiveLivenessDetector:
    """Active liveness detection with user challenges"""
    
    def __init__(self):
        self.challenges = [
            "blink_twice",
            "turn_head_left",
            "turn_head_right",
            "smile",
            "open_mouth"
        ]
        self.current_challenge = None
        self.challenge_start_time = None
        self.challenge_success = False
    
    def start_challenge(self) -> str:
        """Start a random liveness challenge"""
        import random
        self.current_challenge = random.choice(self.challenges)
        self.challenge_start_time = time.time()
        self.challenge_success = False
        return self.current_challenge
    
    def check_challenge_completion(self, image: np.ndarray, face_landmarks) -> Dict:
        """Check if current challenge is completed"""
        if not self.current_challenge:
            return {'completed': False, 'message': 'No active challenge'}
        
        if time.time() - self.challenge_start_time > 10.0:  # 10 second timeout
            return {'completed': False, 'message': 'Challenge timeout'}
        
        success = False
        message = ""
        
        if self.current_challenge == "blink_twice":
            # Implementation for blink detection
            success, message = self._check_blink_challenge()
        elif self.current_challenge == "turn_head_left":
            success, message = self._check_head_turn_challenge(face_landmarks, "left")
        elif self.current_challenge == "turn_head_right":
            success, message = self._check_head_turn_challenge(face_landmarks, "right")
        elif self.current_challenge == "smile":
            success, message = self._check_smile_challenge(face_landmarks)
        elif self.current_challenge == "open_mouth":
            success, message = self._check_mouth_open_challenge(face_landmarks)
        
        if success:
            self.challenge_success = True
            self.current_challenge = None
        
        return {
            'completed': success,
            'message': message,
            'challenge': self.current_challenge
        }
    
    def _check_blink_challenge(self) -> Tuple[bool, str]:
        """Check if user blinked twice"""
        # This would need to be integrated with the main blink detector
        # For now, return a simple implementation
        return False, "Blink detection in progress..."
    
    def _check_head_turn_challenge(self, face_landmarks, direction: str) -> Tuple[bool, str]:
        """Check if user turned head in specified direction"""
        # Simplified head turn detection
        # In real implementation, you'd track nose position relative to face center
        return False, f"Turn head {direction}..."
    
    def _check_smile_challenge(self, face_landmarks) -> Tuple[bool, str]:
        """Check if user is smiling"""
        # Simplified smile detection using mouth landmarks
        return False, "Please smile..."
    
    def _check_mouth_open_challenge(self, face_landmarks) -> Tuple[bool, str]:
        """Check if user opened mouth"""
        # Simplified mouth open detection
        return False, "Please open your mouth..."

# Global instances
liveness_detector = LivenessDetector()
active_liveness_detector = ActiveLivenessDetector() 