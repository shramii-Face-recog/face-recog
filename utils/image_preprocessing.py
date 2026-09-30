"""
Advanced Image Preprocessing Module
Handles face alignment, enhancement, and normalization for better recognition
"""
import cv2
import numpy as np
from typing import Tuple, Optional, List, Dict
import logging
from scipy.spatial.distance import cosine
from scipy.ndimage import uniform_filter

logger = logging.getLogger(__name__)

class ImagePreprocessor:
    """Advanced image preprocessing for face recognition"""
    
    def __init__(self):
        self.target_size = (112, 112)  # Standard face size for most models
        self.face_detector = None
        self._init_opencv_models()
    
    def _init_opencv_models(self):
        """Initialize OpenCV face detection models"""
        try:
            # Use OpenCV DNN face detector (more accurate than Haar cascades)
            self.face_detector = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            logger.info("OpenCV face detector initialized successfully")
        except Exception as e:
            logger.warning(f"Could not initialize face detector: {e}")
    
    def preprocess_image(self, image: np.ndarray, face_bbox: Optional[Tuple[int, int, int, int]] = None) -> Dict:
        """
        Comprehensive image preprocessing pipeline
        
        Args:
            image: Input image (RGB format)
            face_bbox: Optional face bounding box
            
        Returns:
            Dict containing processed image and metadata
        """
        try:
            original_image = image.copy()
            
            # Step 1: Basic image enhancement
            enhanced_image = self._enhance_image(image)
            
            # Step 2: Face detection if bbox not provided
            if face_bbox is None:
                faces = self._detect_faces(enhanced_image)
                if not faces:
                    return {
                        'success': False,
                        'message': 'No face detected',
                        'processed_image': enhanced_image
                    }
                face_bbox = faces[0]  # Use the first/largest face
            
            # Step 3: Extract and align face (simplified without dlib landmarks)
            aligned_face = self._simple_face_crop(enhanced_image, face_bbox)
            
            # Step 4: Normalize the aligned face
            normalized_face = self._normalize_face(aligned_face)
            
            # Step 5: Final enhancements
            final_image = self._apply_final_enhancements(normalized_face)
            
            return {
                'success': True,
                'processed_image': final_image,
                'original_image': original_image,
                'enhanced_image': enhanced_image,
                'aligned_face': aligned_face,
                'face_bbox': face_bbox,
                'preprocessing_applied': [
                    'image_enhancement',
                    'face_crop',
                    'normalization',
                    'final_enhancement'
                ]
            }
            
        except Exception as e:
            logger.error(f"Error in image preprocessing: {str(e)}")
            return {
                'success': False,
                'message': f'Preprocessing failed: {str(e)}',
                'processed_image': image
            }
    
    def _enhance_image(self, image: np.ndarray) -> np.ndarray:
        """Apply basic image enhancements"""
        enhanced = image.copy()
        
        # Convert to different color spaces for processing
        lab = cv2.cvtColor(enhanced, cv2.COLOR_RGB2LAB)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to L channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        
        # Convert back to RGB
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        # Apply gentle denoising
        enhanced = cv2.bilateralFilter(enhanced, 9, 75, 75)
        
        # Enhance edges slightly
        enhanced = self._enhance_edges(enhanced)
        
        return enhanced
    
    def _enhance_edges(self, image: np.ndarray, alpha: float = 0.1) -> np.ndarray:
        """Subtle edge enhancement"""
        # Convert to grayscale for edge detection
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Apply Laplacian filter for edges
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        
        # Convert back to 3 channels
        laplacian_3c = np.stack([laplacian] * 3, axis=-1)
        
        # Add edges to original image
        enhanced = image.astype(np.float64) + alpha * laplacian_3c
        enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)
        
        return enhanced
    
    def _detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect faces in image using OpenCV"""
        faces = []
        
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        if self.face_detector is not None:
            # Use OpenCV Haar cascades
            detected_faces = self.face_detector.detectMultiScale(
                gray, 
                scaleFactor=1.1, 
                minNeighbors=5,
                minSize=(30, 30)
            )
            faces = [(x, y, w, h) for (x, y, w, h) in detected_faces]
        
        # Sort by area (largest first)
        faces.sort(key=lambda f: f[2] * f[3], reverse=True)
        return faces
    
    def _simple_face_crop(self, image: np.ndarray, face_bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """Simple face crop and resize"""
        x, y, w, h = face_bbox
        
        # Add some padding
        padding = int(min(w, h) * 0.2)
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(image.shape[1] - x, w + 2 * padding)
        h = min(image.shape[0] - y, h + 2 * padding)
        
        # Crop face
        face_crop = image[y:y+h, x:x+w]
        
        # Resize to target size
        resized_face = cv2.resize(face_crop, self.target_size, interpolation=cv2.INTER_LINEAR)
        
        return resized_face
    
    def _normalize_face(self, face_image: np.ndarray) -> np.ndarray:
        """Normalize face image"""
        # Convert to float
        normalized = face_image.astype(np.float32)
        
        # Normalize to [0, 1]
        normalized = normalized / 255.0
        
        # Apply z-score normalization per channel
        for c in range(3):
            channel = normalized[:, :, c]
            mean = np.mean(channel)
            std = np.std(channel)
            if std > 0:
                normalized[:, :, c] = (channel - mean) / std
        
        # Convert back to [0, 255] range
        normalized = (normalized + 1) * 127.5
        normalized = np.clip(normalized, 0, 255).astype(np.uint8)
        
        return normalized
    
    def _apply_final_enhancements(self, face_image: np.ndarray) -> np.ndarray:
        """Apply final enhancements to the face image"""
        enhanced = face_image.copy()
        
        # Apply gentle sharpening
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]]) * 0.1
        enhanced = cv2.filter2D(enhanced, -1, kernel)
        
        # Ensure values are in valid range
        enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)
        
        return enhanced
    
    def batch_preprocess(self, images: List[np.ndarray], face_bboxes: Optional[List[Tuple[int, int, int, int]]] = None) -> List[Dict]:
        """Batch preprocessing for multiple images"""
        results = []
        
        if face_bboxes is None:
            face_bboxes = [None] * len(images)
        
        for i, (image, bbox) in enumerate(zip(images, face_bboxes)):
            try:
                result = self.preprocess_image(image, bbox)
                results.append(result)
            except Exception as e:
                logger.error(f"Error processing image {i}: {str(e)}")
                results.append({
                    'success': False,
                    'message': f'Processing failed: {str(e)}',
                    'processed_image': image
                })
        
        return results
    
    def create_face_chips(self, image: np.ndarray, num_jitters: int = 10) -> List[np.ndarray]:
        """Create multiple face chips with slight variations for robust encoding"""
        faces = self._detect_faces(image)
        if not faces:
            return []
        
        face_bbox = faces[0]
        base_result = self.preprocess_image(image, face_bbox)
        
        if not base_result['success']:
            return []
        
        chips = [base_result['processed_image']]
        
        # Create variations
        for _ in range(num_jitters - 1):
            # Apply slight random transformations
            variation = self._create_face_variation(base_result['processed_image'])
            chips.append(variation)
        
        return chips
    
    def _create_face_variation(self, face_image: np.ndarray) -> np.ndarray:
        """Create slight variation of face image"""
        # Random brightness adjustment
        brightness_delta = np.random.uniform(-10, 10)
        varied = cv2.convertScaleAbs(face_image, alpha=1.0, beta=brightness_delta)
        
        # Random slight rotation
        angle = np.random.uniform(-2, 2)
        center = (face_image.shape[1] // 2, face_image.shape[0] // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        varied = cv2.warpAffine(varied, rotation_matrix, (face_image.shape[1], face_image.shape[0]))
        
        # Random slight scale
        scale_factor = np.random.uniform(0.98, 1.02)
        new_size = (int(face_image.shape[1] * scale_factor), int(face_image.shape[0] * scale_factor))
        varied = cv2.resize(varied, new_size)
        varied = cv2.resize(varied, (face_image.shape[1], face_image.shape[0]))
        
        return varied

# Global instance
image_preprocessor = ImagePreprocessor()