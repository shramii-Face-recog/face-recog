"""
Advanced Face Quality Assessment Module
Evaluates face image quality for improved recognition accuracy
"""
import cv2
import numpy as np
from typing import Dict, Tuple, Optional
import logging
from scipy import ndimage
from skimage.feature import local_binary_pattern
from skimage.measure import shannon_entropy

logger = logging.getLogger(__name__)

class FaceQualityAssessment:
    """Comprehensive face quality assessment"""
    
    def __init__(self):
        self.min_blur_threshold = 100.0
        self.min_brightness = 50.0
        self.max_brightness = 200.0
        self.min_contrast = 30.0
        self.min_sharpness = 0.1
        
    def assess_quality(self, face_image: np.ndarray, face_bbox: Optional[Tuple[int, int, int, int]] = None) -> Dict:
        """
        Comprehensive quality assessment
        
        Args:
            face_image: Face image (RGB format)
            face_bbox: Face bounding box (x, y, width, height)
            
        Returns:
            Dict with quality metrics and overall score
        """
        try:
            # Convert to different color spaces for analysis
            gray = cv2.cvtColor(face_image, cv2.COLOR_RGB2GRAY)
            hsv = cv2.cvtColor(face_image, cv2.COLOR_RGB2HSV)
            
            # Extract face region if bbox provided
            if face_bbox:
                x, y, w, h = face_bbox
                gray_face = gray[y:y+h, x:x+w]
                face_region = face_image[y:y+h, x:x+w]
            else:
                gray_face = gray
                face_region = face_image
            
            quality_metrics = {
                # Basic metrics
                'blur_score': self._assess_blur(gray_face),
                'brightness_score': self._assess_brightness(gray_face),
                'contrast_score': self._assess_contrast(gray_face),
                'sharpness_score': self._assess_sharpness(gray_face),
                
                # Advanced metrics
                'noise_level': self._assess_noise(gray_face),
                'exposure_quality': self._assess_exposure(face_region),
                'symmetry_score': self._assess_symmetry(gray_face),
                'resolution_score': self._assess_resolution(gray_face),
                'color_balance': self._assess_color_balance(face_region),
                
                # Pose and angle metrics
                'pose_quality': self._assess_pose_quality(face_region),
                'eye_visibility': self._assess_eye_visibility(face_region),
                
                # Texture and detail metrics
                'texture_richness': self._assess_texture_richness(gray_face),
                'edge_density': self._assess_edge_density(gray_face),
            }
            
            # Calculate overall quality score
            overall_score = self._calculate_overall_score(quality_metrics)
            quality_metrics['overall_score'] = overall_score
            quality_metrics['quality_grade'] = self._get_quality_grade(overall_score)
            
            return quality_metrics
            
        except Exception as e:
            logger.error(f"Error in quality assessment: {str(e)}")
            return {
                'overall_score': 0.0,
                'quality_grade': 'POOR',
                'error': str(e)
            }
    
    def _assess_blur(self, gray_image: np.ndarray) -> float:
        """Assess image blur using Laplacian variance"""
        laplacian_var = cv2.Laplacian(gray_image, cv2.CV_64F).var()
        # Normalize to 0-1 scale
        blur_score = min(laplacian_var / self.min_blur_threshold, 1.0)
        return float(blur_score)
    
    def _assess_brightness(self, gray_image: np.ndarray) -> float:
        """Assess brightness level"""
        mean_brightness = np.mean(gray_image)
        if mean_brightness < self.min_brightness:
            score = mean_brightness / self.min_brightness
        elif mean_brightness > self.max_brightness:
            score = (255 - mean_brightness) / (255 - self.max_brightness)
        else:
            score = 1.0
        return max(0.0, min(1.0, score))
    
    def _assess_contrast(self, gray_image: np.ndarray) -> float:
        """Assess image contrast"""
        contrast = np.std(gray_image)
        contrast_score = min(contrast / self.min_contrast, 1.0)
        return float(contrast_score)
    
    def _assess_sharpness(self, gray_image: np.ndarray) -> float:
        """Assess image sharpness using gradient magnitude"""
        grad_x = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        sharpness = np.mean(gradient_magnitude)
        return min(sharpness / 50.0, 1.0)  # Normalize
    
    def _assess_noise(self, gray_image: np.ndarray) -> float:
        """Assess noise level using local standard deviation"""
        # Apply Gaussian blur and compute difference
        blurred = cv2.GaussianBlur(gray_image, (5, 5), 0)
        noise = np.std(gray_image.astype(float) - blurred.astype(float))
        # Lower noise is better, so invert the score
        noise_score = max(0.0, 1.0 - (noise / 20.0))
        return noise_score
    
    def _assess_exposure(self, face_image: np.ndarray) -> float:
        """Assess exposure quality"""
        # Convert to HSV and analyze V channel
        hsv = cv2.cvtColor(face_image, cv2.COLOR_RGB2HSV)
        v_channel = hsv[:, :, 2]
        
        # Check for over/under exposure
        overexposed = np.sum(v_channel > 240) / v_channel.size
        underexposed = np.sum(v_channel < 15) / v_channel.size
        
        exposure_score = 1.0 - (overexposed + underexposed)
        return max(0.0, exposure_score)
    
    def _assess_symmetry(self, gray_image: np.ndarray) -> float:
        """Assess face symmetry"""
        height, width = gray_image.shape
        left_half = gray_image[:, :width//2]
        right_half = cv2.flip(gray_image[:, width//2:], 1)
        
        # Resize to match if needed
        if left_half.shape != right_half.shape:
            min_width = min(left_half.shape[1], right_half.shape[1])
            left_half = left_half[:, :min_width]
            right_half = right_half[:, :min_width]
        
        # Calculate correlation
        correlation = cv2.matchTemplate(left_half, right_half, cv2.TM_CCOEFF_NORMED)[0, 0]
        return max(0.0, correlation)
    
    def _assess_resolution(self, gray_image: np.ndarray) -> float:
        """Assess image resolution adequacy"""
        height, width = gray_image.shape
        pixel_count = height * width
        
        # Minimum recommended resolution for face recognition
        min_pixels = 80 * 80  # 6400 pixels
        optimal_pixels = 112 * 112  # 12544 pixels
        
        if pixel_count >= optimal_pixels:
            return 1.0
        elif pixel_count >= min_pixels:
            return pixel_count / optimal_pixels
        else:
            return pixel_count / min_pixels * 0.5
    
    def _assess_color_balance(self, face_image: np.ndarray) -> float:
        """Assess color balance"""
        # Calculate mean values for each channel
        r_mean = np.mean(face_image[:, :, 0])
        g_mean = np.mean(face_image[:, :, 1])
        b_mean = np.mean(face_image[:, :, 2])
        
        # Calculate deviation from balanced color
        total_mean = (r_mean + g_mean + b_mean) / 3
        r_dev = abs(r_mean - total_mean) / total_mean
        g_dev = abs(g_mean - total_mean) / total_mean
        b_dev = abs(b_mean - total_mean) / total_mean
        
        avg_deviation = (r_dev + g_dev + b_dev) / 3
        balance_score = max(0.0, 1.0 - avg_deviation)
        return balance_score
    
    def _assess_pose_quality(self, face_image: np.ndarray) -> float:
        """Assess face pose quality (frontal vs profile)"""
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(face_image, cv2.COLOR_RGB2GRAY)
            
            # Simple pose assessment based on intensity distribution
            height, width = gray.shape
            left_half = gray[:, :width//2]
            right_half = gray[:, width//2:]
            
            left_intensity = np.mean(left_half)
            right_intensity = np.mean(right_half)
            
            # Calculate symmetry in intensity
            intensity_balance = 1.0 - abs(left_intensity - right_intensity) / max(left_intensity, right_intensity)
            return max(0.0, intensity_balance)
            
        except Exception:
            return 0.5  # Default moderate score
    
    def _assess_eye_visibility(self, face_image: np.ndarray) -> float:
        """Assess if eyes are visible and clear"""
        try:
            # This is a simplified eye visibility check
            # In production, you'd use a proper eye detection model
            gray = cv2.cvtColor(face_image, cv2.COLOR_RGB2GRAY)
            
            # Focus on upper half where eyes typically are
            height = gray.shape[0]
            eye_region = gray[:height//2, :]
            
            # Calculate variance in the eye region (higher variance suggests more detail/eyes)
            eye_variance = np.var(eye_region)
            eye_score = min(eye_variance / 500.0, 1.0)  # Normalize
            
            return eye_score
            
        except Exception:
            return 0.5
    
    def _assess_texture_richness(self, gray_image: np.ndarray) -> float:
        """Assess texture richness using Local Binary Patterns"""
        try:
            # Calculate LBP
            radius = 1
            n_points = 8 * radius
            lbp = local_binary_pattern(gray_image, n_points, radius, method='uniform')
            
            # Calculate histogram of LBP
            hist, _ = np.histogram(lbp.ravel(), bins=n_points + 2, range=(0, n_points + 2))
            hist = hist.astype(float)
            hist /= (hist.sum() + 1e-7)  # Normalize
            
            # Calculate entropy (higher entropy = more texture)
            texture_entropy = shannon_entropy(hist)
            texture_score = min(texture_entropy / 3.0, 1.0)  # Normalize
            
            return texture_score
            
        except Exception:
            return 0.5
    
    def _assess_edge_density(self, gray_image: np.ndarray) -> float:
        """Assess edge density"""
        try:
            # Apply Canny edge detection
            edges = cv2.Canny(gray_image, 50, 150)
            edge_density = np.sum(edges > 0) / edges.size
            
            # Normalize (typical good images have 5-15% edge pixels)
            edge_score = min(edge_density / 0.1, 1.0)
            return edge_score
            
        except Exception:
            return 0.5
    
    def _calculate_overall_score(self, metrics: Dict) -> float:
        """Calculate weighted overall quality score"""
        # Define weights for different metrics (sum should be 1.0)
        weights = {
            'blur_score': 0.20,
            'brightness_score': 0.15,
            'contrast_score': 0.15,
            'sharpness_score': 0.15,
            'noise_level': 0.10,
            'exposure_quality': 0.10,
            'symmetry_score': 0.05,
            'resolution_score': 0.05,
            'color_balance': 0.03,
            'pose_quality': 0.02,
        }
        
        overall_score = 0.0
        total_weight = 0.0
        
        for metric, weight in weights.items():
            if metric in metrics and isinstance(metrics[metric], (int, float)):
                overall_score += metrics[metric] * weight
                total_weight += weight
        
        # Normalize by actual total weight (in case some metrics failed)
        if total_weight > 0:
            overall_score /= total_weight
        
        return max(0.0, min(1.0, overall_score))
    
    def _get_quality_grade(self, score: float) -> str:
        """Convert quality score to grade"""
        if score >= 0.8:
            return "EXCELLENT"
        elif score >= 0.6:
            return "GOOD"
        elif score >= 0.4:
            return "FAIR"
        elif score >= 0.2:
            return "POOR"
        else:
            return "VERY_POOR"
    
    def is_quality_acceptable(self, quality_metrics: Dict, min_threshold: float = 0.4) -> bool:
        """Check if face quality is acceptable for recognition"""
        return quality_metrics.get('overall_score', 0.0) >= min_threshold

# Global instance
quality_assessor = FaceQualityAssessment() 