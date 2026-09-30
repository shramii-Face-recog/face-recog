"""
Advanced Face Recognition Models
Supports InsightFace, FaceNet, and other state-of-the-art models
"""
import cv2
import numpy as np
from typing import Optional, List, Dict, Tuple
import logging
import os
import onnx
import onnxruntime as ort
from config import config, FaceRecognitionModel

logger = logging.getLogger(__name__)

# InsightFace import with fallback
try:
    import insightface
    INSIGHTFACE_AVAILABLE = True
except ImportError:
    INSIGHTFACE_AVAILABLE = False
    logger.warning("InsightFace library not available")

class AdvancedFaceRecognitionModel:
    """Advanced face recognition model manager"""
    
    def __init__(self):
        self.models = {}
        self.current_model = None
        self.model_configs = {
            FaceRecognitionModel.INSIGHTFACE_ARCFACE: {
                'embedding_size': 512,
                'input_size': (112, 112),
                'threshold': 0.4
            },
            FaceRecognitionModel.INSIGHTFACE_COSFACE: {
                'embedding_size': 512,
                'input_size': (112, 112),
                'threshold': 0.35
            },
            FaceRecognitionModel.FACENET: {
                'embedding_size': 512,
                'input_size': (160, 160),
                'threshold': 0.4
            }
        }
        
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize available models"""
        logger.info("Initializing face recognition models...")
        
        # Initialize primary model
        primary_success = self._load_model(config.model.primary_model)
        
        if not primary_success:
            logger.warning(f"Failed to load primary model: {config.model.primary_model}")
            # Try fallback model
            fallback_success = self._load_model(config.model.fallback_model)
            if fallback_success:
                logger.info(f"Using fallback model: {config.model.fallback_model}")
                self.current_model = config.model.fallback_model
            else:
                logger.error("Failed to load any face recognition model!")
        else:
            self.current_model = config.model.primary_model
            logger.info(f"Successfully loaded primary model: {config.model.primary_model}")
    
    def _load_model(self, model_type: FaceRecognitionModel) -> bool:
        """Load a specific model"""
        try:
            if model_type == FaceRecognitionModel.INSIGHTFACE_ARCFACE:
                return self._load_insightface_model('arcface')
            elif model_type == FaceRecognitionModel.INSIGHTFACE_COSFACE:
                return self._load_insightface_model('cosface')
            elif model_type == FaceRecognitionModel.FACENET:
                return self._load_facenet_model()
            else:
                logger.error(f"Unknown model type: {model_type}")
                return False
        except Exception as e:
            logger.error(f"Error loading model {model_type}: {str(e)}")
            return False
    
    def _load_insightface_model(self, variant: str = 'arcface') -> bool:
        """Load InsightFace model"""
        if not INSIGHTFACE_AVAILABLE:
            logger.warning("InsightFace library not available")
            return False
        
        try:
            model_name = 'buffalo_l'  # High accuracy model
            if variant == 'cosface':
                model_name = 'buffalo_s'  # Smaller, faster model
            
            # Initialize InsightFace app
            root_dir = config.model.insightface_model_path
            logger.info(f"Initializing InsightFace with name={model_name}, root={root_dir}")

            app = insightface.app.FaceAnalysis(
                name=model_name,
                root=root_dir,
                providers=['CPUExecutionProvider'] if not config.performance.use_gpu else ['CUDAExecutionProvider', 'CPUExecutionProvider']
            )
            
            # Prepare with default det_size
            det_size = (640, 640)
            app.prepare(ctx_id=0 if not config.performance.use_gpu else 0, det_size=det_size)
            logger.info(f"InsightFace prepared with det_size={det_size}")
            
            model_key = FaceRecognitionModel.INSIGHTFACE_ARCFACE if variant == 'arcface' else FaceRecognitionModel.INSIGHTFACE_COSFACE
            
            self.models[model_key] = {
                'type': 'insightface',
                'app': app,
                'variant': variant,
                'loaded': True
            }
            
            logger.info(f"Successfully loaded InsightFace {variant} model")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load InsightFace {variant} model: {str(e)}")
            return False
    
    def _load_facenet_model(self) -> bool:
        """Load FaceNet model"""
        try:
            # For now, we'll use a placeholder implementation
            # In production, you'd load the actual FaceNet model
            model_path = config.model.facenet_model_path
            
            if not os.path.exists(model_path):
                logger.warning(f"FaceNet model not found at {model_path}")
                return False
            
            # Load ONNX model if available
            try:
                session = ort.InferenceSession(model_path)
                
                self.models[FaceRecognitionModel.FACENET] = {
                    'type': 'facenet',
                    'session': session,
                    'loaded': True
                }
                
                logger.info("Successfully loaded FaceNet model")
                return True
            except:
                logger.warning("Could not load FaceNet ONNX model")
                return False
                
        except Exception as e:
            logger.error(f"Failed to load FaceNet model: {str(e)}")
            return False
    
    def extract_embedding(self, face_image: np.ndarray, model_type: Optional[FaceRecognitionModel] = None) -> Optional[np.ndarray]:
        """Extract face embedding using specified or current model"""
        if model_type is None:
            model_type = self.current_model
        
        if model_type not in self.models:
            logger.error(f"Model {model_type} not loaded")
            return None
        
        try:
            if model_type in [FaceRecognitionModel.INSIGHTFACE_ARCFACE, FaceRecognitionModel.INSIGHTFACE_COSFACE]:
                return self._extract_insightface_embedding(face_image, model_type)
            elif model_type == FaceRecognitionModel.FACENET:
                return self._extract_facenet_embedding(face_image)
            else:
                logger.error(f"Unknown model type for embedding extraction: {model_type}")
                return None
                
        except Exception as e:
            logger.error(f"Error extracting embedding with {model_type}: {str(e)}")
            return None
    
    def _extract_insightface_embedding(self, face_image: np.ndarray, model_type: FaceRecognitionModel) -> Optional[np.ndarray]:
        """Extract embedding using InsightFace with comprehensive logging"""
        if model_type not in self.models:
            logger.error(f"Model {model_type} not in loaded models")
            return None
        
        try:
            app = self.models[model_type]['app']
            
            # Validate input
            if face_image is None or face_image.size == 0:
                logger.error("Received None or empty image")
                return None
            
            h, w = face_image.shape[:2]
            logger.debug(f"InsightFace input: shape=({h}x{w}), dtype={face_image.dtype}, range=[{float(face_image.min()):.1f}, {float(face_image.max()):.1f}]")
            
            # Convert to BGR for InsightFace
            if len(face_image.shape) == 2:
                bgr_image = cv2.cvtColor(face_image, cv2.COLOR_GRAY2BGR)
                logger.debug("Converted grayscale to BGR")
            elif face_image.shape[2] == 4:
                bgr_image = cv2.cvtColor(face_image, cv2.COLOR_RGBA2BGR)
                logger.debug("Converted RGBA to BGR")
            else:
                bgr_image = cv2.cvtColor(face_image, cv2.COLOR_RGB2BGR)
            
            # Upscale ONLY if image is very small (helps detector)
            original_size = (h, w)
            if min(h, w) < 200:
                scale = 200.0 / float(min(h, w))
                new_w = int(w * scale)
                new_h = int(h * scale)
                bgr_image = cv2.resize(bgr_image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
                logger.info(f"Upscaled small image from {original_size} to {bgr_image.shape[:2]} for better detection")
            
            # Get faces with primary detector
            faces = app.get(bgr_image)
            logger.info(f"InsightFace detector found {len(faces)} face(s)")
            
            if not faces:
                # Log detailed failure info
                logger.warning(
                    f"No face detected - input_shape={bgr_image.shape}, "
                    f"dtype={bgr_image.dtype}, mean_brightness={float(bgr_image.mean()):.1f}, "
                    f"det_size=(640,640)"
                )
                return None
            
            # Return embedding of the first (largest) face
            face = faces[0]
            
            # Safely extract and log detection info
            try:
                det_score = getattr(face, 'det_score', None)
                bbox = getattr(face, 'bbox', None)
                det_score_str = f"{det_score:.3f}" if det_score is not None else "N/A"
                bbox_str = str(bbox.tolist() if hasattr(bbox, 'tolist') else bbox) if bbox is not None else "N/A"
                logger.info(f"Using face with det_score={det_score_str}, bbox={bbox_str}")
            except Exception as log_err:
                logger.debug(f"Could not log detection details: {log_err}")
            
            # Extract embedding
            embedding = face.normed_embedding
            logger.debug(f"Extracted embedding: shape={embedding.shape}, norm={float(np.linalg.norm(embedding)):.3f}")
            
            return embedding
            
        except Exception as e:
            logger.error(f"Error in InsightFace embedding extraction: {str(e)}", exc_info=True)
            return None
    
    def _extract_facenet_embedding(self, face_image: np.ndarray) -> Optional[np.ndarray]:
        """Extract embedding using FaceNet"""
        if FaceRecognitionModel.FACENET not in self.models:
            return None
        
        try:
            session = self.models[FaceRecognitionModel.FACENET]['session']
            
            # Preprocess image for FaceNet
            processed_image = self._preprocess_for_facenet(face_image)
            
            # Run inference
            input_name = session.get_inputs()[0].name
            output = session.run(None, {input_name: processed_image})
            
            embedding = output[0][0]  # Assuming single face
            
            # Normalize embedding
            embedding = embedding / np.linalg.norm(embedding)
            
            return embedding
            
        except Exception as e:
            logger.error(f"Error in FaceNet embedding extraction: {str(e)}")
            return None
    
    def _preprocess_for_facenet(self, face_image: np.ndarray) -> np.ndarray:
        """Preprocess image for FaceNet model"""
        # Resize to expected input size
        target_size = self.model_configs[FaceRecognitionModel.FACENET]['input_size']
        resized = cv2.resize(face_image, target_size)
        
        # Normalize to [-1, 1]
        normalized = (resized.astype(np.float32) - 127.5) / 128.0
        
        # Add batch dimension
        batch_input = np.expand_dims(normalized, axis=0)
        
        return batch_input
    
    def calculate_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray, model_type: Optional[FaceRecognitionModel] = None) -> float:
        """Calculate similarity between two embeddings"""
        if model_type is None:
            model_type = self.current_model
        
        try:
            # Use cosine similarity for deep learning models
            # Normalize embeddings
            norm1 = np.linalg.norm(embedding1)
            norm2 = np.linalg.norm(embedding2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            # Calculate cosine similarity
            similarity = np.dot(embedding1, embedding2) / (norm1 * norm2)
            
            # Ensure similarity is in [0, 1] range
            similarity = (similarity + 1) / 2
            
            return float(similarity)
                
        except Exception as e:
            logger.error(f"Error calculating similarity: {str(e)}")
            return 0.0
    
    def is_match(self, embedding1: np.ndarray, embedding2: np.ndarray, threshold: Optional[float] = None, model_type: Optional[FaceRecognitionModel] = None) -> bool:
        """Check if two embeddings match"""
        if model_type is None:
            model_type = self.current_model
        
        if threshold is None:
            threshold = self.model_configs[model_type]['threshold']
        
        similarity = self.calculate_similarity(embedding1, embedding2, model_type)
        return similarity >= threshold
    
    def get_embedding_size(self, model_type: Optional[FaceRecognitionModel] = None) -> int:
        """Get embedding size for specified model"""
        if model_type is None:
            model_type = self.current_model
        
        return self.model_configs[model_type]['embedding_size']
    
    def get_available_models(self) -> List[FaceRecognitionModel]:
        """Get list of available models"""
        return list(self.models.keys())
    
    def switch_model(self, model_type: FaceRecognitionModel) -> bool:
        """Switch to a different model"""
        if model_type in self.models:
            self.current_model = model_type
            logger.info(f"Switched to model: {model_type}")
            return True
        else:
            logger.error(f"Model {model_type} not available")
            return False
    
    def batch_extract_embeddings(self, face_images: List[np.ndarray], model_type: Optional[FaceRecognitionModel] = None) -> List[Optional[np.ndarray]]:
        """Extract embeddings for multiple faces"""
        embeddings = []
        
        for image in face_images:
            embedding = self.extract_embedding(image, model_type)
            embeddings.append(embedding)
        
        return embeddings
    
    def get_model_info(self) -> Dict:
        """Get information about loaded models"""
        info = {
            'current_model': self.current_model.value if self.current_model else None,
            'available_models': [model.value for model in self.models.keys()],
            'model_configs': {}
        }
        
        for model_type, config in self.model_configs.items():
            if model_type in self.models:
                info['model_configs'][model_type.value] = config
        
        return info

# Global instance
advanced_face_model = AdvancedFaceRecognitionModel() 