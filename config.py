"""
Enhanced Configuration for Advanced Face Recognition System
"""
import os
from typing import Dict, List, Optional
from dataclasses import dataclass
from enum import Enum

class FaceRecognitionModel(Enum):
    """Available face recognition models"""
    INSIGHTFACE_ARCFACE = "insightface_arcface"
    INSIGHTFACE_COSFACE = "insightface_cosface"
    FACENET = "facenet"

class VectorDatabaseType(Enum):
    """Available vector database types"""
    FAISS = "faiss"
    ANNOY = "annoy"
    MEMORY = "memory"

@dataclass
class ModelConfig:
    """Model configuration settings"""
    # Primary model
    primary_model: FaceRecognitionModel = FaceRecognitionModel.INSIGHTFACE_ARCFACE
    fallback_model: FaceRecognitionModel = FaceRecognitionModel.INSIGHTFACE_COSFACE
    
    # Model paths
    insightface_model_path: str = "models"  # Root directory, InsightFace appends model name
    facenet_model_path: str = "models/facenet_keras.h5"
    
    # Recognition thresholds
    recognition_threshold: float = 0.4
    high_confidence_threshold: float = 0.8
    low_confidence_threshold: float = 0.3
    
    # Quality thresholds
    min_face_quality: float = 0.5
    min_blur_threshold: float = 100.0
    min_brightness_threshold: float = 50.0
    max_brightness_threshold: float = 200.0

@dataclass
class DatabaseConfig:
    """Database configuration"""
    # MongoDB
    mongo_url: str = os.getenv("MONGO_URL", "mongodb+srv://shramii:Shramii123@shramii.g8bnwb6.mongodb.net/?appName=Shramii")
    mongo_db_name: str = "shramii"
    face_encodings_collection: str = "face_encodings_v2"
    
    # Redis
    redis_host: str = os.getenv("REDIS_HOST", "localhost")
    redis_port: int = int(os.getenv("REDIS_PORT", "6379"))
    redis_db: int = int(os.getenv("REDIS_DB", "0"))
    redis_password: Optional[str] = os.getenv("REDIS_PASSWORD")
    
    # Vector Database
    vector_db_type: VectorDatabaseType = VectorDatabaseType.FAISS
    vector_db_path: str = "vector_db"
    vector_dimension: int = 512  # InsightFace default
    faiss_index_type: str = "IndexFlatIP"  # Inner Product for cosine similarity

@dataclass
class ProcessingConfig:
    """Image processing configuration"""
    # Image constraints
    max_file_size: int = 10 * 1024 * 1024  # 10MB
    allowed_extensions: List[str] = None
    
    # Face detection
    min_face_size: int = 80
    max_face_size: int = 640
    face_detection_confidence: float = 0.5
    
    # Image preprocessing
    target_face_size: tuple = (112, 112)  # Standard for most models
    normalize_lighting: bool = True
    enhance_contrast: bool = True
    apply_histogram_equalization: bool = True
    
    # Face alignment
    align_faces: bool = True
    alignment_method: str = "similarity"  # or "affine"
    
    def __post_init__(self):
        if self.allowed_extensions is None:
            self.allowed_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

@dataclass
class SecurityConfig:
    """Security and anti-spoofing configuration"""
    # Liveness detection
    enable_liveness_detection: bool = True
    liveness_threshold: float = 0.7
    require_blink_detection: bool = True
    require_head_movement: bool = False
    
    # Anti-spoofing
    enable_anti_spoofing: bool = True
    anti_spoofing_threshold: float = 0.8
    check_image_authenticity: bool = True
    
    # Rate limiting
    max_requests_per_minute: int = 100
    max_failed_attempts: int = 5
    lockout_duration_minutes: int = 15

@dataclass
class PerformanceConfig:
    """Performance optimization configuration"""
    # Caching
    enable_redis_cache: bool = True
    cache_ttl_seconds: int = 3600  # 1 hour
    cache_face_encodings: bool = True
    
    # Batch processing
    enable_batch_processing: bool = True
    batch_size: int = 32
    max_concurrent_requests: int = 10
    
    # GPU settings
    use_gpu: bool = os.getenv("USE_GPU", "false").lower() == "true"
    gpu_memory_fraction: float = 0.5
    
    # Vector database
    vector_db_build_threads: int = 4
    vector_db_search_threads: int = 2

@dataclass
class StorageConfig:
    """Storage configuration for pending assets"""
    enable_s3_storage: bool = os.getenv("ENABLE_S3_STORAGE", "true").lower() == "true"
    s3_bucket_name: Optional[str] = os.getenv("S3_BUCKET_NAME", "shramii")
    s3_region_name: Optional[str] = os.getenv("S3_REGION", "ap-south-1")
    s3_access_key_id: Optional[str] = os.getenv("AWS_ACCESS_KEY_ID", "AKIATVFO3VA4R35SW25A")
    s3_secret_access_key: Optional[str] = os.getenv("AWS_SECRET_ACCESS_KEY", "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")
    s3_pending_prefix: str = os.getenv("S3_PENDING_PREFIX", "face-recog")
    s3_use_presigned_url: bool = os.getenv("S3_USE_PRESIGNED_URL", "false").lower() == "true"
    presigned_url_expiry_seconds: int = int(os.getenv("S3_PRESIGNED_EXPIRY", "86400"))

@dataclass
class LoggingConfig:
    """Logging configuration"""
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    log_file: str = "face_recognition.log"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    enable_performance_logging: bool = True
    enable_audit_logging: bool = True

class Config:
    """Main configuration class"""
    
    def __init__(self):
        self.model = ModelConfig()
        self.database = DatabaseConfig()
        self.processing = ProcessingConfig()
        self.security = SecurityConfig()
        self.performance = PerformanceConfig()
        self.logging = LoggingConfig()
        self.storage = StorageConfig()
        
        # Environment-specific overrides
        self._apply_environment_overrides()
    
    def _apply_environment_overrides(self):
        """Apply environment variable overrides"""
        # Model overrides
        if os.getenv("FACE_MODEL"):
            try:
                self.model.primary_model = FaceRecognitionModel(os.getenv("FACE_MODEL"))
            except ValueError:
                pass
        
        # Threshold overrides
        if os.getenv("RECOGNITION_THRESHOLD"):
            self.model.recognition_threshold = float(os.getenv("RECOGNITION_THRESHOLD"))
        
        # Performance overrides
        if os.getenv("ENABLE_GPU"):
            self.performance.use_gpu = os.getenv("ENABLE_GPU").lower() == "true"
        
        # Security overrides
        if os.getenv("ENABLE_LIVENESS"):
            self.security.enable_liveness_detection = os.getenv("ENABLE_LIVENESS").lower() == "true"
    
    def to_dict(self) -> Dict:
        """Convert config to dictionary"""
        return {
            "model": self.model.__dict__,
            "database": self.database.__dict__,
            "processing": self.processing.__dict__,
            "security": self.security.__dict__,
            "performance": self.performance.__dict__,
            "logging": self.logging.__dict__,
            "storage": self.storage.__dict__
        }

# Global configuration instance
config = Config() 