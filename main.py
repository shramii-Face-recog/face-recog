from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import cv2
import numpy as np
from PIL import Image
import io
import base64
import os
import json
import logging
from datetime import datetime, timedelta
import uvicorn
from pymongo import MongoClient
import asyncio
import aiofiles
import time

# Import enhanced modules (with fallback if not available)
try:
    from config import config
    from utils.quality_assessment import quality_assessor
    from utils.image_preprocessing import image_preprocessor
    from utils.advanced_models import advanced_face_model
    from utils.vector_database import vector_db_manager
    from utils.cache_manager import cache_manager
    from utils.s3_manager import s3_manager
    ENHANCED_FEATURES_AVAILABLE = True
    logger_config = config.logging
except ImportError as e:
    ENHANCED_FEATURES_AVAILABLE = False
    logger_config = None
    print(f"Enhanced features not available: {e}")

# Configure logging
if ENHANCED_FEATURES_AVAILABLE and logger_config:
    logging.basicConfig(
        level=getattr(logging, logger_config.log_level),
        format=logger_config.log_format,
        handlers=[
            logging.FileHandler(logger_config.log_file),
            logging.StreamHandler()
        ]
    )
else:
    logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# FastAPI app initialization
app = FastAPI(
    title="Face Recognition Service",
    description="AI-powered face recognition service for employee verification",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer()

# MongoDB connection (Optional - for storing face encodings)
if ENHANCED_FEATURES_AVAILABLE:
    MONGO_URL = config.database.mongo_url
    MAX_FILE_SIZE = config.processing.max_file_size
    ALLOWED_EXTENSIONS = set(config.processing.allowed_extensions)
    FACE_RECOGNITION_TOLERANCE = config.model.recognition_threshold
else:
    MONGO_URL = os.getenv("MONGO_URL", "mongodb://localhost:27017/shramii")
    MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
    ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
    FACE_RECOGNITION_TOLERANCE = 0.6

mongo_client = MongoClient(
    MONGO_URL,
    serverSelectionTimeoutMS=30000,  # 30 second timeout
    connectTimeoutMS=20000,          # 20 second connection timeout
    socketTimeoutMS=20000,           # 20 second socket timeout
    maxPoolSize=10,
    retryWrites=True
)

if ENHANCED_FEATURES_AVAILABLE:
    db = mongo_client[config.database.mongo_db_name]
    face_encodings_collection = db[config.database.face_encodings_collection]
else:
    db = mongo_client.shramii  # Use the same database as shramikBE
    face_encodings_collection = db.face_encodings

UPLOAD_DIR = "uploads"

# Create necessary directories
os.makedirs(UPLOAD_DIR, exist_ok=True)
if ENHANCED_FEATURES_AVAILABLE:
    os.makedirs("models", exist_ok=True)
    os.makedirs("vector_db", exist_ok=True)

# Pydantic models
class FaceRecognitionRequest(BaseModel):
    employee_id: str = Field(..., description="Employee ID for verification")
    image_base64: Optional[str] = Field(None, description="Base64 encoded image")
    confidence_threshold: float = Field(0.4, ge=0.1, le=1.0, description="Recognition confidence threshold")
    enable_quality_check: bool = Field(True, description="Enable image quality assessment")
    use_advanced_model: bool = Field(True, description="Use advanced recognition model")
    target_employee_id: Optional[str] = Field(None, description="Target employee ID for proxy check-in")

class FaceEncodingRequest(BaseModel):
    employee_id: str = Field(..., description="Employee ID")
    name: str = Field(..., description="Employee name")
    image_base64: str = Field(..., description="Base64 encoded face image")
    department: Optional[str] = Field(None, description="Employee department")
    requested_by: Optional[str] = Field(None, description="User initiating the registration")
    enable_preprocessing: bool = Field(True, description="Enable advanced preprocessing")
    
class FaceRecognitionResponse(BaseModel):
    success: bool
    employee_id: Optional[str] = None
    name: Optional[str] = None
    confidence: Optional[float] = None
    message: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now())
    face_detected: bool = False
    multiple_faces: bool = False
    quality_score: Optional[float] = None
    quality_grade: Optional[str] = None
    model_used: Optional[str] = None
    processing_time_ms: Optional[float] = None
    is_proxy_checkin: bool = False

    class Config:
        protected_namespaces = ()  # Fix the pydantic warning

class FaceEncodingResponse(BaseModel):
    success: bool
    message: str
    employee_id: Optional[str] = None
    encoding_id: Optional[str] = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now())
    quality_metrics: Optional[Dict] = None
    preprocessing_applied: Optional[List[str]] = None
    status: Optional[str] = None

class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now())
    enhanced_features_available: bool
    mongodb_connected: bool
    advanced_models_loaded: Optional[List[str]] = None
    vector_database_status: Optional[Dict] = None
    cache_status: Optional[Dict] = None

class FaceApprovalActionRequest(BaseModel):
    employee_id: str = Field(..., description="Employee ID pending approval")
    approver_id: Optional[str] = Field(None, description="Approver identifier")
    comments: Optional[str] = Field(None, description="Approval or rejection comments")

class PendingFaceRegistration(BaseModel):
    employee_id: str
    name: str
    department: Optional[str] = None
    requested_by: Optional[str] = None
    requested_at: datetime
    quality_score: Optional[float] = None
    quality_grade: Optional[str] = None
    image_base64: Optional[str] = None
    status: str

class PendingFaceApprovalResponse(BaseModel):
    success: bool
    total_pending: int
    pending_faces: List[PendingFaceRegistration]

# Utility functions
def validate_image_file(file: UploadFile) -> bool:
    """Validate uploaded image file"""
    if not file.filename:
        return False
    
    file_ext = os.path.splitext(file.filename)[1].lower()
    return file_ext in ALLOWED_EXTENSIONS

def decode_base64_image(base64_string: str) -> np.ndarray:
    """Decode base64 string to numpy array image"""
    try:
        # Remove data URL prefix if present
        if "," in base64_string:
            base64_string = base64_string.split(",")[1]
        
        image_data = base64.b64decode(base64_string)
        image = Image.open(io.BytesIO(image_data))
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        return np.array(image)
    except Exception as e:
        logger.error(f"Error decoding base64 image: {str(e)}")
        raise HTTPException(status_code=400, detail="Invalid base64 image format")

def process_image_file(file_content: bytes) -> np.ndarray:
    """Process uploaded image file"""
    try:
        image = Image.open(io.BytesIO(file_content))
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        return np.array(image)
    except Exception as e:
        logger.error(f"Error processing image file: {str(e)}")
        raise HTTPException(status_code=400, detail="Invalid image file format")

def calculate_cosine_similarity(encoding1: np.ndarray, encoding2: np.ndarray) -> float:
    """Calculate cosine similarity between two face encodings"""
    try:
        # Normalize the vectors
        encoding1_norm = encoding1 / np.linalg.norm(encoding1)
        encoding2_norm = encoding2 / np.linalg.norm(encoding2)
        
        # Calculate cosine similarity
        similarity = np.dot(encoding1_norm, encoding2_norm)
        
        return float(similarity)
    except Exception as e:
        logger.warning(f"Error calculating cosine similarity: {str(e)}")
        return 0.0

def save_pending_image(employee_id: str, image: np.ndarray) -> Optional[str]:
    """Persist pending approval image locally and optionally in S3"""
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
    filename = f"{employee_id}_{timestamp}.jpg"
    path = os.path.join(UPLOAD_DIR, filename)

    try:
        pil_image = Image.fromarray(image)
        buffer = io.BytesIO()
        pil_image.save(buffer, format="JPEG", quality=90)
        image_bytes = buffer.getvalue()

        # Save locally for backup/debugging
        with open(path, "wb") as image_file:
            image_file.write(image_bytes)

        storage_reference = path
        if hasattr(config, "storage") and config.storage.enable_s3_storage:
            logger.info(f"Attempting S3 upload for {employee_id}: bucket={config.storage.s3_bucket_name}, enabled={s3_manager.enabled}")
            s3_key = f"{config.storage.s3_pending_prefix}/{employee_id}/{filename}"
            s3_uri = s3_manager.upload_image_bytes(image_bytes, s3_key)
            if s3_uri:
                logger.info(f"S3 upload successful for {employee_id}: {s3_uri}")
                storage_reference = s3_uri
            else:
                logger.warning(f"S3 upload failed for {employee_id}, using local path: {path}")
        else:
            logger.debug(f"S3 storage not enabled for {employee_id}, using local path: {path}")

        return storage_reference
    except Exception as e:
        logger.warning(f"Failed to save pending image for {employee_id}: {str(e)}")
        return None

def load_image_as_base64(image_path: Optional[str]) -> Optional[str]:
    """Return base64-encoded image if available"""
    if not image_path:
        return None

    if image_path.startswith("s3://"):
        if hasattr(config, "storage") and config.storage.enable_s3_storage:
            image_bytes = s3_manager.download_bytes(image_path)
            if image_bytes:
                encoded = base64.b64encode(image_bytes).decode("utf-8")
                return f"data:image/jpeg;base64,{encoded}"
        return None

    try:
        if not os.path.exists(image_path):
            return None
        with open(image_path, "rb") as image_file:
            encoded = base64.b64encode(image_file.read()).decode("utf-8")
            return f"data:image/jpeg;base64,{encoded}"
    except Exception as e:
        logger.warning(f"Failed to encode pending image {image_path}: {str(e)}")
        return None

def add_encoding_to_vector_and_cache(employee_id: str, encoding: np.ndarray, metadata: Dict):
    """Push encoding to vector DB and cache"""
    if not ENHANCED_FEATURES_AVAILABLE:
        return
    
    try:
        vector_db_manager.add_face_encoding(employee_id, encoding, metadata)
        logger.debug(f"Added encoding to vector DB for {employee_id}")
    except Exception as e:
        logger.warning(f"Failed to add encoding to vector DB for {employee_id}: {str(e)}")
    
    try:
        cache_manager.store_face_encoding(employee_id, encoding, metadata)
        logger.debug(f"Cached encoding for {employee_id}")
    except Exception as e:
        logger.warning(f"Failed to cache encoding for {employee_id}: {str(e)}")

def remove_encoding_from_vector_and_cache(employee_id: str):
    """Remove encoding artifacts when deactivating/replacing"""
    if not ENHANCED_FEATURES_AVAILABLE:
        return
    
    try:
        removed = vector_db_manager.remove_face_encoding(employee_id)
        if removed:
            vector_db_manager.save_database()
            logger.debug(f"Removed encoding from vector DB for {employee_id}")
    except Exception as e:
        logger.warning(f"Failed to remove encoding from vector DB for {employee_id}: {str(e)}")
    
    try:
        if cache_manager.redis_cache.enabled:
            cache_manager.redis_cache.invalidate_employee_cache(employee_id)
    except Exception as e:
        logger.warning(f"Failed to invalidate cache for {employee_id}: {str(e)}")

def extract_face_encoding(image: np.ndarray, enable_preprocessing: bool = True, enable_quality_check: bool = True) -> dict:
    """Extract face encoding from image with enhanced features and comprehensive error tracking"""
    start_time = time.time()
    
    try:
        # Enhanced version with preprocessing and quality assessment
        if ENHANCED_FEATURES_AVAILABLE and (enable_preprocessing or enable_quality_check):
            result = {
                'encoding': None,
                'face_detected': False,
                'multiple_faces': False,
                'quality_metrics': {},
                'preprocessing_applied': [],
                'processing_time_ms': 0,
                'model_used': None,
                'debug_info': {}
            }
            
            # Pre-flight checks
            if image is None or image.size == 0:
                result['debug_info']['error'] = 'Empty or None image received'
                logger.error("Empty or None image received")
                result['processing_time_ms'] = (time.time() - start_time) * 1000
                return result
            
            h, w = image.shape[:2]
            mean_brightness = float(image.mean())
            result['debug_info']['input_image'] = {
                'shape': f"{h}x{w}",
                'dtype': str(image.dtype),
                'brightness': round(mean_brightness, 2)
            }
            
            # Validate image quality upfront
            if h < 50 or w < 50:
                result['debug_info']['error'] = f'Image too small: {h}x{w} (minimum 50x50)'
                logger.error(f"Image too small for detection: {h}x{w}")
                result['processing_time_ms'] = (time.time() - start_time) * 1000
                return result
            
            if mean_brightness < 10:
                result['debug_info']['warning'] = 'Image too dark (may affect detection)'
                logger.warning(f"Image very dark: mean_brightness={mean_brightness:.1f}")
            elif mean_brightness > 245:
                result['debug_info']['warning'] = 'Image overexposed (may affect detection)'
                logger.warning(f"Image overexposed: mean_brightness={mean_brightness:.1f}")
            
            # Step 1: Image preprocessing (non-destructive, keep variants)
            processed_image = image
            enhanced_full_image = None
            aligned_face_image = None
            if enable_preprocessing:
                preprocessing_result = image_preprocessor.preprocess_image(image)
                if preprocessing_result['success']:
                    processed_image = preprocessing_result['processed_image']
                    enhanced_full_image = preprocessing_result.get('enhanced_image')
                    aligned_face_image = preprocessing_result.get('aligned_face')
                    result['preprocessing_applied'] = preprocessing_result.get('preprocessing_applied', [])
                    logger.debug("Image preprocessing completed successfully")
                else:
                    logger.warning(f"Image preprocessing failed: {preprocessing_result.get('message', 'Unknown error')}")
            
            # Step 2: Quality assessment
            if enable_quality_check:
                quality_metrics = quality_assessor.assess_quality(image)
                result['quality_metrics'] = quality_metrics
                result['debug_info']['quality_score'] = quality_metrics.get('overall_score', 0)
                
                # Check if quality is acceptable
                if not quality_assessor.is_quality_acceptable(quality_metrics, config.model.min_face_quality):
                    logger.warning(f"Image quality below threshold: {quality_metrics.get('overall_score', 0)}")
            
            # Step 3: Face detection with systematic fallbacks (FULL-SIZE IMAGES FIRST)
            candidates: List[tuple] = []
            # Prioritize full-size images for detector (InsightFace needs context)
            candidates.append(('original', image))
            if enhanced_full_image is not None and enhanced_full_image.shape[:2] == image.shape[:2]:
                candidates.append(('enhanced_full', enhanced_full_image))
            # Small/cropped images are last resort
            if aligned_face_image is not None:
                candidates.append(('aligned_crop', aligned_face_image))
            if processed_image is not None and processed_image is not image:
                candidates.append(('normalized_small', processed_image))
            
            result['debug_info']['fallback_attempts'] = []
            encoding = None
            
            for idx, (tag, candidate) in enumerate(candidates):
                attempt_info = {'index': idx, 'variant': tag, 'success': False}
                try:
                    if candidate is None or candidate.size == 0:
                        attempt_info['error'] = 'None or empty'
                        result['debug_info']['fallback_attempts'].append(attempt_info)
                        continue
                    
                    ch, cw = candidate.shape[:2]
                    attempt_info['shape'] = f"{ch}x{cw}"
                    logger.info(f"Attempting extraction [{idx}]: variant='{tag}', shape={ch}x{cw}")
                    
                    # Attempt extraction
                    encoding = advanced_face_model.extract_embedding(candidate)
                    
                    if encoding is not None:
                        attempt_info['success'] = True
                        result['preprocessing_applied'].append(f"success_variant:{tag}")
                        logger.info(f"✓ SUCCESS with variant '{tag}' at attempt {idx}")
                        break
                    else:
                        attempt_info['error'] = 'No face detected by model'
                        logger.warning(f"✗ FAILED with variant '{tag}' - no face detected")
                        
                except Exception as e:
                    attempt_info['error'] = str(e)
                    logger.warning(f"✗ FAILED with variant '{tag}' - exception: {str(e)}")
                finally:
                    result['debug_info']['fallback_attempts'].append(attempt_info)
            
            if encoding is not None:
                result['encoding'] = encoding
                result['face_detected'] = True
                result['model_used'] = advanced_face_model.current_model.value if advanced_face_model.current_model else 'unknown'
                logger.info(f"Face encoding extraction succeeded using {result['model_used']}")
            else:
                logger.error(
                    f"All {len(candidates)} fallback attempts failed. "
                    f"Input: {h}x{w}, brightness={mean_brightness:.1f}"
                )
                result['debug_info']['error'] = f'No face detected in any of {len(candidates)} variants'
            
            # Calculate processing time
            result['processing_time_ms'] = (time.time() - start_time) * 1000
            
            return result
        else:
            # Fallback when enhanced features not available
            raise HTTPException(
                status_code=503,
                detail="Face recognition service unavailable. Enhanced features are required but not loaded."
            )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error extracting face encoding: {str(e)}")
        raise HTTPException(status_code=500, detail="Face encoding extraction failed")

def save_face_encoding(
    employee_id: str,
    name: str,
    encoding: np.ndarray,
    department: str = None,
    quality_metrics: Dict = None,
    preprocessing_applied: List[str] = None,
    active: bool = False,
    status: str = "pending_approval",
    requested_by: Optional[str] = None,
    pending_image_path: Optional[str] = None,
) -> str:
    """Save face encoding to database with enhanced features"""
    try:
        # Test database connection first
        logger.info(f"Testing MongoDB connection for employee: {employee_id}")
        mongo_client.admin.command('ping')
        logger.info("MongoDB connection successful")
        
        # Convert encoding to list of Python floats (not numpy.float32)
        encoding_list = [float(x) for x in encoding.tolist()]
        
        # Convert quality_metrics to JSON-serializable format
        def convert_to_json_serializable(obj):
            """Recursively convert numpy types to Python native types"""
            if isinstance(obj, dict):
                return {k: convert_to_json_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_to_json_serializable(item) for item in obj]
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, (np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, np.bool_):
                return bool(obj)
            return obj
        
        current_time = datetime.now()
        encoding_document = {
            "employee_id": employee_id,
            "name": name,
            "department": department,
            "encoding": encoding_list,  # Now properly serialized
            "created_at": current_time,
            "updated_at": current_time,
            "active": active,
            "status": status,
            "requested_at": current_time,
            "requested_by": requested_by,
            "pending_image_path": pending_image_path
        }
        
        # Add enhanced features if available
        if ENHANCED_FEATURES_AVAILABLE:
            encoding_document.update({
                "quality_metrics": convert_to_json_serializable(quality_metrics or {}),
                "preprocessing_applied": preprocessing_applied or [],
                "model_used": advanced_face_model.current_model.value if advanced_face_model.current_model else 'insightface',
                "encoding_version": "2.0"  # Mark as enhanced version
            })
        
        # Check if employee already exists
        logger.info(f"Checking for existing encoding for employee: {employee_id}")
        existing = face_encodings_collection.find_one({"employee_id": employee_id})
        
        if existing:
            logger.info(f"Updating existing encoding for employee: {employee_id}")
            # Update existing encoding
            update_data = {
                "name": name,
                "department": department,
                "encoding": encoding_list,
                "updated_at": current_time,
                "active": active,
                "status": status,
                "requested_at": current_time,
                "requested_by": requested_by,
                "pending_image_path": pending_image_path
            }
            
            # Add enhanced features to update if available
            if ENHANCED_FEATURES_AVAILABLE:
                update_data.update({
                    "quality_metrics": convert_to_json_serializable(quality_metrics or {}),
                    "preprocessing_applied": preprocessing_applied or [],
                    "model_used": advanced_face_model.current_model.value if advanced_face_model.current_model else 'insightface',
                    "encoding_version": "2.0"
                })
            
            result = face_encodings_collection.update_one(
                {"employee_id": employee_id},
                {"$set": update_data}
            )
            document_id = str(existing["_id"])
        else:
            logger.info(f"Inserting new encoding for employee: {employee_id}")
            result = face_encodings_collection.insert_one(encoding_document)
            document_id = str(result.inserted_id)
        
        # If an active record existed and we just moved to inactive, remove from vector/cache
        if existing and existing.get("active") and not active:
            remove_encoding_from_vector_and_cache(employee_id)

        # Add to enhanced features only when immediately active
        if active:
            metadata = {
                'employee_id': employee_id,
                'name': name,
                'department': department,
                'active': True,
                'quality_score': quality_metrics.get('overall_score', 0) if quality_metrics else 0
            }
            add_encoding_to_vector_and_cache(employee_id, encoding, metadata)
        
        return document_id
            
    except Exception as e:
        logger.error(f"Error saving face encoding for {employee_id}: {str(e)}")
        logger.error(f"MongoDB URL: {MONGO_URL}")
        logger.error(f"Database: {db.name}")
        logger.error(f"Collection: {face_encodings_collection.name}")
        raise HTTPException(status_code=500, detail=f"Failed to save face encoding: {str(e)}")

def approve_face_registration(employee_id: str, approver_id: Optional[str] = None, comments: Optional[str] = None) -> Dict[str, Any]:
    """Activate a pending face registration"""
    face_doc = face_encodings_collection.find_one({"employee_id": employee_id})
    if not face_doc:
        raise HTTPException(status_code=404, detail="Face registration not found")
    
    if face_doc.get("status") != "pending_approval":
        raise HTTPException(status_code=400, detail="Face registration is not pending approval")
    
    encoding_list = face_doc.get("encoding")
    if not encoding_list:
        raise HTTPException(status_code=400, detail="No encoding data available for this employee")
    
    encoding = np.array(encoding_list, dtype=np.float32)
    approval_time = datetime.now()
    
    update_data = {
        "active": True,
        "status": "approved",
        "approved_at": approval_time,
        "approved_by": approver_id,
        "approval_comments": comments,
        "updated_at": approval_time
    }
    
    face_encodings_collection.update_one(
        {"employee_id": employee_id},
        {"$set": update_data}
    )
    
    metadata = {
        'employee_id': employee_id,
        'name': face_doc.get("name"),
        'department': face_doc.get("department"),
        'active': True,
        'quality_score': face_doc.get("quality_metrics", {}).get("overall_score", 0)
    }
    add_encoding_to_vector_and_cache(employee_id, encoding, metadata)
    
    return {
        "employee_id": employee_id,
        "name": face_doc.get("name"),
        "department": face_doc.get("department"),
        "approved_at": approval_time,
        "approved_by": approver_id,
        "status": "approved"
    }

def delete_face_encoding_record(employee_id: str) -> Dict[str, Any]:
    """Delete face encoding and clean up associated resources"""
    logger.info(f"Deleting face encoding for employee: {employee_id}")

    face_doc = face_encodings_collection.find_one({"employee_id": employee_id})
    if not face_doc:
        logger.warning(f"No face encoding found for employee: {employee_id}")
        raise HTTPException(status_code=404, detail="Employee face encoding not found")
    
    result = face_encodings_collection.delete_one({"employee_id": employee_id})
    if result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Employee face encoding not found")
    
    logger.info(f"Permanently deleted face encoding from MongoDB for employee: {employee_id}")
    
    if ENHANCED_FEATURES_AVAILABLE:
        remove_encoding_from_vector_and_cache(employee_id)

    # Clean pending image from S3 if stored remotely
    pending_image_path = face_doc.get("pending_image_path")
    if pending_image_path and pending_image_path.startswith("s3://"):
        try:
            s3_manager.delete_object(pending_image_path)
        except Exception as exc:
            logger.warning(f"Failed to delete pending image from S3 for {employee_id}: {exc}")
    
    return {
        "success": True,
        "message": f"Face encoding deleted for employee: {employee_id}",
        "cleanup": {
            "mongodb": True,
            "vector_database": ENHANCED_FEATURES_AVAILABLE,
            "cache": ENHANCED_FEATURES_AVAILABLE
        }
    }


def _normalize_status(status: Optional[str]) -> str:
    """Map internal status values to user-friendly aliases"""
    if not status:
        return "unknown"
    mapping = {
        "pending_approval": "pending",
        "approved": "approved",
        "rejected": "rejected"
    }
    return mapping.get(status, status)


def get_employee_photo_url(face_doc: Dict[str, Any]) -> Optional[str]:
    """Get the photo URL for an employee from their face encoding record.
    
    Handles S3 paths (generates pre-signed URLs), local paths, and missing paths.
    For S3 paths, generates a pre-signed URL with configured expiration time.
    """
    pending_image_path = face_doc.get("pending_image_path")
    
    if not pending_image_path:
        return None
    
    # If S3 path, generate pre-signed URL for secure access
    if pending_image_path.startswith("s3://"):
        try:
            presigned_url = s3_manager.generate_presigned_url(pending_image_path)
            if presigned_url:
                return presigned_url
            # If pre-signed URL generation fails, return None (graceful degradation)
            logger.warning(f"Failed to generate pre-signed URL for {pending_image_path}")
            return None
        except Exception as e:
            logger.warning(f"Error generating pre-signed URL for {pending_image_path}: {str(e)}")
            return None
    
    # If local path, return the path if file exists
    if os.path.exists(pending_image_path):
        return pending_image_path
    
    return None


def serialize_face_status(face_doc: Dict[str, Any]) -> Dict[str, Any]:
    """Convert MongoDB face document to status payload"""
    quality_metrics = face_doc.get("quality_metrics") or {}
    normalized_status = _normalize_status(face_doc.get("status"))
    
    # Get photo URL from pending_image_path
    photo_url = get_employee_photo_url(face_doc)
    
    payload = {
        "employee_id": face_doc.get("employee_id"),
        "name": face_doc.get("name"),
        "department": face_doc.get("department"),
        "status": face_doc.get("status", "unknown"),
        "status_display": normalized_status,
        "active": face_doc.get("active", False),
        "requested_by": face_doc.get("requested_by"),
        "approved_by": face_doc.get("approved_by"),
        "rejected_by": face_doc.get("rejected_by"),
        "approval_comments": face_doc.get("approval_comments"),
        "rejection_comments": face_doc.get("rejection_comments"),
        "quality_score": quality_metrics.get("overall_score"),
        "quality_grade": quality_metrics.get("quality_grade"),
        "requested_at": face_doc.get("requested_at") or face_doc.get("created_at"),
        "approved_at": face_doc.get("approved_at"),
        "rejected_at": face_doc.get("rejected_at"),
        "updated_at": face_doc.get("updated_at"),
        "photo_url": photo_url
    }
    
    if face_doc.get("_id"):
        payload["record_id"] = str(face_doc["_id"])
    
    return payload


def get_face_status_info(employee_id: str) -> Dict[str, Any]:
    """Fetch the latest face status for a single employee"""
    face_doc = face_encodings_collection.find_one({"employee_id": employee_id})
    if not face_doc:
        raise HTTPException(status_code=404, detail="Face record not found for this employee")
    return serialize_face_status(face_doc)


def get_face_status_overview(department: Optional[str] = None) -> Dict[str, Any]:
    """Aggregate face status information for employer dashboards"""
    query: Dict[str, Any] = {}
    if department:
        query["department"] = department
    
    faces = list(face_encodings_collection.find(query, {"encoding": 0}))
    grouped_statuses = {
        "pending": [],
        "approved": [],
        "rejected": [],
        "other": []
    }
    summary = {
        "total": len(faces),
        "pending": 0,
        "approved": 0,
        "rejected": 0,
        "other": 0
    }
    
    for face in faces:
        serialized = serialize_face_status(face)
        bucket = serialized["status_display"]
        if bucket not in grouped_statuses:
            bucket = "other"
        grouped_statuses[bucket].append(serialized)
        summary[bucket] += 1
    
    return {
        "filters": {"department": department} if department else {},
        "summary": summary,
        "statuses": grouped_statuses
    }

def find_matching_face(unknown_encoding: np.ndarray, tolerance: float = FACE_RECOGNITION_TOLERANCE) -> dict:
    """Find matching face in database with enhanced features"""
    start_time = time.time()
    
    try:
        # Try enhanced vector database search first
        if ENHANCED_FEATURES_AVAILABLE:
            try:
                similar_faces = vector_db_manager.search_similar_faces(
                    unknown_encoding, 
                    k=5, 
                    min_similarity=tolerance
                )
                
                if similar_faces:
                    # Return the best match
                    best_match = similar_faces[0]
                    employee_id, similarity, metadata = best_match
                    
                    processing_time = (time.time() - start_time) * 1000
                    
                    return {
                        "employee_id": employee_id,
                        "name": metadata.get('name', 'Unknown'),
                        "department": metadata.get('department'),
                        "confidence": float(similarity),
                        "distance": float(1.0 - similarity),
                        "search_method": "vector_database",
                        "processing_time_ms": processing_time,
                        "candidates_checked": len(similar_faces)
                    }
                
            except Exception as e:
                logger.warning(f"Vector database search failed, falling back to traditional search: {str(e)}")
        
        # Fallback to traditional database search
        stored_faces = list(face_encodings_collection.find({"active": True}))
        
        if not stored_faces:
            return None
        
        # Convert stored encodings back to numpy arrays
        known_encodings = []
        employee_data = []
        
        for face_data in stored_faces:
            try:
                encoding = np.array(face_data["encoding"], dtype=np.float32)
                known_encodings.append(encoding)
                employee_data.append({
                    "employee_id": face_data["employee_id"],
                    "name": face_data["name"],
                    "department": face_data.get("department"),
                    "encoding_id": str(face_data["_id"])
                })
            except Exception as e:
                logger.warning(f"Error processing stored encoding for employee {face_data.get('employee_id')}: {str(e)}")
                continue
        
        if not known_encodings:
            return None
        
        # Compare faces using enhanced similarity if available
        if ENHANCED_FEATURES_AVAILABLE and advanced_face_model.current_model:
            best_match = None
            best_similarity = 0
            candidates_checked = 0
            
            for i, encoding in enumerate(known_encodings):
                try:
                    similarity = advanced_face_model.calculate_similarity(
                        unknown_encoding, 
                        encoding,
                        advanced_face_model.current_model
                    )
                    candidates_checked += 1
                    
                    if similarity > best_similarity and similarity >= tolerance:
                        best_similarity = similarity
                        best_match = {
                            **employee_data[i],
                            "confidence": float(similarity),
                            "distance": float(1.0 - similarity),
                            "search_method": "enhanced_similarity",
                            "processing_time_ms": (time.time() - start_time) * 1000,
                            "candidates_checked": candidates_checked
                        }
                except Exception as e:
                    logger.warning(f"Enhanced similarity calculation failed for {employee_data[i]['employee_id']}: {str(e)}")
                    continue
            
            return best_match
        else:
            # Fallback: Calculate cosine similarity manually
            best_match = None
            best_similarity = 0
            
            for i, encoding in enumerate(known_encodings):
                try:
                    similarity = calculate_cosine_similarity(unknown_encoding, encoding)
                    
                    if similarity > best_similarity and similarity >= tolerance:
                        best_similarity = similarity
                        best_match = {
                            **employee_data[i],
                            "confidence": float(similarity),
                            "distance": float(1.0 - similarity),
                            "search_method": "cosine_similarity",
                            "processing_time_ms": (time.time() - start_time) * 1000,
                            "candidates_checked": len(known_encodings)
                        }
                except Exception as e:
                    logger.warning(f"Similarity calculation failed for {employee_data[i]['employee_id']}: {str(e)}")
                    continue
            
            return best_match
        
    except Exception as e:
        logger.error(f"Error finding matching face: {str(e)}")
        raise HTTPException(status_code=500, detail="Face matching failed")

# API Endpoints

@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint with enhanced service health status"""
    try:
        # Test MongoDB connection
        mongo_connected = True
        try:
            mongo_client.admin.command('ping')
        except:
            mongo_connected = False
        
        # Enhanced features info
        advanced_models_loaded = []
        vector_database_status = {}
        cache_status = {}
        
        if ENHANCED_FEATURES_AVAILABLE:
            try:
                advanced_models_loaded = [model.value for model in advanced_face_model.get_available_models()]
                vector_database_status = vector_db_manager.get_database_stats()
                cache_status = cache_manager.health_check()
            except Exception as e:
                logger.warning(f"Error getting enhanced features status: {str(e)}")
        
        return HealthResponse(
            status="healthy",
            service="Enhanced Face Recognition API" if ENHANCED_FEATURES_AVAILABLE else "Face Recognition API",
            version="2.0.0" if ENHANCED_FEATURES_AVAILABLE else "1.0.0",
            enhanced_features_available=ENHANCED_FEATURES_AVAILABLE,
            mongodb_connected=mongo_connected,
            advanced_models_loaded=advanced_models_loaded,
            vector_database_status=vector_database_status,
            cache_status=cache_status
        )
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        raise HTTPException(status_code=500, detail="Service health check failed")

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Detailed health check endpoint"""
    return await root()

@app.post("/register-face", response_model=FaceEncodingResponse)
async def register_face(request: FaceEncodingRequest):
    """Register a new face encoding for an employee with enhanced features"""
    start_time = time.time()
    
    try:
        logger.info(f"Registering face for employee: {request.employee_id}")
        
        # Decode the image
        image = decode_base64_image(request.image_base64)
        pending_image_path = save_pending_image(request.employee_id, image)
        
        # Extract face encoding with enhanced features
        extraction_result = extract_face_encoding(
            image, 
            enable_preprocessing=request.enable_preprocessing,
            enable_quality_check=True
        )
        
        # Enhanced result format with actionable error messages
        if not extraction_result['face_detected']:
            debug_info = extraction_result.get('debug_info', {})
            error_message = "No face detected in the image."
            
            # Build actionable error message
            suggestions = []
            if debug_info.get('error'):
                error_message += f" {debug_info['error']}"
            
            input_info = debug_info.get('input_image', {})
            if input_info.get('brightness', 0) < 30:
                suggestions.append("Increase lighting or brightness")
            elif input_info.get('brightness', 0) > 225:
                suggestions.append("Reduce lighting or exposure")
            
            attempts = debug_info.get('fallback_attempts', [])
            if len(attempts) > 0:
                error_message += f" Tried {len(attempts)} detection variant(s)."
            
            if suggestions:
                error_message += f" Suggestions: {', '.join(suggestions)}."
            else:
                error_message += " Try: better lighting, direct face angle, higher resolution."
            
            logger.error(f"Face detection failed for {request.employee_id}: {error_message}")
            logger.error(f"Debug info: {json.dumps(debug_info, indent=2)}")
            
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "No face detected",
                    "message": error_message,
                    "debug_info": debug_info,
                    "employee_id": request.employee_id
                }
            )
        
        if extraction_result['multiple_faces']:
            logger.warning(f"Multiple faces detected for employee {request.employee_id}")
            # Continue processing but log the warning
        
        encoding = extraction_result['encoding']
        if encoding is None:
            debug_info = extraction_result.get('debug_info', {})
            logger.error(f"Encoding extraction failed for {request.employee_id}: {json.dumps(debug_info, indent=2)}")
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "Encoding extraction failed",
                    "message": "Could not extract face encoding. Please try with a different image.",
                    "debug_info": debug_info,
                    "employee_id": request.employee_id
                }
            )
        
        quality_metrics = extraction_result.get('quality_metrics', {})
        preprocessing_applied = extraction_result.get('preprocessing_applied', [])
        
        # Save the encoding with enhanced features
        encoding_id = save_face_encoding(
            employee_id=request.employee_id,
            name=request.name,
            encoding=encoding,
            department=request.department,
            quality_metrics=quality_metrics,
            preprocessing_applied=preprocessing_applied,
            active=False,
            status="pending_approval",
            requested_by=request.requested_by,
            pending_image_path=pending_image_path
        )
        
        processing_time = (time.time() - start_time) * 1000
        
        logger.info(f"Successfully registered face for employee: {request.employee_id} in {processing_time:.2f}ms")
        
        # Convert quality_metrics to JSON-serializable for response
        def convert_to_json_serializable(obj):
            """Recursively convert numpy types to Python native types"""
            if isinstance(obj, dict):
                return {k: convert_to_json_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_to_json_serializable(item) for item in obj]
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, (np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, np.bool_):
                return bool(obj)
            return obj
        
        return FaceEncodingResponse(
            success=True,
            message="Face submitted for approval" if ENHANCED_FEATURES_AVAILABLE else "Face submitted for approval",
            employee_id=request.employee_id,
            encoding_id=encoding_id,
            status="pending_approval",
            quality_metrics=convert_to_json_serializable(quality_metrics) if ENHANCED_FEATURES_AVAILABLE else None,
            preprocessing_applied=preprocessing_applied if ENHANCED_FEATURES_AVAILABLE else None
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error registering face for employee {request.employee_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Face registration failed: {str(e)}")

@app.get("/pending-face-approvals", response_model=PendingFaceApprovalResponse)
async def list_pending_face_approvals():
    """List faces waiting for approval"""
    try:
        pending_faces = list(face_encodings_collection.find(
            {"status": "pending_approval"},
            {"encoding": 0}
        ))
        
        serialized_faces: List[PendingFaceRegistration] = []
        for face in pending_faces:
            quality_metrics = face.get("quality_metrics", {}) or {}
            serialized_faces.append(PendingFaceRegistration(
                employee_id=face.get("employee_id"),
                name=face.get("name"),
                department=face.get("department"),
                requested_by=face.get("requested_by"),
                requested_at=face.get("requested_at") or face.get("created_at") or datetime.now(),
                quality_score=quality_metrics.get("overall_score"),
                quality_grade=quality_metrics.get("quality_grade"),
                status=face.get("status", "pending_approval"),
                image_base64=load_image_as_base64(face.get("pending_image_path"))
            ))
        
        return PendingFaceApprovalResponse(
            success=True,
            total_pending=len(serialized_faces),
            pending_faces=serialized_faces
        )
    except Exception as e:
        logger.error(f"Error listing pending approvals: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to fetch pending approvals")

@app.post("/approve-face")
async def approve_face(request: FaceApprovalActionRequest):
    """Approve a pending face registration"""
    try:
        approval_result = approve_face_registration(
            employee_id=request.employee_id,
            approver_id=request.approver_id,
            comments=request.comments
        )
        return {
            "success": True,
            "message": f"Face approved for employee {request.employee_id}",
            "data": approval_result
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error approving face for {request.employee_id}: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to approve face registration")

@app.post("/reject-face")
async def reject_face(request: FaceApprovalActionRequest):
    """Reject a pending face registration without deleting the record"""
    try:
        face_doc = face_encodings_collection.find_one({"employee_id": request.employee_id})
        if not face_doc:
            raise HTTPException(status_code=404, detail="Face registration not found")
        if face_doc.get("status") != "pending_approval":
            raise HTTPException(status_code=400, detail="Only pending registrations can be rejected")
        
        rejection_time = datetime.now()
        update_data = {
            "status": "rejected",
            "active": False,
            "rejected_at": rejection_time,
            "rejected_by": request.approver_id,
            "rejection_comments": request.comments,
            "updated_at": rejection_time
        }
        
        face_encodings_collection.update_one(
            {"employee_id": request.employee_id},
            {"$set": update_data}
        )
        
        if ENHANCED_FEATURES_AVAILABLE:
            try:
                remove_encoding_from_vector_and_cache(request.employee_id)
            except Exception as cleanup_error:
                logger.warning(f"Cleanup failed for rejected face {request.employee_id}: {cleanup_error}")
        
        return {
            "success": True,
            "message": f"Face registration rejected for employee {request.employee_id}",
            "rejection": {
                "employee_id": request.employee_id,
                "rejected_at": rejection_time,
                "rejected_by": request.approver_id,
                "comments": request.comments
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error rejecting face for {request.employee_id}: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to reject face registration")


@app.get("/face-status/{employee_id}")
async def get_employee_face_status(employee_id: str):
    """Return the latest face registration status for an employee"""
    try:
        status_info = get_face_status_info(employee_id)
        return {
            "success": True,
            "status": status_info
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching face status for {employee_id}: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to fetch face status")


@app.get("/employer-face-status")
async def get_employer_face_status(department: Optional[str] = None):
    """Provide aggregated face status information for employers"""
    try:
        overview = get_face_status_overview(department)
        return {
            "success": True,
            **overview
        }
    except Exception as e:
        logger.error(f"Error fetching employer face status overview: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to fetch employer face status overview")

@app.post("/recognize-face", response_model=FaceRecognitionResponse)
async def recognize_face(request: FaceRecognitionRequest):
    """Recognize a face and return employee information with enhanced features.
    
    If target_employee_id is provided:
    - Use target_employee_id for face matching (proxy check-in scenario)
    - employee_id is the person making the request (employer/manager)
    
    If target_employee_id is NOT provided:
    - Use employee_id for face matching (self check-in scenario)
    """
    start_time = time.time()
    
    try:
        # Determine which employee ID to use for face matching
        match_employee_id = request.target_employee_id if request.target_employee_id else request.employee_id
        is_proxy_checkin = request.target_employee_id is not None
        
        logger.info(f"Recognizing face for verification (target: {match_employee_id}, proxy: {is_proxy_checkin})")
        
        # Check cache first if enhanced features are available
        image_hash = None
        cached_result = None
        
        if ENHANCED_FEATURES_AVAILABLE and request.image_base64:
            try:
                image_data = base64.b64decode(request.image_base64.split(",")[1] if "," in request.image_base64 else request.image_base64)
                image_hash = cache_manager.redis_cache.calculate_image_hash(
                    np.frombuffer(image_data, dtype=np.uint8)
                ) if cache_manager.redis_cache.enabled else None
                
                if image_hash:
                    cached_result = cache_manager.redis_cache.get_recognition_result(image_hash)
                    if cached_result:
                        logger.debug(f"Returning cached recognition result for image hash {image_hash[:8]}")
                        # Update is_proxy_checkin for cached result
                        cached_result['is_proxy_checkin'] = is_proxy_checkin
                        return FaceRecognitionResponse(**cached_result)
            except Exception as e:
                logger.warning(f"Cache lookup failed: {str(e)}")
        
        # Decode the image
        image = decode_base64_image(request.image_base64)
        
        # Extract face encoding with enhanced features
        extraction_result = extract_face_encoding(
            image,
            enable_preprocessing=True,
            enable_quality_check=request.enable_quality_check
        )
        
        processing_time = (time.time() - start_time) * 1000
        
        # Enhanced result format
        response_data = {
            'success': False,
            'message': 'Face not recognized',
            'face_detected': extraction_result['face_detected'],
            'multiple_faces': extraction_result['multiple_faces'],
            'model_used': extraction_result.get('model_used'),
            'processing_time_ms': processing_time,
            'is_proxy_checkin': is_proxy_checkin
        }
        
        # Add quality metrics if available
        quality_metrics = extraction_result.get('quality_metrics', {})
        if quality_metrics:
            response_data['quality_score'] = quality_metrics.get('overall_score')
            response_data['quality_grade'] = quality_metrics.get('quality_grade')
        
        if not extraction_result['face_detected']:
            response_data['message'] = "No face detected in the image"
            return FaceRecognitionResponse(**response_data)
        
        if extraction_result['multiple_faces']:
            response_data['message'] = "Multiple faces detected. Please use an image with only one face."
            return FaceRecognitionResponse(**response_data)
        
        encoding = extraction_result['encoding']
        if encoding is None:
            response_data['message'] = "Could not extract face encoding from the image"
            return FaceRecognitionResponse(**response_data)
        
        # Find matching face with enhanced search
        match = find_matching_face(encoding, tolerance=request.confidence_threshold)
        
        if match:
            logger.info(f"Face recognized for employee: {match['employee_id']} with confidence: {match['confidence']:.3f}")
            
            response_data.update({
                'success': True,
                'employee_id': match["employee_id"],
                'name': match["name"],
                'confidence': match["confidence"],
                'message': "Face recognized successfully with enhanced features" if ENHANCED_FEATURES_AVAILABLE else "Face recognized successfully"
            })
        else:
            logger.info("No matching face found")
            response_data['message'] = "Face not recognized. No matching employee found."
        
        # Cache the result if enhanced features are available
        if ENHANCED_FEATURES_AVAILABLE and image_hash and cache_manager.redis_cache.enabled:
            try:
                cache_manager.redis_cache.store_recognition_result(image_hash, response_data, ttl=300)
            except Exception as e:
                logger.warning(f"Failed to cache recognition result: {str(e)}")
        
        return FaceRecognitionResponse(**response_data)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error recognizing face: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Face recognition failed: {str(e)}")

@app.post("/recognize-face-file", response_model=FaceRecognitionResponse)
async def recognize_face_file(
    file: UploadFile = File(...),
    employee_id: Optional[str] = None,
    confidence_threshold: float = 0.4
):
    """Recognize a face from uploaded file"""
    try:
        # Validate file
        if not validate_image_file(file):
            raise HTTPException(status_code=400, detail="Invalid file type. Please upload an image file.")
        
        # Check file size
        file_content = await file.read()
        if len(file_content) > MAX_FILE_SIZE:
            raise HTTPException(status_code=400, detail="File too large. Maximum size is 10MB.")
        
        # Process image
        image = process_image_file(file_content)
        
        # Extract face encoding
        extraction_result = extract_face_encoding(image)
        
        if not extraction_result['face_detected']:
            return FaceRecognitionResponse(
                success=False,
                message="No face detected in the image",
                face_detected=False,
                multiple_faces=False
            )
        
        if extraction_result['multiple_faces']:
            return FaceRecognitionResponse(
                success=False,
                message="Multiple faces detected. Please use an image with only one face.",
                face_detected=True,
                multiple_faces=True
            )
        
        encoding = extraction_result['encoding']
        if encoding is None:
            return FaceRecognitionResponse(
                success=False,
                message="Could not extract face encoding",
                face_detected=True,
                multiple_faces=False
            )
        
        # Find matching face
        match = find_matching_face(encoding, tolerance=confidence_threshold)
        
        if match:
            return FaceRecognitionResponse(
                success=True,
                employee_id=match["employee_id"],
                name=match["name"],
                confidence=match["confidence"],
                message="Face recognized successfully",
                face_detected=True,
                multiple_faces=False
            )
        else:
            return FaceRecognitionResponse(
                success=False,
                message="Face not recognized. No matching employee found.",
                face_detected=True,
                multiple_faces=False
            )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error recognizing face from file: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Face recognition failed: {str(e)}")

@app.delete("/delete-face/{employee_id}")
async def delete_face_encoding(employee_id: str):
    """Delete face encoding for an employee with complete cleanup"""
    try:
        return delete_face_encoding_record(employee_id)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting face encoding for employee {employee_id}: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to delete face encoding")

@app.get("/list-faces")
async def list_face_encodings():
    """List all registered face encodings"""
    try:
        faces = list(face_encodings_collection.find(
            {"active": True},
            {"encoding": 0}  # Exclude encoding data for performance
        ))
        
        # Convert ObjectId to string
        for face in faces:
            face["_id"] = str(face["_id"])
        
        return {
            "success": True,
            "total_faces": len(faces),
            "faces": faces
        }
        
    except Exception as e:
        logger.error(f"Error listing face encodings: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to list face encodings")

@app.get("/face-info/{employee_id}")
async def get_face_info(employee_id: str):
    """Get face encoding information for an employee"""
    try:
        face_info = face_encodings_collection.find_one(
            {"employee_id": employee_id, "active": True},
            {"encoding": 0}  # Exclude encoding data
        )
        
        if not face_info:
            raise HTTPException(status_code=404, detail="Face encoding not found for this employee")
        
        face_info["_id"] = str(face_info["_id"])
        
        return {
            "success": True,
            "face_info": face_info
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting face info for employee {employee_id}: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to get face information")

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )