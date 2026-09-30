"""
Enhanced Face Recognition Service
Integrates all advanced features while maintaining API compatibility
"""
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

# Import enhanced modules
from config import config
from utils.quality_assessment import quality_assessor
from utils.image_preprocessing import image_preprocessor
from utils.advanced_models import advanced_face_model
from utils.vector_database import vector_db_manager
from utils.cache_manager import cache_manager
from utils.s3_manager import s3_manager

LEGACY_FACE_RECOGNITION_AVAILABLE = False

# Configure enhanced logging
logging.basicConfig(
    level=getattr(logging, config.logging.log_level),
    format=config.logging.log_format,
    handlers=[
        logging.FileHandler(config.logging.log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# FastAPI app initialization
app = FastAPI(
    title="Enhanced Face Recognition Service",
    description="AI-powered face recognition service with advanced features",
    version="2.0.0",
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

# Log S3 Manager status after logging is configured
logger.info("=" * 60)
logger.info("S3 Manager Status Check (After Logging Configuration)")
logger.info("=" * 60)
logger.info(f"S3 Manager Enabled: {s3_manager.enabled}")
logger.info(f"S3 Bucket: {s3_manager.bucket}")
logger.info(f"S3 Region: {s3_manager.region}")
if not s3_manager.enabled:
    logger.warning("S3 is DISABLED - Check S3 Manager initialization logs above for details")
    logger.warning("Pending images will be stored locally in 'uploads/' directory")
else:
    logger.info("S3 is ENABLED - Pending images will be uploaded to S3")
logger.info("=" * 60)

# MongoDB connection
MONGO_URL = config.database.mongo_url
mongo_client = MongoClient(
    MONGO_URL,
    serverSelectionTimeoutMS=30000,
    connectTimeoutMS=20000,
    socketTimeoutMS=20000,
    maxPoolSize=10,
    retryWrites=True
)
db = mongo_client[config.database.mongo_db_name]
face_encodings_collection = db[config.database.face_encodings_collection]

# Configuration constants
MAX_FILE_SIZE = config.processing.max_file_size
ALLOWED_EXTENSIONS = set(config.processing.allowed_extensions)
UPLOAD_DIR = "uploads"

# Create necessary directories
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("vector_db", exist_ok=True)

# Enhanced Pydantic models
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

class EnhancedFaceRecognitionResponse(BaseModel):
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

class FaceEncodingResponse(BaseModel):
    success: bool
    message: str
    employee_id: Optional[str] = None
    encoding_id: Optional[str] = None
    status: Optional[str] = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now())
    quality_metrics: Optional[Dict] = None
    preprocessing_applied: Optional[List[str]] = None

class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now())
    enhanced_features_available: bool
    mongodb_connected: bool
    advanced_models_loaded: List[str]
    vector_database_status: Dict
    cache_status: Dict
    s3_storage_status: Optional[Dict] = None

# Enhanced utility functions
def validate_image_file(file: UploadFile) -> bool:
    """Validate uploaded image file"""
    if not file.filename:
        return False
    
    file_ext = os.path.splitext(file.filename)[1].lower()
    return file_ext in ALLOWED_EXTENSIONS

def decode_base64_image(base64_string: str) -> np.ndarray:
    """Decode base64 string to numpy array image with enhanced error handling"""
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
    """Process uploaded image file with enhanced validation"""
    try:
        image = Image.open(io.BytesIO(file_content))
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        return np.array(image)
    except Exception as e:
        logger.error(f"Error processing image file: {str(e)}")
        raise HTTPException(status_code=400, detail="Invalid image file format")

def extract_face_encoding_enhanced(image: np.ndarray, enable_preprocessing: bool = True, enable_quality_check: bool = True) -> Dict:
    """Enhanced face encoding extraction with comprehensive error tracking and debugging"""
    start_time = time.time()
    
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
    
    try:
        # Pre-flight validation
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
        
        # Step 1: Image preprocessing (non-destructive, keep all variants)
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
        
        # Step 3: Systematic fallbacks - FULL-SIZE IMAGES FIRST
        candidates: List[tuple] = []
        candidates.append(('original', image))
        if enhanced_full_image is not None and enhanced_full_image.shape[:2] == image.shape[:2]:
            candidates.append(('enhanced_full', enhanced_full_image))
        # Small/cropped variants last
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
        
    except Exception as e:
        logger.error(f"Error in enhanced face encoding extraction: {str(e)}", exc_info=True)
        result['processing_time_ms'] = (time.time() - start_time) * 1000
        result['debug_info']['exception'] = str(e)
        raise HTTPException(status_code=500, detail="Face encoding extraction failed")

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

def save_face_encoding_enhanced(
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
    """Enhanced face encoding saving with vector database and caching"""
    try:
        logger.info(f"Saving enhanced face encoding for employee: {employee_id}")
        
        # Test database connection
        mongo_client.admin.command('ping')
        logger.debug("MongoDB connection verified")
        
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
            "encoding": encoding_list,
            "created_at": current_time,
            "updated_at": current_time,
            "active": active,
            "status": status,
            "requested_at": current_time,
            "requested_by": requested_by,
            "pending_image_path": pending_image_path,
            "quality_metrics": convert_to_json_serializable(quality_metrics or {}),
            "preprocessing_applied": preprocessing_applied or [],
            "model_used": advanced_face_model.current_model.value if advanced_face_model.current_model else 'unknown',
            "encoding_version": "2.0"  # Mark as enhanced version
        }
        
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
                "pending_image_path": pending_image_path,
                "quality_metrics": convert_to_json_serializable(quality_metrics or {}),
                "preprocessing_applied": preprocessing_applied or [],
                "model_used": advanced_face_model.current_model.value if advanced_face_model.current_model else 'unknown',
                "encoding_version": "2.0"
            }
            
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
            try:
                vector_db_manager.remove_face_encoding(employee_id)
                cache_manager.remove_face_encoding(employee_id)
                logger.debug(f"Removed encoding from vector/cache for employee: {employee_id}")
            except Exception as e:
                logger.warning(f"Failed to remove from vector/cache: {str(e)}")
        
        # Add to enhanced features only when immediately active
        if active:
            try:
                metadata = {
                    'employee_id': employee_id,
                    'name': name,
                    'department': department,
                    'active': True,
                    'quality_score': quality_metrics.get('overall_score', 0) if quality_metrics else 0
                }
                vector_db_manager.add_face_encoding(employee_id, encoding, metadata)
                logger.debug(f"Added encoding to vector database for employee: {employee_id}")
            except Exception as e:
                logger.warning(f"Failed to add encoding to vector database: {str(e)}")
            
            # Cache the encoding
            try:
                cache_manager.store_face_encoding(employee_id, encoding, {
                    'name': name,
                    'department': department,
                    'quality_metrics': quality_metrics
                })
                logger.debug(f"Cached encoding for employee: {employee_id}")
            except Exception as e:
                logger.warning(f"Failed to cache encoding: {str(e)}")
        
        return document_id
        
    except Exception as e:
        logger.error(f"Error saving enhanced face encoding for {employee_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to save face encoding: {str(e)}")

def find_matching_face_enhanced(unknown_encoding: np.ndarray, tolerance: float = None) -> Dict:
    """Enhanced face matching using vector database and advanced similarity metrics"""
    start_time = time.time()
    
    try:
        if tolerance is None:
            tolerance = config.model.recognition_threshold
        
        # First, try vector database for fast search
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
        
        # Fallback to traditional MongoDB search
        stored_faces = list(face_encodings_collection.find({"active": True}))
        
        if not stored_faces:
            return None
        
        best_match = None
        best_similarity = 0
        candidates_checked = 0
        
        for face_data in stored_faces:
            try:
                stored_encoding = np.array(face_data["encoding"])
                
                # Use appropriate similarity calculation based on model
                if advanced_face_model.current_model:
                    similarity = advanced_face_model.calculate_similarity(
                        unknown_encoding, 
                        stored_encoding,
                        advanced_face_model.current_model
                    )
                else:
                    # Fallback to simple distance calculation
                    distance = np.linalg.norm(unknown_encoding - stored_encoding)
                    similarity = max(0, 1.0 - distance)
                
                candidates_checked += 1
                
                if similarity > best_similarity and similarity >= tolerance:
                    best_similarity = similarity
                    best_match = {
                        "employee_id": face_data["employee_id"],
                        "name": face_data["name"],
                        "department": face_data.get("department"),
                        "confidence": float(similarity),
                        "distance": float(1.0 - similarity),
                        "search_method": "mongodb_scan",
                        "processing_time_ms": (time.time() - start_time) * 1000,
                        "candidates_checked": candidates_checked
                    }
                    
            except Exception as e:
                logger.warning(f"Error processing stored encoding for employee {face_data.get('employee_id')}: {str(e)}")
                continue
        
        return best_match
        
    except Exception as e:
        logger.error(f"Error in enhanced face matching: {str(e)}")
        raise HTTPException(status_code=500, detail="Face matching failed")

# Enhanced API Endpoints

@app.get("/", response_model=HealthResponse)
async def root():
    """Enhanced root endpoint with comprehensive health status"""
    try:
        # Test MongoDB connection
        mongo_connected = True
        try:
            mongo_client.admin.command('ping')
        except:
            mongo_connected = False
        
        # Get available models
        available_models = [model.value for model in advanced_face_model.get_available_models()]
        
        # Get vector database status
        vector_db_status = vector_db_manager.get_database_stats()
        
        # Get cache status
        cache_status = cache_manager.health_check()
        
        # Get S3 storage status
        s3_storage_status = {
            "enabled": s3_manager.enabled,
            "bucket": s3_manager.bucket,
            "region": s3_manager.region,
            "prefix": config.storage.s3_pending_prefix,
            "client_initialized": s3_manager.client is not None,
            "boto3_available": hasattr(s3_manager, 'enabled')  # Check if boto3 was available at init
        }
        
        return HealthResponse(
            status="healthy",
            service="Enhanced Face Recognition API",
            version="2.0.0",
            enhanced_features_available=len(available_models) > 0,
            mongodb_connected=mongo_connected,
            advanced_models_loaded=available_models,
            vector_database_status=vector_db_status,
            cache_status=cache_status,
            s3_storage_status=s3_storage_status
        )
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        raise HTTPException(status_code=500, detail="Service health check failed")

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Detailed health check endpoint"""
    return await root()

@app.get("/s3-status")
async def s3_status():
    """Get detailed S3 storage status and configuration"""
    try:
        import sys
        boto3_available = 'boto3' in sys.modules
        
        status_info = {
            "s3_enabled": s3_manager.enabled,
            "bucket_name": s3_manager.bucket,
            "region": s3_manager.region,
            "pending_prefix": config.storage.s3_pending_prefix,
            "client_initialized": s3_manager.client is not None,
            "boto3_installed": boto3_available,
            "config": {
                "enable_s3_storage": config.storage.enable_s3_storage,
                "s3_bucket_name": config.storage.s3_bucket_name,
                "s3_region_name": config.storage.s3_region_name,
                "s3_pending_prefix": config.storage.s3_pending_prefix,
                "aws_access_key_provided": bool(config.storage.s3_access_key_id),
                "aws_secret_key_provided": bool(config.storage.s3_secret_access_key)
            },
            "status": "enabled" if s3_manager.enabled else "disabled",
            "reason": None
        }
        
        # Determine why S3 is disabled if it is
        if not s3_manager.enabled:
            reasons = []
            if not boto3_available:
                reasons.append("boto3 library not installed")
            if not config.storage.enable_s3_storage:
                reasons.append("S3 storage disabled in configuration")
            if not config.storage.s3_bucket_name:
                reasons.append("S3 bucket name not configured")
            if s3_manager.client is None and boto3_available and config.storage.enable_s3_storage:
                reasons.append("S3 client initialization failed (check server logs for details)")
            status_info["reason"] = "; ".join(reasons) if reasons else "Unknown reason"
        
        return {
            "success": True,
            "s3_status": status_info,
            "message": "S3 is enabled and ready" if s3_manager.enabled else f"S3 is disabled: {status_info['reason']}"
        }
    except Exception as e:
        logger.error(f"Error getting S3 status: {str(e)}")
        return {
            "success": False,
            "error": str(e),
            "message": "Failed to get S3 status"
        }

@app.post("/register-face", response_model=FaceEncodingResponse)
async def register_face(request: FaceEncodingRequest):
    """Enhanced face registration with quality assessment and preprocessing"""
    start_time = time.time()
    
    try:
        logger.info(f"Registering enhanced face for employee: {request.employee_id}")
        
        # Decode the image
        image = decode_base64_image(request.image_base64)
        pending_image_path = save_pending_image(request.employee_id, image)
        
        # Extract face encoding with enhancements
        extraction_result = extract_face_encoding_enhanced(
            image, 
            enable_preprocessing=request.enable_preprocessing,
            enable_quality_check=True
        )
        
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
        
        # Check image quality
        quality_metrics = extraction_result.get('quality_metrics', {})
        if quality_metrics.get('overall_score', 0) < config.model.min_face_quality:
            logger.warning(f"Low quality image for employee {request.employee_id}: {quality_metrics.get('overall_score', 0)}")
            # Continue but include warning in response
        
        preprocessing_applied = extraction_result.get('preprocessing_applied', [])
        
        # Save the encoding with enhanced features (pending approval)
        encoding_id = save_face_encoding_enhanced(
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
        
        logger.info(f"Successfully registered enhanced face for employee: {request.employee_id} in {processing_time:.2f}ms")
        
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
            message="Face submitted for approval",
            employee_id=request.employee_id,
            encoding_id=encoding_id,
            status="pending_approval",
            quality_metrics=convert_to_json_serializable(quality_metrics),
            preprocessing_applied=preprocessing_applied
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error registering enhanced face for employee {request.employee_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Face registration failed: {str(e)}")

@app.post("/recognize-face", response_model=EnhancedFaceRecognitionResponse)
async def recognize_face(request: FaceRecognitionRequest):
    """Enhanced face recognition with quality assessment and vector search.
    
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
        
        logger.info(f"Enhanced face recognition request (target: {match_employee_id}, proxy: {is_proxy_checkin})")
        
        # Check cache first
        image_hash = None
        cached_result = None
        
        if request.image_base64:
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
                        return EnhancedFaceRecognitionResponse(**cached_result)
            except Exception as e:
                logger.warning(f"Cache lookup failed: {str(e)}")
        
        # Decode the image
        image = decode_base64_image(request.image_base64)
        
        # Extract face encoding with enhancements
        extraction_result = extract_face_encoding_enhanced(
            image,
            enable_preprocessing=True,
            enable_quality_check=request.enable_quality_check
        )
        
        processing_time = (time.time() - start_time) * 1000
        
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
            return EnhancedFaceRecognitionResponse(**response_data)
        
        if extraction_result['multiple_faces']:
            response_data['message'] = "Multiple faces detected. Please use an image with only one face."
            return EnhancedFaceRecognitionResponse(**response_data)
        
        encoding = extraction_result['encoding']
        if encoding is None:
            response_data['message'] = "Could not extract face encoding from the image"
            return EnhancedFaceRecognitionResponse(**response_data)
        
        # Find matching face with enhanced search
        match = find_matching_face_enhanced(encoding, tolerance=request.confidence_threshold)
        
        if match:
            logger.info(f"Enhanced face recognized for employee: {match['employee_id']} with confidence: {match['confidence']:.3f}")
            
            response_data.update({
                'success': True,
                'employee_id': match["employee_id"],
                'name': match["name"],
                'confidence': match["confidence"],
                'message': "Face recognized successfully with enhanced features",
                'processing_time_ms': processing_time
            })
        else:
            logger.info("No matching face found with enhanced recognition")
            response_data['message'] = "Face not recognized. No matching employee found."
        
        # Cache the result
        if image_hash and cache_manager.redis_cache.enabled:
            try:
                cache_manager.redis_cache.store_recognition_result(image_hash, response_data, ttl=300)
            except Exception as e:
                logger.warning(f"Failed to cache recognition result: {str(e)}")
        
        return EnhancedFaceRecognitionResponse(**response_data)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in enhanced face recognition: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Face recognition failed: {str(e)}")

# Additional enhanced endpoints
@app.get("/system-stats")
async def get_system_stats():
    """Get comprehensive system statistics"""
    try:
        return {
            "models": advanced_face_model.get_model_info(),
            "vector_database": vector_db_manager.get_database_stats(),
            "cache": cache_manager.redis_cache.get_cache_stats() if cache_manager.redis_cache.enabled else {"enabled": False},
            "database": {
                "total_faces": face_encodings_collection.count_documents({"active": True}),
                "total_employees": len(face_encodings_collection.distinct("employee_id", {"active": True}))
            }
        }
    except Exception as e:
        logger.error(f"Error getting system stats: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to get system statistics")

# Keep all existing endpoints for backward compatibility
@app.post("/recognize-face-file", response_model=EnhancedFaceRecognitionResponse)
async def recognize_face_file(
    file: UploadFile = File(...),
    employee_id: Optional[str] = None,
    confidence_threshold: float = 0.4
):
    """Enhanced face recognition from uploaded file"""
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
        
        # Convert to base64 for internal processing
        _, buffer = cv2.imencode('.jpg', cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        image_base64 = base64.b64encode(buffer).decode()
        
        # Use the enhanced recognition endpoint
        request = FaceRecognitionRequest(
            employee_id=employee_id or "",
            image_base64=image_base64,
            confidence_threshold=confidence_threshold,
            enable_quality_check=True,
            use_advanced_model=True
        )
        
        return await recognize_face(request)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error recognizing face from file: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Face recognition failed: {str(e)}")

# Maintain all existing endpoints for backward compatibility
@app.delete("/delete-face/{employee_id}")
async def delete_face_encoding(employee_id: str):
    """Delete face encoding for an employee with complete enhanced cleanup"""
    try:
        logger.info(f"Deleting face encoding for employee: {employee_id}")
        
        # Step 1: Hard delete from MongoDB
        result = face_encodings_collection.delete_one(
            {"employee_id": employee_id}
        )
        
        if result.deleted_count == 0:
            logger.warning(f"No face encoding found for employee: {employee_id}")
            raise HTTPException(status_code=404, detail="Employee face encoding not found")
        
        logger.info(f"Permanently deleted face encoding from MongoDB for employee: {employee_id}")
        
        # Step 2: Remove from vector database
        vector_db_removed = False
        try:
            vector_db_removed = vector_db_manager.remove_face_encoding(employee_id)
            if vector_db_removed:
                logger.info(f"Removed from vector database for employee: {employee_id}")
                # Save the updated database
                vector_db_manager.save_database()
            else:
                logger.warning(f"Employee {employee_id} not found in vector database")
        except Exception as e:
            logger.warning(f"Failed to remove from vector database for {employee_id}: {str(e)}")
        
        # Step 3: Invalidate all caches for this employee
        cache_cleared = False
        try:
            # Clear face encoding cache
            cache_key = f"face_encoding:{employee_id}"
            if cache_manager.redis_cache.enabled:
                cache_manager.redis_cache.redis_client.delete(cache_key)
                cache_cleared = True
                logger.info(f"Cleared face encoding cache for employee: {employee_id}")
                
                # Also try to clear any recognition result caches
                # In production, you'd track which image hashes map to which employee
                try:
                    # For now, we'll just clear the encoding cache
                    # Recognition caches will expire naturally via TTL
                    pass
                except Exception:
                    pass
        except Exception as e:
            logger.warning(f"Failed to invalidate cache for {employee_id}: {str(e)}")
        
        return {
            "success": True,
            "message": f"Face encoding deleted for employee: {employee_id}",
            "cleanup": {
                "mongodb": True,
                "vector_database": vector_db_removed,
                "cache": cache_cleared
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting enhanced face encoding for employee {employee_id}: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to delete face encoding")

@app.get("/list-faces")
async def list_face_encodings():
    """List all registered face encodings with enhanced metadata"""
    try:
        faces = list(face_encodings_collection.find(
            {"active": True},
            {"encoding": 0}  # Exclude encoding data for performance
        ))
        
        # Convert ObjectId to string and add enhanced metadata
        for face in faces:
            face["_id"] = str(face["_id"])
            # Add quality grade if available
            if "quality_metrics" in face and "quality_grade" in face["quality_metrics"]:
                face["quality_grade"] = face["quality_metrics"]["quality_grade"]
        
        return {
            "success": True,
            "total_faces": len(faces),
            "faces": faces,
            "system_info": {
                "enhanced_version": True,
                "vector_database_size": vector_db_manager.get_database_stats().get('total_vectors', 0),
                "cache_enabled": cache_manager.redis_cache.enabled
            }
        }
        
    except Exception as e:
        logger.error(f"Error listing face encodings: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to list face encodings")

@app.get("/face-info/{employee_id}")
async def get_face_info(employee_id: str):
    """Get enhanced face encoding information for an employee"""
    try:
        face_info = face_encodings_collection.find_one(
            {"employee_id": employee_id, "active": True},
            {"encoding": 0}  # Exclude encoding data
        )
        
        if not face_info:
            raise HTTPException(status_code=404, detail="Face encoding not found for this employee")
        
        face_info["_id"] = str(face_info["_id"])
        
        # Add cache status
        cached_encoding = cache_manager.get_face_encoding(employee_id)
        face_info["cached"] = cached_encoding is not None
        
        return {
            "success": True,
            "face_info": face_info
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting face info for employee {employee_id}: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to get face information")


# ============== Approval Workflow Endpoints ==============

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
    
    # Add to vector database and cache
    metadata = {
        'employee_id': employee_id,
        'name': face_doc.get("name"),
        'department': face_doc.get("department"),
        'active': True,
        'quality_score': face_doc.get("quality_metrics", {}).get("overall_score", 0)
    }
    try:
        vector_db_manager.add_face_encoding(employee_id, encoding, metadata)
        cache_manager.store_face_encoding(employee_id, encoding, metadata)
    except Exception as e:
        logger.warning(f"Failed to add to vector/cache for {employee_id}: {e}")
    
    return {
        "employee_id": employee_id,
        "name": face_doc.get("name"),
        "department": face_doc.get("department"),
        "approved_at": approval_time,
        "approved_by": approver_id,
        "status": "approved"
    }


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
    """Reject a pending face registration"""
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

if __name__ == "__main__":
    logger.info("Starting Enhanced Face Recognition Service...")
    uvicorn.run(
        "main_enhanced:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    ) 