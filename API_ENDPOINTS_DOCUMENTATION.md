# Face Recognition API - Complete Endpoints Documentation

## Base URL
```
http://localhost:8000
```

## Interactive API Documentation
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

---

## 📋 Table of Contents
1. [Health & Status Endpoints](#health--status-endpoints)
2. [Face Registration Endpoints](#face-registration-endpoints)
3. [Face Recognition Endpoints](#face-recognition-endpoints)
4. [Face Status Endpoints](#face-status-endpoints)
5. [Face Management Endpoints](#face-management-endpoints)
6. [Approval Workflow Endpoints](#approval-workflow-endpoints)

---

## 🏥 Health & Status Endpoints

### 1. GET `/` - Root Endpoint
**Description**: Root endpoint with enhanced service health status

**Response**:
```json
{
  "status": "healthy",
  "service": "Enhanced Face Recognition API",
  "version": "2.0.0",
  "timestamp": "2024-01-01T12:00:00",
  "enhanced_features_available": true,
  "mongodb_connected": true,
  "advanced_models_loaded": ["insightface_arcface"],
  "vector_database_status": {...},
  "cache_status": {...}
}
```

**Working**:
- Tests MongoDB connection
- Checks if enhanced features are available
- Returns loaded models, vector database status, and cache status
- Used for monitoring and health checks

---

### 2. GET `/health` - Health Check
**Description**: Detailed health check endpoint (same as root endpoint)

**Response**: Same as `/` endpoint

**Working**:
- Identical to root endpoint
- Provides comprehensive service status
- Useful for load balancers and monitoring systems

---

## 👤 Face Registration Endpoints

### 3. POST `/register-face` - Register New Face
**Description**: Register a new face encoding for an employee with enhanced features

**Request Body**:
```json
{
  "employee_id": "string (required)",
  "name": "string (required)",
  "image_base64": "string (required)",
  "department": "string (optional)",
  "requested_by": "string (optional)",
  "enable_preprocessing": true
}
```

**Response**:
```json
{
  "success": true,
  "message": "Face submitted for approval",
  "employee_id": "EMP001",
  "encoding_id": "507f1f77bcf86cd799439011",
  "timestamp": "2024-01-01T12:00:00",
  "status": "pending_approval",
  "quality_metrics": {
    "overall_score": 0.85,
    "quality_grade": "A",
    "brightness": 120,
    "sharpness": 0.75
  },
  "preprocessing_applied": ["normalization", "enhancement"]
}
```

**Working**:
1. Decodes base64 image
2. Saves pending image locally (and optionally to S3)
3. Extracts face encoding using advanced models
4. Performs quality assessment
5. Applies image preprocessing (if enabled)
6. Stores encoding in MongoDB with `active=false` and `status="pending_approval"`
7. Returns quality metrics and preprocessing details

**Error Cases**:
- **400**: No face detected, multiple faces, or encoding extraction failed
- **500**: Server error during registration

**Notes**:
- Face is stored as **pending** until approved
- Only approved faces can be used for recognition
- Quality metrics help reviewers assess image quality

---

## 🔍 Face Recognition Endpoints

### 4. POST `/recognize-face` - Recognize Face (Base64)
**Description**: Recognize a face from base64 encoded image and return employee information

**Request Body**:
```json
{
  "employee_id": "string (required)",
  "image_base64": "string (required)",
  "confidence_threshold": 0.4,
  "enable_quality_check": true,
  "use_advanced_model": true
}
```

**Response**:
```json
{
  "success": true,
  "employee_id": "EMP001",
  "name": "John Doe",
  "confidence": 0.92,
  "message": "Face recognized successfully",
  "timestamp": "2024-01-01T12:00:00",
  "face_detected": true,
  "multiple_faces": false,
  "quality_score": 0.85,
  "quality_grade": "A",
  "model_used": "insightface_arcface",
  "processing_time_ms": 234.5
}
```

**Working**:
1. Checks cache for previously recognized images (if Redis available)
2. Decodes base64 image
3. Extracts face encoding with preprocessing and quality checks
4. Searches for matching face in database (only active/approved faces)
5. Calculates confidence score using cosine similarity
6. Returns match if confidence exceeds threshold
7. Caches result for faster subsequent requests

**Error Cases**:
- **400**: No face detected, multiple faces, or invalid image
- **500**: Server error during recognition

**Notes**:
- Only recognizes faces that are **approved** (`active=true`)
- Uses vector database (FAISS/ANNOY) for fast similarity search
- Supports caching for improved performance

---

### 5. POST `/recognize-face-file` - Recognize Face (File Upload)
**Description**: Recognize a face from uploaded image file

**Request**:
- **Method**: POST (multipart/form-data)
- **Parameters**:
  - `file`: Image file (required)
  - `employee_id`: string (optional)
  - `confidence_threshold`: float (default: 0.4)

**Response**: Same as `/recognize-face`

**Working**:
1. Validates uploaded file type and size
2. Processes image file
3. Extracts face encoding
4. Finds matching face in database
5. Returns recognition result

**Error Cases**:
- **400**: Invalid file type or file too large (>10MB)
- **500**: Server error

**Notes**:
- Alternative to base64 endpoint for file uploads
- Maximum file size: 10MB
- Supported formats: JPG, JPEG, PNG, BMP

---

## 📊 Face Status Endpoints

### 6. GET `/face-status/{employee_id}` - Employee Face Status
**Description**: Fetch the latest face registration status for a single employee

**Path Parameters**:
- `employee_id`: string (required)

**Response**:
```json
{
  "success": true,
  "status": {
    "employee_id": "EMP001",
    "name": "John Doe",
    "department": "Engineering",
    "status": "approved",
    "status_display": "approved",
    "active": true,
    "requested_at": "2024-01-01T12:00:00",
    "approved_at": "2024-01-01T12:05:00",
    "rejected_at": null,
    "requested_by": "admin",
    "approved_by": "reviewer01",
    "rejected_by": null,
    "approval_comments": "Verified ID",
    "rejection_comments": null,
    "quality_score": 0.87,
    "quality_grade": "A"
  }
}
```

**Working**:
- Looks up the employee's face record
- Returns status metadata without exposing the encoding vector
- Includes timestamps and comments for audit trail

**Error Cases**:
- **404**: No face record found for the employee
- **500**: Server error

---

### 7. GET `/employer-face-status` - Employer Status Dashboard
**Description**: Provide employers a consolidated view of all employee face statuses

**Query Parameters**:
- `department`: string (optional) – filter employees by department

**Response**:
```json
{
  "success": true,
  "filters": {
    "department": "Engineering"
  },
  "summary": {
    "total": 42,
    "pending": 5,
    "approved": 34,
    "rejected": 2,
    "other": 1
  },
  "statuses": {
    "pending": [...],
    "approved": [...],
    "rejected": [...],
    "other": [...]
  }
}
```

**Working**:
1. Queries MongoDB for all face records (optionally filtered by department)
2. Normalizes internal status values into `pending`, `approved`, `rejected`
3. Returns both aggregated counts and detailed employee lists per status bucket

**Notes**:
- Helpful for employer dashboards or admin portals
- Lists include the same metadata returned by `/face-status/{employee_id}`
- `other` bucket captures any legacy or unknown status values

---

## 📊 Face Management Endpoints

### 8. GET `/list-faces` - List All Registered Faces
**Description**: List all registered and active face encodings

**Response**:
```json
{
  "success": true,
  "total_faces": 150,
  "faces": [
    {
      "_id": "507f1f77bcf86cd799439011",
      "employee_id": "EMP001",
      "name": "John Doe",
      "department": "Engineering",
      "active": true,
      "status": "approved",
      "created_at": "2024-01-01T12:00:00",
      "quality_metrics": {...}
    }
  ]
}
```

**Working**:
- Queries MongoDB for all faces with `active=true`
- Excludes encoding data for performance
- Returns metadata for all registered faces

**Notes**:
- Only returns active/approved faces
- Encoding vectors are excluded to reduce response size

---

### 9. GET `/face-info/{employee_id}` - Get Face Information
**Description**: Get detailed face encoding information for a specific employee

**Path Parameters**:
- `employee_id`: string (required)

**Response**:
```json
{
  "success": true,
  "employee_id": "EMP001",
  "name": "John Doe",
  "department": "Engineering",
  "active": true,
  "status": "approved",
  "created_at": "2024-01-01T12:00:00",
  "approved_at": "2024-01-01T12:05:00",
  "quality_metrics": {...},
  "preprocessing_applied": [...]
}
```

**Working**:
- Finds face record by employee_id
- Returns all metadata except encoding vector
- Includes quality metrics and preprocessing info

**Error Cases**:
- **404**: Face encoding not found for employee

---

### 10. DELETE `/delete-face/{employee_id}` - Delete Face Encoding
**Description**: Delete face encoding for an employee with complete cleanup

**Path Parameters**:
- `employee_id`: string (required)

**Response**:
```json
{
  "success": true,
  "message": "Face encoding deleted successfully",
  "employee_id": "EMP001",
  "cleanup": {
    "mongodb_deleted": true,
    "local_file_deleted": true,
    "s3_file_deleted": true,
    "vector_db_removed": true,
    "cache_cleared": true
  }
}
```

**Working**:
1. Removes face encoding from MongoDB
2. Deletes local image file
3. Removes from S3 (if stored there)
4. Removes from vector database
5. Clears cache entries
6. Returns cleanup status

**Error Cases**:
- **404**: Face encoding not found
- **500**: Server error during deletion

**Notes**:
- Performs complete cleanup across all storage systems
- Cannot be undone

---

## ✅ Approval Workflow Endpoints

### 11. GET `/pending-face-approvals` - List Pending Approvals
**Description**: List all faces waiting for approval

**Response**:
```json
{
  "success": true,
  "total_pending": 5,
  "pending_faces": [
    {
      "employee_id": "EMP002",
      "name": "Jane Smith",
      "department": "HR",
      "requested_by": "admin",
      "requested_at": "2024-01-01T12:00:00",
      "quality_score": 0.82,
      "quality_grade": "B",
      "status": "pending_approval",
      "image_base64": "data:image/jpeg;base64,..."
    }
  ]
}
```

**Working**:
1. Queries MongoDB for faces with `status="pending_approval"`
2. Loads image from local storage or S3
3. Converts image to base64 for preview
4. Returns list with quality metrics and metadata

**Notes**:
- Includes base64 image preview for reviewers
- Images are loaded from local `uploads/` folder or S3
- Quality scores help reviewers make decisions

---

### 12. POST `/approve-face` - Approve Face Registration
**Description**: Approve a pending face registration and activate it

**Request Body**:
```json
{
  "employee_id": "string (required)",
  "approver_id": "string (optional)",
  "comments": "string (optional)"
}
```

**Response**:
```json
{
  "success": true,
  "message": "Face approved for employee EMP002",
  "data": {
    "employee_id": "EMP002",
    "status": "approved",
    "active": true,
    "approved_at": "2024-01-01T12:05:00",
    "approver_id": "admin",
    "vector_db_added": true,
    "cache_updated": true
  }
}
```

**Working**:
1. Finds pending face registration
2. Updates status to `"approved"` and `active=true`
3. Adds face encoding to vector database for fast search
4. Updates cache
5. Records approval metadata (approver, timestamp, comments)

**Error Cases**:
- **404**: Face registration not found
- **400**: Face is not in pending status
- **500**: Server error

**Notes**:
- Once approved, face becomes available for recognition
- Adds encoding to vector database for optimized search

---

### 13. POST `/reject-face` - Reject Face Registration
**Description**: Reject a pending face registration without deleting the record

**Request Body**:
```json
{
  "employee_id": "string (required)",
  "approver_id": "string (optional)",
  "comments": "string (optional)"
}
```

**Response**:
```json
{
  "success": true,
  "message": "Face registration rejected for employee EMP002",
  "rejection": {
    "approver_id": "admin",
    "rejected_at": "2024-01-01T12:06:00",
    "comments": "Image quality too low"
  }
}
```

**Working**:
1. Validates face record is still pending approval
2. Updates record with `status="rejected"` and `active=false`
3. Stores rejection metadata (who, when, why)
4. Removes any cached/vector entries if they were preloaded
5. Preserves the stored encoding and pending assets for audit or future resubmission

**Error Cases**:
- **404**: Face registration not found
- **400**: Only pending registrations can be rejected
- **500**: Server error

**Notes**:
- Rejected records remain in MongoDB for traceability
- Images/Pending assets are retained so the employee can resubmit quickly
- Use comments to document why the registration was rejected

---

## 🔄 Complete Workflow Example

### Registration to Recognition Flow:

1. **Register Face** → `POST /register-face`
   - Face stored with `status="pending_approval"` and `active=false`
   - Image saved locally/S3 for review

2. **Review Pending** → `GET /pending-face-approvals`
   - Reviewer sees all pending faces with preview images
   - Quality scores help decision making

3. **Approve/Reject** → `POST /approve-face` or `POST /reject-face`
   - **Approve**: Sets `active=true`, adds to vector DB
   - **Reject**: Deletes registration completely

4. **Recognize Face** → `POST /recognize-face`
   - Only recognizes faces with `active=true`
   - Uses vector database for fast matching
   - Returns confidence score and employee info

---

## 🔐 Authentication

Currently, the API uses:
- **JWT Bearer Token** (via `HTTPBearer` security scheme)
- Token should be included in `Authorization` header: `Bearer <token>`

**Note**: Some endpoints may not require authentication depending on your configuration.

---

## 📝 Request/Response Formats

### Base64 Image Format
Images should be base64 encoded. Can include data URL prefix:
```
data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQ...
```
Or just the base64 string:
```
/9j/4AAQSkZJRgABAQAAAQ...
```

### Error Response Format
```json
{
  "detail": "Error message or object"
}
```

---

## ⚙️ Configuration Impact

### Enhanced Features Available
When `ENHANCED_FEATURES_AVAILABLE=true`:
- Advanced face recognition models (InsightFace, FaceNet)
- Vector database for fast similarity search (FAISS/ANNOY)
- Redis caching for improved performance
- Image quality assessment
- Advanced preprocessing

### Without Enhanced Features
- Falls back to basic face recognition
- In-memory storage for encodings
- No caching
- Basic preprocessing

---

## 🚀 Performance Notes

- **Face Recognition**: ~1-3 seconds per request
- **Caching**: Redis cache reduces recognition time for repeated images
- **Vector Database**: FAISS/ANNOY enables fast similarity search across thousands of faces
- **Concurrent Requests**: Supports 50+ concurrent face recognition requests

---

## 📚 Additional Resources

- **Swagger Documentation**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **Health Check**: http://localhost:8000/health

---

## 🔧 Common Use Cases

### 1. Employee Onboarding
```
POST /register-face → GET /pending-face-approvals → POST /approve-face
```

### 2. Attendance Check-in
```
POST /recognize-face → Returns employee_id and confidence
```

### 3. Face Management
```
GET /list-faces → GET /face-info/{employee_id} → DELETE /delete-face/{employee_id}
```

### 4. Quality Review
```
GET /pending-face-approvals → Review quality_score → POST /approve-face or /reject-face
```

---

**Last Updated**: Based on main.py analysis
**API Version**: 2.0.0 (with enhanced features) / 1.0.0 (basic)

