# Design Document

## Overview

This design document describes the implementation approach for two updates to the FastAPI face recognition service:
1. Adding proxy check-in support via an optional `target_employee_id` parameter
2. Fixing the `photo_url: null` issue in employer status responses

The changes are minimal and focused, modifying existing endpoint logic and response models without introducing new architectural components.

## Architecture

The existing architecture remains unchanged. The updates involve:
- Modifying the `FaceRecognitionRequest` Pydantic model to accept an optional `target_employee_id`
- Updating the `/recognize-face` endpoint logic to use `target_employee_id` when provided
- Updating the `FaceRecognitionResponse` model to include `is_proxy_checkin`
- Modifying the `serialize_face_status` function to include `photo_url`

```mermaid
sequenceDiagram
    participant Client
    participant FastAPI as /recognize-face
    participant DB as MongoDB
    participant VectorDB as Vector Database

    Client->>FastAPI: POST /recognize-face (with optional target_employee_id)
    FastAPI->>FastAPI: Determine match_employee_id
    Note over FastAPI: If target_employee_id provided, use it<br/>Otherwise use employee_id
    FastAPI->>FastAPI: Extract face encoding from image
    FastAPI->>VectorDB: Search for matching face
    VectorDB-->>FastAPI: Match results
    FastAPI->>DB: Get employee details
    DB-->>FastAPI: Employee data
    FastAPI-->>Client: Response with is_proxy_checkin flag
```

## Components and Interfaces

### Modified Components

#### 1. FaceRecognitionRequest Model

**Location:** `main.py` (line ~107)

**Current:**
```python
class FaceRecognitionRequest(BaseModel):
    employee_id: str = Field(..., description="Employee ID for verification")
    image_base64: Optional[str] = Field(None, description="Base64 encoded image")
    confidence_threshold: float = Field(0.4, ge=0.1, le=1.0)
    enable_quality_check: bool = Field(True)
    use_advanced_model: bool = Field(True)
```

**Updated:**
```python
class FaceRecognitionRequest(BaseModel):
    employee_id: str = Field(..., description="Employee ID for verification")
    image_base64: Optional[str] = Field(None, description="Base64 encoded image")
    confidence_threshold: float = Field(0.4, ge=0.1, le=1.0)
    enable_quality_check: bool = Field(True)
    use_advanced_model: bool = Field(True)
    target_employee_id: Optional[str] = Field(None, description="Target employee ID for proxy check-in")
```

#### 2. FaceRecognitionResponse Model

**Location:** `main.py` (line ~118)

**Updated to include:**
```python
class FaceRecognitionResponse(BaseModel):
    # ... existing fields ...
    is_proxy_checkin: bool = False  # NEW FIELD
```

#### 3. recognize_face Endpoint

**Location:** `main.py` (line ~1201)

**Logic Change:**
```python
# Determine which employee ID to use for face matching
match_employee_id = request.target_employee_id if request.target_employee_id else request.employee_id

# ... existing face extraction and matching logic ...

# In response, set is_proxy_checkin flag
response_data['is_proxy_checkin'] = request.target_employee_id is not None
```

#### 4. serialize_face_status Function

**Location:** `main.py` (line ~700)

**Updated to include photo_url:**
```python
def serialize_face_status(face_doc: Dict[str, Any]) -> Dict[str, Any]:
    # ... existing code ...
    
    # Add photo_url from pending_image_path or S3
    photo_url = get_employee_photo_url(face_doc)
    
    payload = {
        # ... existing fields ...
        "photo_url": photo_url,  # NEW FIELD
    }
    return payload
```

#### 5. New Helper Function: get_employee_photo_url

**Purpose:** Extract photo URL from face document, handling S3 and local storage

```python
def parse_s3_path(s3_path: str) -> tuple[str, str]:
    """
    Parse S3 path to extract bucket and key.
    s3://bucket-name/path/to/file.jpg -> (bucket-name, path/to/file.jpg)
    """
    s3_path = s3_path.replace("s3://", "")
    bucket, key = s3_path.split("/", 1)
    return bucket, key

def generate_presigned_url(bucket: str, key: str) -> str:
    """Generate a pre-signed URL for S3 object access."""
    return s3_client.generate_presigned_url(
        ClientMethod="get_object",
        Params={
            "Bucket": bucket,
            "Key": key
        },
        ExpiresIn=3600  # 1 hour
    )

def get_employee_photo_url(face_doc: Dict[str, Any]) -> Optional[str]:
    """Get the photo URL for an employee from their face encoding record."""
    pending_image_path = face_doc.get("pending_image_path")
    
    if not pending_image_path:
        return None
    
    # If S3 path, generate pre-signed URL
    if pending_image_path.startswith("s3://"):
        try:
            bucket, key = parse_s3_path(pending_image_path)
            return generate_presigned_url(bucket, key)
        except Exception:
            return None
    
    # If local path, return the path if file exists
    if os.path.exists(pending_image_path):
        return pending_image_path
    
    return None
```

## Data Models

### Request Model Changes

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| employee_id | str | Yes | - | Requesting user's employee ID |
| image_base64 | str | No | None | Base64 encoded face image |
| confidence_threshold | float | No | 0.4 | Recognition threshold (0.1-1.0) |
| enable_quality_check | bool | No | True | Enable quality assessment |
| use_advanced_model | bool | No | True | Use advanced recognition |
| **target_employee_id** | str | No | None | **NEW: Target employee for proxy check-in** |

### Response Model Changes

| Field | Type | Description |
|-------|------|-------------|
| success | bool | Operation success status |
| employee_id | str | Matched employee ID |
| name | str | Employee name |
| confidence | float | Match confidence score |
| message | str | Status message |
| face_detected | bool | Whether face was detected |
| multiple_faces | bool | Whether multiple faces detected |
| quality_score | float | Image quality score |
| quality_grade | str | Quality grade (A/B/C/D/F) |
| model_used | str | Recognition model used |
| processing_time_ms | float | Processing time |
| **is_proxy_checkin** | bool | **NEW: True if proxy check-in** |

### Face Status Response Changes

| Field | Type | Description |
|-------|------|-------------|
| employee_id | str | Employee ID |
| name | str | Employee name |
| status | str | Registration status |
| active | bool | Whether face is active |
| **photo_url** | str | **NEW: URL to employee photo** |
| ... | ... | Other existing fields |



## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Match Employee ID Selection

*For any* `/recognize-face` request, the employee ID used for face matching SHALL equal `target_employee_id` if it is provided and non-null, otherwise it SHALL equal `employee_id`.

**Validates: Requirements 1.1, 1.2**

### Property 2: Proxy Check-In Flag Consistency

*For any* successful `/recognize-face` response, the `is_proxy_checkin` field SHALL be `true` if and only if `target_employee_id` was provided in the request.

**Validates: Requirements 1.3, 1.4**

### Property 3: Photo URL Reflects Storage Type

*For any* face encoding record serialized by `serialize_face_status`:
- If `pending_image_path` starts with "s3://", then `photo_url` SHALL be a valid pre-signed URL (starting with "https://")
- If `pending_image_path` is a valid local path, then `photo_url` SHALL equal that path
- If `pending_image_path` is null or empty, then `photo_url` SHALL be null

**Validates: Requirements 2.1, 2.2, 2.3, 2.4**

### Property 4: S3 Path Parsing Round-Trip

*For any* valid S3 path in the format `s3://bucket-name/path/to/file`, parsing the path SHALL correctly extract the bucket name and object key such that reconstructing the path produces the original value.

**Validates: Requirements 4.1**

### Property 5: Pre-Signed URL Expiration

*For any* generated pre-signed URL, the URL SHALL contain an expiration parameter set to 3600 seconds.

**Validates: Requirements 4.3**

## Error Handling

### Proxy Check-In Errors

| Scenario | HTTP Status | Error Response |
|----------|-------------|----------------|
| `target_employee_id` provided but no face encoding exists | 200 | `{"success": false, "message": "No registered face found for target employee {id}"}` |
| Invalid `target_employee_id` format | 422 | Pydantic validation error |
| Face not detected in image | 200 | `{"success": false, "message": "No face detected in the image"}` |

### Photo URL Errors

| Scenario | Behavior |
|----------|----------|
| S3 path but S3 unavailable | Return null (graceful degradation) |
| S3 path format invalid | Return null |
| Local path but file missing | Return null |
| No `pending_image_path` stored | Return null |
| AWS credentials missing | Return null (log error) |

## Testing Strategy

### Unit Tests

Unit tests verify specific examples and edge cases:

1. **Request Model Validation**
   - Test `FaceRecognitionRequest` accepts `target_employee_id` as optional
   - Test request without `target_employee_id` is valid
   - Test request with `target_employee_id` is valid

2. **Photo URL Helper Function**
   - Test `get_employee_photo_url` with S3 path returns pre-signed URL
   - Test `get_employee_photo_url` with local path returns path
   - Test `get_employee_photo_url` with null returns null
   - Test `get_employee_photo_url` with non-existent local path returns null
   - Test `parse_s3_path` correctly extracts bucket and key
   - Test `generate_presigned_url` returns valid URL with expiration

3. **Response Model**
   - Test `FaceRecognitionResponse` includes `is_proxy_checkin` field
   - Test default value of `is_proxy_checkin` is `false`

### Property-Based Tests

Property-based tests validate universal properties across many generated inputs using **pytest** with **hypothesis**.

**Configuration:**
- Minimum 100 iterations per property test
- Each test tagged with: **Feature: fastapi-face-recognition-updates, Property {N}: {description}**

1. **Property Test: Match Employee ID Selection**
   - Generate random `employee_id` and optional `target_employee_id`
   - Verify the logic selects the correct ID for matching
   - **Feature: fastapi-face-recognition-updates, Property 1: Match Employee ID Selection**

2. **Property Test: Proxy Check-In Flag Consistency**
   - Generate requests with and without `target_employee_id`
   - Verify `is_proxy_checkin` matches presence of `target_employee_id`
   - **Feature: fastapi-face-recognition-updates, Property 2: Proxy Check-In Flag Consistency**

3. **Property Test: Photo URL Reflects Storage Type**
   - Generate face documents with various `pending_image_path` values (S3, local, null)
   - Verify `photo_url` output matches expected behavior (pre-signed URL for S3, path for local, null otherwise)
   - **Feature: fastapi-face-recognition-updates, Property 3: Photo URL Reflects Storage Type**

4. **Property Test: S3 Path Parsing Round-Trip**
   - Generate random valid S3 paths with various bucket names and keys
   - Verify parsing and reconstruction produces original path
   - **Feature: fastapi-face-recognition-updates, Property 4: S3 Path Parsing Round-Trip**

### Integration Tests

1. **End-to-End Proxy Check-In**
   - Register a face for an employee
   - Approve the face
   - Call `/recognize-face` with `target_employee_id`
   - Verify response includes correct employee and `is_proxy_checkin: true`

2. **End-to-End Self Check-In**
   - Call `/recognize-face` without `target_employee_id`
   - Verify response includes `is_proxy_checkin: false`

3. **Employer Status with Photo URL**
   - Register and approve a face
   - Call `/employer-face-status`
   - Verify response includes `photo_url` with actual value
