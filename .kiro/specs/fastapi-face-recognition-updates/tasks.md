# Implementation Plan: FastAPI Face Recognition Updates

## Overview

This implementation plan covers two updates to the FastAPI face recognition service:
1. Adding proxy check-in support via `target_employee_id` parameter
2. Fixing `photo_url: null` in employer status responses

The implementation follows an incremental approach, updating models first, then endpoint logic, and finally adding tests.

## Tasks

- [x] 1. Update Request and Response Models
  - [x] 1.1 Add `target_employee_id` field to `FaceRecognitionRequest` model
    - Add `target_employee_id: Optional[str] = Field(None, description="Target employee ID for proxy check-in")` to the model
    - Location: `main.py` line ~107
    - _Requirements: 1.5_

  - [x] 1.2 Add `is_proxy_checkin` field to `FaceRecognitionResponse` model
    - Add `is_proxy_checkin: bool = False` to the response model
    - Location: `main.py` line ~118
    - _Requirements: 3.1_

- [x] 2. Implement Proxy Check-In Logic
  - [x] 2.1 Update `/recognize-face` endpoint to support proxy check-in
    - Determine `match_employee_id` based on `target_employee_id` presence
    - Use `match_employee_id` for face matching instead of `employee_id`
    - Set `is_proxy_checkin` flag in response based on whether `target_employee_id` was provided
    - Location: `main.py` line ~1201
    - _Requirements: 1.1, 1.2, 1.3, 1.4_

  - [ ]* 2.2 Write property test for match employee ID selection
    - **Property 1: Match Employee ID Selection**
    - **Validates: Requirements 1.1, 1.2**

  - [ ]* 2.3 Write property test for proxy check-in flag consistency
    - **Property 2: Proxy Check-In Flag Consistency**
    - **Validates: Requirements 1.3, 1.4**

- [x] 3. Checkpoint - Verify proxy check-in functionality
  - Ensure all tests pass, ask the user if questions arise.

- [x] 4. Implement Photo URL Fix
  - [x] 4.1 Create `get_employee_photo_url` helper function
    - Extract photo URL from face document's `pending_image_path` field
    - Handle S3 paths (return as-is)
    - Handle local paths (return if file exists)
    - Return None if no path or file doesn't exist
    - Location: `main.py` after `serialize_face_status` function (~line 730)
    - _Requirements: 2.2, 2.3, 2.4, 2.5_

  - [x] 4.2 Update `serialize_face_status` to include `photo_url`
    - Call `get_employee_photo_url` and add result to payload
    - Location: `main.py` line ~700
    - _Requirements: 2.1_

  - [ ]* 4.3 Write property test for photo URL reflects storage type
    - **Property 3: Photo URL Reflects Storage Type**
    - **Validates: Requirements 2.1, 2.2, 2.3, 2.4**

- [x] 5. Checkpoint - Verify photo URL fix
  - Ensure all tests pass, ask the user if questions arise.

- [x] 8. Implement S3 Pre-Signed URL Generation
  - [x] 8.1 Create `parse_s3_path` helper function
    - Parse S3 path format `s3://bucket-name/path/to/file` to extract bucket and key
    - Handle edge cases (missing key, invalid format)
    - Location: `main.py` near other helper functions
    - _Requirements: 4.1, 4.5_

  - [x] 8.2 Create `generate_presigned_url` function
    - Use boto3 S3 client to generate pre-signed URL
    - Set expiration to 3600 seconds (1 hour)
    - Use `get_object` client method
    - Location: `main.py` near S3 helper functions
    - _Requirements: 4.2, 4.3, 4.6_

  - [x] 8.3 Update `get_employee_photo_url` to use pre-signed URLs
    - Replace raw S3 path return with pre-signed URL generation
    - Add error handling for S3 client failures
    - Return null on errors instead of raw S3 path
    - _Requirements: 4.4, 4.5_

  - [ ]* 8.4 Write property test for S3 path parsing round-trip
    - **Property 4: S3 Path Parsing Round-Trip**
    - **Validates: Requirements 4.1**

- [x] 9. Checkpoint - Verify S3 pre-signed URL functionality
  - Ensure all tests pass, ask the user if questions arise.

- [x] 6. Update main_enhanced.py for consistency
  - [x] 6.1 Apply same model changes to `main_enhanced.py`
    - Add `target_employee_id` to `FaceRecognitionRequest`
    - Add `is_proxy_checkin` to `EnhancedFaceRecognitionResponse`
    - Update `/recognize-face` endpoint logic
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 3.1_

  - [x] 6.2 Apply S3 pre-signed URL changes to `main_enhanced.py`
    - Add `parse_s3_path` and `generate_presigned_url` functions
    - Update `get_employee_photo_url` to use pre-signed URLs
    - _Requirements: 4.1, 4.2, 4.3, 4.4_

- [x] 10. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Checkpoints ensure incremental validation
- Property tests validate universal correctness properties
- The implementation modifies existing files rather than creating new ones
