# Requirements Document

## Introduction

This document specifies the requirements for two updates to the FastAPI face recognition service:
1. Adding proxy check-in support to the `/recognize-face` endpoint via an optional `target_employee_id` parameter
2. Fixing the `photo_url: null` issue in the `/employer-face-status` endpoint

These updates enable employers to perform check-ins on behalf of employees and ensure employee photo URLs are properly returned in status queries.

## Glossary

- **Face_Recognition_Service**: The FastAPI-based service that handles face encoding, registration, and recognition operations
- **Proxy_Check_In**: A check-in operation where an employer or manager performs face recognition on behalf of a target employee
- **Self_Check_In**: A standard check-in where an employee performs face recognition for themselves
- **Target_Employee**: The employee whose face is being matched during a proxy check-in operation
- **Requesting_User**: The employer or manager initiating a proxy check-in request
- **Photo_URL**: The URL pointing to an employee's registered face photo, stored in S3 or locally
- **Face_Encoding**: A numerical vector representation of facial features used for matching
- **Pre_Signed_URL**: A time-limited URL that provides temporary access to an S3 object without requiring AWS credentials
- **S3_Path**: A URI in the format `s3://bucket-name/path/to/object` identifying an object in Amazon S3

## Requirements

### Requirement 1: Proxy Check-In Support

**User Story:** As an employer, I want to perform face recognition on behalf of an employee, so that I can complete proxy check-ins when employees cannot check in themselves.

#### Acceptance Criteria

1. WHEN a `/recognize-face` request includes a `target_employee_id` parameter, THE Face_Recognition_Service SHALL use the `target_employee_id` for face matching instead of `employee_id`
2. WHEN a `/recognize-face` request does not include a `target_employee_id` parameter, THE Face_Recognition_Service SHALL use the `employee_id` for face matching (self check-in behavior)
3. WHEN a proxy check-in succeeds, THE Face_Recognition_Service SHALL return `is_proxy_checkin: true` in the response
4. WHEN a self check-in succeeds, THE Face_Recognition_Service SHALL return `is_proxy_checkin: false` in the response
5. THE Face_Recognition_Service SHALL accept `target_employee_id` as an optional string parameter in the request body
6. WHEN `target_employee_id` is provided but no face encoding exists for that employee, THE Face_Recognition_Service SHALL return an appropriate error message indicating the target employee has no registered face

### Requirement 2: Photo URL in Employer Status

**User Story:** As an employer, I want to see employee photo URLs in the face status response, so that I can display employee photos in my dashboard.

#### Acceptance Criteria

1. WHEN the `/employer-face-status` endpoint returns employee data, THE Face_Recognition_Service SHALL include the `photo_url` field with the actual URL value
2. WHEN an employee has a photo stored in S3, THE Face_Recognition_Service SHALL generate a pre-signed URL with 1-hour expiration for secure access
3. WHEN an employee has a photo stored locally, THE Face_Recognition_Service SHALL return the local file path or a URL to access the photo
4. WHEN an employee has no photo available, THE Face_Recognition_Service SHALL return `photo_url: null`
5. THE Face_Recognition_Service SHALL check the `pending_image_path` field in the face encoding record to retrieve the photo URL

### Requirement 4: S3 Pre-Signed URL Generation

**User Story:** As an API consumer, I want to receive usable pre-signed URLs for S3-stored images, so that I can directly access employee photos without needing S3 credentials.

#### Acceptance Criteria

1. WHEN parsing an S3 path, THE Face_Recognition_Service SHALL extract the bucket name and object key from the `s3://bucket-name/path/to/file` format
2. WHEN generating a pre-signed URL, THE Face_Recognition_Service SHALL use AWS credentials configured in the environment
3. WHEN generating a pre-signed URL, THE Face_Recognition_Service SHALL set the expiration time to 3600 seconds (1 hour)
4. WHEN returning employee data with S3-stored images, THE Face_Recognition_Service SHALL replace raw S3 paths with pre-signed URLs
5. IF the S3 path format is invalid, THEN THE Face_Recognition_Service SHALL return null for the photo URL
6. THE Face_Recognition_Service SHALL use the `get_object` client method for generating pre-signed URLs

### Requirement 3: Response Schema Updates

**User Story:** As an API consumer, I want consistent and documented response schemas, so that I can properly integrate with the face recognition service.

#### Acceptance Criteria

1. THE Face_Recognition_Service SHALL include `is_proxy_checkin` as a boolean field in the `/recognize-face` success response
2. THE Face_Recognition_Service SHALL include `photo_url` as an optional string field in the `/employer-face-status` employee records
3. WHEN serializing face status records, THE Face_Recognition_Service SHALL include the photo URL from the stored face encoding data
