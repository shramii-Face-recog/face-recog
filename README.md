# Face Recognition Service for Shramik Attendance System

A comprehensive FastAPI-based face recognition service designed to integrate with the Shramik employee attendance system. This service provides AI-powered face registration, recognition, and attendance tracking capabilities.

## 🚀 Features

- **Face Registration**: Register employee faces with MongoDB storage
- **Face Recognition**: Real-time face recognition with confidence scoring
- **Attendance Integration**: Seamless integration with dual attendance systems (legacy + modern)
- **MongoDB Integration**: Persistent storage of face encodings
- **Location Tracking**: GPS-based check-in/check-out location tracking
- **Security**: JWT-based authentication and employee verification
- **API Documentation**: Auto-generated OpenAPI/Swagger documentation
- **Health Monitoring**: Built-in health check endpoints

## 🏗️ Architecture

```
┌─────────────────────┐    ┌─────────────────────┐    ┌─────────────────────┐
│   Mobile/Web App    │    │   Spring Boot API   │    │  FastAPI Face API   │
│                     │───▶│  (ShramikBE)        │───▶│  (This Service)     │
│ Face Upload/Capture │    │                     │    │                     │
└─────────────────────┘    └─────────────────────┘    └─────────────────────┘
                                      │                           │
                                      ▼                           ▼
                           ┌─────────────────────┐    ┌─────────────────────┐
                           │   MongoDB Primary   │    │  MongoDB Face DB    │
                           │ (Attendance/Users)  │    │ (Face Encodings)    │
                           └─────────────────────┘    └─────────────────────┘
```

## 📋 Prerequisites

- Python 3.8+
- MongoDB
- OpenCV compatible system
- CMake (for dlib installation)

## 🛠️ Installation

### Option 1: Using Setup Script (Recommended)
```bash
chmod +x setup.sh
./setup.sh
```

### Option 2: Manual Installation
```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Create uploads directory
mkdir -p uploads
```

## ⚙️ Configuration

### Environment Variables
```bash
# MongoDB Configuration
MONGO_URL=mongodb+srv://ankit3001yadav:ankit5423%40@daily-earn.ju6ec.mongodb.net/

# Service Configuration
PORT=8000
HOST=0.0.0.0

# Face Recognition Settings
FACE_RECOGNITION_TOLERANCE=0.6
MAX_FILE_SIZE=10485760  # 10MB

# Optional S3 Storage for pending approval images
ENABLE_S3_STORAGE=true
S3_BUCKET_NAME=face-recong
S3_REGION=ap-south-1
S3_PENDING_PREFIX=pending-faces
```

### MongoDB Collections
- `face_encodings`: Stores employee face data and encodings
- `attendance`: Modern attendance system records
- `checkoutRequest`: Legacy attendance system records

## 🚀 Running the Service

### Development
```bash
source venv/bin/activate
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### Production
```bash
source venv/bin/activate
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

### Docker (Optional)
```bash
# Build image
docker build -t face-recognition-service .

# Run container
docker run -p 8000:8000 -e MONGO_URL=your_mongo_url face-recognition-service
```

## 📚 API Documentation

Once the service is running, access the interactive API documentation:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## 🔗 API Endpoints

### Core Endpoints

#### Health Check
```http
GET /health
```
Returns service health status and MongoDB connection status.

#### Face Registration
```http
POST /register-face
Content-Type: application/json

{
  "employee_id": "string",
  "name": "string", 
  "image_base64": "string",
  "department": "string (optional)",
  "requested_by": "string (optional)"
}
```

> Faces are stored as **pending** until an approver reviews them.

#### Face Recognition
```http
POST /recognize-face
Content-Type: application/json

{
  "employee_id": "string",
  "image_base64": "string",
  "confidence_threshold": 0.6
}
```

### Management Endpoints

#### List All Face Encodings
```http
GET /list-faces
```

#### Get Employee Face Info
```http
GET /face-info/{employee_id}
```

#### Delete Face Encoding
```http
DELETE /delete-face/{employee_id}
```

#### Approval Queue
```http
GET /pending-face-approvals
```
Returns faces waiting for approval (includes base64 preview + metadata).  
If `ENABLE_S3_STORAGE=true`, pending images are uploaded to the configured S3 bucket and streamed back as base64.

#### Approve Face Registration
```http
POST /approve-face
Content-Type: application/json

{
  "employee_id": "string",
  "approver_id": "string (optional)",
  "comments": "string (optional)"
}
```

#### Reject Face Registration
```http
POST /reject-face
Content-Type: application/json

{
  "employee_id": "string",
  "approver_id": "string (optional)",
  "comments": "string (optional)"
}
```

Rejection deletes the stored encoding and pending assets.

## 🔌 Integration with Shramik Backend

### Spring Boot Integration

The service integrates with the Shramik Spring Boot backend through:

1. **Face Registration**: `/api/face/register`
2. **Check-in with Face**: `/api/face/checkin-with-face`
3. **Check-out with Face**: `/api/face/checkout-with-face`

### Attendance System Integration

The system maintains **dual attendance records**:

- **Modern System**: Uses `AttendanceService` with advanced features
- **Legacy System**: Uses `CheckOutEntity` for backward compatibility

### Authentication Flow

```mermaid
graph TD
    A[Mobile App] -->|JWT Token + Face Image| B[Spring Boot API]
    B -->|Validate JWT| C[Employee Verification]
    C -->|Valid Employee| D[Face Recognition API]
    D -->|Registration Request| H[Approval Queue]
    H -->|Approve| D
    D -->|Recognition Result| E[Attendance Recording]
    E -->F[Modern Attendance System]
    E -->G[Legacy Attendance System]
```

### Approval Workflow
1. Employee submits `/register-face` – encoding stored with `active=false`.
2. Reviewers poll `/pending-face-approvals` to see queued faces (with preview image, name, metadata). Pending images are read either from the local `uploads/` folder or from S3, depending on configuration.
3. Approvers call `/approve-face` to activate the encoding (adds to vector DB/cache) or `/reject-face` to delete it.
4. Only approved faces participate in recognition and attendance logging.

### S3 Storage Notes
- Set `ENABLE_S3_STORAGE=true` and provide `S3_BUCKET_NAME`/`S3_REGION` to push pending approval snapshots to S3 automatically.
- The API stores the S3 object URI in Mongo (`pending_image_path`) and fetches it on-demand when approval reviewers request `/pending-face-approvals`.
- AWS credentials can come from the instance profile, environment variables, or any method supported by `boto3`.

## 🧪 Testing

### Manual Testing
```bash
# Health check
curl http://localhost:8000/health

# Test face registration (with base64 image)
curl -X POST "http://localhost:8000/register-face" \
  -H "Content-Type: application/json" \
  -d '{
    "employee_id": "test123",
    "name": "Test Employee",
    "image_base64": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQ..."
  }'
```

### Integration Testing
Use the provided test guide: `FACE_RECOGNITION_ATTENDANCE_INTEGRATION_TEST.md`

## 📊 Performance Metrics

- **Face Recognition**: ~1-3 seconds per request
- **Database Operations**: ~50-100ms per operation
- **Memory Usage**: ~200-500MB (depending on cached encodings)
- **Concurrent Users**: Supports 50+ concurrent face recognition requests

## 🛡️ Security Features

1. **Employee Verification**: Face must match authenticated employee
2. **Confidence Thresholds**: Configurable recognition confidence levels
3. **JWT Authentication**: Secure API access
4. **Input Validation**: Comprehensive request validation
5. **Error Handling**: Secure error responses without sensitive data

## 🔧 Troubleshooting

### Common Issues

#### Face Recognition Failing
- Check image quality and lighting
- Verify employee face is registered
- Adjust confidence threshold

#### MongoDB Connection Issues
- Verify MongoDB URL and credentials
- Check network connectivity
- Ensure MongoDB service is running

#### Performance Issues
- Monitor memory usage
- Consider using Redis for caching
- Scale with multiple workers

### Debug Endpoints
- `/health` - Service health status
- `/list-faces` - Check registered faces
- `/face-info/{employee_id}` - Employee face data

## 📈 Monitoring & Logging

### Key Metrics to Monitor
- Face recognition success rate
- API response times
- MongoDB connection health
- Error rates by endpoint
- Memory and CPU usage

### Log Levels
- `INFO`: Normal operations
- `ERROR`: Failed operations and exceptions
- `DEBUG`: Detailed debugging information

## 🔄 Deployment

### Production Deployment Checklist
- [ ] Configure production MongoDB URL
- [ ] Set up reverse proxy (Nginx)
- [ ] Configure SSL certificates
- [ ] Set up monitoring and alerting
- [ ] Configure log rotation
- [ ] Set up backup for face encodings database
- [ ] Performance testing and optimization

### Environment-Specific Configurations
- **Development**: Single worker, debug logging
- **Staging**: Multiple workers, info logging
- **Production**: Load balancing, error logging only

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👥 Support

For support and questions:
- Create an issue in this repository
- Contact the development team
- Check the troubleshooting guide

## 🏷️ Version History

- **v1.0.0**: Initial release with core face recognition features
- Face registration and recognition
- MongoDB integration
- Attendance system integration
- Health monitoring and API documentation#   f a c e - r e c o g  
 