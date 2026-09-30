"""
Simple S3 manager used for pending face image storage
"""
import logging
import traceback
from typing import Optional

try:
    import boto3
    from botocore.exceptions import BotoCoreError, ClientError
    BOTO3_AVAILABLE = True
except ImportError:
    BOTO3_AVAILABLE = False
    boto3 = None  # type: ignore
    BotoCoreError = ClientError = Exception  # type: ignore

from config import config

logger = logging.getLogger(__name__)


class S3Manager:
    """Wrapper around boto3 for optional S3 usage"""

    def __init__(self):
        # Log configuration details
        logger.info("=" * 60)
        logger.info("S3 Manager Initialization")
        logger.info("=" * 60)
        logger.info(f"BOTO3_AVAILABLE: {BOTO3_AVAILABLE}")
        logger.info(f"enable_s3_storage (config): {config.storage.enable_s3_storage}")
        logger.info(f"s3_bucket_name: {config.storage.s3_bucket_name}")
        logger.info(f"s3_region_name: {config.storage.s3_region_name}")
        logger.info(f"s3_pending_prefix: {config.storage.s3_pending_prefix}")
        logger.info(f"AWS_ACCESS_KEY_ID provided: {bool(config.storage.s3_access_key_id)}")
        logger.info(f"AWS_SECRET_ACCESS_KEY provided: {bool(config.storage.s3_secret_access_key)}")
        
        # Check each condition
        check_boto3 = BOTO3_AVAILABLE
        check_enabled = config.storage.enable_s3_storage
        check_bucket = bool(config.storage.s3_bucket_name)
        
        logger.info("-" * 60)
        logger.info("S3 Enablement Checks:")
        logger.info(f"  ✓ boto3 library available: {check_boto3}")
        if not check_boto3:
            logger.warning("  ✗ boto3 library is NOT installed. Install with: pip install boto3")
        logger.info(f"  ✓ S3 storage enabled in config: {check_enabled}")
        if not check_enabled:
            logger.warning("  ✗ S3 storage is disabled in configuration (ENABLE_S3_STORAGE=false)")
        logger.info(f"  ✓ Bucket name provided: {check_bucket} (bucket: {config.storage.s3_bucket_name})")
        if not check_bucket:
            logger.warning("  ✗ S3 bucket name is missing or empty")
        
        self.enabled = (
            check_boto3
            and check_enabled
            and check_bucket
        )
        
        self.bucket = config.storage.s3_bucket_name
        self.region = config.storage.s3_region_name
        self.access_key_id = config.storage.s3_access_key_id
        self.secret_access_key = config.storage.s3_secret_access_key
        self.client = None

        if self.enabled:
            logger.info("-" * 60)
            logger.info("All checks passed. Attempting to initialize S3 client...")
            self._initialize_client()
        else:
            logger.warning("=" * 60)
            logger.warning("S3 storage DISABLED - One or more checks failed above")
            logger.warning("Using local storage only for pending images")
            logger.warning("=" * 60)

    def _initialize_client(self):
        try:
            logger.info("Step 1: Building S3 client configuration...")
            # Build client kwargs
            client_kwargs = {}
            if self.region:
                client_kwargs["region_name"] = self.region
                logger.info(f"  → Region set to: {self.region}")
            else:
                logger.warning("  → No region specified, using default")
            
            # Add credentials if provided
            if self.access_key_id and self.secret_access_key:
                client_kwargs["aws_access_key_id"] = self.access_key_id
                client_kwargs["aws_secret_access_key"] = self.secret_access_key
                logger.info("  → Using explicit AWS credentials from configuration")
                logger.info(f"  → Access Key ID: {self.access_key_id[:10]}...")
            else:
                logger.info("  → Using default AWS credential chain (env vars, ~/.aws/credentials, IAM role, etc.)")
            
            logger.info("Step 2: Creating boto3 S3 client...")
            self.client = boto3.client("s3", **client_kwargs)
            logger.info("  ✓ S3 client created successfully")
            
            logger.info("Step 3: Verifying bucket access...")
            logger.info(f"  → Attempting to access bucket: {self.bucket}")
            if self.bucket:
                self.client.head_bucket(Bucket=self.bucket)
                logger.info(f"  ✓ Successfully accessed bucket: {self.bucket}")
            
            logger.info("=" * 60)
            logger.info(f"✓ S3 Manager INITIALIZED SUCCESSFULLY")
            logger.info(f"  Bucket: {self.bucket}")
            logger.info(f"  Region: {self.region or 'default'}")
            logger.info(f"  Prefix: {config.storage.s3_pending_prefix}")
            logger.info("=" * 60)
        except ImportError as exc:
            logger.error("=" * 60)
            logger.error("✗ S3 INITIALIZATION FAILED: boto3 import error")
            logger.error(f"  Error: {exc}")
            logger.error("  Solution: Install boto3 with: pip install boto3")
            logger.error("=" * 60)
            self.enabled = False
            self.client = None
        except ClientError as exc:
            error_code = exc.response.get('Error', {}).get('Code', 'Unknown')
            error_message = exc.response.get('Error', {}).get('Message', str(exc))
            logger.error("=" * 60)
            logger.error("✗ S3 INITIALIZATION FAILED: AWS Client Error")
            logger.error(f"  Error Code: {error_code}")
            logger.error(f"  Error Message: {error_message}")
            logger.error(f"  Bucket: {self.bucket}")
            logger.error(f"  Region: {self.region}")
            if error_code == 'NoSuchBucket':
                logger.error("  → The bucket does not exist or is in a different region")
            elif error_code == '403' or 'AccessDenied' in error_code:
                logger.error("  → Access denied. Check AWS credentials and IAM permissions")
            elif error_code == 'InvalidAccessKeyId':
                logger.error("  → Invalid AWS Access Key ID")
            elif error_code == 'SignatureDoesNotMatch':
                logger.error("  → Invalid AWS Secret Access Key")
            else:
                logger.error(f"  → Full error: {exc}")
            logger.error("=" * 60)
            self.enabled = False
            self.client = None
        except BotoCoreError as exc:
            logger.error("=" * 60)
            logger.error("✗ S3 INITIALIZATION FAILED: BotoCore Error")
            logger.error(f"  Error: {exc}")
            logger.error("  This is usually a network or configuration issue")
            logger.error("=" * 60)
            self.enabled = False
            self.client = None
        except Exception as exc:
            logger.error("=" * 60)
            logger.error("✗ S3 INITIALIZATION FAILED: Unexpected Error")
            logger.error(f"  Error Type: {type(exc).__name__}")
            logger.error(f"  Error Message: {str(exc)}")
            logger.error(f"  Full Exception: {exc}")
            logger.error(f"  Traceback:\n{traceback.format_exc()}")
            logger.error("=" * 60)
            self.enabled = False
            self.client = None

    def upload_image_bytes(self, data: bytes, key: str, content_type: str = "image/jpeg") -> Optional[str]:
        """Upload image bytes to S3 and return s3:// URI"""
        if not self.enabled or not self.client or not self.bucket:
            return None

        try:
            self.client.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=data,
                ContentType=content_type
            )
            return f"s3://{self.bucket}/{key}"
        except (BotoCoreError, ClientError) as exc:
            logger.warning(f"Failed to upload pending image to S3: {exc}")
            return None

    def download_bytes(self, uri_or_key: str) -> Optional[bytes]:
        """Download object bytes using either s3:// URI or raw key"""
        if not self.enabled or not self.client or not self.bucket:
            return None

        bucket = self.bucket
        key = uri_or_key
        if uri_or_key.startswith("s3://"):
            _, _, remainder = uri_or_key.partition("s3://")
            bucket, _, key = remainder.partition("/")

        try:
            obj = self.client.get_object(Bucket=bucket, Key=key)
            return obj["Body"].read()
        except (BotoCoreError, ClientError) as exc:
            logger.warning(f"Failed to download image from S3 ({uri_or_key}): {exc}")
            return None

    def generate_presigned_url(self, uri_or_key: str) -> Optional[str]:
        """Generate presigned HTTPS URL for S3 object"""
        if not self.enabled or not self.client or not self.bucket:
            return None

        bucket = self.bucket
        key = uri_or_key
        if uri_or_key.startswith("s3://"):
            _, _, remainder = uri_or_key.partition("s3://")
            bucket, _, key = remainder.partition("/")

        try:
            return self.client.generate_presigned_url(
                "get_object",
                Params={"Bucket": bucket, "Key": key},
                ExpiresIn=config.storage.presigned_url_expiry_seconds
            )
        except (BotoCoreError, ClientError) as exc:
            logger.warning(f"Failed to generate presigned URL for {uri_or_key}: {exc}")
            return None

    def delete_object(self, uri_or_key: str) -> bool:
        """Delete object referenced by uri/key"""
        if not self.enabled or not self.client or not self.bucket or not uri_or_key:
            return False

        bucket = self.bucket
        key = uri_or_key
        if uri_or_key.startswith("s3://"):
            _, _, remainder = uri_or_key.partition("s3://")
            bucket, _, key = remainder.partition("/")

        try:
            self.client.delete_object(Bucket=bucket, Key=key)
            return True
        except (BotoCoreError, ClientError) as exc:
            logger.warning(f"Failed to delete S3 object {uri_or_key}: {exc}")
            return False


s3_manager = S3Manager()

