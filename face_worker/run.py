"""Entry point for a face queue worker: ``python -m face_worker.run``.

Workers only pull from SQS, so they open no ports and can run with no inbound access at all.
"""
import logging
import os
import signal
import time
from typing import Any, Optional

import boto3
import onnxruntime
from botocore.exceptions import ClientError
from fastapi import HTTPException

from config import config
from face_worker.processor import (
    FaceJobProcessor,
    PermanentJobError,
    RegisteredFace,
    poll_once,
)

# Importing main_enhanced loads the model and opens the MongoDB client. It starts no web server.
from main_enhanced import (  # noqa: E402
    MAX_FILE_SIZE,
    extract_face_encoding_enhanced,
    face_encodings_collection,
    process_image_file,
)

logger = logging.getLogger("face_worker")


def extract_encoding_for_job(image: Any, enhance: bool) -> Optional[Any]:
    return extract_face_encoding_enhanced(
        image, enable_preprocessing=enhance, enable_quality_check=False
    )["encoding"]


def check_gpu_available() -> None:
    """ONNX Runtime falls back to CPU silently, which would mean paying for a GPU and not using it."""
    if not config.performance.use_gpu:
        return
    providers = onnxruntime.get_available_providers()
    if "CUDAExecutionProvider" not in providers:
        raise RuntimeError(f"USE_GPU is set but CUDA isn't available: {providers}")


def build_processor(region: str, max_age_seconds: int) -> FaceJobProcessor:
    s3 = boto3.client("s3", region_name=region)

    def fetch_photo(bucket: str, key: str) -> bytes:
        try:
            # Presigned uploads can't limit size, so enforce it here before reading the photo.
            size = s3.head_object(Bucket=bucket, Key=key)["ContentLength"]
            if size > MAX_FILE_SIZE:
                raise PermanentJobError(f"Photo is too large ({size} bytes)")
            return s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") in ("404", "NoSuchKey"):
                raise PermanentJobError("Photo was not found") from error
            raise

    def decode_image(data: bytes) -> Any:
        try:
            return process_image_file(data)
        except HTTPException as error:
            raise PermanentJobError("Photo could not be read") from error

    def load_registered_face(employee_id: str) -> Optional[RegisteredFace]:
        document = face_encodings_collection.find_one(
            {"employee_id": employee_id, "active": True}, {"encoding": 1, "name": 1}
        )
        if document is None:
            return None
        return RegisteredFace(encoding=document.get("encoding"), name=document.get("name"))

    return FaceJobProcessor(
        fetch_photo=fetch_photo,
        decode_image=decode_image,
        extract_encoding=extract_encoding_for_job,
        load_registered_face=load_registered_face,
        max_age_seconds=max_age_seconds,
    )


def main() -> None:
    jobs_queue_url = os.environ["FACE_JOBS_QUEUE_URL"]
    results_queue_url = os.environ["FACE_RESULTS_QUEUE_URL"]
    region = os.getenv("S3_REGION", "ap-south-1")
    max_age_seconds = int(os.getenv("FACE_WORKER_MAX_AGE_SECONDS", "900"))

    check_gpu_available()

    stopping = {"value": False}

    def request_stop(signum: int, _frame: Any) -> None:
        # Finish the current job first. If the server is killed anyway, SQS redelivers the job.
        logger.info("Received signal %s, stopping after the current job", signum)
        stopping["value"] = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    # Each job looks up one employee, so this query must not scan the whole collection.
    face_encodings_collection.create_index("employee_id")

    sqs = boto3.client("sqs", region_name=region)
    processor = build_processor(region, max_age_seconds)
    logger.info("Face worker started")

    while not stopping["value"]:
        try:
            poll_once(sqs, jobs_queue_url, results_queue_url, processor)
        except Exception:
            logger.exception("Could not read from the job queue; retrying shortly")
            time.sleep(5)

    logger.info("Face worker stopped")


if __name__ == "__main__":
    main()
