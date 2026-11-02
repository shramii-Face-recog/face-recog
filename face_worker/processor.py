"""Queue job logic for face verification.

Everything heavy (model, MongoDB, S3, SQS) is injected, so this module imports only numpy and the
decisions here can be tested without loading the model. See ``run.py`` for the real wiring.

A job compares the photo with ONE employee's registered face rather than searching everyone: the
backend already knows who is checking in, so the workers need no shared vector index and can be
added or removed freely.
"""
import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)

STATUS_MATCH = "MATCH"
STATUS_NO_MATCH = "NO_MATCH"
STATUS_NO_FACE = "NO_FACE"
STATUS_NOT_REGISTERED = "NOT_REGISTERED"
STATUS_BAD_IMAGE = "BAD_IMAGE"
STATUS_EXPIRED = "EXPIRED"


class PermanentJobError(Exception):
    """Retrying cannot help (photo missing, too large or corrupt): report it to the backend.

    Any other exception is treated as temporary: the message is left on the queue, SQS redelivers
    it, and after repeated failures it moves to the dead-letter queue.
    """


@dataclass(frozen=True)
class RegisteredFace:
    encoding: Any
    name: Optional[str] = None


def cosine_similarity(first: Any, second: Any) -> float:
    a = np.asarray(first, dtype=np.float32)
    b = np.asarray(second, dtype=np.float32)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(a, b) / denominator)


class FaceJobProcessor:
    def __init__(
        self,
        fetch_photo: Callable[[str, str], bytes],
        decode_image: Callable[[bytes], Any],
        extract_encoding: Callable[[Any, bool], Optional[Any]],
        load_registered_face: Callable[[str], Optional[RegisteredFace]],
        max_age_seconds: int = 900,
        clock: Callable[[], float] = time.time,
    ):
        self._fetch_photo = fetch_photo
        self._decode_image = decode_image
        self._extract_encoding = extract_encoding
        self._load_registered_face = load_registered_face
        self._max_age_seconds = max_age_seconds
        self._clock = clock

    def process(self, job: Dict[str, Any]) -> Dict[str, Any]:
        """Return the result message for a job. Temporary failures raise."""
        started = self._clock()
        request_id = job["requestId"]
        employee_id = job["employeeId"]
        threshold = float(job.get("threshold", 0.4))

        def result(status: str, message: str, **extra: Any) -> Dict[str, Any]:
            return {
                "requestId": request_id,
                "employeeId": employee_id,
                "status": status,
                "message": message,
                "processingMs": int((self._clock() - started) * 1000),
                **extra,
            }

        # The backend has already told this user to retry, so don't spend GPU time on it.
        age_seconds = started - float(job["receivedAtEpochMs"]) / 1000.0
        if age_seconds > self._max_age_seconds:
            return result(STATUS_EXPIRED, "Request waited too long in the queue")

        # Cheapest check first: no point downloading a photo if there is nothing to compare with.
        registered = self._load_registered_face(employee_id)
        if registered is None or registered.encoding is None:
            return result(STATUS_NOT_REGISTERED, "No approved face registration found")

        try:
            image = self._decode_image(self._fetch_photo(job["s3Bucket"], job["s3Key"]))
        except PermanentJobError as error:
            return result(STATUS_BAD_IMAGE, str(error))

        # The extra image variants are slow, so only use them when the plain photo finds no face.
        encoding = self._extract_encoding(image, False)
        if encoding is None:
            encoding = self._extract_encoding(image, True)
        if encoding is None:
            return result(STATUS_NO_FACE, "No face detected in the image")

        confidence = cosine_similarity(encoding, registered.encoding)
        if confidence < threshold:
            return result(STATUS_NO_MATCH, "Face does not match", confidence=confidence)
        return result(
            STATUS_MATCH, "Face verified", confidence=confidence, name=registered.name
        )


def handle_message(sqs: Any, results_queue_url: str, jobs_queue_url: str, message: Dict[str, Any],
                   processor: FaceJobProcessor) -> None:
    """Process one SQS message. It is deleted only after its result has been sent.

    A crash between sending and deleting redelivers the job, so the backend may see a result twice;
    it ignores the second one. Any exception leaves the message for SQS to redeliver.
    """
    job = json.loads(message["Body"])
    outcome = processor.process(job)
    sqs.send_message(QueueUrl=results_queue_url, MessageBody=json.dumps(outcome))
    sqs.delete_message(QueueUrl=jobs_queue_url, ReceiptHandle=message["ReceiptHandle"])
    logger.info(
        "Processed face job %s: %s in %sms",
        outcome["requestId"], outcome["status"], outcome["processingMs"],
    )


def poll_once(sqs: Any, jobs_queue_url: str, results_queue_url: str, processor: FaceJobProcessor,
              wait_seconds: int = 20) -> int:
    """Long-poll for one job. Returns how many messages were received."""
    response = sqs.receive_message(
        QueueUrl=jobs_queue_url, MaxNumberOfMessages=1, WaitTimeSeconds=wait_seconds
    )
    messages = response.get("Messages", [])
    for message in messages:
        try:
            handle_message(sqs, results_queue_url, jobs_queue_url, message, processor)
        except Exception:
            logger.exception("Face job failed; leaving it on the queue for redelivery")
    return len(messages)
