"""Run with: python -m unittest discover -s tests -t ."""
import json
import unittest

import numpy as np

from face_worker.processor import (
    STATUS_BAD_IMAGE,
    STATUS_EXPIRED,
    STATUS_MATCH,
    STATUS_NO_FACE,
    STATUS_NO_MATCH,
    STATUS_NOT_REGISTERED,
    FaceJobProcessor,
    PermanentJobError,
    RegisteredFace,
    cosine_similarity,
    poll_once,
)

NOW = 1_000_000.0
REGISTERED = [1.0, 0.0]


def job(**overrides):
    base = {
        "requestId": "req-1",
        "employeeId": "emp-1",
        "s3Bucket": "bucket",
        "s3Key": "face-requests/emp-1/a.jpg",
        "threshold": 0.4,
        "receivedAtEpochMs": int((NOW - 10) * 1000),
    }
    base.update(overrides)
    return base


def processor(encodings=(REGISTERED,), registered=None, fetch=None, calls=None):
    remaining = list(encodings)

    def extract(_image, enhance):
        if calls is not None:
            calls.append(enhance)
        return remaining.pop(0)

    return FaceJobProcessor(
        fetch_photo=fetch or (lambda _bucket, _key: b"photo"),
        decode_image=lambda data: data,
        extract_encoding=extract,
        load_registered_face=lambda _id: registered
        if registered is not None
        else RegisteredFace(encoding=REGISTERED, name="Asha"),
        clock=lambda: NOW,
    )


class ProcessTest(unittest.TestCase):
    def test_match_above_threshold(self):
        outcome = processor().process(job())
        self.assertEqual(outcome["status"], STATUS_MATCH)
        self.assertAlmostEqual(outcome["confidence"], 1.0)
        self.assertEqual(outcome["name"], "Asha")

    def test_no_match_below_threshold(self):
        outcome = processor(encodings=[[0.0, 1.0]]).process(job())
        self.assertEqual(outcome["status"], STATUS_NO_MATCH)

    def test_similarity_exactly_at_threshold_matches(self):
        outcome = processor(encodings=[REGISTERED]).process(job(threshold=1.0))
        self.assertEqual(outcome["status"], STATUS_MATCH)

    def test_unregistered_employee_skips_the_photo(self):
        def fail_fetch(_bucket, _key):
            raise AssertionError("photo should not be downloaded")

        outcome = FaceJobProcessor(
            fetch_photo=fail_fetch,
            decode_image=lambda data: data,
            extract_encoding=lambda _image, _enhance: REGISTERED,
            load_registered_face=lambda _id: None,
            clock=lambda: NOW,
        ).process(job())
        self.assertEqual(outcome["status"], STATUS_NOT_REGISTERED)

    def test_enhanced_variants_only_used_when_plain_photo_fails(self):
        calls = []
        outcome = processor(encodings=[None, REGISTERED], calls=calls).process(job())
        self.assertEqual(calls, [False, True])
        self.assertEqual(outcome["status"], STATUS_MATCH)

    def test_plain_photo_success_does_not_run_enhancement(self):
        calls = []
        processor(calls=calls).process(job())
        self.assertEqual(calls, [False])

    def test_no_face_after_both_attempts(self):
        outcome = processor(encodings=[None, None]).process(job())
        self.assertEqual(outcome["status"], STATUS_NO_FACE)

    def test_stale_job_is_not_processed(self):
        def fail_fetch(_bucket, _key):
            raise AssertionError("stale job should not be processed")

        stale = job(receivedAtEpochMs=int((NOW - 901) * 1000))
        outcome = processor(fetch=fail_fetch).process(stale)
        self.assertEqual(outcome["status"], STATUS_EXPIRED)

    def test_permanent_photo_error_is_reported(self):
        def missing(_bucket, _key):
            raise PermanentJobError("Photo was not found")

        outcome = processor(fetch=missing).process(job())
        self.assertEqual(outcome["status"], STATUS_BAD_IMAGE)
        self.assertEqual(outcome["message"], "Photo was not found")

    def test_temporary_error_propagates(self):
        def s3_down(_bucket, _key):
            raise ConnectionError("S3 unavailable")

        with self.assertRaises(ConnectionError):
            processor(fetch=s3_down).process(job())


class SimilarityTest(unittest.TestCase):
    def test_zero_vector_never_matches(self):
        self.assertEqual(cosine_similarity(np.zeros(2), [1.0, 0.0]), 0.0)


class FakeSqs:
    def __init__(self, messages, fail_send=False):
        self.messages = messages
        self.fail_send = fail_send
        self.sent = []
        self.deleted = []

    def receive_message(self, **_kwargs):
        return {"Messages": self.messages}

    def send_message(self, QueueUrl, MessageBody):
        if self.fail_send:
            raise ConnectionError("SQS unavailable")
        self.sent.append((QueueUrl, json.loads(MessageBody)))

    def delete_message(self, QueueUrl, ReceiptHandle):
        self.deleted.append((QueueUrl, ReceiptHandle))


class PollTest(unittest.TestCase):
    def message(self):
        return {"Body": json.dumps(job()), "ReceiptHandle": "handle-1"}

    def test_result_is_sent_then_job_deleted(self):
        sqs = FakeSqs([self.message()])
        self.assertEqual(poll_once(sqs, "jobs", "results", processor()), 1)
        self.assertEqual(sqs.sent[0][0], "results")
        self.assertEqual(sqs.sent[0][1]["status"], STATUS_MATCH)
        self.assertEqual(sqs.deleted, [("jobs", "handle-1")])

    def test_job_is_kept_when_processing_fails(self):
        def s3_down(_bucket, _key):
            raise ConnectionError("S3 unavailable")

        sqs = FakeSqs([self.message()])
        poll_once(sqs, "jobs", "results", processor(fetch=s3_down))
        self.assertEqual(sqs.sent, [])
        self.assertEqual(sqs.deleted, [])

    def test_job_is_kept_when_result_cannot_be_sent(self):
        sqs = FakeSqs([self.message()], fail_send=True)
        poll_once(sqs, "jobs", "results", processor())
        self.assertEqual(sqs.deleted, [])

    def test_malformed_message_is_left_for_the_dead_letter_queue(self):
        sqs = FakeSqs([{"Body": "not json", "ReceiptHandle": "bad"}])
        poll_once(sqs, "jobs", "results", processor())
        self.assertEqual(sqs.deleted, [])

    def test_empty_poll(self):
        self.assertEqual(poll_once(FakeSqs([]), "jobs", "results", processor()), 0)


if __name__ == "__main__":
    unittest.main()
