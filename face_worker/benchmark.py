"""Measures how many photos per second this machine can process.

    python -m face_worker.benchmark /path/to/photos --count 200 --require-gpu

Runs the same steps as a queue job, apart from S3 and MongoDB: decode the photo, detect the face,
make the vector. It prints totals only, never photo contents or names. Set the result as
face.forecast.gpu-photos-per-second in the backend.
"""
import argparse
import itertools
import statistics
import sys
import time
from pathlib import Path
from typing import List

# 10,000 photos in 5 minutes on the 2 GPUs left if the spare is out of service.
REQUIRED_PHOTOS_PER_SECOND = 17.0
PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png"}


def percentile(values: List[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(int(len(ordered) * fraction), len(ordered) - 1)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path, help="Folder of real photos, like those the app takes")
    parser.add_argument("--count", type=int, default=200, help="Photos to process, reusing them if needed")
    parser.add_argument("--require-gpu", action="store_true", help="Fail if the GPU isn't being used")
    args = parser.parse_args()

    paths = sorted(p for p in args.photos.iterdir() if p.suffix.lower() in PHOTO_SUFFIXES)
    if not paths:
        print(f"No photos found in {args.photos}", file=sys.stderr)
        return 2

    # Imported here because this loads the model, which takes a while.
    import onnxruntime

    from face_worker.run import extract_encoding_for_job
    from main_enhanced import process_image_file

    providers = onnxruntime.get_available_providers()
    using_gpu = "CUDAExecutionProvider" in providers
    print(f"ONNX Runtime providers: {providers}")
    if args.require_gpu and not using_gpu:
        print("GPU required, but CUDA isn't available", file=sys.stderr)
        return 2

    photos = [p.read_bytes() for p in paths]

    # The first run is slower while the model warms up, so it isn't counted.
    extract_encoding_for_job(process_image_file(photos[0]), False)

    timings: List[float] = []
    faces_found = 0
    started = time.perf_counter()
    for data in itertools.islice(itertools.cycle(photos), args.count):
        photo_started = time.perf_counter()
        encoding = extract_encoding_for_job(process_image_file(data), False)
        timings.append(time.perf_counter() - photo_started)
        faces_found += encoding is not None
    elapsed = time.perf_counter() - started

    rate = args.count / elapsed
    print(f"Photos processed:   {args.count} ({len(paths)} different)")
    print(f"Faces found:        {faces_found}")
    print(f"Average per photo:  {statistics.mean(timings) * 1000:.0f} ms")
    print(f"95th percentile:    {percentile(timings, 0.95) * 1000:.0f} ms")
    print(f"Photos per second:  {rate:.2f}")

    if rate < REQUIRED_PHOTOS_PER_SECOND:
        print(f"BELOW TARGET: need {REQUIRED_PHOTOS_PER_SECOND:.0f} photos per second for the 3-GPU plan")
        return 1
    print(f"MEETS TARGET of {REQUIRED_PHOTOS_PER_SECOND:.0f} photos per second")
    return 0


if __name__ == "__main__":
    sys.exit(main())
