"""Preview Stride's first CUDA check offline. No credentials or network access."""

import json
from datetime import UTC, datetime, timedelta

POD_NAME = "stride-gpu"


def pod_request(now: datetime) -> dict:
    """Build a fresh RunPod v2 request at submission time, never reuse a preview."""
    if now.utcoffset() is None:
        raise ValueError("A timezone-aware start time is required")

    # Leave two minutes in our 30-minute target for RunPod to release the GPU.
    deadline = now.astimezone(UTC).replace(microsecond=0) + timedelta(minutes=28)
    return {
        "name": POD_NAME,
        "cloud": "SECURE",
        "image": "runpod/pytorch:3.1.1-cu1320-torch280-ubuntu2404",
        "gpu": {"id": "NVIDIA GeForce RTX 4090", "count": 1, "minCudaVersion": "13.2"},
        "disk": 50,
        "mounts": {},
        "ports": ["22/tcp"],
        "startSsh": True,
        "startJupyter": False,
        "stopAt": deadline.isoformat().replace("+00:00", "Z"),
    }


if __name__ == "__main__":
    print("OFFLINE PREVIEW | No Pod requested. No timer set.")
    print(json.dumps(pod_request(datetime.now(UTC)), indent=2))
