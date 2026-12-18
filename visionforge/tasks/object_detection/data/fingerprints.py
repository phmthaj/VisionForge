"""Stable annotation fingerprints shared by mining and workflow validation."""
import hashlib
import json


def annotation_hash(sample):
    data = json.dumps([a.model_dump(mode="json") for a in sample.annotations],
                      sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()
