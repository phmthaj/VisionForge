"""Escalate a stuck cancellation without signalling a reused process ID."""

import os
import signal
import sys
import time

from .manager import process_identity
from .store import JobStore


def main(database_path, job_id):
    time.sleep(3)
    job = JobStore(database_path).get(job_id)
    if job.status != "cancelling" or job.pid is None or job.process_start_token is None:
        return
    if process_identity(job.pid) != job.process_start_token:
        return
    try:
        if os.getpgid(job.pid) == job.pid and process_identity(job.pid) == job.process_start_token:
            os.killpg(job.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Expected database path and job ID")
    main(sys.argv[1], sys.argv[2])
