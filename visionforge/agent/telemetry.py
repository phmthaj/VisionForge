"""Best-effort audit events for VisionForge MCP calls, without raw payloads."""

import os
import sqlite3
import sys
import uuid
from datetime import datetime, timezone


def _now():
    return datetime.now(timezone.utc).isoformat()


def record(database, *, call_id, phase, tool, workflow_id=None, job_id=None,
           outcome=None, stage=None, elapsed_ms=None, error_type=None):
    """Log identifiers and status only; never store prompts, arguments or results."""
    try:
        with sqlite3.connect(database, timeout=.5) as db:
            db.execute("CREATE TABLE IF NOT EXISTS agent_tool_events (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL, call_id TEXT NOT NULL, phase TEXT NOT NULL, tool TEXT NOT NULL, workflow_id TEXT, job_id TEXT, outcome TEXT, stage TEXT, elapsed_ms REAL, error_type TEXT, server_pid INTEGER NOT NULL)")
            db.execute("INSERT INTO agent_tool_events(timestamp,call_id,phase,tool,workflow_id,job_id,outcome,stage,elapsed_ms,error_type,server_pid) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                       (_now(), call_id, phase, tool, workflow_id, job_id, outcome, stage, elapsed_ms, error_type, os.getpid()))
    except (sqlite3.Error, OSError) as exc:
        # Observability must not change workflow execution or expose payloads.
        print(f"VisionForge monitor could not record an event: {type(exc).__name__}", file=sys.stderr)


def identifiers(result):
    if not isinstance(result, dict):
        return None, None, None, None
    state = result.get("state") if isinstance(result.get("state"), dict) else result
    job = result.get("job") if isinstance(result.get("job"), dict) else result
    return (state.get("workflow_id") or job.get("workflow_id"), job.get("job_id"),
            state.get("stage"), job.get("status"))
