"""Follow VisionForge MCP calls, workflow events and optional background job logs.

This observes only this server's MCP calls and stored workflow data; it does not
expose model reasoning or tool calls made by other MCP servers or Codex itself.
"""

import argparse
import json
import os
import re
import sqlite3
import time
from pathlib import Path

from visionforge.core.experiments import ExperimentManager
from visionforge.core.jobs import JobManager


def query_events(database, table, after=0, workflow_id=None, job_id=None, limit=50):
    if table not in ("agent_tool_events", "workflow_events"):
        raise ValueError("Unsupported event table")
    with sqlite3.connect(f"file:{Path(database).resolve()}?mode=ro", uri=True, timeout=2) as db:
        db.row_factory = sqlite3.Row
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
            return []
        clauses, params = ["id > ?"], [after]
        if workflow_id:
            clauses.append("workflow_id = ?"); params.append(workflow_id)
        if job_id and table == "agent_tool_events":
            # Include workflow-level calls too; they can create or control this job.
            if workflow_id:
                clauses.append("(job_id = ? OR job_id IS NULL)")
            else:
                clauses.append("job_id = ?")
            params.append(job_id)
        order = "ASC" if after else "DESC"
        statement = f"SELECT * FROM {table} WHERE {' AND '.join(clauses)} ORDER BY id {order} LIMIT ?"
        params.append(limit)
        rows = db.execute(statement, params).fetchall()
        return [dict(row) for row in (rows if after else reversed(rows))]


def render_event(event, table):
    if table == "agent_tool_events":
        parts = [event["timestamp"], "MCP", event["phase"].upper(), event["tool"],
                 f"call={event['call_id'][:8]}"]
        for field in ("workflow_id", "job_id", "stage", "outcome", "elapsed_ms", "error_type"):
            if event.get(field) is not None:
                parts.append(f"{field}={event[field]}")
        return " | ".join(map(str, parts))
    return f"{event['created_at']} | WORKFLOW | {event['event']} | revision={event['revision']} | workflow_id={event['workflow_id']}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", default=os.environ.get("VISIONFORGE_DB", "artifacts/visionforge.db"))
    parser.add_argument("--workflow", help="Only show events for this workflow")
    parser.add_argument("--job", help="Show and follow this job's output log")
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--once", action="store_true", help="Print a snapshot and exit")
    args = parser.parse_args()
    if not 0.5 <= args.interval <= 60:
        parser.error("--interval must be between 0.5 and 60 seconds")
    database = Path(args.database).expanduser().resolve()
    if not database.is_file():
        parser.error(f"Database not found: {database}")
    workflow_id, log_path, monitored_job_id = args.workflow, None, args.job
    job_manager = JobManager(database) if args.job or args.workflow else None
    if args.job:
        job = job_manager.jobs.get(args.job)
        if workflow_id and workflow_id != job.workflow_id:
            parser.error("Job does not belong to the requested workflow")
        workflow_id = job.workflow_id
        log_path = Path(job.log_path)
    cursors = {"agent_tool_events": 0, "workflow_events": 0}
    offset = 0
    last_job_status = None
    print("VisionForge monitor: MCP calls and workflow events; model reasoning is not available.", flush=True)
    if log_path and log_path.exists():
        offset = max(0, log_path.stat().st_size - 4096)
    try:
        while True:
            if job_manager and workflow_id and not args.job:
                recent = job_manager.list_jobs(workflow_id, limit=1)
                if recent and recent[0]["job_id"] != monitored_job_id:
                    monitored_job_id = recent[0]["job_id"]
                    log_path = Path(recent[0]["log_path"])
                    offset = max(0, log_path.stat().st_size - 4096) if log_path.exists() else 0
                    last_job_status = None
                    print(f"Following latest job: {monitored_job_id}", flush=True)
            events = []
            for table in cursors:
                rows = query_events(database, table, cursors[table], workflow_id, args.job)
                for event in rows:
                    cursors[table] = max(cursors[table], event["id"])
                    events.append((event.get("timestamp", event.get("created_at", "")), table, event))
            for _, table, event in sorted(events, key=lambda x: (x[0], x[1], x[2]["id"])):
                print(render_event(event, table), flush=True)
            if monitored_job_id:
                job = job_manager.get_job_status(monitored_job_id)
                status = (job["job"]["status"], json.dumps(job["progress"], sort_keys=True))
                if status != last_job_status:
                    print("JOB | " + json.dumps(job, ensure_ascii=False), flush=True)
                    last_job_status = status
                if log_path.exists():
                    with log_path.open("rb") as file:
                        size = file.seek(0, os.SEEK_END)
                        if size < offset:
                            offset = 0
                        file.seek(offset)
                        text = file.read(16384)
                        offset = file.tell()
                    if text:
                        clean = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text.decode("utf-8", errors="replace"))
                        print("JOB LOG | " + clean.replace("\r", "\n").strip(), flush=True)
            if args.once:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nMonitor stopped; background jobs continue.", flush=True)


if __name__ == "__main__":
    main()
