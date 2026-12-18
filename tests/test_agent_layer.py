import asyncio
import json
import os
import sqlite3
import subprocess
import runpy
import sys
from datetime import timedelta
from pathlib import Path

import pytest

from visionforge.agent.tools import WorkflowTools
from visionforge.core.experiments import Objective
from visionforge.tasks.object_detection.analysis import GapAnalysisConfig, KPIConfig, analyze_gaps
from visionforge.tasks.object_detection.mining import MiningConfig, build_queries


def fixture_paths(tmp_path):
    helpers = runpy.run_path(str(Path(__file__).with_name("test_data_mining.py")))
    dataset, pool, gap = helpers["create_fixture"](tmp_path)
    data = tmp_path / "dataset.json"; data.write_text(dataset.model_dump_json())
    return dataset, pool, gap, data, helpers


def test_schemas_gap_and_mining_use_same_weak_score(tmp_path):
    dataset, _, _, _, _ = fixture_paths(tmp_path)
    from visionforge.tasks.object_detection.models.schemas import ImagePrediction, InferenceConfig, PredictionResult
    val = dataset.get_split("val")[0]
    pred = PredictionResult(dataset_id=dataset.dataset_id, model_artifact_id="m",
                            config=InferenceConfig(confidence_threshold=.001), inference_time_seconds=0,
                            images=(ImagePrediction(image_id=val.image_id, file_path=val.file_path,
                                                    width=val.width, height=val.height),))
    report = analyze_gaps(dataset, pred, GapAnalysisConfig(kpi=KPIConfig(default_ap50=.9, default_precision=.8, default_recall=.75)))
    queries, _ = build_queries(dataset, report, MiningConfig())
    assert queries[0].weak_score == report.image_metrics[0].weak_score == pytest.approx(.9)
    assert report.image_metrics[0].classes[0].kpi_recall == .75


def test_agent_facade_exposes_state_and_rejects_plan_before_planning(tmp_path):
    _, _, _, data, _ = fixture_paths(tmp_path)
    tools = WorkflowTools(tmp_path / "db")
    state = tools.create_workflow("traffic", {"dataset_path": str(data), "max_rounds": 0},
                                  [Objective(metric="map50", operator=">=", target=.7)])
    context = tools.get_workflow_context(state["workflow_id"])
    assert context["stage"] == "initialized" and context["next_action"] == "advance_workflow or run_until_blocked"
    with pytest.raises(ValueError, match="planning state"):
        tools.submit_refinement_plan(state["workflow_id"], {"mining_budget": 1, "epochs": 1})
    with pytest.raises(ValueError, match="No gap report"):
        tools.get_gap_report(state["workflow_id"])


def test_mcp_stdio_handshake_tool_calls_and_errors(tmp_path):
    pytest.importorskip("mcp")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    _, _, _, data, _ = fixture_paths(tmp_path)
    root = Path(__file__).resolve().parents[1]

    async def scenario():
        env = dict(os.environ, VISIONFORGE_DB=str(tmp_path / "mcp.db"))
        server = StdioServerParameters(command="bash", args=[".codex/run-visionforge-mcp.sh"], env=env, cwd=root)
        async with stdio_client(server) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                tools = await session.list_tools()
                names = {tool.name for tool in tools.tools}
                assert {"resume_workflow", "submit_experiment", "export_workflow_report", "compare_experiments", "submit_dataset_inspection", "get_system_capabilities", "submit_dataset_preparation", "wait_for_job", "prepare_dataset", "create_workflow", "advance_workflow", "get_gap_report", "submit_annotation_reviews",
                        "submit_job", "get_job_status", "get_job_logs", "get_job_result", "cancel_job", "list_jobs"} <= names
                prep = await session.call_tool("prepare_dataset", {"config": {"dataset_path": str(data), "pool_fraction": 0}})
                assert not prep.isError and prep.structuredContent["train_count"] == 1
                assert Path(prep.structuredContent["dataset_path"]).is_file()
                submitted_prep = await session.call_tool("submit_dataset_preparation", {"config": {"dataset_path": str(data), "pool_fraction": 0}})
                assert not submitted_prep.isError
                prep_job = submitted_prep.structuredContent["job_id"]
                for _ in range(100):
                    prep_status = await session.call_tool("wait_for_job", {"job_id": prep_job, "timeout_seconds": 1})
                    assert not prep_status.isError
                    if prep_status.structuredContent["job"]["status"] not in ("queued", "running", "cancelling"):
                        break
                assert prep_status.structuredContent["job"]["status"] == "completed"
                prep_result = await session.call_tool("get_job_result", {"job_id": prep_job})
                assert not prep_result.isError and prep_result.structuredContent["train_count"] == 1
                created = await session.call_tool("create_workflow", {"name": "PRIVATE_PAYLOAD_TEST", "config": {"dataset_path": str(data), "max_rounds": 0},
                    "objectives": [{"metric": "map50", "operator": ">=", "target": .7}]})
                assert not created.isError
                wf_id = created.structuredContent["workflow_id"]
                resumed = await session.call_tool("resume_workflow", {"workflow_id": wf_id})
                assert not resumed.isError and resumed.structuredContent["status"] == "ready"
                prepared = await session.call_tool("advance_workflow", {"workflow_id": wf_id})
                assert not prepared.isError and prepared.structuredContent["stage"] == "data_prepared"
                state = await session.call_tool("get_workflow_context", {"workflow_id": wf_id})
                assert not state.isError and state.structuredContent["stage"] == "data_prepared"
                bad = await session.call_tool("submit_refinement_plan", {"workflow_id": wf_id, "plan": {"mining_budget": 1, "epochs": 1}})
                assert bad.isError
                # A detached job for another workflow survives tool return.
                created2 = await session.call_tool("create_workflow", {"name": "background", "config": {"dataset_path": str(data), "max_rounds": 0},
                    "objectives": [{"metric": "map50", "operator": ">=", "target": .7}]})
                assert not created2.isError
                wid2 = created2.structuredContent["workflow_id"]
                submitted = await session.call_tool("submit_job", {"workflow_id": wid2, "operation": "advance_workflow"})
                assert not submitted.isError
                job_id = submitted.structuredContent["job_id"]
                for _ in range(100):
                    status = await session.call_tool("get_job_status", {"job_id": job_id})
                    assert not status.isError
                    if status.structuredContent["job"]["status"] in ("completed", "failed", "interrupted"):
                        break
                    await asyncio.sleep(.1)
                assert status.structuredContent["job"]["status"] == "completed", status
                result = await session.call_tool("get_job_result", {"job_id": job_id})
                assert not result.isError and result.structuredContent["state"]["stage"] == "data_prepared"
    asyncio.run(scenario())
    with sqlite3.connect(tmp_path / "mcp.db") as db:
        rows = db.execute("SELECT phase,tool,workflow_id FROM agent_tool_events ORDER BY id").fetchall()
        assert any(phase == "started" and tool == "create_workflow" for phase, tool, _ in rows)
        assert any(phase == "finished" and tool == "submit_job" for phase, tool, _ in rows)
        assert any(phase == "failed" and tool == "submit_refinement_plan" for phase, tool, _ in rows)
        raw = " ".join(str(v) for row in db.execute("SELECT * FROM agent_tool_events") for v in row)
        assert "PRIVATE_PAYLOAD_TEST" not in raw
    monitor = subprocess.run([sys.executable, "-m", "visionforge.agent.monitor", "--database", str(tmp_path / "mcp.db"), "--once"],
                             capture_output=True, text=True, check=True)
    assert "MCP" in monitor.stdout and "submit_job" in monitor.stdout


def test_resume_idle_workflow_and_reject_conflicting_identifiers(tmp_path):
    _, _, _, data, _ = fixture_paths(tmp_path)
    tools = WorkflowTools(tmp_path / 'db')
    state = tools.create_workflow('resume', {'dataset_path': str(data), 'max_rounds': 0},
                                  [Objective(metric='map50', operator='>=', target=.7)])
    result = tools.resume_workflow(workflow_id=state['workflow_id'])
    assert result['status'] == 'ready' and result['state']['stage'] == 'initialized'
    with pytest.raises(ValueError, match='exactly one'):
        tools.resume_workflow(workflow_id=state['workflow_id'], run_id='other')


def test_resume_does_not_reset_training_attempt_budget(tmp_path):
    _, _, _, data, _ = fixture_paths(tmp_path)
    tools = WorkflowTools(tmp_path / 'db')
    raw = tools.create_workflow('resume', {'dataset_path': str(data), 'max_rounds': 0},
                               [Objective(metric='map50', operator='>=', target=.7)])
    state = tools.workflow.get(raw['workflow_id'])
    tools.workflow.store.update(state, 'test_failure', stage='failed', failed_stage='data_prepared', training_attempts=1)
    with pytest.raises(ValueError, match='budget exhausted'):
        tools.resume_workflow(workflow_id=state.workflow_id)
    assert tools.workflow.get(state.workflow_id).training_attempts == 1
