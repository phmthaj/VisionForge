#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Keep the project environment isolated from unrelated user-site packages.
export PYTHONNOUSERSITE=1
if python -c 'import mcp, pydantic, visionforge' >/dev/null 2>&1; then
    exec python -m visionforge.agent.mcp_server
fi
if command -v micromamba >/dev/null 2>&1; then
    exec micromamba run -n visionforge python -m visionforge.agent.mcp_server
fi
printf '%s\n' "Install VisionForge's agent dependencies in the Python environment." >&2
exit 1
