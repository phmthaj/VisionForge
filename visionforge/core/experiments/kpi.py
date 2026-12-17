"""Three-valued KPI evaluation independent of task and metric names."""

import math
import operator
from .schemas import KPICheck, MetricResult

_OPS = {">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt, "==": operator.eq}


def check_kpi(objectives, metrics):
    results = []
    for objective in objectives:
        value = metrics.get(objective.metric)
        valid = not isinstance(value, bool) and isinstance(value, (float, int)) and math.isfinite(value)
        status = ("passed" if _OPS[objective.operator](value, objective.target) else "failed") if valid else "unknown"
        results.append(MetricResult(metric=objective.metric, operator=objective.operator,
                                    target=objective.target, value=float(value) if valid else None, status=status))
    status = "unknown" if not results or any(r.status == "unknown" for r in results) else (
        "failed" if any(r.status == "failed" for r in results) else "passed")
    return KPICheck(status=status, results=tuple(results))
