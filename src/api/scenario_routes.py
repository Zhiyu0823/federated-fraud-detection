"""
Read-only endpoints for the IID vs non-IID scenario comparison.

All values come from results/scenarios/, written by scenario_report.py.
Official results and the model registry are not read here.
"""

import json
import os
import sys

from fastapi import APIRouter
from fastapi.responses import JSONResponse

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import SCENARIO_MODES
from src.api.phase1_routes import _nan_to_none, _read_csv_or_none

SCENARIO_ROOT = os.path.join("results", "scenarios")
COMPARISON_PATH = os.path.join(SCENARIO_ROOT, "comparison_table.csv")
CONVERGENCE_PATH = os.path.join(SCENARIO_ROOT, "convergence_by_round.csv")

router = APIRouter(prefix="/scenarios")


@router.get("")
def scenarios():
    df = _read_csv_or_none(COMPARISON_PATH)
    if df is None:
        return JSONResponse(
            status_code=503,
            content={"success": False, "error": "Scenario comparison has not been generated yet."},
        )
    return {"success": True, "scenarios": _nan_to_none(df.to_dict(orient="records"))}


@router.get("/convergence")
def convergence():
    df = _read_csv_or_none(CONVERGENCE_PATH)
    if df is None:
        return JSONResponse(
            status_code=503,
            content={"success": False, "error": "Round-by-round results have not been generated yet."},
        )
    return {"success": True, "rounds": _nan_to_none(df.to_dict(orient="records"))}


@router.get("/{mode}")
def scenario_detail(mode: str):
    if mode not in SCENARIO_MODES:
        return JSONResponse(
            status_code=404,
            content={"success": False, "error": f"Unknown scenario '{mode}'."},
        )
    path = os.path.join(SCENARIO_ROOT, mode, "experiment_summary.json")
    if not os.path.exists(path):
        return JSONResponse(
            status_code=503,
            content={"success": False, "error": f"No summary for '{mode}' yet."},
        )
    with open(path) as f:
        return {"success": True, "summary": json.load(f)}
