#!/usr/bin/env python3
"""Post-run checker for Exp12 accuracy-guarded adaptive strategy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def _latest_run_dir(metrics_dir: Path) -> Path | None:
    run_dirs = sorted(
        (p for p in metrics_dir.glob("run_*") if p.is_dir()),
        key=lambda p: p.name,
    )
    return run_dirs[-1] if run_dirs else None


def _load_round_logs(run_dir: Path) -> list[dict[str, Any]]:
    logs: list[dict[str, Any]] = []
    for path in sorted(run_dir.glob("round_*.json")):
        with open(path, "r") as f:
            logs.append(json.load(f))
    return logs


def _resolve_run_dir(run_dir_arg: str, metrics_dir_arg: str) -> Path:
    if run_dir_arg:
        run_dir = Path(run_dir_arg)
        if not run_dir.is_dir():
            raise FileNotFoundError(f"run_dir not found: {run_dir}")
        return run_dir

    metrics_dir = Path(metrics_dir_arg)
    if not metrics_dir.is_dir():
        raise FileNotFoundError(f"metrics_dir not found: {metrics_dir}")
    run_dir = _latest_run_dir(metrics_dir)
    if run_dir is None:
        raise FileNotFoundError(f"no run_* directories found in {metrics_dir}")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check Exp12 accuracy-guarded adaptive path evidence"
    )
    parser.add_argument("--run-dir", default="")
    parser.add_argument(
        "--metrics-dir",
        default="outputs/exp12_accuracy_guarded_adaptive/metrics",
    )
    parser.add_argument("--report-path", default="")
    args = parser.parse_args()

    run_dir = _resolve_run_dir(args.run_dir, args.metrics_dir)
    round_logs = _load_round_logs(run_dir)

    violations: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []
    rounds_with_policy = 0
    rounds_with_bf16 = 0
    rounds_with_int8_transport = 0
    rounds_with_variable_selection = 0
    previous_selection: tuple[str, ...] | None = None

    for entry in round_logs:
        round_id = int(entry.get("round", -1))
        policy = entry.get("exp12_policy", {}) or {}
        if not isinstance(policy, dict) or policy.get("name") != "accuracy_guarded":
            violations.append(
                {
                    "round": round_id,
                    "reason": "missing_exp12_accuracy_guarded_policy",
                }
            )
            continue

        rounds_with_policy += 1
        decisions = policy.get("decisions", {}) or {}
        if not decisions:
            violations.append(
                {
                    "round": round_id,
                    "reason": "missing_policy_decisions",
                }
            )

        selected = tuple(str(cid) for cid in policy.get("selected_clients", []) or [])
        if previous_selection is not None and selected != previous_selection:
            rounds_with_variable_selection += 1
        previous_selection = selected

        training_precision = entry.get("training_precision_actual", {}) or {}
        if any(str(v).lower() == "bf16" for v in training_precision.values()):
            rounds_with_bf16 += 1

        transport_actual = entry.get("transport_dtype_actual", {}) or {}
        if any(str(v).lower() == "int8" for v in transport_actual.values()):
            rounds_with_int8_transport += 1

        decode_success = entry.get("decode_success", {}) or {}
        for cid, dtype in transport_actual.items():
            if str(dtype).lower() == "int8" and int(decode_success.get(cid, 0)) != 1:
                violations.append(
                    {
                        "round": round_id,
                        "client_id": cid,
                        "reason": "int8_transport_without_decode_success",
                    }
                )

    if not round_logs:
        violations.append({"round": None, "reason": "no_round_logs_found"})

    if rounds_with_policy == 0:
        violations.append({"round": None, "reason": "no_exp12_policy_rounds"})

    # BF16 training is optional for the fast/high-accuracy Exp12 policy variant.
    # The critical evidence is that the accuracy-guarded strategy ran and emitted
    # per-round policy diagnostics; INT8 transport remains tracked separately.
    if rounds_with_bf16 == 0:
        warnings.append({"round": None, "reason": "no_bf16_training_observed"})

    # Validation runs may not reach a healthy post-warmup INT8 transport decision,
    # so keep this as a warning instead of a hard failure.
    if rounds_with_int8_transport == 0:
        warnings.append({"round": None, "reason": "no_int8_transport_observed"})

    if len(round_logs) > 3 and rounds_with_variable_selection == 0:
        warnings.append({"round": None, "reason": "selection_did_not_vary"})

    status = "passed" if not violations else "failed"
    report = {
        "status": status,
        "policy": "exp12_accuracy_guarded_adaptive",
        "run_dir": str(run_dir),
        "rounds_checked": len(round_logs),
        "rounds_with_policy": rounds_with_policy,
        "rounds_with_bf16": rounds_with_bf16,
        "rounds_with_int8_transport": rounds_with_int8_transport,
        "rounds_with_variable_selection": rounds_with_variable_selection,
        "violations": violations,
        "warnings": warnings,
    }

    report_path = (
        Path(args.report_path)
        if args.report_path
        else run_dir / "exp12_path_report.json"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    if status != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
