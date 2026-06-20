#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover - only used on minimal local envs
    yaml = None

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auditor.amr_auditor import AuditConfig, run_audit


def load_task_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        text = handle.read()
    if yaml is None:
        data = load_simple_yaml(text)
    else:
        data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config {path} did not contain a mapping.")
    return data


def load_simple_yaml(text: str) -> dict[str, Any]:
    """Parse the repository's simple two-level task YAML without PyYAML."""
    root: dict[str, Any] = {}
    current: dict[str, Any] | None = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line:
            continue
        if not raw_line.startswith(" "):
            key, value = parse_yaml_line(line)
            if value is None:
                current = {}
                root[key] = current
            else:
                root[key] = value
                current = None
        elif current is not None:
            key, value = parse_yaml_line(line.strip())
            current[key] = value
    return root


def parse_yaml_line(line: str) -> tuple[str, Any]:
    key, _, raw_value = line.partition(":")
    key = key.strip()
    value = raw_value.strip()
    if value == "":
        return key, None
    if value.startswith('"') and value.endswith('"'):
        return key, value[1:-1]
    if value.startswith("'") and value.endswith("'"):
        return key, value[1:-1]
    if value.lower() in {"true", "false"}:
        return key, value.lower() == "true"
    try:
        if "." in value:
            return key, float(value)
        return key, int(value)
    except ValueError:
        return key, value


def audit_config_from_yaml(path: Path) -> AuditConfig:
    data = load_task_config(path)
    input_cfg = data.get("input", {})
    column_cfg = data.get("columns", {})
    modeling_cfg = data.get("modeling", {})
    output_cfg = data.get("outputs", {})

    return AuditConfig(
        input_path=ROOT / input_cfg["ml_ready"],
        output_dir=ROOT / output_cfg["report_dir"],
        target_col=column_cfg["target"],
        feature_prefix=modeling_cfg.get("feature_prefix", "amr__"),
        location_col=column_cfg.get("location", "Location"),
        source_col=column_cfg.get("source", "Isolation source"),
        isolation_type_col=column_cfg.get("isolation_type", "Isolation type"),
        cluster_col=column_cfg.get("snp_cluster", "snp_cluster"),
        test_size=float(modeling_cfg.get("test_size", 0.2)),
        random_state=int(modeling_cfg.get("random_seed", 42)),
        min_group_n=int(modeling_cfg.get("min_group_n", 50)),
        rule_markers=modeling_cfg.get("rule_markers"),
        task_name=data.get("task_name", path.stem),
        organism_group=data.get("organism_group"),
        antibiotic=data.get("antibiotic"),
        config_path=path,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one AMR Bias Auditor task from YAML.")
    parser.add_argument("--config", required=True, help="Path to task YAML config.")
    args = parser.parse_args()
    cfg = audit_config_from_yaml((ROOT / args.config).resolve() if not Path(args.config).is_absolute() else Path(args.config))
    run_audit(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
