#!/usr/bin/env python3
from __future__ import annotations

from run_one_task import ROOT, audit_config_from_yaml, run_audit


def main() -> int:
    config_paths = sorted((ROOT / "configs").glob("*.yaml"))
    if not config_paths:
        raise SystemExit("No YAML configs found in configs/.")
    for config_path in config_paths:
        print(f"Running {config_path.name}")
        run_audit(audit_config_from_yaml(config_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
