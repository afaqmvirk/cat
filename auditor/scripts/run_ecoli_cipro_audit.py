#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

from run_one_task import ROOT, audit_config_from_yaml, run_audit


def main() -> int:
    cfg = audit_config_from_yaml(ROOT / "configs" / "ecoli_ciprofloxacin.yaml")
    run_audit(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
