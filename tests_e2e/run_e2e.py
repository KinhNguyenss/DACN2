"""CLI runner for the Bài Chòi ACE-Step opaque-box E2E test suite."""

from __future__ import annotations

import argparse
import json
import time
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from tests_e2e.config import DEFAULT_BASE_DIR, E2EConfig, set_active_config
from tests_e2e.fixtures import cleanup_cached_workspace, get_cached_valid_workspace


TIER_MODULES: Dict[str, str] = {
    "1": "tests_e2e.test_tier1_features",
    "2": "tests_e2e.test_tier2_boundaries",
    "3": "tests_e2e.test_tier3_cross_feature",
    "4": "tests_e2e.test_tier4_scenarios",
}


def build_suite(tier: str) -> unittest.TestSuite:
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    keys = ["1", "2", "3", "4"] if tier == "all" else [tier]
    for k in keys:
        mod_name = TIER_MODULES[k]
        mod = __import__(mod_name, fromlist=["*"])
        suite.addTests(loader.loadTestsFromModule(mod))
    return suite


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Bài Chòi ACE-Step E2E Test Suite Runner")
    parser.add_argument("--tier", choices=["1", "2", "3", "4", "all"], default="all")
    parser.add_argument("--self-test", action="store_true", help="Run Tiers 1-4 against isolated synthetic valid workspace")
    parser.add_argument("--base-dir", type=Path, default=None, help="Project root directory (default d:\\Workspace\\DACN2)")
    parser.add_argument("--target-dir", type=Path, default=None, help="Dataset directory (default <base_dir>/dataset_baichoi)")
    parser.add_argument("--raw-sources-dir", type=Path, default=None, help="Raw sources dir (default <base_dir>/_raw_sources)")
    parser.add_argument("--zip-path", type=Path, default=None, help="Colab ZIP archive path")
    parser.add_argument("--json-report", type=Path, default=None, help="Optional path to write JSON test summary")
    parser.add_argument("-v", "--verbosity", type=int, default=2, choices=[0, 1, 2])
    args = parser.parse_args(argv)

    if args.self_test:
        ws = get_cached_valid_workspace()
        cfg = ws.to_config()
    else:
        base_dir = args.base_dir or DEFAULT_BASE_DIR
        cfg = E2EConfig(
            base_dir=base_dir,
            target_dir=args.target_dir,
            raw_sources_dir=args.raw_sources_dir,
            zip_path=args.zip_path,
            self_test=False,
        )
    set_active_config(cfg)

    try:
        t0 = time.perf_counter()
        suite = build_suite(args.tier)
        runner = unittest.TextTestRunner(verbosity=args.verbosity)
        result = runner.run(suite)
        elapsed = round(time.perf_counter() - t0, 3)

        failed_ids: List[str] = [str(t[0]) for t in result.failures]
        error_ids: List[str] = [str(t[0]) for t in result.errors]
        total = result.testsRun
        passed_count = total - len(result.failures) - len(result.errors) - len(result.skipped)
        ok = result.wasSuccessful() and total > 0

        summary = {
            "tier": args.tier,
            "self_test": args.self_test,
            "total": total,
            "passed": passed_count,
            "failed": len(result.failures),
            "errors": len(result.errors),
            "skipped": len(result.skipped),
            "overall_pass": ok,
            "duration_sec": elapsed,
            "failures": failed_ids,
            "errors_list": error_ids,
        }

        if args.json_report is not None:
            args.json_report.parent.mkdir(parents=True, exist_ok=True)
            args.json_report.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

        print(
            f"\n[E2E SUMMARY] tier={args.tier} self_test={args.self_test} "
            f"total={total} passed={passed_count} failed={len(result.failures)} "
            f"errors={len(result.errors)} duration={elapsed:.2f}s"
        )
        return 0 if ok else 1
    finally:
        cleanup_cached_workspace()


if __name__ == "__main__":
    raise SystemExit(main())
