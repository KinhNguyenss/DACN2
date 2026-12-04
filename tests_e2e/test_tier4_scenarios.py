"""Tier 4: Real-World E2E Application Scenario Tests (6 scenarios, T4_01-T4_06)."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import unittest
import zipfile
from pathlib import Path

from tests_e2e.config import COLAB_ZIP_NAME
from tests_e2e.fixtures import resolve_test_config
from tests_e2e.validators import (
    simulate_colab_notebook_cells,
    simulate_convert2hf,
    validate_bijection,
    validate_data_dir_clean,
    validate_id_contiguity,
    validate_legacy_isolation,
    validate_legacy_purge,
    validate_loudness,
    validate_lyrics,
    validate_metadata,
    validate_no_db14_17_provenance,
    validate_peak,
    validate_prompt,
    validate_provenance,
    validate_quad_completeness,
    validate_segments_manifest,
    validate_source_manifest,
    validate_workspace_hygiene,
    validate_zero_bleed_boundaries,
    validate_zip,
)
from tests_e2e.zero_bleed_judge import build_judge_package


class TestTier4Scenarios(unittest.TestCase):
    """6 full end-to-end real-world application workflows."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = resolve_test_config()

    def test_t4_01_colab_zip_extraction_and_convert2hf_simulation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baichoi_t4_hf_") as td:
            ext = Path(td) / "dataset_baichoi"
            ext.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(self.cfg.zip_path, "r") as zf:
                zf.extractall(ext)

            res = simulate_convert2hf(ext / "data")
            self.assertTrue(res.passed, res.summary)
            self.assertEqual(res.metrics["skipped"], 0)
            rows = res.metrics["rows"]
            self.assertGreaterEqual(len(rows), 2, "Need >=2 samples for notebook pretrain_ds[1] check")
            for row in rows:
                self.assertGreaterEqual(len(row["tags"]), 6)
                self.assertIn("[intro]", row["norm_lyrics"])
                self.assertIn("[verse]", row["norm_lyrics"])
                self.assertIn("[outro]", row["norm_lyrics"])
                self.assertTrue(re.findall(r"\[.*?\]", row["norm_lyrics"]))

    def test_t4_02_colab_notebook_cell2_and_cell3_simulation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baichoi_t4_nb_") as td:
            ext = Path(td) / "dataset_baichoi"
            ext.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(self.cfg.zip_path, "r") as zf:
                zf.extractall(ext)

            res = simulate_colab_notebook_cells(ext)
            self.assertTrue(res.passed, res.summary)
            self.assertGreater(res.metrics["total_duration_sec"], 0.0)

    def test_t4_03_full_100pct_public_provenance_and_db_zero_overlap_audit(self) -> None:
        for fn, args in (
            (validate_legacy_purge, (self.cfg.base_dir, self.cfg.target_dir)),
            (validate_legacy_isolation, (self.cfg.base_dir,)),
            (validate_source_manifest, (self.cfg.raw_sources_dir,)),
            (validate_segments_manifest, (self.cfg.raw_sources_dir,)),
            (validate_provenance, (self.cfg.target_dir, self.cfg.raw_sources_dir)),
            (validate_no_db14_17_provenance, (self.cfg.target_dir, self.cfg.base_dir, True)),
        ):
            res = fn(*args)
            self.assertTrue(res.passed, f"{fn.__name__}: {res.summary}")

    def test_t4_04_full_zero_bleed_acoustic_scan_and_judge_packaging(self) -> None:
        zb_res = validate_zero_bleed_boundaries(self.cfg.target_dir)
        self.assertTrue(zb_res.passed, zb_res.summary)
        self.assertEqual(zb_res.metrics["fail_count"], 0)

        lufs_res = validate_loudness(self.cfg.target_dir, check_wav=True, check_mp3=True)
        self.assertTrue(lufs_res.passed, lufs_res.summary)

        pk_res = validate_peak(self.cfg.target_dir, check_wav=True, check_mp3=True)
        self.assertTrue(pk_res.passed, pk_res.summary)

        with tempfile.TemporaryDirectory(prefix="baichoi_t4_judge_") as td:
            pkg_path, sheet_path, summary = build_judge_package(self.cfg.target_dir, Path(td), seed=42)
            self.assertTrue(pkg_path.is_file())
            self.assertTrue(sheet_path.is_file())
            pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
            self.assertEqual(pkg["scanner_fail_count"], 0)
            self.assertEqual(len(pkg["items"]), pkg["selected_count"])
            for item in pkg["items"]:
                self.assertIn("judge_response_template", item)
                self.assertIn("acoustic_telemetry", item)

    def test_t4_05_full_nfc_digit_expansion_prompt_and_bijection_audit(self) -> None:
        for fn in (
            validate_quad_completeness,
            validate_lyrics,
            validate_prompt,
            validate_metadata,
            validate_bijection,
            validate_id_contiguity,
        ):
            res = fn(self.cfg.target_dir)
            self.assertTrue(res.passed, f"{fn.__name__}: {res.summary}")

    def test_t4_06_clean_disk_non_regression_and_zip_hygiene_audit(self) -> None:
        hyg = validate_workspace_hygiene(self.cfg.base_dir, self.cfg.target_dir, self.cfg.zip_path)
        self.assertTrue(hyg.passed, hyg.summary)
        clean = validate_data_dir_clean(self.cfg.target_dir)
        self.assertTrue(clean.passed, clean.summary)
        zres = validate_zip(self.cfg.zip_path, expected_target_dir=self.cfg.target_dir)
        self.assertTrue(zres.passed, zres.summary)
        target_colab_zip = self.cfg.target_dir / COLAB_ZIP_NAME
        if target_colab_zip.is_file():
            self.assertEqual(
                hashlib.sha256(target_colab_zip.read_bytes()).hexdigest(),
                hashlib.sha256(self.cfg.zip_path.read_bytes()).hexdigest(),
                "target_dir Colab ZIP SHA-256 differs from root zip_path",
            )
        lres = validate_legacy_purge(self.cfg.base_dir, self.cfg.target_dir)
        self.assertTrue(lres.passed, lres.summary)


if __name__ == "__main__":
    unittest.main()
