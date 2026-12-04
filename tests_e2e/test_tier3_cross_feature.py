"""Tier 3: Pairwise Cross-Feature Consistency Tests (12 tests, T3_01-T3_12)."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import tempfile
import unicodedata
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tests_e2e.config import (
    COLAB_ZIP_NAME,
    LEGACY_DIRS,
    MAX_PEAK_DBFS,
    TARGET_CH,
    TARGET_SR,
    VOCAL_TO_PROMPT_TAG,
    WAV_MP3_DUR_DIFF_MAX_SEC,
    WAV_MP3_LUFS_DIFF_MAX,
    ZB_BODY_EDGE_CONTRAST_MIN_DB,
    ZB_CLICK_5MS_PEAK_DBFS,
    ZB_HOT_CUT_RMS_DBFS,
    ZB_PERCUSSIVE_CREST_MIN_DB,
    ZB_PERCUSSIVE_PREROLL_50MS_DBFS,
)
from tests_e2e.fixtures import resolve_test_config
from tests_e2e.validators import (
    inspect_wav_native,
    measure_ebur128_ffmpeg,
    probe_audio_ffprobe,
    simulate_colab_notebook_cells,
    simulate_convert2hf,
    validate_bijection,
    validate_no_db14_17_provenance,
)
from tests_e2e.zero_bleed_judge import build_judge_package, scan_boundary


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class TestTier3CrossFeature(unittest.TestCase):
    """12 pairwise cross-feature invariant tests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = resolve_test_config()
        cls.data_dir = cls.cfg.target_dir / "data"
        cls.json_records = json.loads((cls.cfg.target_dir / "metadata.json").read_text(encoding="utf-8"))
        with open(cls.cfg.target_dir / "metadata.csv", "r", encoding="utf-8-sig", newline="") as f:
            cls.csv_rows = list(csv.DictReader(f))

    def test_t3_01_wav_mp3_duration_lufs_channel_sr_parity(self) -> None:
        wavs = sorted(self.data_dir.glob("BC_*.wav"))
        mp3s = sorted(self.data_dir.glob("BC_*.mp3"))
        self.assertEqual([w.stem for w in wavs], [m.stem for m in mp3s])

        with ThreadPoolExecutor(max_workers=4) as ex:
            mp3_probes = list(ex.map(probe_audio_ffprobe, mp3s))
            mp3_ebur = list(ex.map(measure_ebur128_ffmpeg, mp3s))

        for w, m, mp_info, mp_lufs in zip(wavs, mp3s, mp3_probes, mp3_ebur):
            wv = inspect_wav_native(w)
            self.assertEqual(wv["sr"], TARGET_SR, w.name)
            self.assertEqual(mp_info["sample_rate"], TARGET_SR, m.name)
            self.assertEqual(wv["ch"], TARGET_CH, w.name)
            self.assertEqual(mp_info["channels"], TARGET_CH, m.name)
            self.assertLessEqual(abs(wv["duration_sec"] - mp_info["duration_sec"]), WAV_MP3_DUR_DIFF_MAX_SEC, w.stem)
            self.assertLessEqual(abs(wv["lufs"] - mp_lufs["lufs"]), WAV_MP3_LUFS_DIFF_MAX, w.stem)
            self.assertLess(wv["sample_peak_dbfs"], MAX_PEAK_DBFS, w.name)
            self.assertLess(mp_lufs["sample_peak_dbfs"], MAX_PEAK_DBFS, m.name)

    def test_t3_02_metadata_csv_json_data_dir_bijection(self) -> None:
        res = validate_bijection(self.cfg.target_dir)
        self.assertTrue(res.passed, res.summary)

        csv_by_id = {r["id"]: r for r in self.csv_rows}
        for r in self.json_records:
            sid = r["id"]
            cr = csv_by_id[sid]
            actual_dur = inspect_wav_native(self.data_dir / f"{sid}.wav", compute_lufs=False)["duration_sec"]
            self.assertLessEqual(abs(float(r["duration"]) - actual_dur), WAV_MP3_DUR_DIFF_MAX_SEC, sid)
            self.assertLessEqual(abs(float(cr["duration"]) - float(r["duration"])), 0.02, sid)
            self.assertEqual(int(cr["bpm"]), int(r["bpm"]), sid)
            self.assertEqual(cr["source_url"], r["source_url"], sid)
            self.assertEqual(cr["card_name"], r["card_name"], sid)
            self.assertEqual(cr["pho"], r["pho"], sid)
            self.assertEqual(cr["tags"], r["tags"], sid)
            self.assertEqual(cr["lyrics"].replace("\r\n", "\n"), r["lyrics"].replace("\r\n", "\n"), sid)

    def test_t3_03_prompt_vocal_and_bpm_match_metadata(self) -> None:
        for r in self.json_records:
            sid = r["id"]
            prompt_txt = (self.data_dir / f"{sid}_prompt.txt").read_text(encoding="utf-8").strip()
            tags = prompt_txt.split(", ")
            expected_vocal_tag = VOCAL_TO_PROMPT_TAG[r["vocal"]]
            self.assertIn(expected_vocal_tag, tags, f"{sid}: missing {expected_vocal_tag}")
            for other_vocal, other_tag in VOCAL_TO_PROMPT_TAG.items():
                if other_vocal != r["vocal"]:
                    self.assertNotIn(other_tag, tags, f"{sid}: contradictory {other_tag}")
            self.assertIn(f"{r['bpm']} bpm", tags, sid)
            self.assertEqual(r["tags"].strip(), prompt_txt, sid)

    def test_t3_04_lyrics_txt_matches_metadata_lyrics_and_card_name(self) -> None:
        csv_by_id = {r["id"]: r for r in self.csv_rows}
        seg_path = self.cfg.raw_sources_dir / "segments_manifest.json"
        seg_by_id = {s["id"]: s for s in json.loads(seg_path.read_text(encoding="utf-8"))} if seg_path.is_file() else {}

        for r in self.json_records:
            sid = r["id"]
            disk_lyrics = (self.data_dir / f"{sid}_lyrics.txt").read_text(encoding="utf-8").strip().replace("\r\n", "\n")
            json_lyrics = str(r["lyrics"]).strip().replace("\r\n", "\n")
            csv_lyrics = str(csv_by_id[sid]["lyrics"]).strip().replace("\r\n", "\n")
            self.assertEqual(disk_lyrics, json_lyrics, sid)
            self.assertEqual(disk_lyrics, csv_lyrics, sid)
            self.assertTrue(unicodedata.is_normalized("NFC", disk_lyrics), sid)
            if sid in seg_by_id:
                seg_card = seg_by_id[sid].get("card_name", seg_by_id[sid].get("card_name_hint", r["card_name"]))
                self.assertEqual(seg_card, r["card_name"], sid)
                seg_pho = seg_by_id[sid].get("pho", seg_by_id[sid].get("pho_hint"))
                if seg_pho is not None:
                    self.assertEqual(seg_pho, r["pho"], sid)
            if r["form"] == "ho_thai":
                card_lower = r["card_name"].strip().lower()
                self.assertTrue(
                    card_lower and card_lower in disk_lyrics.lower(),
                    f"{sid}: full card_name {r['card_name']!r} not reflected in lyrics",
                )

    def test_t3_05_zip_contents_match_dataset_dir_byte_for_byte(self) -> None:
        target_colab_zip = self.cfg.target_dir / COLAB_ZIP_NAME
        if target_colab_zip.is_file():
            self.assertEqual(_sha256(target_colab_zip), _sha256(self.cfg.zip_path))

        with tempfile.TemporaryDirectory(prefix="baichoi_t3_zip_") as td:
            ext = Path(td)
            with zipfile.ZipFile(self.cfg.zip_path, "r") as zf:
                zf.extractall(ext)
            zip_files = sorted(p.relative_to(ext).as_posix() for p in ext.rglob("*") if p.is_file())
            excluded_zips = {self.cfg.zip_path.resolve(), target_colab_zip.resolve()}
            disk_files = sorted(
                p.relative_to(self.cfg.target_dir).as_posix()
                for p in self.cfg.target_dir.rglob("*")
                if p.is_file() and p.resolve() not in excluded_zips
            )
            self.assertEqual(zip_files, disk_files)
            for rel in disk_files:
                self.assertEqual(_sha256(ext / rel), _sha256(self.cfg.target_dir / rel), rel)

    def test_t3_06_zip_extracted_dataset_passes_convert2hf_and_notebook(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baichoi_t3_colab_") as td:
            ext = Path(td)
            with zipfile.ZipFile(self.cfg.zip_path, "r") as zf:
                zf.extractall(ext)
            res_c = simulate_convert2hf(ext / "data")
            self.assertTrue(res_c.passed, res_c.summary)
            res_n = simulate_colab_notebook_cells(ext)
            self.assertTrue(res_n.passed, res_n.summary)

    def test_t3_07_provenance_links_metadata_to_source_and_segments_manifests(self) -> None:
        sm = json.loads((self.cfg.raw_sources_dir / "source_manifest.json").read_text(encoding="utf-8"))
        seg = json.loads((self.cfg.raw_sources_dir / "segments_manifest.json").read_text(encoding="utf-8"))
        sm_by_url = {s["source_url"]: s for s in sm}
        seg_by_id = {s["id"]: s for s in seg}

        for r in self.json_records:
            sid = r["id"]
            url = r["source_url"]
            self.assertIn(url, sm_by_url, sid)
            self.assertTrue(sm_by_url[url]["authenticity_verified"], sid)
            self.assertFalse(sm_by_url[url]["is_excluded_ai_or_pop"], sid)
            self.assertIn(sid, seg_by_id, sid)
            st_val = seg_by_id[sid].get("start_sec", seg_by_id[sid].get("segment_start_sec"))
            en_val = seg_by_id[sid].get("end_sec", seg_by_id[sid].get("segment_end_sec"))
            span = float(en_val) - float(st_val)
            wav_dur = inspect_wav_native(self.data_dir / f"{sid}.wav", compute_lufs=False)["duration_sec"]
            self.assertLessEqual(abs(span - wav_dur), 0.35, sid)

    def test_t3_08_db14_17_audio_duration_and_sha256_non_overlap(self) -> None:
        res = validate_no_db14_17_provenance(self.cfg.target_dir, self.cfg.base_dir, check_audio_sha256=True)
        self.assertTrue(res.passed, res.summary)
        self.assertEqual(res.metrics["sha_collisions"], 0)
        for db in LEGACY_DIRS:
            db_dir = self.cfg.base_dir / db
            for mp3 in db_dir.glob("*.mp3"):
                h_db = _sha256(mp3)
                for ds_file in self.data_dir.glob("BC_*.mp3"):
                    self.assertNotEqual(_sha256(ds_file), h_db)

    def test_t3_09_loudness_normalization_preserves_zero_bleed_valleys(self) -> None:
        for w in sorted(self.data_dir.glob("BC_*.wav")):
            sc = scan_boundary(w)
            for side, status, pk5, rms50, rms100, crest100 in (
                (
                    "head",
                    sc.head_status,
                    sc.head_5ms_peak_dbfs,
                    sc.head_50ms_rms_dbfs,
                    sc.head_100ms_rms_dbfs,
                    sc.head_crest_100ms_db,
                ),
                (
                    "tail",
                    sc.tail_status,
                    sc.tail_5ms_peak_dbfs,
                    sc.tail_50ms_rms_dbfs,
                    sc.tail_100ms_rms_dbfs,
                    sc.tail_crest_100ms_db,
                ),
            ):
                self.assertNotEqual(status, "FAIL", f"{w.name} {side} failed Zero-Bleed scan")
                is_percussive_trong_mo = (
                    rms50 <= ZB_PERCUSSIVE_PREROLL_50MS_DBFS
                    and crest100 >= ZB_PERCUSSIVE_CREST_MIN_DB
                    and pk5 <= ZB_CLICK_5MS_PEAK_DBFS
                )
                if is_percussive_trong_mo:
                    continue
                self.assertLessEqual(rms100, ZB_HOT_CUT_RMS_DBFS, f"{w.name} {side}")
                if status == "WARN":
                    self.assertGreater(sc.body_rms_dbfs, rms100, f"{w.name} {side}")
                else:
                    self.assertGreaterEqual(sc.body_rms_dbfs - rms100, ZB_BODY_EDGE_CONTRAST_MIN_DB, f"{w.name} {side}")

    def test_t3_10_instrumental_tag_consistency_across_lyrics_prompt_metadata(self) -> None:
        for r in self.json_records:
            sid = r["id"]
            tags = (self.data_dir / f"{sid}_prompt.txt").read_text(encoding="utf-8").strip().split(", ")
            lyrics = (self.data_dir / f"{sid}_lyrics.txt").read_text(encoding="utf-8")
            if r["form"] == "hoa_tau" or r["vocal"] == "khong_loi":
                self.assertIn("instrumental", tags, sid)
            else:
                self.assertIn("[verse]", lyrics, sid)
                self.assertIn("[outro]", lyrics, sid)
                self.assertTrue(any(t in tags for t in ("male vocal", "female vocal", "duet vocal", "folk vocal")), sid)

    def test_t3_11_lyrics_duration_word_rate_plausibility(self) -> None:
        for r in self.json_records:
            if r["form"] != "ho_thai":
                continue
            sid = r["id"]
            dur = inspect_wav_native(self.data_dir / f"{sid}.wav", compute_lufs=False)["duration_sec"]
            lines = (self.data_dir / f"{sid}_lyrics.txt").read_text(encoding="utf-8").splitlines()
            spoken_words = []
            in_spoken = False
            for ln in lines:
                s = ln.strip()
                if s in ("[verse]", "[outro]"):
                    in_spoken = True
                    continue
                if s.startswith("["):
                    in_spoken = False
                    continue
                if in_spoken and s:
                    spoken_words.extend(s.split())
            self.assertGreaterEqual(len(spoken_words), 8, sid)
            self.assertLessEqual(len(spoken_words) / dur, 4.5, sid)

    def test_t3_12_judge_scanner_agreement_with_metadata_quality(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baichoi_t3_judge_") as td:
            _, _, summary = build_judge_package(self.cfg.target_dir, Path(td), seed=42)
            scans_by_id = {s["id"]: s for s in summary["all_scans"]}
            selected = set(summary["selected_ids"])
            for r in self.json_records:
                sid = r["id"]
                verdict = scans_by_id[sid]["overall_verdict"]
                if verdict == "FAIL":
                    self.assertLess(int(r["quality"]), 4, sid)
                    self.assertNotEqual(r["status"], "da_kiem_tra", sid)
                if verdict == "WARN":
                    self.assertIn(sid, selected, sid)


if __name__ == "__main__":
    unittest.main()
