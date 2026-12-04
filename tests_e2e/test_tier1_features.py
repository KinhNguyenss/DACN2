"""Tier 1: Feature Functional Verification (55 tests, 5 per feature F1-F11)."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import tempfile
import unicodedata
import unittest
import wave
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tests_e2e.config import (
    ALLOWED_FORM_ENUMS,
    ALLOWED_LYRICS_TAGS,
    ALLOWED_MELODY_ENUMS,
    ALLOWED_VOCAL_ENUMS,
    COLAB_ZIP_NAME,
    DISALLOWED_PLACEHOLDER_LABELS,
    LEGACY_DIRS,
    LEGACY_FORBIDDEN_WAV_GLOBS,
    MAX_BPM,
    MAX_DUR_SEC,
    MAX_LUFS,
    MAX_PEAK_DBFS,
    MEAN_LUFS_TOLERANCE,
    METADATA_COLUMNS,
    MIN_BPM,
    MIN_DUR_SEC,
    MIN_LUFS,
    PROMPT_GROUP_ACOUSTIC,
    PROMPT_GROUP_INSTRUMENTS,
    PROMPT_GROUP_ORIGIN,
    PROMPT_GROUP_VOCAL,
    REQUIRED_LYRICS_TAGS,
    TARGET_CH,
    TARGET_LUFS,
    TARGET_MP3_BITRATE_MAX,
    TARGET_MP3_BITRATE_MIN,
    TARGET_SR,
    TARGET_WAV_SAMPWIDTH,
)
from tests_e2e.fixtures import resolve_test_config
from tests_e2e.validators import (
    inspect_wav_native,
    measure_ebur128_ffmpeg,
    probe_audio_ffprobe,
    simulate_colab_notebook_cells,
    simulate_convert2hf,
    validate_all,
    validate_bijection,
    validate_data_dir_clean,
    validate_id_contiguity,
    validate_legacy_isolation,
    validate_legacy_purge,
    validate_no_db14_17_provenance,
    validate_provenance,
    validate_runtime_tooling,
    validate_segments_manifest,
    validate_source_manifest,
    validate_workspace_hygiene,
    validate_zip,
)
from tests_e2e.zero_bleed_judge import build_judge_package, scan_boundary


class TestTier1Features(unittest.TestCase):
    """55 opaque-box feature tests across F1-F11."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = resolve_test_config()

    # ---- F1: Legacy mono .wav purge & DB14-DB17 isolation ----

    def test_t1_f01_01_no_legacy_cut_wavs_in_db14_to_db17(self) -> None:
        for db in LEGACY_DIRS:
            db_dir = self.cfg.base_dir / db
            self.assertTrue(db_dir.is_dir(), f"Missing {db_dir}")
            for pat in LEGACY_FORBIDDEN_WAV_GLOBS:
                self.assertEqual(list(db_dir.rglob(pat)), [], f"Found forbidden {pat} in {db}")

    def test_t1_f01_02_no_any_wav_in_db14_to_db17(self) -> None:
        for db in LEGACY_DIRS:
            db_dir = self.cfg.base_dir / db
            self.assertEqual(list(db_dir.rglob("*.wav")), [], f"Found stray .wav in {db}")

    def test_t1_f01_03_raw_mp3_and_txt_preserved_in_db14_to_db17(self) -> None:
        res = validate_legacy_isolation(self.cfg.base_dir)
        self.assertTrue(res.passed, res.summary)
        self.assertEqual(res.metrics["preserved_count"], 16)

    def test_t1_f01_04_no_legacy_wav_names_in_dataset_data(self) -> None:
        res = validate_legacy_purge(self.cfg.base_dir, self.cfg.target_dir)
        self.assertTrue(res.passed, res.summary)

    def test_t1_f01_05_zero_db14_17_references_in_metadata(self) -> None:
        res = validate_no_db14_17_provenance(self.cfg.target_dir, self.cfg.base_dir, check_audio_sha256=False)
        self.assertTrue(res.passed, res.summary)

    # ---- F2: Old dataset wipe & runtime/workspace hygiene ----

    def test_t1_f02_01_dataset_root_structure_clean(self) -> None:
        res = validate_workspace_hygiene(self.cfg.base_dir, self.cfg.target_dir, self.cfg.zip_path)
        self.assertTrue(res.passed, res.summary)

    def test_t1_f02_02_no_stale_zip_inside_dataset_dir(self) -> None:
        self.assertTrue(self.cfg.zip_path.is_file(), f"Missing {self.cfg.zip_path}")
        self.assertGreater(self.cfg.zip_path.stat().st_size, 0)
        allowed_target_zip = (self.cfg.target_dir / COLAB_ZIP_NAME).resolve()
        zips_in_target = list(self.cfg.target_dir.rglob("*.zip"))
        for z in zips_in_target:
            self.assertEqual(z.resolve(), allowed_target_zip, f"Disallowed zip inside dataset dir: {z}")
        if allowed_target_zip.is_file():
            h_root = hashlib.sha256(self.cfg.zip_path.read_bytes()).hexdigest()
            h_target = hashlib.sha256(allowed_target_zip.read_bytes()).hexdigest()
            self.assertEqual(h_target, h_root, "target_dir Colab ZIP SHA-256 differs from root zip_path")

    def test_t1_f02_03_bc_ids_contiguous_from_0001(self) -> None:
        res = validate_id_contiguity(self.cfg.target_dir)
        self.assertTrue(res.passed, res.summary)
        self.assertGreaterEqual(res.metrics["count"], 1)

    def test_t1_f02_04_required_cli_and_python_runtime_available(self) -> None:
        res = validate_runtime_tooling()
        self.assertTrue(res.passed, res.summary)

    def test_t1_f02_05_staging_raw_sources_isolated_from_dataset(self) -> None:
        res = validate_data_dir_clean(self.cfg.target_dir)
        self.assertTrue(res.passed, res.summary)
        self.assertNotIn(self.cfg.target_dir.resolve(), self.cfg.raw_sources_dir.resolve().parents)

    # ---- F3: Public Bài Chòi source discovery & provenance ----

    def test_t1_f03_01_source_manifest_valid_schema(self) -> None:
        res = validate_source_manifest(self.cfg.raw_sources_dir)
        self.assertTrue(res.passed, res.summary)

    def test_t1_f03_02_excluded_ai_and_pop_sources_absent(self) -> None:
        res = validate_provenance(self.cfg.target_dir, self.cfg.raw_sources_dir)
        self.assertTrue(res.passed, res.summary)

    def test_t1_f03_03_every_sample_has_traceable_public_url_and_title(self) -> None:
        records = json.loads((self.cfg.target_dir / "metadata.json").read_text(encoding="utf-8"))
        self.assertTrue(records)
        for r in records:
            self.assertRegex(str(r.get("source_url", "")), r"^https?://\S+")
            self.assertGreaterEqual(len(str(r.get("source_title", "")).strip()), 5)

    def test_t1_f03_04_segments_manifest_valid_spans(self) -> None:
        res = validate_segments_manifest(self.cfg.raw_sources_dir)
        self.assertTrue(res.passed, res.summary)

    def test_t1_f03_05_card_names_non_empty_authentic(self) -> None:
        records = json.loads((self.cfg.target_dir / "metadata.json").read_text(encoding="utf-8"))
        for r in records:
            cn = str(r.get("card_name", "")).strip()
            self.assertTrue(cn)
            self.assertNotIn(cn.lower(), DISALLOWED_PLACEHOLDER_LABELS)
            self.assertTrue(unicodedata.is_normalized("NFC", cn))
            pho = str(r.get("pho", "")).strip()
            self.assertTrue(pho, f"{r.get('id')}: missing pho")
            self.assertNotIn(pho.lower(), DISALLOWED_PLACEHOLDER_LABELS)
            self.assertTrue(unicodedata.is_normalized("NFC", pho))
            self.assertIn(r.get("form"), ALLOWED_FORM_ENUMS)

    # ---- F4: Zero-Bleed whole-card segmentation ----

    def test_t1_f04_01_all_wav_durations_within_15_to_60s(self) -> None:
        wavs = sorted((self.cfg.target_dir / "data").glob("BC_*.wav"))
        self.assertTrue(wavs)
        for w in wavs:
            with wave.open(str(w), "rb") as wf:
                dur = wf.getnframes() / float(wf.getframerate())
            self.assertGreaterEqual(dur, MIN_DUR_SEC, f"{w.name} too short: {dur}")
            self.assertLessEqual(dur, MAX_DUR_SEC, f"{w.name} too long: {dur}")

    def test_t1_f04_02_all_mp3_durations_within_15_to_60s(self) -> None:
        mp3s = sorted((self.cfg.target_dir / "data").glob("BC_*.mp3"))
        self.assertTrue(mp3s)
        with ThreadPoolExecutor(max_workers=4) as ex:
            probes = list(ex.map(probe_audio_ffprobe, mp3s))
        for p, info in zip(mp3s, probes):
            self.assertGreaterEqual(info["duration_sec"], MIN_DUR_SEC, f"{p.name} too short")
            self.assertLessEqual(info["duration_sec"], MAX_DUR_SEC, f"{p.name} too long")

    def test_t1_f04_03_zero_bleed_head_boundary_energy_clean(self) -> None:
        wavs = sorted((self.cfg.target_dir / "data").glob("BC_*.wav"))
        self.assertTrue(wavs)
        for w in wavs:
            sc = scan_boundary(w)
            self.assertNotEqual(sc.head_status, "FAIL", f"{w.name}: {sc.head_code} {sc.reasons}")

    def test_t1_f04_04_zero_bleed_tail_boundary_energy_clean(self) -> None:
        wavs = sorted((self.cfg.target_dir / "data").glob("BC_*.wav"))
        self.assertTrue(wavs)
        for w in wavs:
            sc = scan_boundary(w)
            self.assertNotEqual(sc.tail_status, "FAIL", f"{w.name}: {sc.tail_code} {sc.reasons}")

    def test_t1_f04_05_whole_card_three_tags_present_in_lyrics(self) -> None:
        files = sorted((self.cfg.target_dir / "data").glob("BC_*_lyrics.txt"))
        self.assertTrue(files)
        for f in files:
            lines = [ln.strip() for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
            positions = {tag: lines.index(tag) for tag in REQUIRED_LYRICS_TAGS if tag in lines}
            self.assertEqual(set(positions.keys()), set(REQUIRED_LYRICS_TAGS), f"{f.name} missing required tags")
            self.assertLess(positions["[intro]"], positions["[verse]"], f"{f.name} order invalid")
            self.assertLess(positions["[verse]"], positions["[outro]"], f"{f.name} order invalid")

    # ---- F5: Dual audio format normalization (WAV + MP3) ----

    def test_t1_f05_01_wav_sample_rate_44100_and_stereo_2ch(self) -> None:
        wavs = sorted((self.cfg.target_dir / "data").glob("BC_*.wav"))
        self.assertTrue(wavs)
        for w in wavs:
            with wave.open(str(w), "rb") as wf:
                self.assertEqual(wf.getframerate(), TARGET_SR, w.name)
                self.assertEqual(wf.getnchannels(), TARGET_CH, w.name)

    def test_t1_f05_02_wav_16bit_pcm_s16le(self) -> None:
        wavs = sorted((self.cfg.target_dir / "data").glob("BC_*.wav"))
        self.assertTrue(wavs)
        with ThreadPoolExecutor(max_workers=4) as ex:
            probes = list(ex.map(probe_audio_ffprobe, wavs))
        for w, info in zip(wavs, probes):
            with wave.open(str(w), "rb") as wf:
                self.assertEqual(wf.getsampwidth(), TARGET_WAV_SAMPWIDTH, w.name)
            self.assertEqual(info["codec_name"], "pcm_s16le", w.name)

    def test_t1_f05_03_mp3_sample_rate_44100_and_stereo_2ch(self) -> None:
        mp3s = sorted((self.cfg.target_dir / "data").glob("BC_*.mp3"))
        self.assertTrue(mp3s)
        with ThreadPoolExecutor(max_workers=4) as ex:
            probes = list(ex.map(probe_audio_ffprobe, mp3s))
        for m, info in zip(mp3s, probes):
            self.assertEqual(info["codec_name"], "mp3", m.name)
            self.assertEqual(info["sample_rate"], TARGET_SR, m.name)
            self.assertEqual(info["channels"], TARGET_CH, m.name)

    def test_t1_f05_04_mp3_bitrate_320kbps(self) -> None:
        mp3s = sorted((self.cfg.target_dir / "data").glob("BC_*.mp3"))
        self.assertTrue(mp3s)
        with ThreadPoolExecutor(max_workers=4) as ex:
            probes = list(ex.map(probe_audio_ffprobe, mp3s))
        for m, info in zip(mp3s, probes):
            br = info["stream_bit_rate"]
            self.assertGreaterEqual(br, TARGET_MP3_BITRATE_MIN, f"{m.name} bit_rate={br}")
            self.assertLessEqual(br, TARGET_MP3_BITRATE_MAX, f"{m.name} bit_rate={br}")

    def test_t1_f05_05_every_sample_has_both_wav_and_mp3(self) -> None:
        data_dir = self.cfg.target_dir / "data"
        wav_stems = {p.stem for p in data_dir.glob("BC_*.wav")}
        mp3_stems = {p.stem for p in data_dir.glob("BC_*.mp3")}
        self.assertTrue(wav_stems)
        self.assertEqual(wav_stems, mp3_stems)

    # ---- F6: EBU R128 loudness & anti-clipping ----

    def test_t1_f06_01_wav_integrated_loudness_within_minus17_to_minus15_lufs(self) -> None:
        wavs = sorted((self.cfg.target_dir / "data").glob("BC_*.wav"))
        self.assertTrue(wavs)
        for w in wavs:
            info = inspect_wav_native(w)
            self.assertGreaterEqual(info["lufs"], MIN_LUFS, w.name)
            self.assertLessEqual(info["lufs"], MAX_LUFS, w.name)

    def test_t1_f06_02_mp3_integrated_loudness_within_minus17_to_minus15_lufs(self) -> None:
        mp3s = sorted((self.cfg.target_dir / "data").glob("BC_*.mp3"))
        self.assertTrue(mp3s)
        with ThreadPoolExecutor(max_workers=4) as ex:
            res = list(ex.map(measure_ebur128_ffmpeg, mp3s))
        for m, info in zip(mp3s, res):
            self.assertGreaterEqual(info["lufs"], MIN_LUFS, m.name)
            self.assertLessEqual(info["lufs"], MAX_LUFS, m.name)

    def test_t1_f06_03_wav_no_clipping_peak_below_0_dbfs(self) -> None:
        wavs = sorted((self.cfg.target_dir / "data").glob("BC_*.wav"))
        for w in wavs:
            info = inspect_wav_native(w, compute_lufs=False)
            self.assertLess(info["sample_peak_dbfs"], MAX_PEAK_DBFS, w.name)
            self.assertFalse(info["clipped_int"], w.name)

    def test_t1_f06_04_mp3_no_clipping_peak_below_0_dbfs(self) -> None:
        mp3s = sorted((self.cfg.target_dir / "data").glob("BC_*.mp3"))
        with ThreadPoolExecutor(max_workers=4) as ex:
            res = list(ex.map(measure_ebur128_ffmpeg, mp3s))
        for m, info in zip(mp3s, res):
            self.assertLess(info["sample_peak_dbfs"], MAX_PEAK_DBFS, m.name)

    def test_t1_f06_05_dataset_mean_lufs_centered_near_minus16(self) -> None:
        wavs = sorted((self.cfg.target_dir / "data").glob("BC_*.wav"))
        vals = [inspect_wav_native(w)["lufs"] for w in wavs]
        mean_val = sum(vals) / len(vals)
        self.assertLessEqual(abs(mean_val - TARGET_LUFS), MEAN_LUFS_TOLERANCE)

    # ---- F7: Verified NFC Vietnamese lyrics & structure tags ----

    def test_t1_f07_01_lyrics_files_utf8_and_unicode_nfc(self) -> None:
        files = sorted((self.cfg.target_dir / "data").glob("BC_*_lyrics.txt"))
        self.assertTrue(files)
        for f in files:
            text = f.read_bytes().decode("utf-8")
            self.assertNotIn("\ufffd", text)
            self.assertTrue(unicodedata.is_normalized("NFC", text), f.name)

    def test_t1_f07_02_lyrics_digits_0_to_999_spelled_out(self) -> None:
        files = sorted((self.cfg.target_dir / "data").glob("BC_*_lyrics.txt"))
        for f in files:
            text = f.read_text(encoding="utf-8")
            self.assertIsNone(re.search(r"\d", text), f.name)

    def test_t1_f07_03_lyrics_no_ellipsis_or_noisy_punctuation(self) -> None:
        files = sorted((self.cfg.target_dir / "data").glob("BC_*_lyrics.txt"))
        for f in files:
            text = f.read_text(encoding="utf-8")
            self.assertNotIn("..", text, f.name)
            self.assertNotIn("[]", text, f.name)
            self.assertIsNone(re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", text), f.name)

    def test_t1_f07_04_lyrics_non_empty_lines_under_verse_and_outro(self) -> None:
        files = sorted((self.cfg.target_dir / "data").glob("BC_*_lyrics.txt"))
        for f in files:
            lines = [ln.strip() for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertGreaterEqual(len(lines), 6, f.name)
            i_idx = lines.index("[intro]")
            v_idx = lines.index("[verse]")
            o_idx = lines.index("[outro]")
            self.assertGreater(v_idx - i_idx, 1, f"{f.name}: empty [intro]")
            self.assertGreater(o_idx - v_idx, 1, f"{f.name}: empty [verse]")
            self.assertGreater(len(lines) - 1 - o_idx, 0, f"{f.name}: empty [outro]")

    def test_t1_f07_05_lyrics_valid_acestep_tag_lines(self) -> None:
        files = sorted((self.cfg.target_dir / "data").glob("BC_*_lyrics.txt"))
        for f in files:
            for ln in f.read_text(encoding="utf-8").splitlines():
                s = ln.strip()
                if s.startswith("[") or s.endswith("]"):
                    self.assertIn(s, ALLOWED_LYRICS_TAGS, f"{f.name}: bad tag {s}")

    # ---- F8: ACE-Step prompt tags & convert2hf_dataset.py contract ----

    def test_t1_f08_01_prompt_single_line_utf8_ascii_english(self) -> None:
        files = sorted((self.cfg.target_dir / "data").glob("BC_*_prompt.txt"))
        self.assertTrue(files)
        for f in files:
            s = f.read_text(encoding="utf-8").strip()
            self.assertTrue(s)
            self.assertNotIn("\n", s, f.name)
            self.assertTrue(s.isascii(), f.name)
            self.assertEqual(s, s.lower(), f.name)

    def test_t1_f08_02_prompt_strict_comma_space_delimiter(self) -> None:
        files = sorted((self.cfg.target_dir / "data").glob("BC_*_prompt.txt"))
        for f in files:
            s = f.read_text(encoding="utf-8").strip()
            self.assertIsNone(re.search(r",(?! )", s), f.name)
            self.assertNotIn(";", s, f.name)
            self.assertNotIn("|", s, f.name)
            tags = s.split(", ")
            self.assertGreaterEqual(len(tags), 6, f.name)
            self.assertTrue(all(tags), f.name)

    def test_t1_f08_03_prompt_contains_five_required_tag_groups(self) -> None:
        files = sorted((self.cfg.target_dir / "data").glob("BC_*_prompt.txt"))
        for f in files:
            tags = f.read_text(encoding="utf-8").strip().split(", ")
            self.assertTrue(any(t in PROMPT_GROUP_ORIGIN for t in tags), f"{f.name}: missing origin")
            self.assertTrue(any(t in PROMPT_GROUP_INSTRUMENTS for t in tags), f"{f.name}: missing instrument")
            self.assertTrue(any(t in PROMPT_GROUP_VOCAL for t in tags), f"{f.name}: missing vocal")
            bpm_matches = [m for t in tags for m in [re.match(r"^(\d{2,3}) bpm$", t)] if m is not None]
            self.assertTrue(bpm_matches, f"{f.name}: missing bpm")
            for m in bpm_matches:
                self.assertTrue(MIN_BPM <= int(m.group(1)) <= MAX_BPM, f"{f.name}: bpm out of range")
            self.assertTrue(any(t in PROMPT_GROUP_ACOUSTIC for t in tags), f"{f.name}: missing acoustic")

    def test_t1_f08_04_every_mp3_has_prompt_and_lyrics_siblings(self) -> None:
        data_dir = self.cfg.target_dir / "data"
        for mp3 in sorted(data_dir.glob("BC_*.mp3")):
            stem = mp3.stem
            self.assertTrue((data_dir / f"{stem}_prompt.txt").is_file(), stem)
            self.assertTrue((data_dir / f"{stem}_lyrics.txt").is_file(), stem)

    def test_t1_f08_05_simulated_convert2hf_dataset_zero_skips(self) -> None:
        res = simulate_convert2hf(self.cfg.target_dir / "data")
        self.assertTrue(res.passed, res.summary)
        self.assertEqual(res.metrics["skipped"], 0)

    # ---- F9: Tabular / JSON metadata & provenance ----

    def test_t1_f09_01_metadata_json_schema_and_types(self) -> None:
        records = json.loads((self.cfg.target_dir / "metadata.json").read_text(encoding="utf-8"))
        self.assertTrue(records)
        for r in records:
            for col in METADATA_COLUMNS:
                self.assertIn(col, r, f"{r.get('id')} missing {col}")
            self.assertIsInstance(r["duration"], (int, float))
            self.assertIsInstance(r["bpm"], int)
            self.assertGreaterEqual(r["bpm"], 50)
            self.assertLessEqual(r["bpm"], 160)
            self.assertIsInstance(r["quality"], int)
            self.assertIn(r["quality"], (1, 2, 3, 4, 5))

    def test_t1_f09_02_metadata_csv_utf8_sig_and_columns(self) -> None:
        csv_path = self.cfg.target_dir / "metadata.csv"
        self.assertTrue(csv_path.read_bytes().startswith(b"\xef\xbb\xbf"))
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            cols = reader.fieldnames or []
            rows = list(reader)
        for col in METADATA_COLUMNS:
            self.assertIn(col, cols)
        records = json.loads((self.cfg.target_dir / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(len(rows), len(records))

    def test_t1_f09_03_metadata_all_text_fields_unicode_nfc(self) -> None:
        records = json.loads((self.cfg.target_dir / "metadata.json").read_text(encoding="utf-8"))
        for r in records:
            for k, v in r.items():
                if isinstance(v, str):
                    self.assertTrue(unicodedata.is_normalized("NFC", v), f"{r['id']}.{k}")
        with open(self.cfg.target_dir / "metadata.csv", "r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                for k, v in r.items():
                    if isinstance(v, str):
                        self.assertTrue(unicodedata.is_normalized("NFC", v), f"csv {r['id']}.{k}")

    def test_t1_f09_04_metadata_file_path_points_to_existing_wav(self) -> None:
        records = json.loads((self.cfg.target_dir / "metadata.json").read_text(encoding="utf-8"))
        for r in records:
            self.assertRegex(r["file_path"], r"^data/BC_\d{4}\.wav$")
            self.assertTrue((self.cfg.target_dir / r["file_path"]).is_file(), r["file_path"])

    def test_t1_f09_05_metadata_no_placeholder_draft_labels(self) -> None:
        records = json.loads((self.cfg.target_dir / "metadata.json").read_text(encoding="utf-8"))
        for r in records:
            self.assertIn(r["melody"], ALLOWED_MELODY_ENUMS)
            self.assertIn(r["form"], ALLOWED_FORM_ENUMS)
            self.assertIn(r["vocal"], ALLOWED_VOCAL_ENUMS)

    # ---- F10: Colab ZIP packaging & layout ----

    def test_t1_f10_01_zip_exists_and_valid_archive(self) -> None:
        self.assertTrue(zipfile.is_zipfile(self.cfg.zip_path))
        with zipfile.ZipFile(self.cfg.zip_path, "r") as zf:
            self.assertIsNone(zf.testzip())

    def test_t1_f10_02_zip_root_has_no_outer_dataset_wrapper(self) -> None:
        with zipfile.ZipFile(self.cfg.zip_path, "r") as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
        self.assertFalse(any(n.startswith("dataset_baichoi/") for n in names))
        self.assertIn("metadata.csv", names)
        self.assertIn("metadata.json", names)

    def test_t1_f10_03_zip_contains_complete_quads_and_metadata(self) -> None:
        res = validate_zip(self.cfg.zip_path)
        self.assertTrue(res.passed, res.summary)

    def test_t1_f10_04_zip_excludes_self_and_temp_artifacts(self) -> None:
        with zipfile.ZipFile(self.cfg.zip_path, "r") as zf:
            names = zf.namelist()
        bad = [n for n in names if n.endswith((".zip", ".part", ".tmp")) or "_tmp" in n or "__MACOSX" in n or ".DS_Store" in n or "Thumbs.db" in n]
        self.assertEqual(bad, [])

    def test_t1_f10_05_zip_forward_slash_posix_paths(self) -> None:
        with zipfile.ZipFile(self.cfg.zip_path, "r") as zf:
            for zi in zf.infolist():
                self.assertNotIn("\\", zi.orig_filename)
                self.assertNotIn("\\", zi.filename)

    # ---- F11: E2E acceptance & Zero-Bleed judge readiness ----

    def test_t1_f11_01_full_quad_bijection_disk_csv_json(self) -> None:
        res = validate_bijection(self.cfg.target_dir)
        self.assertTrue(res.passed, res.summary)

    def test_t1_f11_02_zero_bleed_scanner_100pct_no_hard_failures(self) -> None:
        wavs = sorted((self.cfg.target_dir / "data").glob("BC_*.wav"))
        scans = [scan_boundary(w) for w in wavs]
        fails = [sc.id for sc in scans if sc.overall_verdict == "FAIL"]
        self.assertEqual(fails, [])

    def test_t1_f11_03_zero_bleed_judge_package_generation_succeeds(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baichoi_judge_pkg_") as td:
            pkg_path, sheet_path, summary = build_judge_package(self.cfg.target_dir, Path(td), seed=42)
            self.assertTrue(pkg_path.is_file())
            self.assertTrue(sheet_path.is_file())
            n = summary["total_dataset_samples"]
            self.assertGreaterEqual(summary["selected_count"], min(n, 12))

    def test_t1_f11_04_colab_extract_and_integrity_check_passes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baichoi_colab_ext_") as td:
            with zipfile.ZipFile(self.cfg.zip_path, "r") as zf:
                zf.extractall(td)
            res = simulate_colab_notebook_cells(Path(td))
            self.assertTrue(res.passed, res.summary)

    def test_t1_f11_05_full_acceptance_summary_all_gates_green(self) -> None:
        report = validate_all(self.cfg)
        self.assertTrue(report["overall_pass"], f"Failing checks: {report['failing_checks']}")


if __name__ == "__main__":
    unittest.main()
