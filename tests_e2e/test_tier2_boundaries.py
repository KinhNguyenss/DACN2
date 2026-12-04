"""Tier 2: Negative & Boundary Mutation Tests (55 tests, 5 per feature F1-F11)."""

from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
import tempfile
import unicodedata
import unittest
import zipfile
from pathlib import Path

import numpy as np

from tests_e2e.config import COLAB_ZIP_NAME, MAX_LUFS, MIN_LUFS, TARGET_SR, E2EConfig
from tests_e2e.fixtures import (
    clone_workspace,
    encode_mp3_from_wav,
    generate_synthetic_baichoi_wav,
    get_cached_valid_workspace,
    make_hot_edge_samples,
    make_masked_fade_tail_samples,
    repack_zip_from_target,
    rewrite_metadata_from_json,
    write_wav_pcm,
)
from tests_e2e.validators import (
    inspect_wav_native,
    simulate_colab_notebook_cells,
    simulate_convert2hf,
    validate_all,
    validate_audio_format,
    validate_bijection,
    validate_data_dir_clean,
    validate_durations,
    validate_id_contiguity,
    validate_legacy_isolation,
    validate_legacy_purge,
    validate_loudness,
    validate_lyrics,
    validate_metadata,
    validate_metadata_csv,
    validate_no_db14_17_provenance,
    validate_non_empty_dataset,
    validate_peak,
    validate_prompt,
    validate_provenance,
    validate_quad_completeness,
    validate_source_manifest,
    validate_wav_duration_file,
    validate_workspace_hygiene,
    validate_zip,
)
from tests_e2e.zero_bleed_judge import evaluate_judge_verdicts, scan_boundary, scan_boundary_samples


class TestTier2Boundaries(unittest.TestCase):
    """55 isolated negative & boundary value tests (always run on temp clones)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.base_ws = get_cached_valid_workspace()

    def _with_clone(self, copy_zip: bool = False, copy_audio: bool = False):
        td = tempfile.TemporaryDirectory(prefix="baichoi_t2_")
        ws = clone_workspace(self.base_ws, Path(td.name), copy_zip=copy_zip, copy_audio=copy_audio)
        return td, ws

    # ---- F1: Legacy purge & DB14-DB17 isolation ----

    def test_t2_f01_01_stray_db14_open_wav_rejected(self) -> None:
        td, ws = self._with_clone()
        with td:
            (ws.root_dir / "DB14" / "DB14_OPEN.wav").write_bytes(b"RIFFstray")
            res = validate_legacy_purge(ws.root_dir, ws.target_dir)
            self.assertFalse(res.passed)
            self.assertIn("DB14_OPEN.wav", res.summary)

    def test_t2_f01_02_stray_db15_body_and_db16_end_rejected(self) -> None:
        td, ws = self._with_clone()
        with td:
            (ws.root_dir / "DB15" / "DB15_BODY.wav").write_bytes(b"RIFFstray1")
            (ws.root_dir / "DB16" / "DB16_END.wav").write_bytes(b"RIFFstray2")
            res = validate_legacy_purge(ws.root_dir, ws.target_dir)
            self.assertFalse(res.passed)
            self.assertIn("DB15_BODY.wav", res.summary)
            self.assertIn("DB16_END.wav", res.summary)

    def test_t2_f01_03_stray_db17_hocon_wav_rejected(self) -> None:
        td, ws = self._with_clone()
        with td:
            (ws.root_dir / "DB17" / "DB17_HOCON.wav").write_bytes(b"RIFFstray")
            res = validate_legacy_purge(ws.root_dir, ws.target_dir)
            self.assertFalse(res.passed)
            self.assertIn("DB17_HOCON.wav", res.summary)

    def test_t2_f01_04_missing_preserved_raw_mp3_or_txt_rejected(self) -> None:
        td, ws = self._with_clone()
        with td:
            (ws.root_dir / "DB14" / "Dan-ca-bai-da-nang-que-em.mp3").unlink()
            (ws.root_dir / "DB15" / "DB15 END.txt").unlink()
            res = validate_legacy_isolation(ws.root_dir)
            self.assertFalse(res.passed)
            self.assertIn("DB14/Dan-ca-bai-da-nang-que-em.mp3", res.summary)
            self.assertIn("DB15/DB15 END.txt", res.summary)

    def test_t2_f01_05_db14_provenance_string_in_metadata_rejected(self) -> None:
        td, ws = self._with_clone()
        with td:
            records = json.loads((ws.target_dir / "metadata.json").read_text(encoding="utf-8"))
            records[0]["source"] = "DB14/Dan-ca-bai-da-nang-que-em.mp3 (BODY, 0.0s-32.0s)"
            rewrite_metadata_from_json(ws.target_dir, records)
            res = validate_no_db14_17_provenance(ws.target_dir, ws.root_dir)
            self.assertFalse(res.passed)
            self.assertIn("BC_0001", res.summary)

    # ---- F2: Workspace hygiene, ID contiguity & non-empty ----

    def test_t2_f02_01_leftover_tmp_dir_in_dataset_rejected(self) -> None:
        td, ws = self._with_clone(copy_zip=True)
        with td:
            tmp_dir = ws.target_dir / "_tmp"
            tmp_dir.mkdir()
            (tmp_dir / "scratch.wav").write_bytes(b"x")
            res = validate_workspace_hygiene(ws.root_dir, ws.target_dir, ws.zip_path)
            self.assertFalse(res.passed)
            self.assertIn("_tmp", res.summary)

    def test_t2_f02_02_stale_zip_inside_dataset_dir_rejected(self) -> None:
        td, ws = self._with_clone(copy_zip=True)
        with td:
            target_zip = ws.target_dir / COLAB_ZIP_NAME
            # Identical dual-path Colab ZIP inside target_dir is permitted per PROJECT.md
            shutil.copy2(ws.zip_path, target_zip)
            self.assertTrue(validate_workspace_hygiene(ws.root_dir, ws.target_dir, ws.zip_path).passed)

            # Stale/mismatched target_dir/dataset_baichoi_colab.zip MUST be rejected
            target_zip.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
            res_stale = validate_workspace_hygiene(ws.root_dir, ws.target_dir, ws.zip_path)
            self.assertFalse(res_stale.passed)
            self.assertIn(COLAB_ZIP_NAME, res_stale.summary)

            # Restore matching Colab ZIP and place another stale *.zip inside target_dir / data/
            shutil.copy2(ws.zip_path, target_zip)
            (ws.target_dir / "stale_old.zip").write_bytes(b"PK\x05\x06" + b"\x00" * 18)
            res_other = validate_workspace_hygiene(ws.root_dir, ws.target_dir, ws.zip_path)
            self.assertFalse(res_other.passed)
            self.assertIn("stale_old.zip", res_other.summary)

    def test_t2_f02_03_gap_in_bc_id_sequence_rejected(self) -> None:
        td, ws = self._with_clone(copy_audio=True)
        with td:
            data_dir = ws.target_dir / "data"
            for suf in (".wav", ".mp3", "_prompt.txt", "_lyrics.txt"):
                (data_dir / f"BC_0002{suf}").rename(data_dir / f"BC_0009{suf}")
            res = validate_id_contiguity(ws.target_dir)
            self.assertFalse(res.passed)
            self.assertIn("BC_0002", res.summary)

    def test_t2_f02_04_raw_m4a_leaked_into_data_dir_rejected(self) -> None:
        td, ws = self._with_clone()
        with td:
            (ws.target_dir / "data" / "SRC_0001.m4a").write_bytes(b"rawm4a")
            res = validate_data_dir_clean(ws.target_dir)
            self.assertFalse(res.passed)
            self.assertIn(".m4a", res.summary)

    def test_t2_f02_05_empty_dataset_zero_samples_rejected(self) -> None:
        td, ws = self._with_clone()
        with td:
            for p in (ws.target_dir / "data").iterdir():
                p.unlink()
            rewrite_metadata_from_json(ws.target_dir, [])
            res = validate_non_empty_dataset(ws.target_dir)
            self.assertFalse(res.passed)

    # ---- F3: Public provenance & AI/pop blocklist ----

    def test_t2_f03_01_excluded_ai_hat_source_title_rejected(self) -> None:
        td, ws = self._with_clone()
        with td:
            records = json.loads((ws.target_dir / "metadata.json").read_text(encoding="utf-8"))
            records[0]["source_title"] = "AI hat - Quân bài Ba Gà (Bài Chòi Xứ Quảng)"
            rewrite_metadata_from_json(ws.target_dir, records)
            res = validate_provenance(ws.target_dir, ws.raw_sources_dir)
            self.assertFalse(res.passed)

    def test_t2_f03_02_excluded_playlist_url_plprixinips3u_rejected(self) -> None:
        td, ws = self._with_clone()
        with td:
            records = json.loads((ws.target_dir / "metadata.json").read_text(encoding="utf-8"))
            records[0]["source_url"] = "https://www.youtube.com/watch?v=0xEZpvdD6F0&list=PLPrIxinipS3U"
            rewrite_metadata_from_json(ws.target_dir, records)
            res = validate_provenance(ws.target_dir, ws.raw_sources_dir)
            self.assertFalse(res.passed)

    def test_t2_f03_03_missing_source_url_rejected(self) -> None:
        td, ws = self._with_clone()
        with td:
            records = json.loads((ws.target_dir / "metadata.json").read_text(encoding="utf-8"))
            records[0]["source_url"] = ""
            rewrite_metadata_from_json(ws.target_dir, records)
            res = validate_provenance(ws.target_dir, ws.raw_sources_dir)
            self.assertFalse(res.passed)
            self.assertIn("source_url", res.summary)

    def test_t2_f03_04_non_http_local_file_source_url_rejected(self) -> None:
        td, ws = self._with_clone()
        with td:
            records = json.loads((ws.target_dir / "metadata.json").read_text(encoding="utf-8"))
            records[0]["source_url"] = "file:///D:/Workspace/DACN2/DB15/DB15.mp3"
            rewrite_metadata_from_json(ws.target_dir, records)
            res = validate_provenance(ws.target_dir, ws.raw_sources_dir)
            self.assertFalse(res.passed)

    def test_t2_f03_05_manifest_is_excluded_flag_true_rejected(self) -> None:
        td, ws = self._with_clone()
        with td:
            sm_path = ws.raw_sources_dir / "source_manifest.json"
            sm = json.loads(sm_path.read_text(encoding="utf-8"))
            sm[0]["is_excluded_ai_or_pop"] = True
            sm_path.write_text(json.dumps(sm, ensure_ascii=False, indent=2), encoding="utf-8")
            self.assertFalse(validate_source_manifest(ws.raw_sources_dir).passed)
            self.assertFalse(validate_provenance(ws.target_dir, ws.raw_sources_dir).passed)

    # ---- F4: Zero-Bleed & duration boundaries ----

    def test_t2_f04_01_duration_14_99s_below_min_rejected_15_00s_accepted(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baichoi_t2_dur15_") as td:
            p_bad = Path(td) / "short_14_99.wav"
            p_ok = Path(td) / "exact_15_00.wav"
            t_bad = np.zeros((661059, 2), dtype=np.float64)
            t_ok = np.zeros((661500, 2), dtype=np.float64)
            write_wav_pcm(p_bad, t_bad)
            write_wav_pcm(p_ok, t_ok)
            self.assertFalse(validate_wav_duration_file(p_bad).passed)
            self.assertTrue(validate_wav_duration_file(p_ok).passed)

    def test_t2_f04_02_duration_60_01s_above_max_rejected_60_00s_accepted(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baichoi_t2_dur60_") as td:
            p_bad = Path(td) / "long_60_01.wav"
            p_ok = Path(td) / "exact_60_00.wav"
            t_bad = np.zeros((2646441, 2), dtype=np.float64)
            t_ok = np.zeros((2646000, 2), dtype=np.float64)
            write_wav_pcm(p_bad, t_bad)
            write_wav_pcm(p_ok, t_ok)
            self.assertFalse(validate_wav_duration_file(p_bad).passed)
            self.assertTrue(validate_wav_duration_file(p_ok).passed)

    def test_t2_f04_03_hot_head_boundary_rms_above_minus15_dbfs_rejected(self) -> None:
        samples = make_hot_edge_samples(side="head", edge_dbfs=-9.9, duration_sec=16.0)
        sc = scan_boundary_samples(samples, sr=TARGET_SR, sample_id="HOT_HEAD")
        self.assertEqual(sc.head_status, "FAIL")
        self.assertEqual(sc.head_code, "HOT_BOUNDARY_CRITICAL")

    def test_t2_f04_04_hot_tail_boundary_rms_above_minus15_dbfs_rejected(self) -> None:
        samples = make_hot_edge_samples(side="tail", edge_dbfs=-14.5, duration_sec=16.0)
        sc = scan_boundary_samples(samples, sr=TARGET_SR, sample_id="HOT_TAIL")
        self.assertEqual(sc.tail_status, "FAIL")

    def test_t2_f04_05_masked_15ms_fade_mid_word_cut_rejected(self) -> None:
        samples = make_masked_fade_tail_samples(duration_sec=16.0)
        sc = scan_boundary_samples(samples, sr=TARGET_SR, sample_id="MASKED_FADE")
        self.assertEqual(sc.tail_status, "FAIL")
        self.assertEqual(sc.tail_code, "MASKED_FADE_CUT")

    # ---- F5: Dual audio format normalization ----

    def test_t2_f05_01_mono_1ch_wav_and_mp3_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baichoi_t2_") as td:
            target = Path(td) / "ds"
            w = target / "data" / "BC_0001.wav"
            m = target / "data" / "BC_0001.mp3"
            generate_synthetic_baichoi_wav(w, duration_sec=2.0, ch=1, seed=10)
            encode_mp3_from_wav(w, m, bitrate="320k", ch=1)
            res = validate_audio_format(target)
            self.assertFalse(res.passed)
            self.assertIn("BC_0001.wav", res.summary)
            self.assertIn("BC_0001.mp3", res.summary)

    def test_t2_f05_02_sample_rate_48000hz_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baichoi_t2_") as td:
            target = Path(td) / "ds"
            w = target / "data" / "BC_0001.wav"
            m = target / "data" / "BC_0001.mp3"
            generate_synthetic_baichoi_wav(w, duration_sec=2.0, sr=48000, seed=11)
            encode_mp3_from_wav(w, m, bitrate="320k", sr=48000)
            res = validate_audio_format(target)
            self.assertFalse(res.passed)
            self.assertIn("48000", res.summary)

    def test_t2_f05_03_24bit_pcm_wav_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baichoi_t2_") as td:
            target = Path(td) / "ds"
            w = target / "data" / "BC_0001.wav"
            generate_synthetic_baichoi_wav(w, duration_sec=2.0, sampwidth=3, seed=12)
            res = validate_audio_format(target)
            self.assertFalse(res.passed)
            self.assertIn("24", res.summary)

            # pcm_f32le (wFormatTag=3) and WAVE_FORMAT_EXTENSIBLE (wFormatTag=65534) must fail cleanly without crashing
            w_src = Path(td) / "src44.wav"
            generate_synthetic_baichoi_wav(w_src, duration_sec=2.0, seed=14)
            for tag_label, ff_args in (
                ("pcm_f32le", ["-ar", "44100", "-ac", "2", "-c:a", "pcm_f32le"]),
                ("extensible_65534", ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", "192000", "-ac", "2", "-c:a", "pcm_s16le"]),
            ):
                subprocess.run(
                    ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(w_src), *ff_args, str(w)],
                    check=True,
                )
                self.assertFalse(validate_audio_format(target, check_ffprobe_wav=False).passed, tag_label)
                self.assertFalse(validate_wav_duration_file(w).passed, tag_label)
                self.assertFalse(validate_loudness(target, check_wav=True, check_mp3=False, check_mean=False).passed, tag_label)
                self.assertFalse(validate_peak(target, check_wav=True, check_mp3=False).passed, tag_label)
                self.assertEqual(scan_boundary(w).overall_verdict, "FAIL", tag_label)

    def test_t2_f05_04_mp3_low_bitrate_192kbps_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baichoi_t2_") as td:
            target = Path(td) / "ds"
            w = target / "data" / "BC_0001.wav"
            m = target / "data" / "BC_0001.mp3"
            generate_synthetic_baichoi_wav(w, duration_sec=2.0, seed=13)
            encode_mp3_from_wav(w, m, bitrate="192k")
            res = validate_audio_format(target)
            self.assertFalse(res.passed)
            self.assertIn("BC_0001.mp3", res.summary)

    def test_t2_f05_05_missing_mp3_sibling_rejected(self) -> None:
        td, ws = self._with_clone(copy_audio=True)
        with td:
            (ws.target_dir / "data" / "BC_0001.mp3").unlink()
            res = validate_quad_completeness(ws.target_dir)
            self.assertFalse(res.passed)
            self.assertIn("BC_0001.mp3", res.summary)

    # ---- F6: EBU R128 loudness & anti-clipping ----

    def test_t2_f06_01_too_quiet_minus18_5_lufs_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baichoi_t2_") as td:
            target = Path(td) / "ds"
            w = target / "data" / "BC_0001.wav"
            m = target / "data" / "BC_0001.mp3"
            generate_synthetic_baichoi_wav(w, duration_sec=2.0, target_lufs=-18.5, seed=21)
            encode_mp3_from_wav(w, m, bitrate="320k")
            res = validate_loudness(target, check_wav=True, check_mp3=True, check_mean=False)
            self.assertFalse(res.passed)
            self.assertIn("BC_0001.wav", res.summary)
            self.assertIn("BC_0001.mp3", res.summary)

    def test_t2_f06_02_too_loud_minus14_0_lufs_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baichoi_t2_") as td:
            target = Path(td) / "ds"
            w = target / "data" / "BC_0001.wav"
            m = target / "data" / "BC_0001.mp3"
            generate_synthetic_baichoi_wav(w, duration_sec=2.0, target_lufs=-14.0, seed=22)
            encode_mp3_from_wav(w, m, bitrate="320k")
            res = validate_loudness(target, check_wav=True, check_mp3=True, check_mean=False)
            self.assertFalse(res.passed)
            self.assertIn("BC_0001.wav", res.summary)
            self.assertIn("BC_0001.mp3", res.summary)

    def test_t2_f06_03_boundary_minus17_0_and_minus15_0_lufs_accepted(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baichoi_t2_lufs_edge_") as td:
            p_lo_ok = Path(td) / "lo_ok.wav"
            p_hi_ok = Path(td) / "hi_ok.wav"
            p_lo_bad = Path(td) / "lo_bad.wav"
            p_hi_bad = Path(td) / "hi_bad.wav"
            generate_synthetic_baichoi_wav(p_lo_ok, duration_sec=2.0, target_lufs=-16.995, seed=31)
            generate_synthetic_baichoi_wav(p_hi_ok, duration_sec=2.0, target_lufs=-15.005, seed=32)
            generate_synthetic_baichoi_wav(p_lo_bad, duration_sec=2.0, target_lufs=-17.05, seed=33)
            generate_synthetic_baichoi_wav(p_hi_bad, duration_sec=2.0, target_lufs=-14.95, seed=34)

            v_lo_ok = inspect_wav_native(p_lo_ok)["lufs"]
            v_hi_ok = inspect_wav_native(p_hi_ok)["lufs"]
            v_lo_bad = inspect_wav_native(p_lo_bad)["lufs"]
            v_hi_bad = inspect_wav_native(p_hi_bad)["lufs"]

            self.assertTrue(MIN_LUFS <= v_lo_ok <= MAX_LUFS, f"v_lo_ok={v_lo_ok}")
            self.assertTrue(MIN_LUFS <= v_hi_ok <= MAX_LUFS, f"v_hi_ok={v_hi_ok}")
            self.assertFalse(MIN_LUFS <= v_lo_bad <= MAX_LUFS, f"v_lo_bad={v_lo_bad}")
            self.assertFalse(MIN_LUFS <= v_hi_bad <= MAX_LUFS, f"v_hi_bad={v_hi_bad}")

    def test_t2_f06_04_digital_clipping_0_dbfs_wav_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baichoi_t2_") as td:
            target = Path(td) / "ds"
            (target / "data").mkdir(parents=True, exist_ok=True)
            w = target / "data" / "BC_0001.wav"
            n = int(round(2.0 * TARGET_SR))
            t = np.arange(n, dtype=np.float64) / TARGET_SR
            sig = 0.16 * np.sin(2.0 * math.pi * 440.0 * t)
            sig[44100:44150] = 1.0
            stereo = np.column_stack([sig, sig])
            pcm = np.clip(np.round(stereo * 32767.0), -32768, 32767).astype(np.int16)
            import wave
            with wave.open(str(w), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(TARGET_SR)
                wf.writeframes(pcm.tobytes())
            res = validate_peak(target, check_wav=True, check_mp3=False)
            self.assertFalse(res.passed)
            self.assertIn("BC_0001.wav", res.summary)

    def test_t2_f06_05_mp3_clipping_peak_above_0_dbfs_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baichoi_t2_") as td:
            target = Path(td) / "ds"
            (target / "data").mkdir(parents=True, exist_ok=True)
            w = target / "data" / "BC_0001.wav"
            m = target / "data" / "BC_0001.mp3"
            n = int(round(2.0 * TARGET_SR))
            t = np.arange(n, dtype=np.float64) / TARGET_SR
            sig = 0.14 * np.sin(2.0 * math.pi * 440.0 * t)
            # Sharp full-scale square/impulse transients cause MP3 psychoacoustic overshoot >= 0 dBFS
            for pos in range(22050, n - 22050, 22050):
                sig[pos : pos + 64] = 0.999
                sig[pos + 64 : pos + 128] = -0.999
            stereo = np.column_stack([sig, sig])
            pcm = np.clip(np.round(stereo * 32767.0), -32768, 32767).astype(np.int16)
            import wave
            with wave.open(str(w), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(TARGET_SR)
                wf.writeframes(pcm.tobytes())
            encode_mp3_from_wav(w, m, bitrate="320k")
            res = validate_peak(target, check_wav=False, check_mp3=True)
            self.assertFalse(res.passed)
            self.assertIn("BC_0001.mp3", res.summary)

    # ---- F7: NFC Vietnamese lyrics & structure tags ----

    def test_t2_f07_01_nfd_decomposed_vietnamese_lyrics_rejected(self) -> None:
        td, ws = self._with_clone()
        with td:
            p = ws.target_dir / "data" / "BC_0001_lyrics.txt"
            p.write_text(unicodedata.normalize("NFD", p.read_text(encoding="utf-8")), encoding="utf-8")
            res = validate_lyrics(ws.target_dir)
            self.assertFalse(res.passed)
            self.assertIn("NFC", res.summary)

    def test_t2_f07_02_missing_outro_tag_rejected(self) -> None:
        td, ws = self._with_clone()
        with td:
            p = ws.target_dir / "data" / "BC_0001_lyrics.txt"
            p.write_text("[intro]\nNhạc lưu không\n[verse]\nHai mươi bốn nhịp trống vang\n", encoding="utf-8")
            res = validate_lyrics(ws.target_dir)
            self.assertFalse(res.passed)
            self.assertIn("[outro]", res.summary)

    def test_t2_f07_03_unexpanded_digits_12_in_lyrics_rejected(self) -> None:
        td, ws = self._with_clone()
        with td:
            p = ws.target_dir / "data" / "BC_0001_lyrics.txt"
            p.write_text(
                "[intro]\nNhạc lưu không\n[verse]\nCó 12 con bài trên chòi\n[outro]\nẤy là con Ba Gà\n",
                encoding="utf-8",
            )
            res = validate_lyrics(ws.target_dir)
            self.assertFalse(res.passed)
            self.assertIn("digit", res.summary)

            p.write_text(
                "[intro]\nNhạc lưu không\n[verse]\nMã BC12 chưa mở chữ\n[outro]\nẤy là con Ba Gà\n",
                encoding="utf-8",
            )
            res_cmp = validate_lyrics(ws.target_dir)
            self.assertFalse(res_cmp.passed)
            self.assertIn("digit", res_cmp.summary)

    def test_t2_f07_04_ellipsis_double_dots_artifact_rejected(self) -> None:
        td, ws = self._with_clone()
        with td:
            p = ws.target_dir / "data" / "BC_0001_lyrics.txt"
            p.write_text(
                "[intro]\nNhạc lưu không\n[verse]\nNghe tiếng trống.. vang rền\n[outro]\nẤy là con Ba Gà\n",
                encoding="utf-8",
            )
            res = validate_lyrics(ws.target_dir)
            self.assertFalse(res.passed)
            self.assertIn("..", res.summary)

    def test_t2_f07_05_out_of_order_tags_outro_before_verse_rejected(self) -> None:
        td, ws = self._with_clone()
        with td:
            p = ws.target_dir / "data" / "BC_0001_lyrics.txt"
            p.write_text(
                "[intro]\nNhạc lưu không\n[outro]\nẤy là con Ba Gà\n[verse]\nĐi đâu mà vội mà vàng\n",
                encoding="utf-8",
            )
            res = validate_lyrics(ws.target_dir)
            self.assertFalse(res.passed)
            self.assertIn("order", res.summary)

            # Duplicate/post-[outro] tags and empty [intro] must also be rejected
            for bad_text in (
                "[intro]\nNhạc lưu không\n[verse]\nHô thai lục bát\n[outro]\nẤy là con Ba Gà\n[verse]\nDư đoạn\n",
                "[intro]\nNhạc lưu không\n[verse]\nHô thai lục bát\n[outro]\nẤy là con Ba Gà\n[outro]\n",
                "[intro]\n[verse]\nHô thai lục bát\n[outro]\nẤy là con Ba Gà\n",
            ):
                p.write_text(bad_text, encoding="utf-8")
                self.assertFalse(validate_lyrics(ws.target_dir).passed)

    # ---- F8: ACE-Step prompt tags & convert2hf_dataset.py ----

    def test_t2_f08_01_bad_prompt_delimiter_no_space_or_semicolon_rejected(self) -> None:
        td, ws = self._with_clone()
        with td:
            p = ws.target_dir / "data" / "BC_0001_prompt.txt"
            p.write_text("vietnamese folk,bai choi; dan nhi, male vocal, 92 bpm, acoustic\n", encoding="utf-8")
            res = validate_prompt(ws.target_dir)
            self.assertFalse(res.passed)

    def test_t2_f08_02_multiline_prompt_rejected(self) -> None:
        td, ws = self._with_clone()
        with td:
            p = ws.target_dir / "data" / "BC_0001_prompt.txt"
            p.write_text("vietnamese folk, bai choi, dan nhi\nmale vocal, 92 bpm, acoustic\n", encoding="utf-8")
            res = validate_prompt(ws.target_dir)
            self.assertFalse(res.passed)
            self.assertIn("single line", res.summary)

    def test_t2_f08_03_missing_bpm_tag_in_prompt_rejected(self) -> None:
        td, ws = self._with_clone()
        with td:
            p = ws.target_dir / "data" / "BC_0001_prompt.txt"
            p.write_text("vietnamese folk, bai choi, dan nhi, moon lute, male vocal, acoustic\n", encoding="utf-8")
            res = validate_prompt(ws.target_dir)
            self.assertFalse(res.passed)
            self.assertIn("bpm", res.summary)

            for bad_bpm in ("999 bpm", "00 bpm", "92\tbpm"):
                p.write_text(
                    f"vietnamese folk, bai choi, dan nhi, male vocal, {bad_bpm}, acoustic\n",
                    encoding="utf-8",
                )
                self.assertFalse(validate_prompt(ws.target_dir).passed, bad_bpm)

    def test_t2_f08_04_missing_prompt_file_causes_convert2hf_skip(self) -> None:
        td, ws = self._with_clone(copy_audio=True)
        with td:
            (ws.target_dir / "data" / "BC_0001_prompt.txt").unlink()
            res_c = simulate_convert2hf(ws.target_dir / "data")
            self.assertFalse(res_c.passed)
            self.assertEqual(res_c.metrics["skipped"], 1)
            self.assertFalse(validate_quad_completeness(ws.target_dir).passed)

    def test_t2_f08_05_empty_lyrics_file_rejected(self) -> None:
        td, ws = self._with_clone(copy_audio=True)
        with td:
            (ws.target_dir / "data" / "BC_0001_lyrics.txt").write_text("   \n\n", encoding="utf-8")
            self.assertFalse(validate_lyrics(ws.target_dir).passed)
            self.assertFalse(simulate_convert2hf(ws.target_dir / "data").passed)

    # ---- F9: Metadata tables & provenance ----

    def test_t2_f09_01_wrong_file_path_pointing_to_mp3_rejected(self) -> None:
        td, ws = self._with_clone(copy_audio=True)
        with td:
            records = json.loads((ws.target_dir / "metadata.json").read_text(encoding="utf-8"))
            records[0]["file_path"] = "data/BC_0001.mp3"
            rewrite_metadata_from_json(ws.target_dir, records)
            res = validate_metadata(ws.target_dir)
            self.assertFalse(res.passed)
            self.assertIn("file_path", res.summary)

    def test_t2_f09_02_missing_file_path_target_rejected(self) -> None:
        td, ws = self._with_clone(copy_audio=True)
        with td:
            records = json.loads((ws.target_dir / "metadata.json").read_text(encoding="utf-8"))
            records[0]["file_path"] = "data/BC_9999.wav"
            rewrite_metadata_from_json(ws.target_dir, records)
            res = validate_metadata(ws.target_dir)
            self.assertFalse(res.passed)
            self.assertIn("BC_9999.wav", res.summary)

    def test_t2_f09_03_nfd_text_inside_metadata_csv_and_json_rejected(self) -> None:
        td, ws = self._with_clone(copy_zip=True, copy_audio=True)
        with td:
            records = json.loads((ws.target_dir / "metadata.json").read_text(encoding="utf-8"))
            orig_records = json.loads(json.dumps(records))
            records[0]["card_name"] = unicodedata.normalize("NFD", records[0]["card_name"])
            rewrite_metadata_from_json(ws.target_dir, records)
            res = validate_metadata(ws.target_dir)
            self.assertFalse(res.passed)
            self.assertIn("NFC", res.summary)

            # Restore NFC JSON/CSV, then drift CSV-only fields without modifying metadata.json
            rewrite_metadata_from_json(ws.target_dir, orig_records)
            csv_path = ws.target_dir / "metadata.csv"
            with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                fieldnames = reader.fieldnames or []
                csv_rows = list(reader)
            csv_rows[0]["card_name"] = "DRIFTED_CARD"
            csv_rows[0]["pho"] = "Phô Bị Trôi"
            csv_rows[0]["bpm"] = "999"
            csv_rows[0]["file_path"] = "data/BC_0001.mp3"
            csv_rows[0]["form"] = "INVALID_FORM"
            csv_rows[0]["vocal"] = "can_gan_nhan"
            csv_rows[0]["lyrics"] = "12345 drifted no tags"
            with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(csv_rows)
            repack_zip_from_target(ws.target_dir, ws.zip_path)
            shutil.copy2(ws.zip_path, ws.target_dir / COLAB_ZIP_NAME)
            res_drift = validate_metadata(ws.target_dir)
            self.assertFalse(res_drift.passed)
            self.assertIn("drift", res_drift.summary.lower())
            report = validate_all(ws.to_config())
            self.assertFalse(report["overall_pass"])
            self.assertIn("F09_metadata", report["failing_checks"])

    def test_t2_f09_04_placeholder_can_gan_nhan_label_rejected(self) -> None:
        td, ws = self._with_clone(copy_audio=True)
        with td:
            records = json.loads((ws.target_dir / "metadata.json").read_text(encoding="utf-8"))
            records[0]["melody"] = "bai_choi_can_gan_nhan"
            records[0]["vocal"] = "can_gan_nhan"
            rewrite_metadata_from_json(ws.target_dir, records)
            res = validate_metadata(ws.target_dir)
            self.assertFalse(res.passed)
            self.assertIn("can_gan_nhan", res.summary)

    def test_t2_f09_05_metadata_csv_without_utf8_bom_rejected(self) -> None:
        td, ws = self._with_clone()
        with td:
            records = json.loads((ws.target_dir / "metadata.json").read_text(encoding="utf-8"))
            rewrite_metadata_from_json(ws.target_dir, records, csv_bom=False)
            res = validate_metadata_csv(ws.target_dir)
            self.assertFalse(res.passed)
            self.assertIn("BOM", res.summary)

    # ---- F10: Colab ZIP packaging & layout ----

    def test_t2_f10_01_zip_with_outer_dataset_baichoi_wrapper_rejected(self) -> None:
        td, ws = self._with_clone(copy_audio=True)
        with td:
            repack_zip_from_target(ws.target_dir, ws.zip_path, prefix="dataset_baichoi/")
            res = validate_zip(ws.zip_path)
            self.assertFalse(res.passed)
            self.assertIn("dataset_baichoi/", res.summary)

    def test_t2_f10_02_zip_missing_metadata_json_rejected(self) -> None:
        td, ws = self._with_clone(copy_audio=True)
        with td:
            (ws.target_dir / "metadata.json").unlink()
            repack_zip_from_target(ws.target_dir, ws.zip_path)
            res = validate_zip(ws.zip_path)
            self.assertFalse(res.passed)
            self.assertIn("metadata.json", res.summary)

    def test_t2_f10_03_zip_containing_nested_zip_or_tmp_rejected(self) -> None:
        td, ws = self._with_clone(copy_zip=True)
        with td:
            for bad_entry in (
                "data/_tmp/x.wav",
                "../../evil_payload.txt",
                "/etc/cron.d/pwn",
                "extra_junk/hack.txt",
                "nested.zip",
            ):
                z_test = Path(td.name) / "probe.zip"
                shutil.copy2(ws.zip_path, z_test)
                with zipfile.ZipFile(z_test, "a") as zf:
                    zf.writestr(bad_entry, b"junk")
                res = validate_zip(z_test, expected_target_dir=None)
                self.assertFalse(res.passed, f"Expected rejection for ZIP entry {bad_entry}")

    def test_t2_f10_04_zip_with_windows_backslash_entries_rejected(self) -> None:
        td, ws = self._with_clone(copy_zip=True)
        with td:
            raw = ws.zip_path.read_bytes()
            mutated = raw.replace(b"data/BC_0001.wav", rb"data\BC_0001.wav")
            self.assertNotEqual(mutated, raw)
            ws.zip_path.write_bytes(mutated)
            res = validate_zip(ws.zip_path)
            self.assertFalse(res.passed)
            self.assertIn("backslash", res.summary)

    def test_t2_f10_05_corrupt_truncated_zip_rejected(self) -> None:
        td, ws = self._with_clone(copy_zip=True)
        with td:
            raw = ws.zip_path.read_bytes()
            ws.zip_path.write_bytes(raw[:-64])
            res = validate_zip(ws.zip_path)
            self.assertFalse(res.passed)

    # ---- F11: Zero-Bleed judge & aggregate gate ----

    def test_t2_f11_01_judge_score_2_clipped_chu_ngan_fails_rubric(self) -> None:
        verdicts = [
            {
                "id": "BC_0001",
                "card_completeness_score": 5,
                "boundary_cleanliness_score": 2,
                "lyrics_alignment_score": 5,
                "scanner_verdict": "FAIL",
            }
        ]
        out = evaluate_judge_verdicts(verdicts)
        self.assertFalse(out["items"][0]["zero_bleed_pass"])
        self.assertFalse(out["dataset_gate_passed"])

    def test_t2_f11_02_judge_incomplete_card_no_outro_fails_rubric(self) -> None:
        verdicts = [
            {
                "id": "BC_0001",
                "card_completeness_score": 2,
                "boundary_cleanliness_score": 5,
                "lyrics_alignment_score": 4,
                "scanner_verdict": "PASS",
            }
        ]
        out = evaluate_judge_verdicts(verdicts)
        self.assertFalse(out["items"][0]["zero_bleed_pass"])
        self.assertFalse(out["dataset_gate_passed"])

    def test_t2_f11_03_silent_dead_audio_track_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baichoi_t2_") as td:
            target = Path(td) / "ds"
            (target / "data").mkdir(parents=True, exist_ok=True)
            w = target / "data" / "BC_0001.wav"
            m = target / "data" / "BC_0001.mp3"
            write_wav_pcm(w, np.zeros((int(2.0 * TARGET_SR), 2), dtype=np.float64))
            encode_mp3_from_wav(w, m, bitrate="320k")
            res = validate_loudness(target, check_wav=True, check_mp3=True, check_mean=False)
            self.assertFalse(res.passed)

    def test_t2_f11_04_orphan_metadata_row_without_audio_rejected(self) -> None:
        td, ws = self._with_clone(copy_audio=True)
        with td:
            records = json.loads((ws.target_dir / "metadata.json").read_text(encoding="utf-8"))
            orphan = dict(records[0])
            orphan["id"] = "BC_0099"
            orphan["file_path"] = "data/BC_0099.wav"
            orphan["mp3_path"] = "data/BC_0099.mp3"
            records.append(orphan)
            rewrite_metadata_from_json(ws.target_dir, records)
            res = validate_bijection(ws.target_dir)
            self.assertFalse(res.passed)
            self.assertIn("BC_0099", res.summary)

    def test_t2_f11_05_aggregate_gate_fails_on_single_tier_defect(self) -> None:
        td, ws = self._with_clone(copy_audio=True)
        with td:
            w = ws.target_dir / "data" / "BC_0001.wav"
            m = ws.target_dir / "data" / "BC_0001.mp3"
            encode_mp3_from_wav(w, m, bitrate="128k")
            repack_zip_from_target(ws.target_dir, ws.zip_path)
            report = validate_all(ws.to_config())
            self.assertFalse(report["overall_pass"])
            self.assertIn("F05_audio_format", report["failing_checks"])


if __name__ == "__main__":
    unittest.main()
