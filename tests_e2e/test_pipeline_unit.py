"""Focused unit tests for pipeline M2/M3/M4 bug-fix invariants."""

from __future__ import annotations

import ast
import json
import math
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.audio_standardize import compute_true_peak_dbtp, standardize_segment_pair
from pipeline.build_dataset import (
    _estimate_median_f0,
    build_structured_lyrics,
    expand_numbers_and_clean,
    infer_vocal_and_melody,
    number_to_vi_words,
)
from pipeline.segment_baichoi import CardLexiconMatcher, is_excluded_source
from tests_e2e.fixtures import write_wav_pcm
from tests_e2e.validators import validate_lyrics_text, validate_no_db14_17_provenance, _matches_excluded_pattern


class TestPipelineUnit(unittest.TestCase):
    """Verify M2/M3/M4 pipeline invariants independently of full dataset state."""

    def test_exclusion_allows_bai_hat_and_quang_nam_but_blocks_ai_hat(self) -> None:
        self.assertIsNone(_matches_excluded_pattern("Bài hát dân ca Bài Chòi Bình Định"))
        self.assertIsNone(_matches_excluded_pattern("Lễ Hội Bài Chòi Xứ Quảng - Hội An"))
        self.assertIsNotNone(_matches_excluded_pattern("AI hat - Quân bài Ba Gà"))
        self.assertIsNotNone(_matches_excluded_pattern("https://youtube.com/channel/UCKOLQKKbDHY1yGf-9HU6-pA"))

        entry_ok = {
            "authenticity_verified": True,
            "is_excluded_ai_or_pop": False,
            "source_id": "SRC_0035",
            "source_url": "https://www.youtube.com/watch?v=tqU5s8IRoC8",
            "source_title": "Bài Chòi Xứ Quảng",
            "channel_or_portal": "Thanh Binh QRT",
            "local_audio_path": "",
        }
        self.assertIsNone(is_excluded_source(entry_ok))

        entry_ai = dict(entry_ok, source_title="AI hát bài chòi thử nghiệm")
        self.assertIsNotNone(is_excluded_source(entry_ai))

    def test_db14_regex_does_not_false_positive_on_random_url_id(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baichoi_u_db_") as td:
            tdir = Path(td)
            records = [
                {
                    "id": "BC_0001",
                    "source": "SRC_0001 (0.0s-20.0s)",
                    "source_url": "https://www.youtube.com/watch?v=xYzdb14AbCd",
                    "source_title": "Hội đánh Bài Chòi cổ Bình Định",
                    "card_name": "Ba Gà",
                }
            ]
            (tdir / "metadata.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
            res = validate_no_db14_17_provenance(tdir)
            self.assertTrue(res.passed, res.summary)

    def test_match_text_deduplicates_punctuated_utterance(self) -> None:
        lex_path = Path(r"d:\Workspace\DACN2\_raw_sources\scripts\canonical_cards_lexicon.json")
        matcher = CardLexiconMatcher(lex_path)
        hits = matcher.match_text("Chiều, chiều... quả, nói, với, diều — đây là con Ba Gà.")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][0], "ba_ga")

    def test_alimiter_tail_and_true_peak_ceiling(self) -> None:
        sr = 44100
        dur = 16.0
        n = int(round(dur * sr))
        t = np.arange(n, dtype=np.float64) / sr
        # Continuous bed + realistic damped drum transients that trigger alimiter at -16 LUFS
        sig = 0.14 * np.sin(2.0 * math.pi * 440.0 * t)
        dt_drum = np.arange(int(0.04 * sr), dtype=np.float64) / sr
        drum_pulse = 0.72 * np.exp(-60.0 * dt_drum) * np.sin(2.0 * math.pi * 180.0 * dt_drum)
        for pos in range(44100, n - 44100, 44100):
            sig[pos : pos + len(drum_pulse)] += drum_pulse
        env = np.ones(n, dtype=np.float64)
        e_len = int(0.25 * sr)
        env[:e_len] = np.linspace(0.0, 1.0, e_len) ** 2
        env[-e_len:] = np.linspace(1.0, 0.0, e_len) ** 2
        stereo = np.column_stack([sig * env, sig * env])

        with tempfile.TemporaryDirectory(prefix="baichoi_u_std_") as td:
            src_wav = Path(td) / "raw.wav"
            out_wav = Path(td) / "out.wav"
            out_mp3 = Path(td) / "out.mp3"
            write_wav_pcm(src_wav, stereo, sr=sr)
            metrics = standardize_segment_pair(
                raw_audio_path=src_wav,
                start_sec=0.0,
                end_sec=16.0,
                out_wav_path=out_wav,
                out_mp3_path=out_mp3,
                max_true_peak_dbtp=-1.5,
                edge_fade_ms=12.0,
            )
            self.assertNotEqual(metrics.boundary_verdict, "FAIL")
            self.assertLessEqual(metrics.true_peak_wav_dbtp, -1.5 + 1e-6)

    def test_m4_number_expansion_and_lyrics_validation(self) -> None:
        self.assertEqual(number_to_vi_words(9000), "chín nghìn")
        self.assertEqual(expand_numbers_and_clean("Anh 9 .000 gói.. 2025"), "Anh chín nghìn gói hai nghìn không trăm hai mươi lăm")
        self.assertEqual(expand_numbers_and_clean("Nửа \ufffd ة 9 .000"), "Nửa chín nghìn")
        seg = {
            "card_name_hint": "Ngũ Dụm",
            "asr_text": "Anh 9 .000 gói.. ba tìm bảy 12 con bài",
            "word_timestamps": [{"word": "Anh", "start": 2.0, "end": 2.3}],
        }
        lyrics = build_structured_lyrics(seg, duration_sec=24.0)
        res = validate_lyrics_text(lyrics)
        self.assertTrue(res.passed, res.summary)
        self.assertIn("Ngũ Dụm", lyrics)

    def test_colab_notebook_cells_parse_and_fail_closed(self) -> None:
        nb_path = Path(r"d:\Workspace\DACN2\train_acestep_baichoi_colab.ipynb")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 9)

        for idx, cell in enumerate(code_cells):
            src = "".join(cell.get("source", []))
            collapsed = re.sub(r"\\\r?\n", " ", src)
            py_lines = [ln for ln in collapsed.splitlines() if not ln.lstrip().startswith(("!", "%"))]
            ast.parse("\n".join(py_lines), filename=f"colab_code_cell_{idx}")

        # Cell 3 (2nd code cell): URL-first dataset acquisition & fail-closed zip/metadata checks
        acq_src = "".join(code_cells[1]["source"])
        self.assertIn(
            "https://github.com/KinhNguyenss/DACN2/releases/latest/download/dataset_baichoi_colab.zip",
            acq_src,
        )
        self.assertIn("zipfile.is_zipfile", acq_src)
        self.assertIn("metadata.json", acq_src)

        # Cell 15 (last code cell): fail-loud checkpoint check, archive export & guarded Drive copy
        export_src = "".join(code_cells[-1]["source"])
        self.assertIn("RuntimeError", export_src)
        self.assertIn(".safetensors", export_src)
        self.assertIn("baichoi_lora_checkpoints.zip", export_src)
        self.assertIn("os.path.ismount", export_src)
        self.assertNotIn("|| true", export_src)

    def test_f0_no_octave_halving_and_single_gender_hints(self) -> None:
        sr = 44100
        dur = 2.0
        t = np.arange(int(sr * dur), dtype=np.float64) / sr
        # 210 Hz harmonic signal with slight 105 Hz subharmonic perturbation (must not halve to ~105 Hz)
        sig_210 = (
            0.55 * np.sin(2.0 * math.pi * 210.0 * t)
            + 0.35 * np.sin(2.0 * math.pi * 420.0 * t)
            + 0.20 * np.sin(2.0 * math.pi * 630.0 * t)
            + 0.08 * np.sin(2.0 * math.pi * 105.0 * t)
        )
        stereo_210 = np.column_stack([sig_210, sig_210])
        med_f0, _ = _estimate_median_f0(stereo_210, sr)
        self.assertGreaterEqual(med_f0, 195.0)
        self.assertLessEqual(med_f0, 225.0)

        # Male artist hint must stay "nam" even when F0 > 185 Hz
        vocal_m, _ = infer_vocal_and_melody(
            stereo_210,
            sr,
            bpm=88,
            seg_entry={"source_title": "Bài Chòi Bình Định - NNND Minh Đức & NNUT Nguyễn Phú", "asr_text": ""},
            src_entry={},
        )
        self.assertEqual(vocal_m, "nam")

        # Female artist hint must stay "nu" even with low F0 < 150 Hz
        sig_130 = 0.6 * np.sin(2.0 * math.pi * 130.0 * t) + 0.3 * np.sin(2.0 * math.pi * 260.0 * t)
        stereo_130 = np.column_stack([sig_130, sig_130])
        vocal_f, _ = infer_vocal_and_melody(
            stereo_130,
            sr,
            bpm=88,
            seg_entry={"source_title": "Hội Bài Chòi - Nghệ sĩ Huyền Tân", "asr_text": ""},
            src_entry={},
        )
        self.assertEqual(vocal_f, "nu")

    def test_build_structured_lyrics_appends_full_card_name_over_partial_token(self) -> None:
        seg = {
            "card_name_hint": "Ba Gà",
            "asr_text": "Đi ba bước qua cầu làng nghe tiếng trống vang đêm xuân",
            "word_timestamps": [{"word": "Đi", "start": 2.0, "end": 2.2}],
        }
        lyrics = build_structured_lyrics(seg, duration_sec=20.0)
        self.assertIn("ba gà", lyrics.lower())
        res = validate_lyrics_text(lyrics)
        self.assertTrue(res.passed, res.summary)

    def test_db14_17_word_boundary_allows_youtube_id_and_blocks_standalone(self) -> None:
        yt_url = "https://www.youtube.com/watch?v=xYzdb14AbCd"
        self.assertIsNone(_matches_excluded_pattern(yt_url))
        self.assertIsNotNone(_matches_excluded_pattern("DB14"))
        self.assertIsNotNone(_matches_excluded_pattern("db17"))
        self.assertIsNotNone(_matches_excluded_pattern("Legacy db15 recording"))

        entry_ok = {
            "authenticity_verified": True,
            "is_excluded_ai_or_pop": False,
            "source_id": "SRC_0099",
            "source_url": yt_url,
            "source_title": "Hội đánh Bài Chòi cổ Bình Định",
            "channel_or_portal": "Di Sản Dân Ca",
            "local_audio_path": "",
        }
        self.assertIsNone(is_excluded_source(entry_ok))

        self.assertIsNotNone(is_excluded_source(dict(entry_ok, source_title="Bài chòi DB14")))
        self.assertIsNotNone(is_excluded_source(dict(entry_ok, local_audio_path="d:/DACN2/db17/sample.mp3")))


if __name__ == "__main__":
    unittest.main()
