# Zero-Bleed & Whole-Card Completeness Evaluation Rubric

## Purpose
This rubric governs independent Agent-as-Judge and automated acoustic boundary auditing of every *Hội đánh Bài Chòi* sample (`BC_xxxx`) in `dataset_baichoi/`. It enforces Requirement R3 & Acceptance Criterion AC4:
- **1 sample = 1 complete *quân bài*** containing `[intro]` (*nhạc lưu không / trống mở*) + `[verse]` (*hô thai lục bát*) + `[outro]` (*chốt xướng tên quân bài + trống/mõ dồn*).
- **Zero-Bleed boundaries**: cuts must land on natural silence or soft *nhạc lưu không* valleys without clipping held vocal tails (*chữ ngân*) or bleeding into adjacent cards / MC chatter.

---

## Automated Boundary Scanner Verdict Classes (`tests_e2e/zero_bleed_judge.py`)
Every `.wav` file (`44100 Hz`, 2ch stereo, normalized near `-16 LUFS`) is scanned across head (`0–5ms`, `0–50ms`, `0–100ms`, `50–250ms`, `0–250ms`) and tail (`-5ms`, `-50ms`, `-100ms`, `-250ms..-50ms`, `-500ms..-250ms`) windows, including `300–3500 Hz` vocal-band RMS and crest factor:

| Verdict | Code | Acoustic Condition |
|---|---|---|
| **FAIL** | `HOT_BOUNDARY_CRITICAL` | `edge_100ms_rms > -15.0 dBFS` unless percussive attack exception (`edge_50ms_rms <= -30.0 dBFS` AND `crest_100ms >= 10.0 dB` AND `edge_5ms_peak <= -24.0 dBFS`) |
| **FAIL** | `HOT_BOUNDARY_CUT` | `-18.0 < edge_100ms_rms <= -15.0 dBFS` unless percussive attack exception (`edge_50ms_rms <= -30.0 dBFS` AND `crest_100ms >= 10.0 dB` AND `edge_5ms_peak <= -24.0 dBFS`) |
| **FAIL** | `MASKED_FADE_CUT` | `inner_50_250ms_rms > -19.0 dBFS` AND `vocal_band_250ms_rms > -19.8 dBFS` AND `crest_250ms < 10.0 dB` AND (`inner_50_250ms_rms - edge_50ms_rms > 4.0 dB` OR `inner_50_250ms_rms - edge_5ms_peak > 6.0 dB`) (mid-word cut disguised by 15–80ms fade) |
| **FAIL** | `BOUNDARY_CLICK_OR_NONZERO` | `edge_5ms_peak_dbfs > -24.0 dBFS` (abrupt non-zero-crossing splice click) |
| **WARN** | `BORDERLINE_REVIEW` | `-24.0 < edge_100ms_rms <= -18.0 dBFS`, OR rising tail energy (`tail_100ms_rms > tail_prev_rms + 2.0 dB` and `> -32.0 dBFS`), OR percussive exception edge (`> -24.0 dBFS`) |
| **PASS** | `CLEAN_ZERO_BLEED` | `edge_100ms_rms <= -24.0 dBFS`, no masked-fade signature, and `edge_5ms_peak_dbfs <= -24.0 dBFS` |

---

## Agent-as-Judge 1–5 Scoring Scale

### Dimension 1: `card_completeness_score` (`[intro]` + `[verse]` + `[outro]`)
| Score | Criteria |
|---|---|
| **5** | Complete self-contained *quân bài*: clear *nhạc lưu không/trống mở* intro, full *hô thai lục bát* riddle, clear card-name *chốt* reveal + *trống/mõ* cadence. |
| **4** | Complete *quân bài* with brief intro or outro, riddle and card reveal fully intact, no adjacent card intrusion. |
| **3** | Minor intro or outro truncation, but core riddle and card-name reveal remain intelligible. |
| **2** | Missing riddle or missing card reveal, or includes substantial bleed from an adjacent card or MC announcement. |
| **1** | Arbitrary mid-sentence fragment, MC-only chatter, applause-only, or dead silence. |

### Dimension 2: `boundary_cleanliness_score` (*Zero-Bleed* / *Chữ ngân*)
| Score | Criteria |
|---|---|
| **5** | Both boundaries sit in clean silence or soft *nhạc lưu không* valley; *chữ ngân* decays naturally with zero clipping. |
| **4** | Clean boundary with subtle 15–30ms fade over a low instrumental floor; zero vocal syllable cut. |
| **3** | Mild ambient/crowd tail at boundary without cutting a sung vowel or word. |
| **2** | Clipped *chữ ngân* at opening or closing, or audible next-card/MC bleed at boundary. |
| **1** | Severe mid-word or mid-vowel cut at head or tail. |

### Dimension 3: `lyrics_alignment_score` (NFC & Structure Tags)
| Score | Criteria |
|---|---|
| **5** | `<id>_lyrics.txt` is valid Unicode NFC with `[intro]`, `[verse]`, `[outro]` in order, digits expanded, matching the sung/spoken audio and card reveal. |
| **4** | Accurate tags and card reveal with at most minor punctuation/particle difference. |
| **3** | Minor regional dialect transcription variation while card identity and structure tags are intact. |
| **2** | Missing required structure tag, unexpanded digits, or significant lyric mismatch. |
| **1** | Wrong card lyrics, non-NFC corruption, or empty/missing lyrics. |

---

## Binary Sample Verdict & Dataset Acceptance Gate

- **Per-sample `zero_bleed_pass` (Boolean)**:
  `True` **if and only if**:
  1. `card_completeness_score >= 4`
  2. `boundary_cleanliness_score >= 4`
  3. `lyrics_alignment_score >= 3`
  4. `scanner_verdict != "FAIL"`

- **Dataset Acceptance Gate**:
  1. **0** hard scanner `FAIL` verdicts across **100%** of `.wav` files in `dataset_baichoi/data/`.
  2. **0** judge items receiving `card_completeness_score <= 2` or `boundary_cleanliness_score <= 2` or `lyrics_alignment_score <= 2`.
  3. **`>= 95.0%`** binary `zero_bleed_pass` rate across the stratified judge sample (`K = len(records)` if `N <= 12` else `max(12, ceil(0.20 * N))`, mandatory inclusion of 100% of `WARN` items).
  4. Mean `card_completeness_score >= 4.0` and mean `boundary_cleanliness_score >= 4.0`.
