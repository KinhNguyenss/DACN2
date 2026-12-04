"""Multi-zone Zero-Bleed acoustic boundary scanner & Agent-as-Judge packager."""

from __future__ import annotations

import argparse
import json
import math
import random
import struct
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import butter, sosfilt

from tests_e2e.config import (
    TARGET_SR,
    ZB_CLEAN_RMS_DBFS,
    ZB_CLICK_5MS_PEAK_DBFS,
    ZB_CRITICAL_RMS_DBFS,
    ZB_HOT_CUT_RMS_DBFS,
    ZB_MASKED_CREST_MAX_DB,
    ZB_MASKED_INNER_RMS_DBFS,
    ZB_MASKED_JUMP_DB,
    ZB_MASKED_VOCAL_RMS_DBFS,
    ZB_PERCUSSIVE_CREST_MIN_DB,
    ZB_PERCUSSIVE_PREROLL_50MS_DBFS,
    ZB_TAIL_RISING_DB,
    ZB_TAIL_RISING_FLOOR_DBFS,
)


_VOCAL_BAND_SOS_CACHE: Dict[int, np.ndarray] = {}


def _get_vocal_band_sos(sr: int) -> np.ndarray:
    sos = _VOCAL_BAND_SOS_CACHE.get(sr)
    if sos is None:
        hi = min(3500.0, 0.45 * sr)
        sos = butter(4, [300.0, hi], btype="bandpass", fs=sr, output="sos")
        _VOCAL_BAND_SOS_CACHE[sr] = sos
    return sos


def _rms_dbfs(arr: np.ndarray) -> float:
    if arr.size == 0:
        return -180.0
    rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
    return 20.0 * math.log10(max(1e-9, rms))


def _peak_dbfs(arr: np.ndarray) -> float:
    if arr.size == 0:
        return -180.0
    peak = float(np.max(np.abs(arr)))
    return 20.0 * math.log10(max(1e-9, peak))


def _vocal_band_rms_dbfs(arr: np.ndarray, sr: int) -> float:
    if arr.shape[0] < 32:
        return -180.0
    sos = _get_vocal_band_sos(sr)
    filtered = sosfilt(sos, arr.astype(np.float64), axis=0)
    return _rms_dbfs(filtered)


def _load_wav_float(wav_path: Path) -> Tuple[int, np.ndarray]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if sw == 2:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int8).astype(np.int32) << 16)
        )
        pcm = signed.astype(np.float32) / 8388608.0
    elif sw == 4:
        pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sw == 1:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw} bytes in {wav_path}")

    if ch > 1:
        pcm = pcm.reshape(-1, ch)
    else:
        pcm = pcm.reshape(-1, 1)
    return sr, pcm


@dataclass
class BoundaryScanResult:
    id: str
    wav_path: str
    duration_sec: float
    head_5ms_peak_dbfs: float
    head_50ms_rms_dbfs: float
    head_100ms_rms_dbfs: float
    head_250ms_rms_dbfs: float
    head_inner_50_250ms_rms_dbfs: float
    head_vocal_band_250ms_rms_dbfs: float
    head_crest_100ms_db: float
    head_crest_250ms_db: float
    tail_5ms_peak_dbfs: float
    tail_50ms_rms_dbfs: float
    tail_100ms_rms_dbfs: float
    tail_250ms_rms_dbfs: float
    tail_inner_250_50ms_rms_dbfs: float
    tail_prev_500_250ms_rms_dbfs: float
    tail_vocal_band_250ms_rms_dbfs: float
    tail_crest_100ms_db: float
    tail_crest_250ms_db: float
    tail_decay_db: float
    body_rms_dbfs: float
    head_status: str
    head_code: str
    tail_status: str
    tail_code: str
    overall_verdict: str
    overall_code: str
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _classify_edge(
    *,
    side: str,
    edge_5ms_peak: float,
    edge_50ms_rms: float,
    edge_100ms_rms: float,
    inner_50_250ms_rms: float,
    vocal_band_250ms_rms: float,
    crest_100ms: float,
    crest_250ms: float,
    tail_prev_rms: Optional[float] = None,
) -> Tuple[str, str, str]:
    percussive_exception = (
        edge_50ms_rms <= ZB_PERCUSSIVE_PREROLL_50MS_DBFS
        and crest_100ms >= ZB_PERCUSSIVE_CREST_MIN_DB
        and edge_5ms_peak <= ZB_CLICK_5MS_PEAK_DBFS
    )

    if percussive_exception:
        if edge_100ms_rms > ZB_CLEAN_RMS_DBFS:
            return (
                "WARN",
                "BORDERLINE_REVIEW",
                f"{side}_100ms_rms={edge_100ms_rms:.2f} dBFS percussive attack after clean pre-roll requires judge review",
            )
        return (
            "PASS",
            "CLEAN_ZERO_BLEED",
            f"{side}_100ms_rms={edge_100ms_rms:.2f} dBFS clean percussive attack",
        )

    if edge_100ms_rms > ZB_CRITICAL_RMS_DBFS:
        return (
            "FAIL",
            "HOT_BOUNDARY_CRITICAL",
            f"{side}_100ms_rms={edge_100ms_rms:.2f} dBFS > {ZB_CRITICAL_RMS_DBFS:.1f} dBFS",
        )

    if (
        inner_50_250ms_rms > ZB_MASKED_INNER_RMS_DBFS
        and vocal_band_250ms_rms > ZB_MASKED_VOCAL_RMS_DBFS
        and crest_250ms < ZB_MASKED_CREST_MAX_DB
        and (
            (inner_50_250ms_rms - edge_50ms_rms) > ZB_MASKED_JUMP_DB
            or (inner_50_250ms_rms - edge_5ms_peak) > 6.0
        )
    ):
        return (
            "FAIL",
            "MASKED_FADE_CUT",
            (
                f"{side}_inner_50_250ms={inner_50_250ms_rms:.2f} dBFS, "
                f"vocal={vocal_band_250ms_rms:.2f} dBFS, "
                f"jump={inner_50_250ms_rms - edge_50ms_rms:.2f} dB"
            ),
        )

    if ZB_HOT_CUT_RMS_DBFS < edge_100ms_rms <= ZB_CRITICAL_RMS_DBFS:
        return (
            "FAIL",
            "HOT_BOUNDARY_CUT",
            f"{side}_100ms_rms={edge_100ms_rms:.2f} dBFS > {ZB_HOT_CUT_RMS_DBFS:.1f} dBFS",
        )

    if edge_5ms_peak > ZB_CLICK_5MS_PEAK_DBFS:
        return (
            "FAIL",
            "BOUNDARY_CLICK_OR_NONZERO",
            f"{side}_5ms_peak={edge_5ms_peak:.2f} dBFS > {ZB_CLICK_5MS_PEAK_DBFS:.1f} dBFS",
        )

    tail_rising = (
        tail_prev_rms is not None
        and edge_100ms_rms > tail_prev_rms + ZB_TAIL_RISING_DB
        and edge_100ms_rms > ZB_TAIL_RISING_FLOOR_DBFS
    )
    if (ZB_CLEAN_RMS_DBFS < edge_100ms_rms <= ZB_HOT_CUT_RMS_DBFS) or tail_rising:
        return (
            "WARN",
            "BORDERLINE_REVIEW",
            f"{side}_100ms_rms={edge_100ms_rms:.2f} dBFS requires judge review",
        )

    return (
        "PASS",
        "CLEAN_ZERO_BLEED",
        f"{side}_100ms_rms={edge_100ms_rms:.2f} dBFS clean",
    )


def scan_boundary_samples(samples: np.ndarray, sr: int = TARGET_SR, sample_id: str = "SAMPLE", wav_path: str = "") -> BoundaryScanResult:
    """Scan stereo float PCM array in [-1, 1] for Zero-Bleed head/tail acoustic anomalies."""
    if samples.ndim == 1:
        samples = samples.reshape(-1, 1)
    n = samples.shape[0]
    dur = n / float(sr) if sr > 0 else 0.0

    def sl(a: int, b: int) -> np.ndarray:
        lo = max(0, min(n, a))
        hi = max(lo, min(n, b))
        return samples[lo:hi]

    s_5ms = max(1, int(round(0.005 * sr)))
    s_50ms = max(1, int(round(0.050 * sr)))
    s_100ms = max(1, int(round(0.100 * sr)))
    s_250ms = max(1, int(round(0.250 * sr)))
    s_500ms = max(1, int(round(0.500 * sr)))

    head_5 = sl(0, s_5ms)
    head_50 = sl(0, s_50ms)
    head_100 = sl(0, s_100ms)
    head_250 = sl(0, s_250ms)
    head_inner = sl(s_50ms, s_250ms)

    tail_5 = sl(n - s_5ms, n)
    tail_50 = sl(n - s_50ms, n)
    tail_100 = sl(n - s_100ms, n)
    tail_250 = sl(n - s_250ms, n)
    tail_inner = sl(n - s_250ms, n - s_50ms)
    tail_prev = sl(n - s_500ms, n - s_250ms)

    body = sl(s_500ms, n - s_500ms) if n > 2 * s_500ms else samples

    head_5ms_peak = _peak_dbfs(head_5)
    head_50ms_rms = _rms_dbfs(head_50)
    head_100ms_rms = _rms_dbfs(head_100)
    head_250ms_rms = _rms_dbfs(head_250)
    head_inner_rms = _rms_dbfs(head_inner)
    head_vocal_250 = _vocal_band_rms_dbfs(head_250, sr)
    head_crest_100 = _peak_dbfs(head_100) - head_100ms_rms
    head_crest_250 = _peak_dbfs(head_250) - head_250ms_rms

    tail_5ms_peak = _peak_dbfs(tail_5)
    tail_50ms_rms = _rms_dbfs(tail_50)
    tail_100ms_rms = _rms_dbfs(tail_100)
    tail_250ms_rms = _rms_dbfs(tail_250)
    tail_inner_rms = _rms_dbfs(tail_inner)
    tail_prev_rms = _rms_dbfs(tail_prev)
    tail_vocal_250 = _vocal_band_rms_dbfs(tail_250, sr)
    tail_crest_100 = _peak_dbfs(tail_100) - tail_100ms_rms
    tail_crest_250 = _peak_dbfs(tail_250) - tail_250ms_rms
    tail_decay = tail_prev_rms - tail_100ms_rms
    body_rms = _rms_dbfs(body)

    h_status, h_code, h_reason = _classify_edge(
        side="head",
        edge_5ms_peak=head_5ms_peak,
        edge_50ms_rms=head_50ms_rms,
        edge_100ms_rms=head_100ms_rms,
        inner_50_250ms_rms=head_inner_rms,
        vocal_band_250ms_rms=head_vocal_250,
        crest_100ms=head_crest_100,
        crest_250ms=head_crest_250,
    )
    t_status, t_code, t_reason = _classify_edge(
        side="tail",
        edge_5ms_peak=tail_5ms_peak,
        edge_50ms_rms=tail_50ms_rms,
        edge_100ms_rms=tail_100ms_rms,
        inner_50_250ms_rms=tail_inner_rms,
        vocal_band_250ms_rms=tail_vocal_250,
        crest_100ms=tail_crest_100,
        crest_250ms=tail_crest_250,
        tail_prev_rms=tail_prev_rms,
    )

    rank = {"PASS": 0, "WARN": 1, "FAIL": 2}
    if rank[h_status] >= rank[t_status]:
        overall_verdict = h_status
        overall_code = h_code if h_status != "PASS" else "CLEAN_ZERO_BLEED"
    else:
        overall_verdict = t_status
        overall_code = t_code

    return BoundaryScanResult(
        id=sample_id,
        wav_path=wav_path,
        duration_sec=round(dur, 4),
        head_5ms_peak_dbfs=round(head_5ms_peak, 2),
        head_50ms_rms_dbfs=round(head_50ms_rms, 2),
        head_100ms_rms_dbfs=round(head_100ms_rms, 2),
        head_250ms_rms_dbfs=round(head_250ms_rms, 2),
        head_inner_50_250ms_rms_dbfs=round(head_inner_rms, 2),
        head_vocal_band_250ms_rms_dbfs=round(head_vocal_250, 2),
        head_crest_100ms_db=round(head_crest_100, 2),
        head_crest_250ms_db=round(head_crest_250, 2),
        tail_5ms_peak_dbfs=round(tail_5ms_peak, 2),
        tail_50ms_rms_dbfs=round(tail_50ms_rms, 2),
        tail_100ms_rms_dbfs=round(tail_100ms_rms, 2),
        tail_250ms_rms_dbfs=round(tail_250ms_rms, 2),
        tail_inner_250_50ms_rms_dbfs=round(tail_inner_rms, 2),
        tail_prev_500_250ms_rms_dbfs=round(tail_prev_rms, 2),
        tail_vocal_band_250ms_rms_dbfs=round(tail_vocal_250, 2),
        tail_crest_100ms_db=round(tail_crest_100, 2),
        tail_crest_250ms_db=round(tail_crest_250, 2),
        tail_decay_db=round(tail_decay, 2),
        body_rms_dbfs=round(body_rms, 2),
        head_status=h_status,
        head_code=h_code,
        tail_status=t_status,
        tail_code=t_code,
        overall_verdict=overall_verdict,
        overall_code=overall_code,
        reasons=[h_reason, t_reason],
    )


def scan_boundary(wav_path: Path, sample_id: Optional[str] = None) -> BoundaryScanResult:
    """Load WAV file and run Zero-Bleed multi-zone acoustic scan."""
    wav_path = Path(wav_path)
    sid = sample_id or wav_path.stem
    try:
        sr, pcm = _load_wav_float(wav_path)
    except (wave.Error, EOFError, OSError, struct.error, ValueError) as exc:
        msg = f"Failed to read WAV ({type(exc).__name__}: {exc})"
        return BoundaryScanResult(
            id=sid,
            wav_path=str(wav_path),
            duration_sec=0.0,
            head_5ms_peak_dbfs=-180.0,
            head_50ms_rms_dbfs=-180.0,
            head_100ms_rms_dbfs=-180.0,
            head_250ms_rms_dbfs=-180.0,
            head_inner_50_250ms_rms_dbfs=-180.0,
            head_vocal_band_250ms_rms_dbfs=-180.0,
            head_crest_100ms_db=0.0,
            head_crest_250ms_db=0.0,
            tail_5ms_peak_dbfs=-180.0,
            tail_50ms_rms_dbfs=-180.0,
            tail_100ms_rms_dbfs=-180.0,
            tail_250ms_rms_dbfs=-180.0,
            tail_inner_250_50ms_rms_dbfs=-180.0,
            tail_prev_500_250ms_rms_dbfs=-180.0,
            tail_vocal_band_250ms_rms_dbfs=-180.0,
            tail_crest_100ms_db=0.0,
            tail_crest_250ms_db=0.0,
            tail_decay_db=0.0,
            body_rms_dbfs=-180.0,
            head_status="FAIL",
            head_code="UNREADABLE_WAV",
            tail_status="FAIL",
            tail_code="UNREADABLE_WAV",
            overall_verdict="FAIL",
            overall_code="UNREADABLE_WAV",
            reasons=[msg],
        )
    return scan_boundary_samples(pcm, sr=sr, sample_id=sid, wav_path=str(wav_path))


def _duration_bucket(dur: float) -> str:
    if dur < 25.0:
        return "short_15_25"
    if dur < 45.0:
        return "med_25_45"
    return "long_45_60"


def select_judge_samples(
    scan_results: Sequence[BoundaryScanResult],
    metadata_records: Sequence[Dict[str, Any]],
    seed: int = 42,
) -> List[str]:
    """Deterministically select stratified samples for Agent-as-Judge audit."""
    if not metadata_records:
        return []
    n = len(metadata_records)
    k = n if n <= 12 else max(12, math.ceil(0.20 * n))
    scan_by_id = {s.id: s for s in scan_results}
    meta_by_id = {str(r["id"]): r for r in metadata_records}

    selected: List[str] = []
    seen = set()

    # Priority 1: 100% of FAIL and WARN samples
    for sid in sorted(meta_by_id.keys()):
        sc = scan_by_id.get(sid)
        if sc is not None and sc.overall_verdict in ("FAIL", "WARN"):
            selected.append(sid)
            seen.add(sid)

    if len(selected) >= k:
        return selected

    # Priority 2: Round-robin across (duration_bucket, source, vocal)
    strata: Dict[Tuple[str, str, str], List[str]] = {}
    for r in metadata_records:
        sid = str(r["id"])
        if sid in seen:
            continue
        dur = float(r.get("duration", 30.0))
        src = str(r.get("source_url", r.get("source", "unknown")))
        vocal = str(r.get("vocal", "unknown"))
        key = (_duration_bucket(dur), src, vocal)
        strata.setdefault(key, []).append(sid)

    rng = random.Random(seed)
    ordered_keys = sorted(strata.keys())
    rng.shuffle(ordered_keys)
    for key in ordered_keys:
        rng.shuffle(strata[key])

    while len(selected) < k:
        progressed = False
        for key in ordered_keys:
            bucket = strata[key]
            if bucket:
                sid = bucket.pop(0)
                if sid not in seen:
                    selected.append(sid)
                    seen.add(sid)
                    progressed = True
                if len(selected) >= k:
                    break
        if not progressed:
            break

    return selected


def build_judge_package(
    dataset_dir: Path,
    output_dir: Path,
    seed: int = 42,
) -> Tuple[Path, Path, Dict[str, Any]]:
    """Run acoustic scanner on dataset_dir and emit judge_package.json + judge_sheet.md."""
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    meta_path = dataset_dir / "metadata.json"
    records = json.loads(meta_path.read_text(encoding="utf-8"))
    data_dir = dataset_dir / "data"

    scan_results: List[BoundaryScanResult] = []
    for r in records:
        sid = str(r["id"])
        wav_path = dataset_dir / str(r.get("file_path", f"data/{sid}.wav"))
        if wav_path.is_file():
            scan_results.append(scan_boundary(wav_path, sample_id=sid))

    selected_ids = select_judge_samples(scan_results, records, seed=seed)
    scan_by_id = {s.id: s for s in scan_results}
    meta_by_id = {str(r["id"]): r for r in records}

    items: List[Dict[str, Any]] = []
    for sid in selected_ids:
        r = meta_by_id[sid]
        sc = scan_by_id.get(sid)
        prompt_path = data_dir / f"{sid}_prompt.txt"
        lyrics_path = data_dir / f"{sid}_lyrics.txt"
        prompt_text = prompt_path.read_text(encoding="utf-8").strip() if prompt_path.is_file() else str(r.get("tags", ""))
        lyrics_text = lyrics_path.read_text(encoding="utf-8").strip() if lyrics_path.is_file() else str(r.get("lyrics", ""))
        items.append(
            {
                "id": sid,
                "wav_path": str(r.get("file_path", f"data/{sid}.wav")),
                "mp3_path": str(r.get("mp3_path", f"data/{sid}.mp3")),
                "duration": float(r.get("duration", 0.0)),
                "source_url": str(r.get("source_url", "")),
                "source_title": str(r.get("source_title", "")),
                "card_name": str(r.get("card_name", "")),
                "segment_start_sec": r.get("segment_start_sec"),
                "segment_end_sec": r.get("segment_end_sec"),
                "acoustic_telemetry": sc.to_dict() if sc else {},
                "scanner_verdict": sc.overall_verdict if sc else "MISSING",
                "prompt_text": prompt_text,
                "lyrics_text": lyrics_text,
                "judge_response_template": {
                    "card_completeness_score": None,
                    "boundary_cleanliness_score": None,
                    "lyrics_alignment_score": None,
                    "zero_bleed_pass": None,
                    "notes": "",
                },
            }
        )

    summary = {
        "total_dataset_samples": len(records),
        "scanned_samples": len(scan_results),
        "scanner_fail_count": sum(1 for s in scan_results if s.overall_verdict == "FAIL"),
        "scanner_warn_count": sum(1 for s in scan_results if s.overall_verdict == "WARN"),
        "scanner_pass_count": sum(1 for s in scan_results if s.overall_verdict == "PASS"),
        "selected_count": len(selected_ids),
        "selected_ids": selected_ids,
        "seed": seed,
        "items": items,
        "all_scans": [s.to_dict() for s in scan_results],
    }

    pkg_path = output_dir / "judge_package.json"
    pkg_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# Zero-Bleed & Whole-Card Agent-as-Judge Evaluation Sheet",
        "",
        f"- Total dataset samples: `{len(records)}`",
        f"- Scanner verdicts: PASS=`{summary['scanner_pass_count']}`, WARN=`{summary['scanner_warn_count']}`, FAIL=`{summary['scanner_fail_count']}`",
        f"- Selected for judge review (`seed={seed}`): `{len(selected_ids)}` (`{', '.join(selected_ids)}`)",
        "",
        "See `tests_e2e/RUBRIC_ZERO_BLEED.md` for scoring rules (`1–5`).",
        "",
    ]
    for it in items:
        sc_dict = it["acoustic_telemetry"]
        md_lines.extend(
            [
                f"## {it['id']} — {it['card_name']} ({it['duration']:.2f}s)",
                f"- Source: `{it['source_title']}` ({it['source_url']})",
                f"- Scanner Verdict: **{it['scanner_verdict']}** (`head={sc_dict.get('head_100ms_rms_dbfs')} dBFS`, `tail={sc_dict.get('tail_100ms_rms_dbfs')} dBFS`)",
                f"- Prompt: `{it['prompt_text']}`",
                "```text",
                it["lyrics_text"],
                "```",
                "- Judge scores: `completeness=_/5`, `cleanliness=_/5`, `alignment=_/5`, `zero_bleed_pass=_`",
                "",
            ]
        )

    sheet_path = output_dir / "judge_sheet.md"
    sheet_path.write_text("\n".join(md_lines), encoding="utf-8")
    return pkg_path, sheet_path, summary


def evaluate_judge_verdicts(
    verdicts: Sequence[Dict[str, Any]],
    scan_results: Optional[Sequence[BoundaryScanResult]] = None,
) -> Dict[str, Any]:
    """Evaluate Agent-as-Judge scores against RUBRIC_ZERO_BLEED.md acceptance gate."""
    scan_by_id = {s.id: s for s in (scan_results or [])}
    evaluated: List[Dict[str, Any]] = []
    low_score_ids: List[str] = []
    completeness_scores: List[float] = []
    cleanliness_scores: List[float] = []

    for v in verdicts:
        sid = str(v["id"])
        comp = int(v["card_completeness_score"])
        clean = int(v["boundary_cleanliness_score"])
        align = int(v["lyrics_alignment_score"])
        sc_verdict = str(v.get("scanner_verdict") or (scan_by_id[sid].overall_verdict if sid in scan_by_id else "PASS"))

        sample_pass = (comp >= 4) and (clean >= 4) and (align >= 3) and (sc_verdict != "FAIL")
        if comp <= 2 or clean <= 2 or align <= 2:
            low_score_ids.append(sid)
        completeness_scores.append(float(comp))
        cleanliness_scores.append(float(clean))

        evaluated.append(
            {
                "id": sid,
                "card_completeness_score": comp,
                "boundary_cleanliness_score": clean,
                "lyrics_alignment_score": align,
                "scanner_verdict": sc_verdict,
                "zero_bleed_pass": sample_pass,
            }
        )

    total = len(evaluated)
    passed_count = sum(1 for e in evaluated if e["zero_bleed_pass"])
    pass_rate = (passed_count / total) if total > 0 else 0.0
    scanner_fail_count = sum(1 for s in (scan_results or []) if s.overall_verdict == "FAIL")
    mean_comp = (sum(completeness_scores) / total) if total > 0 else 0.0
    mean_clean = (sum(cleanliness_scores) / total) if total > 0 else 0.0

    dataset_gate_passed = (
        total > 0
        and scanner_fail_count == 0
        and len(low_score_ids) == 0
        and pass_rate >= 0.95
        and mean_comp >= 4.0
        and mean_clean >= 4.0
    )

    return {
        "dataset_gate_passed": dataset_gate_passed,
        "total_evaluated": total,
        "passed_count": passed_count,
        "pass_rate": round(pass_rate, 4),
        "scanner_fail_count": scanner_fail_count,
        "low_score_ids": low_score_ids,
        "mean_completeness": round(mean_comp, 3),
        "mean_cleanliness": round(mean_clean, 3),
        "items": evaluated,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-Bleed Acoustic Scanner & Judge Packager")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Path to dataset_baichoi/")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for judge_package.json & judge_sheet.md")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    pkg_path, sheet_path, summary = build_judge_package(args.dataset_dir, args.output_dir, seed=args.seed)
    print(f"Wrote {pkg_path} and {sheet_path} (FAIL={summary['scanner_fail_count']}, WARN={summary['scanner_warn_count']}, PASS={summary['scanner_pass_count']})")
    return 0 if summary["scanner_fail_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
