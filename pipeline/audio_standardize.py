"""Self-contained dual audio standardization and Zero-Bleed verification for Bài Chòi M3."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import re
import subprocess
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyloudnorm as pyln
from scipy.signal import butter, lfilter, resample_poly, sosfilt

TARGET_SR = 44100
TARGET_CH = 2
TARGET_LUFS = -16.0
MIN_LUFS = -17.0
MAX_LUFS = -15.0
MAX_TRUE_PEAK_DBTP = -1.5
MIN_DUR_SEC = 15.0
MAX_DUR_SEC = 60.0
WAV_MP3_DUR_DIFF_MAX_SEC = 0.15
WAV_MP3_LUFS_DIFF_MAX = 0.6
MP3_BITRATE_MIN = 310_000
MP3_BITRATE_MAX = 330_000

# Zero-Bleed acoustic thresholds (dBFS / dB)
ZB_CRITICAL_RMS_DBFS = -15.0
ZB_HOT_CUT_RMS_DBFS = -18.0
ZB_CLEAN_RMS_DBFS = -24.0
ZB_CLICK_5MS_PEAK_DBFS = -24.0
ZB_PERCUSSIVE_PREROLL_50MS_DBFS = -30.0
ZB_PERCUSSIVE_CREST_MIN_DB = 10.0
ZB_MASKED_INNER_RMS_DBFS = -19.0
ZB_MASKED_VOCAL_RMS_DBFS = -19.8
ZB_MASKED_CREST_MAX_DB = 10.0
ZB_MASKED_JUMP_DB = 4.0
ZB_TAIL_RISING_DB = 2.0
ZB_TAIL_RISING_FLOOR_DBFS = -32.0
ZB_BODY_EDGE_CONTRAST_MIN_DB = 6.0

_VOCAL_BAND_SOS_CACHE: Dict[int, np.ndarray] = {}


def get_pyloudnorm_version() -> str:
    return importlib.metadata.version("pyloudnorm")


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


def compute_true_peak_dbtp(samples: np.ndarray) -> float:
    """Estimate ITU-R BS.1770 true peak via 4x polyphase oversampling."""
    if samples.size == 0:
        return -180.0
    up = resample_poly(samples.astype(np.float64), 4, 1, axis=0)
    pk = float(np.max(np.abs(up)))
    return 20.0 * math.log10(max(1e-9, pk))


def compute_bs1770_lufs(samples: np.ndarray, sr: int = TARGET_SR) -> float:
    """Compute ITU-R BS.1770-4 integrated loudness (LUFS) for stereo/mono float PCM."""
    if samples.ndim == 1:
        samples = samples.reshape(-1, 1)
    x = samples.astype(np.float64)

    f0 = 1681.974450955533
    G = 3.999843853973347
    Q = 0.7071752369554196
    K = math.tan(math.pi * f0 / sr)
    Vh = 10.0 ** (G / 20.0)
    Vb = Vh ** 0.4996667741545416
    a0 = 1.0 + K / Q + K * K
    b1 = np.array([(Vh + Vb * K / Q + K * K) / a0, 2.0 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0])
    a1 = np.array([1.0, 2.0 * (K * K - 1.0) / a0, (1.0 - K / Q + K * K) / a0])

    f0_2 = 38.13547087602444
    Q_2 = 0.5003270373238773
    K_2 = math.tan(math.pi * f0_2 / sr)
    a0_2 = 1.0 + K_2 / Q_2 + K_2 * K_2
    b2 = np.array([1.0 / a0_2, -2.0 / a0_2, 1.0 / a0_2])
    a2 = np.array([1.0, 2.0 * (K_2 * K_2 - 1.0) / a0_2, (1.0 - K_2 / Q_2 + K_2 * K_2) / a0_2])

    y = lfilter(b1, a1, x, axis=0)
    y = lfilter(b2, a2, y, axis=0)

    win = int(round(0.400 * sr))
    hop = int(round(0.100 * sr))
    n = y.shape[0]
    if n < win or win <= 0:
        return float("-inf")

    y2 = y * y
    cs = np.empty((n + 1, y.shape[1]), dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(y2, axis=0, out=cs[1:])
    starts = np.arange(0, n - win + 1, hop)
    z = (cs[starts + win] - cs[starts]) / float(win)

    power = np.sum(z, axis=1)
    lj = np.where(power > 0.0, -0.691 + 10.0 * np.log10(np.maximum(power, 1e-20)), -200.0)
    mask_abs = lj > -70.0
    if not np.any(mask_abs):
        return float("-inf")

    mean_abs = float(np.sum(np.mean(z[mask_abs], axis=0)))
    if mean_abs <= 0.0:
        return float("-inf")
    gamma_r = -0.691 + 10.0 * math.log10(mean_abs) - 10.0
    mask_rel = (lj > gamma_r) & (lj > -70.0)
    if not np.any(mask_rel):
        return float("-inf")

    mean_rel = float(np.sum(np.mean(z[mask_rel], axis=0)))
    if mean_rel <= 0.0:
        return float("-inf")
    return -0.691 + 10.0 * math.log10(mean_rel)


@dataclass
class BoundaryScanResult:
    id: str
    duration_sec: float
    head_5ms_peak_dbfs: float
    head_50ms_rms_dbfs: float
    head_100ms_rms_dbfs: float
    head_150ms_rms_dbfs: float
    head_250ms_rms_dbfs: float
    head_inner_50_250ms_rms_dbfs: float
    head_vocal_band_250ms_rms_dbfs: float
    head_crest_100ms_db: float
    head_crest_250ms_db: float
    tail_5ms_peak_dbfs: float
    tail_50ms_rms_dbfs: float
    tail_100ms_rms_dbfs: float
    tail_150ms_rms_dbfs: float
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
                f"{side}_100ms_rms={edge_100ms_rms:.2f} dBFS percussive attack after clean pre-roll",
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
            f"{side}_100ms_rms={edge_100ms_rms:.2f} dBFS borderline/rising",
        )

    return (
        "PASS",
        "CLEAN_ZERO_BLEED",
        f"{side}_100ms_rms={edge_100ms_rms:.2f} dBFS clean",
    )


def scan_boundary_samples(
    samples: np.ndarray,
    sr: int = TARGET_SR,
    sample_id: str = "SAMPLE",
) -> BoundaryScanResult:
    """Evaluate multi-zone Zero-Bleed boundaries on float PCM in [-1, 1]."""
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
    s_150ms = max(1, int(round(0.150 * sr)))
    s_250ms = max(1, int(round(0.250 * sr)))
    s_500ms = max(1, int(round(0.500 * sr)))

    head_5 = sl(0, s_5ms)
    head_50 = sl(0, s_50ms)
    head_100 = sl(0, s_100ms)
    head_150 = sl(0, s_150ms)
    head_250 = sl(0, s_250ms)
    head_inner = sl(s_50ms, s_250ms)

    tail_5 = sl(n - s_5ms, n)
    tail_50 = sl(n - s_50ms, n)
    tail_100 = sl(n - s_100ms, n)
    tail_150 = sl(n - s_150ms, n)
    tail_250 = sl(n - s_250ms, n)
    tail_inner = sl(n - s_250ms, n - s_50ms)
    tail_prev = sl(n - s_500ms, n - s_250ms)

    body = sl(s_500ms, n - s_500ms) if n > 2 * s_500ms else samples

    head_5ms_peak = _peak_dbfs(head_5)
    head_50ms_rms = _rms_dbfs(head_50)
    head_100ms_rms = _rms_dbfs(head_100)
    head_150ms_rms = _rms_dbfs(head_150)
    head_250ms_rms = _rms_dbfs(head_250)
    head_inner_rms = _rms_dbfs(head_inner)
    head_vocal_250 = _vocal_band_rms_dbfs(head_250, sr)
    head_crest_100 = _peak_dbfs(head_100) - head_100ms_rms
    head_crest_250 = _peak_dbfs(head_250) - head_250ms_rms

    tail_5ms_peak = _peak_dbfs(tail_5)
    tail_50ms_rms = _rms_dbfs(tail_50)
    tail_100ms_rms = _rms_dbfs(tail_100)
    tail_150ms_rms = _rms_dbfs(tail_150)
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

    # Enforce body-edge contrast check matching T3_09
    if h_status == "PASS" and (body_rms - head_100ms_rms) < ZB_BODY_EDGE_CONTRAST_MIN_DB:
        if not (
            head_50ms_rms <= ZB_PERCUSSIVE_PREROLL_50MS_DBFS
            and head_crest_100 >= ZB_PERCUSSIVE_CREST_MIN_DB
            and head_5ms_peak <= ZB_CLICK_5MS_PEAK_DBFS
        ):
            h_status = "WARN"
            h_code = "LOW_BODY_CONTRAST"
            h_reason = f"head contrast {body_rms - head_100ms_rms:.2f} dB < {ZB_BODY_EDGE_CONTRAST_MIN_DB:.1f} dB"
    if t_status == "PASS" and (body_rms - tail_100ms_rms) < ZB_BODY_EDGE_CONTRAST_MIN_DB:
        if not (
            tail_50ms_rms <= ZB_PERCUSSIVE_PREROLL_50MS_DBFS
            and tail_crest_100 >= ZB_PERCUSSIVE_CREST_MIN_DB
            and tail_5ms_peak <= ZB_CLICK_5MS_PEAK_DBFS
        ):
            t_status = "WARN"
            t_code = "LOW_BODY_CONTRAST"
            t_reason = f"tail contrast {body_rms - tail_100ms_rms:.2f} dB < {ZB_BODY_EDGE_CONTRAST_MIN_DB:.1f} dB"

    rank = {"PASS": 0, "WARN": 1, "FAIL": 2}
    if rank[h_status] >= rank[t_status]:
        overall_verdict = h_status
        overall_code = h_code if h_status != "PASS" else "CLEAN_ZERO_BLEED"
    else:
        overall_verdict = t_status
        overall_code = t_code

    return BoundaryScanResult(
        id=sample_id,
        duration_sec=round(dur, 4),
        head_5ms_peak_dbfs=round(head_5ms_peak, 2),
        head_50ms_rms_dbfs=round(head_50ms_rms, 2),
        head_100ms_rms_dbfs=round(head_100ms_rms, 2),
        head_150ms_rms_dbfs=round(head_150ms_rms, 2),
        head_250ms_rms_dbfs=round(head_250ms_rms, 2),
        head_inner_50_250ms_rms_dbfs=round(head_inner_rms, 2),
        head_vocal_band_250ms_rms_dbfs=round(head_vocal_250, 2),
        head_crest_100ms_db=round(head_crest_100, 2),
        head_crest_250ms_db=round(head_crest_250, 2),
        tail_5ms_peak_dbfs=round(tail_5ms_peak, 2),
        tail_50ms_rms_dbfs=round(tail_50ms_rms, 2),
        tail_100ms_rms_dbfs=round(tail_100ms_rms, 2),
        tail_150ms_rms_dbfs=round(tail_150ms_rms, 2),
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


def load_wav_pcm16(wav_path: Path) -> Tuple[int, int, int, int, np.ndarray]:
    """Load WAV via stdlib wave.open, returning (sr, ch, sampwidth, max_abs_int, float64_samples)."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        nf = wf.getnframes()
        raw = wf.readframes(nf)
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV (sampwidth=2), got {sw} in {wav_path}")
    pcm_int = np.frombuffer(raw, dtype=np.int16)
    max_abs_int = int(np.max(np.abs(pcm_int.astype(np.int32)))) if pcm_int.size else 0
    samples = pcm_int.astype(np.float64) / 32768.0
    if ch > 1:
        samples = samples.reshape(-1, ch)
    else:
        samples = samples.reshape(-1, 1)
    return sr, ch, sw, max_abs_int, samples


def scan_wav_boundary(wav_path: Path, sample_id: Optional[str] = None) -> BoundaryScanResult:
    _, _, _, _, samples = load_wav_pcm16(wav_path)
    return scan_boundary_samples(samples, sr=TARGET_SR, sample_id=sample_id or wav_path.stem)


def probe_audio_ffprobe(audio_path: Path) -> Dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-of",
        "json",
        "-show_format",
        "-show_streams",
        str(audio_path),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", check=True)
    data = json.loads(proc.stdout)
    fmt = data.get("format", {})
    streams = [s for s in data.get("streams", []) if s.get("codec_type") == "audio"]
    if not streams:
        raise ValueError(f"No audio stream found in {audio_path}")
    s0 = streams[0]
    dur_raw = s0.get("duration") or fmt.get("duration") or 0.0
    return {
        "codec_name": str(s0.get("codec_name", "")),
        "sample_rate": int(s0.get("sample_rate") or 0),
        "channels": int(s0.get("channels") or 0),
        "bits_per_sample": int(s0.get("bits_per_sample") or 0),
        "stream_bit_rate": int(s0.get("bit_rate") or 0),
        "format_bit_rate": int(fmt.get("bit_rate") or 0),
        "duration_sec": float(dur_raw),
    }


def measure_ebur128_ffmpeg(audio_path: Path) -> Dict[str, float]:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        str(audio_path),
        "-af",
        "ebur128=peak=sample+true",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", check=True)
    stderr = proc.stderr
    m_i = re.search(r"Integrated loudness:\s+I:\s+([-\d.inf]+)\s+LUFS", stderr, re.IGNORECASE)
    m_sp = re.search(r"Sample peak:\s+Peak:\s+([-\d.inf]+)\s+dBFS", stderr, re.IGNORECASE)
    m_tp = re.search(r"True peak:\s+Peak:\s+([-\d.inf]+)\s+dBFS", stderr, re.IGNORECASE)
    if not m_i or not m_sp:
        raise RuntimeError(f"Failed to parse ffmpeg ebur128 output for {audio_path}")

    def _pf(raw: str) -> float:
        low = raw.lower()
        if "inf" in low:
            return float("-inf") if low.startswith("-") else float("inf")
        return float(raw)

    return {
        "lufs": _pf(m_i.group(1)),
        "sample_peak_dbfs": _pf(m_sp.group(1)),
        "true_peak_dbtp": _pf(m_tp.group(1)) if m_tp else _pf(m_sp.group(1)),
    }


def decode_segment_stereo_44k(
    raw_audio_path: Path,
    start_sec: float,
    end_sec: float,
) -> np.ndarray:
    """Decode [start_sec, end_sec] cleanly to float64 (N, 2) at 44100 Hz stereo."""
    if end_sec <= start_sec:
        raise ValueError(f"Invalid segment span [{start_sec}, {end_sec}]")
    dur = end_sec - start_sec
    pre_seek = max(0.0, start_sec - 2.0)
    post_seek = start_sec - pre_seek
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-v",
        "error",
        "-ss",
        f"{pre_seek:.6f}",
        "-i",
        str(raw_audio_path),
        "-ss",
        f"{post_seek:.6f}",
        "-t",
        f"{dur:.6f}",
        "-vn",
        "-sn",
        "-dn",
        "-ar",
        str(TARGET_SR),
        "-ac",
        str(TARGET_CH),
        "-f",
        "f64le",
        "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    raw = proc.stdout
    n_floats = len(raw) // 8
    n_frames = n_floats // TARGET_CH
    if n_frames <= 0:
        raise RuntimeError(f"Decoded 0 audio frames from {raw_audio_path} [{start_sec}, {end_sec}]")
    arr = np.frombuffer(raw[: n_frames * TARGET_CH * 8], dtype="<f8").reshape(n_frames, TARGET_CH).copy()
    return arr


def _apply_micro_taper(samples: np.ndarray, sr: int, fade_ms: float) -> np.ndarray:
    """Apply gentle half-cosine micro-taper at zero-crossing edges (5-15ms only)."""
    if fade_ms <= 0.0:
        return samples
    clamped_ms = min(15.0, max(5.0, float(fade_ms)))
    n_fade = int(round((clamped_ms / 1000.0) * sr))
    n = samples.shape[0]
    if n_fade <= 1 or 2 * n_fade >= n:
        return samples
    out = samples.copy()
    t = np.linspace(0.0, math.pi, n_fade, endpoint=False, dtype=np.float64)
    ramp_in = (0.5 * (1.0 - np.cos(t)))[:, None]
    ramp_out = ramp_in[::-1].copy()
    out[:n_fade] *= ramp_in
    out[-n_fade:] *= ramp_out
    return out


def _apply_ffmpeg_alimiter(
    samples: np.ndarray,
    sr: int,
    limit_linear: float,
    scratch_prefix: Path,
) -> np.ndarray:
    """Run deterministic ffmpeg alimiter (level=disabled) while compensating its 5 ms lookahead delay."""
    tmp_in = scratch_prefix.with_name(scratch_prefix.name + ".lim_in.wav")
    tmp_out = scratch_prefix.with_name(scratch_prefix.name + ".lim_out.wav")
    n_orig = samples.shape[0]
    pad_n = max(1, int(round(0.025 * sr)))
    delay_n = max(0, int(round(0.005 * sr)) - 1)
    try:
        padded = np.vstack([samples, np.zeros((pad_n, samples.shape[1]), dtype=samples.dtype)])
        f32 = np.clip(padded, -10.0, 10.0).astype("<f4")
        cmd_in = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-v",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(sr),
            "-ac",
            str(TARGET_CH),
            "-i",
            "-",
            "-af",
            f"alimiter=level_in=1:level_out=1:limit={limit_linear:.6f}:attack=5:release=50:level=disabled",
            "-ar",
            str(sr),
            "-ac",
            str(TARGET_CH),
            "-f",
            "f64le",
            str(tmp_out),
        ]
        subprocess.run(cmd_in, input=f32.tobytes(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        raw = tmp_out.read_bytes()
        n_frames = (len(raw) // 8) // TARGET_CH
        arr = np.frombuffer(raw[: n_frames * TARGET_CH * 8], dtype="<f8").reshape(n_frames, TARGET_CH)
        end_idx = min(arr.shape[0], delay_n + n_orig)
        start_idx = max(0, end_idx - n_orig)
        out = arr[start_idx:end_idx].copy()
        if out.shape[0] < n_orig:
            out = np.vstack([out, np.zeros((n_orig - out.shape[0], TARGET_CH), dtype=np.float64)])
        return out
    finally:
        for p in (tmp_in, tmp_out):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass


def _write_pcm16_wav(samples: np.ndarray, out_path: Path, sr: int = TARGET_SR) -> int:
    """Write standard PCM_16 RIFF WAV (wFormatTag=1, sampwidth=2) and return max_abs_int."""
    clipped = np.clip(samples, -0.99993, 0.99993)
    pcm_i16 = np.round(clipped * 32767.0).astype("<i2")
    max_abs = int(np.max(np.abs(pcm_i16.astype(np.int32)))) if pcm_i16.size else 0
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(TARGET_CH)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm_i16.tobytes())
    return max_abs


def _encode_mp3_320k(wav_path: Path, mp3_path: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-nostats",
        "-v",
        "error",
        "-i",
        str(wav_path),
        "-ar",
        str(TARGET_SR),
        "-ac",
        str(TARGET_CH),
        "-c:a",
        "libmp3lame",
        "-b:a",
        "320k",
        "-write_xing",
        "1",
        str(mp3_path),
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)


@dataclass
class StandardizedAudioMetrics:
    wav_path: str
    mp3_path: str
    duration_wav_sec: float
    duration_mp3_sec: float
    integrated_lufs_wav: float
    integrated_lufs_mp3: float
    sample_peak_wav_dbfs: float
    sample_peak_mp3_dbfs: float
    true_peak_wav_dbtp: float
    head_150ms_rms_dbfs: float
    tail_150ms_rms_dbfs: float
    used_limiter: bool
    limiter_gain_reduction_db: float
    boundary_verdict: str
    boundary_code: str


def standardize_segment_pair(
    raw_audio_path: Path,
    start_sec: float,
    end_sec: float,
    out_wav_path: Path,
    out_mp3_path: Path,
    target_lufs: float = TARGET_LUFS,
    max_true_peak_dbtp: float = MAX_TRUE_PEAK_DBTP,
    edge_fade_ms: float = 8.0,
    reject_boundary_fail: bool = True,
) -> StandardizedAudioMetrics:
    """Decode, linearly loudness-normalize, peak-guard, and export dual WAV + 320k MP3."""
    raw_audio_path = Path(raw_audio_path)
    out_wav_path = Path(out_wav_path)
    out_mp3_path = Path(out_mp3_path)
    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    out_mp3_path.parent.mkdir(parents=True, exist_ok=True)

    samples = decode_segment_stereo_44k(raw_audio_path, start_sec, end_sec)
    dur_raw = samples.shape[0] / float(TARGET_SR)
    if not (MIN_DUR_SEC <= dur_raw <= MAX_DUR_SEC):
        raise ValueError(f"Segment decoded duration {dur_raw:.3f}s outside [{MIN_DUR_SEC}, {MAX_DUR_SEC}]s")

    meter = pyln.Meter(TARGET_SR)
    lufs_in = float(meter.integrated_loudness(samples))
    if not math.isfinite(lufs_in) or lufs_in < -65.0:
        raise ValueError(f"Input segment has invalid/silent integrated loudness: {lufs_in}")

    # Linear loudness gain + gentle zero-crossing micro-taper
    gain_db = target_lufs - lufs_in
    scaled_raw = samples * (10.0 ** (gain_db / 20.0))
    scaled = _apply_micro_taper(scaled_raw, TARGET_SR, edge_fade_ms)

    # Check raw boundary integrity BEFORE limiter/export so fade never masks a hot cut
    pre_scan = scan_boundary_samples(scaled, sr=TARGET_SR, sample_id=out_wav_path.stem)
    if reject_boundary_fail and pre_scan.overall_verdict == "FAIL":
        raise ValueError(
            f"Pre-export Zero-Bleed FAIL ({pre_scan.overall_code}): {'; '.join(pre_scan.reasons)}"
        )

    used_limiter = False
    limiter_gr_db = 0.0
    limit_linear = 10.0 ** (max_true_peak_dbtp / 20.0)  # ~0.8414 for -1.5 dBFS

    tmp_wav = out_wav_path.with_name(f".tmp_{out_wav_path.stem}.wav")
    tmp_mp3 = out_mp3_path.with_name(f".tmp_{out_mp3_path.stem}.mp3")

    try:
        sp_db = _peak_dbfs(scaled)
        tp_db = compute_true_peak_dbtp(scaled)
        if sp_db > max_true_peak_dbtp or tp_db > max_true_peak_dbtp:
            used_limiter = True
            peak_before = max(sp_db, tp_db)
            scaled = _apply_ffmpeg_alimiter(scaled_raw, TARGET_SR, limit_linear, tmp_wav)
            scaled = _apply_micro_taper(scaled, TARGET_SR, edge_fade_ms)
            peak_after = max(_peak_dbfs(scaled), compute_true_peak_dbtp(scaled))
            limiter_gr_db = max(0.0, peak_before - peak_after)
            # Re-measure and re-center near target_lufs within [-16.8, -15.2]
            lufs_post_lim = float(meter.integrated_loudness(scaled))
            if math.isfinite(lufs_post_lim) and abs(lufs_post_lim - target_lufs) > 0.25:
                trim_db = target_lufs - lufs_post_lim
                # Cap upward trim so both sample peak and 4x true peak stay safely below ceiling
                tp_ceil = min(-1.2, max_true_peak_dbtp - 0.1)
                headroom_db = tp_ceil - max(_peak_dbfs(scaled), compute_true_peak_dbtp(scaled))
                if trim_db > 0.0:
                    trim_db = min(trim_db, max(0.0, headroom_db))
                if abs(trim_db) > 0.05:
                    scaled = scaled * (10.0 ** (trim_db / 20.0))

        # Iterative MP3 & true-peak anti-overshoot trim loop (up to 4 attempts)
        work = scaled
        for attempt in range(4):
            max_abs_int = _write_pcm16_wav(work, tmp_wav, TARGET_SR)
            _encode_mp3_320k(tmp_wav, tmp_mp3)

            # Verify WAV natively
            sr_w, ch_w, sw_w, max_int_w, wav_samples = load_wav_pcm16(tmp_wav)
            dur_wav = wav_samples.shape[0] / float(sr_w)
            lufs_wav = compute_bs1770_lufs(wav_samples, sr_w)
            sp_wav = _peak_dbfs(wav_samples)
            tp_wav = compute_true_peak_dbtp(wav_samples)

            # Verify MP3 via ffprobe + ffmpeg ebur128
            mp3_probe = probe_audio_ffprobe(tmp_mp3)
            mp3_ebur = measure_ebur128_ffmpeg(tmp_mp3)
            dur_mp3 = mp3_probe["duration_sec"]
            lufs_mp3 = mp3_ebur["lufs"]
            sp_mp3 = mp3_ebur["sample_peak_dbfs"]

            if sp_mp3 < -0.1 and sp_wav < -0.3 and tp_wav <= max_true_peak_dbtp and max_int_w < 32767:
                break

            # Attenuate to clear MP3 encoder / true-peak overshoot while keeping LUFS >= -16.8
            excess_sp = max(sp_mp3 + 0.8, sp_wav + 0.8)
            excess_tp = tp_wav - (max_true_peak_dbtp - 0.15)
            needed_atten_db = -max(excess_sp, excess_tp, 0.0)
            if needed_atten_db >= -0.05:
                needed_atten_db = -0.5
            if (lufs_wav + needed_atten_db) < -16.8:
                # Use tighter alimiter instead of pushing LUFS out of bounds
                used_limiter = True
                lim_target = min(-2.0, max_true_peak_dbtp - 0.5)
                work = _apply_ffmpeg_alimiter(work, TARGET_SR, 10.0 ** (lim_target / 20.0), tmp_wav)
                work = _apply_micro_taper(work, TARGET_SR, edge_fade_ms)
                lufs_lim2 = float(meter.integrated_loudness(work))
                if math.isfinite(lufs_lim2) and lufs_lim2 < -16.5:
                    up_db = min(target_lufs - lufs_lim2, (max_true_peak_dbtp - 0.1) - max(_peak_dbfs(work), compute_true_peak_dbtp(work)))
                    if up_db > 0.05:
                        work = work * (10.0 ** (up_db / 20.0))
            else:
                work = work * (10.0 ** (needed_atten_db / 20.0))
        else:
            raise RuntimeError(
                f"Failed to clear peak ceiling after retries: sp_wav={sp_wav:.2f}, tp_wav={tp_wav:.2f}, sp_mp3={sp_mp3:.2f}"
            )

        # Final strict post-export assertions
        assert sr_w == TARGET_SR and ch_w == TARGET_CH and sw_w == 2, f"WAV format invalid: {(sr_w, ch_w, sw_w)}"
        assert max_int_w < 32767, f"WAV int16 clipping: max_abs_int={max_int_w}"
        assert mp3_probe["codec_name"] == "mp3" and mp3_probe["sample_rate"] == TARGET_SR and mp3_probe["channels"] == TARGET_CH
        assert MP3_BITRATE_MIN <= mp3_probe["stream_bit_rate"] <= MP3_BITRATE_MAX, f"MP3 bitrate={mp3_probe['stream_bit_rate']}"
        assert MIN_DUR_SEC <= dur_wav <= MAX_DUR_SEC and MIN_DUR_SEC <= dur_mp3 <= MAX_DUR_SEC
        assert abs(dur_wav - dur_mp3) <= WAV_MP3_DUR_DIFF_MAX_SEC, f"dur parity {dur_wav:.3f} vs {dur_mp3:.3f}"
        assert MIN_LUFS <= lufs_wav <= MAX_LUFS and MIN_LUFS <= lufs_mp3 <= MAX_LUFS, f"LUFS {lufs_wav:.2f} / {lufs_mp3:.2f}"
        assert abs(lufs_wav - lufs_mp3) <= WAV_MP3_LUFS_DIFF_MAX, f"LUFS parity {lufs_wav:.2f} vs {lufs_mp3:.2f}"
        assert sp_wav < -0.3 and sp_mp3 < -0.1 and tp_wav <= max_true_peak_dbtp + 1e-6, (
            f"Peak ceiling violated: sp_wav={sp_wav:.2f}, tp_wav={tp_wav:.2f}, sp_mp3={sp_mp3:.2f}"
        )

        final_scan = scan_boundary_samples(wav_samples, sr=TARGET_SR, sample_id=out_wav_path.stem)
        if reject_boundary_fail and final_scan.overall_verdict == "FAIL":
            raise ValueError(
                f"Post-export Zero-Bleed FAIL ({final_scan.overall_code}): {'; '.join(final_scan.reasons)}"
            )

        os.replace(tmp_wav, out_wav_path)
        os.replace(tmp_mp3, out_mp3_path)

        return StandardizedAudioMetrics(
            wav_path=str(out_wav_path),
            mp3_path=str(out_mp3_path),
            duration_wav_sec=round(dur_wav, 4),
            duration_mp3_sec=round(dur_mp3, 4),
            integrated_lufs_wav=round(lufs_wav, 2),
            integrated_lufs_mp3=round(lufs_mp3, 2),
            sample_peak_wav_dbfs=round(sp_wav, 2),
            sample_peak_mp3_dbfs=round(sp_mp3, 2),
            true_peak_wav_dbtp=round(tp_wav, 2),
            head_150ms_rms_dbfs=final_scan.head_150ms_rms_dbfs,
            tail_150ms_rms_dbfs=final_scan.tail_150ms_rms_dbfs,
            used_limiter=used_limiter,
            limiter_gain_reduction_db=round(limiter_gr_db, 2),
            boundary_verdict=final_scan.overall_verdict,
            boundary_code=final_scan.overall_code,
        )
    finally:
        for p in (tmp_wav, tmp_mp3):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Bài Chòi Dual Audio Standardization (M3)")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument("--out-wav", type=Path, required=True)
    parser.add_argument("--out-mp3", type=Path, required=True)
    parser.add_argument("--allow-boundary-fail", action="store_true")
    args = parser.parse_args(argv)

    metrics = standardize_segment_pair(
        raw_audio_path=args.input,
        start_sec=args.start,
        end_sec=args.end,
        out_wav_path=args.out_wav,
        out_mp3_path=args.out_mp3,
        reject_boundary_fail=not args.allow_boundary_fail,
    )
    print(json.dumps(asdict(metrics), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
