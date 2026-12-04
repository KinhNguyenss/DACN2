"""Opaque-box validation functions for Bài Chòi ACE-Step dataset deliverables."""

from __future__ import annotations

import csv
import functools
import hashlib
import importlib
import json
import math
import re
import struct
import subprocess
import unicodedata
import wave
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.signal import lfilter, resample_poly

from tests_e2e.config import (
    ALLOWED_FORM_ENUMS,
    ALLOWED_LYRICS_TAGS,
    ALLOWED_MELODY_ENUMS,
    ALLOWED_PLATFORMS,
    ALLOWED_VOCAL_ENUMS,
    COLAB_ZIP_NAME,
    DISALLOWED_PLACEHOLDER_LABELS,
    EXCLUDED_SOURCE_PATTERNS,
    EXCLUDED_WORD_REGEXES,
    FORBIDDEN_TEMP_EXTS,
    FORBIDDEN_TEMP_NAMES,
    LEGACY_DIRS,
    LEGACY_FORBIDDEN_WAV_GLOBS,
    LEGACY_PRESERVED_FILES,
    LEGACY_SOURCE_MP3_NAMES,
    LEGACY_SOURCE_TITLES,
    MAX_BPM,
    MAX_DUR_SEC,
    MAX_LUFS,
    MAX_PEAK_DBFS,
    MAX_QUALITY,
    MEAN_LUFS_TOLERANCE,
    METADATA_COLUMNS,
    MIN_BPM,
    MIN_DUR_SEC,
    MIN_LUFS,
    MIN_QUALITY,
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
    TARGET_WAV_BITS,
    TARGET_WAV_SAMPWIDTH,
    E2EConfig,
)
from tests_e2e.zero_bleed_judge import scan_boundary


@dataclass
class ValidationResult:
    passed: bool
    details: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    @property
    def summary(self) -> str:
        if not self.details:
            return "PASS" if self.passed else "FAIL"
        return "; ".join(self.details)


def _strip_accents(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").lower()


def _is_nfc(text: str) -> bool:
    return unicodedata.is_normalized("NFC", text) and unicodedata.normalize("NFC", text) == text


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Audio & Loudness Primitives (stdlib wave + numpy/scipy + ffmpeg/ffprobe)
# ---------------------------------------------------------------------------


def k_weight_audio(samples: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Apply exact ITU-R BS.1770-4 two-stage K-weighting filter."""
    if samples.ndim == 1:
        samples = samples.reshape(-1, 1)
    x = samples.astype(np.float64)

    # Stage 1: High-shelf pre-filter (+4 dB)
    f0 = 1681.974450955533
    G = 3.999843853973347
    Q = 0.7071752369554196
    K = math.tan(math.pi * f0 / sr)
    Vh = 10.0 ** (G / 20.0)
    Vb = Vh ** 0.4996667741545416
    a0 = 1.0 + K / Q + K * K
    b1 = np.array([(Vh + Vb * K / Q + K * K) / a0, 2.0 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0])
    a1 = np.array([1.0, 2.0 * (K * K - 1.0) / a0, (1.0 - K / Q + K * K) / a0])

    # Stage 2: RLB high-pass weighting (~38 Hz)
    f0_2 = 38.13547087602444
    Q_2 = 0.5003270373238773
    K_2 = math.tan(math.pi * f0_2 / sr)
    a0_2 = 1.0 + K_2 / Q_2 + K_2 * K_2
    b2 = np.array([1.0 / a0_2, -2.0 / a0_2, 1.0 / a0_2])
    a2 = np.array([1.0, 2.0 * (K_2 * K_2 - 1.0) / a0_2, (1.0 - K_2 / Q_2 + K_2 * K_2) / a0_2])

    y = lfilter(b1, a1, x, axis=0)
    y = lfilter(b2, a2, y, axis=0)
    return y


def compute_bs1770_lufs(samples: np.ndarray, sr: int = TARGET_SR) -> float:
    """Compute ITU-R BS.1770-4 integrated loudness (LUFS) for mono/stereo float PCM."""
    y = k_weight_audio(samples, sr)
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

    # Channel weights G_i = 1.0 for L/R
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


@functools.lru_cache(maxsize=512)
def _inspect_wav_native_by_sha(file_sha256: str, wav_path_str: str, compute_lufs: bool) -> Dict[str, Any]:
    try:
        with wave.open(wav_path_str, "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            nf = wf.getnframes()
            raw = wf.readframes(nf)

        dur = nf / float(sr) if sr > 0 else 0.0
        if sw == 2:
            pcm_int = np.frombuffer(raw, dtype=np.int16)
            max_abs_int = int(np.max(np.abs(pcm_int.astype(np.int32)))) if pcm_int.size else 0
            samples = pcm_int.astype(np.float64) / 32768.0
            clipped_int = max_abs_int >= 32767
        elif sw == 3:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            signed = (
                b[:, 0].astype(np.int32)
                | (b[:, 1].astype(np.int32) << 8)
                | (b[:, 2].astype(np.int8).astype(np.int32) << 16)
            )
            max_abs_int = int(np.max(np.abs(signed))) if signed.size else 0
            samples = signed.astype(np.float64) / 8388608.0
            clipped_int = max_abs_int >= 8388607
        elif sw == 4:
            pcm_int = np.frombuffer(raw, dtype=np.int32)
            max_abs_int = int(np.max(np.abs(pcm_int.astype(np.int64)))) if pcm_int.size else 0
            samples = pcm_int.astype(np.float64) / 2147483648.0
            clipped_int = max_abs_int >= 2147483647
        elif sw == 1:
            pcm_u8 = np.frombuffer(raw, dtype=np.uint8).astype(np.int32) - 128
            max_abs_int = int(np.max(np.abs(pcm_u8))) if pcm_u8.size else 0
            samples = pcm_u8.astype(np.float64) / 128.0
            clipped_int = max_abs_int >= 127
        else:
            raise ValueError(f"Unsupported WAV sample width: {sw} bytes")

        if ch > 1 and samples.size > 0:
            samples = samples.reshape(-1, ch)
        else:
            samples = samples.reshape(-1, 1)

        peak_lin = float(np.max(np.abs(samples))) if samples.size else 0.0
        sample_peak_dbfs = 20.0 * math.log10(max(1e-9, peak_lin))
        lufs = (compute_bs1770_lufs(samples, sr) if samples.size else float("-inf")) if compute_lufs else float("nan")

        return {
            "path": wav_path_str,
            "error": None,
            "sr": sr,
            "ch": ch,
            "sampwidth": sw,
            "bits_per_sample": sw * 8,
            "nframes": nf,
            "duration_sec": dur,
            "lufs": lufs,
            "sample_peak_dbfs": sample_peak_dbfs,
            "max_abs_int": max_abs_int,
            "clipped_int": clipped_int,
        }
    except (wave.Error, EOFError, OSError, struct.error, ValueError) as exc:
        return {
            "path": wav_path_str,
            "error": f"{type(exc).__name__}: {exc}",
            "sr": 0,
            "ch": 0,
            "sampwidth": 0,
            "bits_per_sample": 0,
            "nframes": 0,
            "duration_sec": 0.0,
            "lufs": float("-inf"),
            "sample_peak_dbfs": 0.0,
            "max_abs_int": 0,
            "clipped_int": False,
        }


def inspect_wav_native(wav_path: Path, compute_lufs: bool = True) -> Dict[str, Any]:
    """Read WAV header & compute duration, BS.1770-4 LUFS, and sample peak via wave+numpy (SHA-256 memoized)."""
    wav_path = Path(wav_path)
    digest = _sha256_file(wav_path)
    res = dict(_inspect_wav_native_by_sha(digest, str(wav_path), compute_lufs))
    res["path"] = str(wav_path)
    return res


def _safe_int(val: Any) -> int:
    try:
        return int(val)
    except (TypeError, ValueError):
        return 0


def _safe_float(val: Any) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


@functools.lru_cache(maxsize=512)
def _probe_audio_ffprobe_by_sha(file_sha256: str, audio_path_str: str) -> Dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-of",
        "json",
        "-show_format",
        "-show_streams",
        audio_path_str,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    data = json.loads(proc.stdout)
    fmt = data.get("format", {})
    streams = [s for s in data.get("streams", []) if s.get("codec_type") == "audio"]
    if not streams:
        raise ValueError(f"No audio stream found in {audio_path_str}")
    s0 = streams[0]
    dur_raw = s0.get("duration") or fmt.get("duration") or 0.0
    stream_br_raw = s0.get("bit_rate")
    fmt_br_raw = fmt.get("bit_rate")
    return {
        "path": audio_path_str,
        "format_name": str(fmt.get("format_name", "")),
        "codec_name": str(s0.get("codec_name", "")),
        "sample_fmt": str(s0.get("sample_fmt", "")),
        "sample_rate": _safe_int(s0.get("sample_rate")),
        "channels": _safe_int(s0.get("channels")),
        "bits_per_sample": _safe_int(s0.get("bits_per_sample")),
        "stream_bit_rate": _safe_int(stream_br_raw),
        "format_bit_rate": _safe_int(fmt_br_raw),
        "duration_sec": _safe_float(dur_raw),
    }


def probe_audio_ffprobe(audio_path: Path) -> Dict[str, Any]:
    """Run ffprobe JSON probe (SHA-256 memoized) and return normalized metadata."""
    audio_path = Path(audio_path)
    digest = _sha256_file(audio_path)
    res = dict(_probe_audio_ffprobe_by_sha(digest, str(audio_path)))
    res["path"] = str(audio_path)
    return res


@functools.lru_cache(maxsize=512)
def _measure_ebur128_ffmpeg_by_sha(file_sha256: str, audio_path_str: str) -> Dict[str, Any]:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        audio_path_str,
        "-af",
        "ebur128=peak=sample",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    stderr = proc.stderr
    m_i = re.search(r"Integrated loudness:\s+I:\s+([-\d.inf]+)\s+LUFS", stderr, re.IGNORECASE)
    m_p = re.search(r"Sample peak:\s+Peak:\s+([-\d.inf]+)\s+dBFS", stderr, re.IGNORECASE)
    if not m_i or not m_p:
        raise RuntimeError(f"Failed to parse ffmpeg ebur128 output for {audio_path_str}")

    def _parse_f(raw: str) -> float:
        low = raw.lower()
        if "inf" in low:
            return float("-inf") if low.startswith("-") else float("inf")
        return float(raw)

    return {
        "path": audio_path_str,
        "lufs": _parse_f(m_i.group(1)),
        "sample_peak_dbfs": _parse_f(m_p.group(1)),
    }


def measure_ebur128_ffmpeg(audio_path: Path) -> Dict[str, Any]:
    """Measure integrated LUFS and sample peak using ffmpeg ebur128=peak=sample (SHA-256 memoized)."""
    audio_path = Path(audio_path)
    digest = _sha256_file(audio_path)
    res = dict(_measure_ebur128_ffmpeg_by_sha(digest, str(audio_path)))
    res["path"] = str(audio_path)
    return res


# ---------------------------------------------------------------------------
# Feature 1: Legacy Purge & DB14-DB17 Isolation
# ---------------------------------------------------------------------------


def validate_legacy_purge(base_dir: Path, target_dir: Path) -> ValidationResult:
    errors: List[str] = []
    found_forbidden: List[str] = []

    for db in LEGACY_DIRS:
        db_dir = Path(base_dir) / db
        if not db_dir.exists():
            errors.append(f"Missing legacy directory: {db_dir}")
            continue
        for pat in LEGACY_FORBIDDEN_WAV_GLOBS:
            for match in sorted(db_dir.rglob(pat)):
                found_forbidden.append(str(match))
                errors.append(f"Legacy cut WAV still present: {match}")
        for wav in sorted(db_dir.rglob("*.wav")):
            if str(wav) not in found_forbidden:
                found_forbidden.append(str(wav))
                errors.append(f"Unexpected WAV in {db}: {wav.name}")

    data_dir = Path(target_dir) / "data"
    if data_dir.exists():
        for pat in LEGACY_FORBIDDEN_WAV_GLOBS:
            for match in sorted(data_dir.rglob(pat)):
                found_forbidden.append(str(match))
                errors.append(f"Legacy cut WAV leaked into dataset data/: {match.name}")
        for p in sorted(data_dir.iterdir()):
            if p.name.upper().startswith(("DB14", "DB15", "DB16", "DB17")):
                found_forbidden.append(str(p))
                errors.append(f"Legacy DB14-17 prefix file in dataset data/: {p.name}")

    return ValidationResult(
        passed=len(errors) == 0,
        details=errors,
        metrics={"forbidden_count": len(found_forbidden), "forbidden_files": found_forbidden},
    )


def validate_legacy_isolation(base_dir: Path) -> ValidationResult:
    errors: List[str] = []
    present = 0
    for db, expected_files in LEGACY_PRESERVED_FILES.items():
        db_dir = Path(base_dir) / db
        if not db_dir.exists():
            errors.append(f"Missing legacy directory: {db}")
            continue
        for fname in expected_files:
            fpath = db_dir / fname
            if not fpath.is_file():
                errors.append(f"Missing preserved raw file: {db}/{fname}")
            elif fpath.stat().st_size <= 0:
                errors.append(f"Empty preserved raw file: {db}/{fname}")
            else:
                present += 1

    return ValidationResult(
        passed=len(errors) == 0,
        details=errors,
        metrics={"preserved_count": present},
    )


def _load_records(target_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    json_path = Path(target_dir) / "metadata.json"
    csv_path = Path(target_dir) / "metadata.csv"
    json_records = json.loads(json_path.read_text(encoding="utf-8")) if json_path.is_file() else []
    csv_rows: List[Dict[str, str]] = []
    if csv_path.is_file():
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            csv_rows = list(csv.DictReader(f))
    return json_records, csv_rows


def validate_no_db14_17_provenance(
    target_dir: Path,
    base_dir: Optional[Path] = None,
    check_audio_sha256: bool = False,
) -> ValidationResult:
    errors: List[str] = []
    json_records, csv_rows = _load_records(target_dir)

    def _scan_record(rec: Dict[str, Any], origin: str) -> None:
        rid = str(rec.get("id", "<unknown>"))
        fields_to_check = ("id", "source", "source_url", "source_title", "card_name")
        combined = " ".join(str(rec.get(k, "")) for k in fields_to_check)
        low = combined.lower()
        folded = _strip_accents(combined)

        for db in ("db14", "db15", "db16", "db17"):
            if re.search(rf"\b{db}\b", low):
                errors.append(f"{origin} {rid} references legacy {db.upper()}")
        for mp3_name in LEGACY_SOURCE_MP3_NAMES:
            if mp3_name in low:
                errors.append(f"{origin} {rid} references legacy file {mp3_name}")
        for title in LEGACY_SOURCE_TITLES:
            if title in low or title in folded:
                errors.append(f"{origin} {rid} references legacy title '{title}'")

    for r in json_records:
        _scan_record(r, "metadata.json")
    for r in csv_rows:
        _scan_record(r, "metadata.csv")

    sha_collisions = 0
    if check_audio_sha256 and base_dir is not None:
        db_hashes: Set[str] = set()
        for db in LEGACY_DIRS:
            db_dir = Path(base_dir) / db
            if db_dir.exists():
                for mp3 in db_dir.glob("*.mp3"):
                    db_hashes.add(_sha256_file(mp3))
        data_dir = Path(target_dir) / "data"
        if db_hashes and data_dir.exists():
            for f in sorted(data_dir.glob("BC_*.*")):
                if f.suffix in (".mp3", ".wav") and _sha256_file(f) in db_hashes:
                    sha_collisions += 1
                    errors.append(f"SHA-256 collision with DB14-17 raw mp3: {f.name}")

    return ValidationResult(
        passed=len(errors) == 0,
        details=errors,
        metrics={"checked_json": len(json_records), "checked_csv": len(csv_rows), "sha_collisions": sha_collisions},
    )


# ---------------------------------------------------------------------------
# Feature 2: Workspace Hygiene, Contiguity & Runtime Tooling
# ---------------------------------------------------------------------------


def validate_workspace_hygiene(base_dir: Path, target_dir: Path, zip_path: Path) -> ValidationResult:
    errors: List[str] = []
    target_dir = Path(target_dir)
    zip_path = Path(zip_path)
    base_dir = Path(base_dir)

    if not target_dir.is_dir():
        errors.append(f"Missing target dataset dir: {target_dir}")
        return ValidationResult(passed=False, details=errors)

    data_dir = target_dir / "data"
    if not data_dir.is_dir():
        errors.append(f"Missing data dir: {data_dir}")
    if not (target_dir / "metadata.csv").is_file():
        errors.append("Missing metadata.csv")
    if not (target_dir / "metadata.json").is_file():
        errors.append("Missing metadata.json")

    target_colab_zip = target_dir / COLAB_ZIP_NAME
    for p in sorted(target_dir.rglob("*")):
        name = p.name
        if p.is_file() and p.resolve() == target_colab_zip.resolve():
            if p.stat().st_size <= 0:
                errors.append(f"Empty {COLAB_ZIP_NAME} inside {target_dir}")
            elif zip_path.is_file() and _sha256_file(p) != _sha256_file(zip_path):
                errors.append(
                    f"Stale/mismatched {COLAB_ZIP_NAME} inside {target_dir}: SHA-256 differs from {zip_path}"
                )
            continue
        if name in FORBIDDEN_TEMP_NAMES or name.lower().endswith(FORBIDDEN_TEMP_EXTS):
            errors.append(f"Forbidden temp/nested artifact in dataset dir: {p.relative_to(target_dir)}")
        if name == "_raw_sources":
            errors.append("_raw_sources must not reside inside dataset_baichoi/")

    if not zip_path.is_file() or zip_path.stat().st_size <= 0:
        errors.append(f"Missing or empty zip archive at {zip_path}")
    elif zip_path.resolve().parent == target_dir.resolve():
        errors.append(f"ZIP archive must be at project root, not inside {target_dir}")

    return ValidationResult(passed=len(errors) == 0, details=errors)


def validate_data_dir_clean(target_dir: Path) -> ValidationResult:
    errors: List[str] = []
    data_dir = Path(target_dir) / "data"
    if not data_dir.is_dir():
        return ValidationResult(passed=False, details=[f"Missing data dir: {data_dir}"])

    valid_re = re.compile(r"^BC_\d{4}(?:\.wav|\.mp3|_prompt\.txt|_lyrics\.txt)$")
    file_count = 0
    for p in sorted(data_dir.iterdir()):
        if p.is_dir():
            errors.append(f"Unexpected subdirectory inside data/: {p.name}")
            continue
        file_count += 1
        if not valid_re.match(p.name):
            errors.append(f"Unexpected or malformed file inside data/: {p.name}")

    return ValidationResult(passed=len(errors) == 0, details=errors, metrics={"file_count": file_count})


def validate_id_contiguity(target_dir: Path) -> ValidationResult:
    errors: List[str] = []
    data_dir = Path(target_dir) / "data"
    if not data_dir.is_dir():
        return ValidationResult(passed=False, details=[f"Missing data dir: {data_dir}"])

    wavs = sorted(data_dir.glob("BC_*.wav"))
    stems = [p.stem for p in wavs]
    if not stems:
        return ValidationResult(passed=False, details=["No BC_*.wav files found in data/"])

    bad_stems = [s for s in stems if not re.match(r"^BC_\d{4}$", s)]
    if bad_stems:
        errors.append(f"Malformed BC IDs: {bad_stems}")

    nums = sorted(int(s.split("_")[1]) for s in stems if re.match(r"^BC_\d{4}$", s))
    expected = list(range(1, len(nums) + 1))
    if nums != expected:
        missing = sorted(set(range(1, max(nums) + 1)) - set(nums))
        missing_ids = [f"BC_{m:04d}" for m in missing]
        errors.append(f"Non-contiguous BC IDs (expected BC_0001..BC_{len(nums):04d}; missing {missing_ids})")

    return ValidationResult(passed=len(errors) == 0, details=errors, metrics={"count": len(stems), "ids": stems})


def validate_non_empty_dataset(target_dir: Path) -> ValidationResult:
    errors: List[str] = []
    data_dir = Path(target_dir) / "data"
    wavs = list(data_dir.glob("BC_*.wav")) if data_dir.is_dir() else []
    mp3s = list(data_dir.glob("BC_*.mp3")) if data_dir.is_dir() else []
    json_records, csv_rows = _load_records(target_dir)

    if len(wavs) == 0:
        errors.append("Dataset has 0 WAV samples")
    if len(mp3s) == 0:
        errors.append("Dataset has 0 MP3 samples")
    if len(json_records) == 0:
        errors.append("metadata.json is empty")
    if len(csv_rows) == 0:
        errors.append("metadata.csv is empty")

    return ValidationResult(passed=len(errors) == 0, details=errors, metrics={"wav_count": len(wavs)})


def validate_runtime_tooling() -> ValidationResult:
    errors: List[str] = []
    versions: Dict[str, str] = {}

    for mod in ("wave", "json", "csv", "zipfile", "unicodedata", "numpy", "scipy"):
        try:
            m = importlib.import_module(mod)
            versions[mod] = str(getattr(m, "__version__", "stdlib"))
        except Exception as exc:
            errors.append(f"Failed to import {mod}: {exc}")

    for tool in ("ffmpeg", "ffprobe"):
        try:
            proc = subprocess.run([tool, "-version"], capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
            versions[tool] = proc.stdout.splitlines()[0] if proc.stdout else "ok"
        except Exception as exc:
            errors.append(f"CLI tool {tool} unavailable: {exc}")

    return ValidationResult(passed=len(errors) == 0, details=errors, metrics=versions)


# ---------------------------------------------------------------------------
# Feature 3: Public Source Discovery & Provenance
# ---------------------------------------------------------------------------


def _matches_excluded_pattern(text: str) -> Optional[str]:
    low = text.lower()
    folded = _strip_accents(text)
    for pat in EXCLUDED_SOURCE_PATTERNS:
        if pat in low or pat in folded:
            return pat
    for rx in EXCLUDED_WORD_REGEXES:
        if re.search(rx, low) or re.search(rx, folded):
            return rx
    return None


def validate_source_manifest(raw_sources_dir: Path) -> ValidationResult:
    manifest_path = Path(raw_sources_dir) / "source_manifest.json"
    if not manifest_path.is_file():
        return ValidationResult(passed=False, details=[f"Missing source_manifest.json: {manifest_path}"])

    errors: List[str] = []
    try:
        items = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return ValidationResult(passed=False, details=[f"Invalid JSON in source_manifest.json: {exc}"])

    if not isinstance(items, list) or len(items) == 0:
        return ValidationResult(passed=False, details=["source_manifest.json must be a non-empty JSON list"])

    for idx, item in enumerate(items):
        sid = str(item.get("source_id", f"idx_{idx}"))
        url = str(item.get("source_url", ""))
        title = str(item.get("source_title", ""))
        platform = str(item.get("platform", ""))
        dur = item.get("duration_sec", 0)
        if not sid:
            errors.append(f"Entry {idx} missing source_id")
        if not re.match(r"^https?://\S+", url):
            errors.append(f"{sid}: invalid source_url '{url}'")
        if len(title.strip()) < 3:
            errors.append(f"{sid}: missing/short source_title")
        if platform not in ALLOWED_PLATFORMS:
            errors.append(f"{sid}: invalid platform '{platform}'")
        if not isinstance(dur, (int, float)) or dur <= 0:
            errors.append(f"{sid}: duration_sec must be > 0 (got {dur})")
        if item.get("authenticity_verified") is not True:
            errors.append(f"{sid}: authenticity_verified must be True")
        if item.get("is_excluded_ai_or_pop") is not False:
            errors.append(f"{sid}: is_excluded_ai_or_pop must be False")
        bad_pat = _matches_excluded_pattern(f"{url} {title} {item.get('channel_or_portal', '')}")
        if bad_pat:
            errors.append(f"{sid}: matched excluded pattern '{bad_pat}'")

    return ValidationResult(passed=len(errors) == 0, details=errors, metrics={"source_count": len(items)})


def validate_segments_manifest(raw_sources_dir: Path) -> ValidationResult:
    seg_path = Path(raw_sources_dir) / "segments_manifest.json"
    if not seg_path.is_file():
        return ValidationResult(passed=False, details=[f"Missing segments_manifest.json: {seg_path}"])

    errors: List[str] = []
    try:
        items = json.loads(seg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return ValidationResult(passed=False, details=[f"Invalid JSON in segments_manifest.json: {exc}"])

    if not isinstance(items, list) or len(items) == 0:
        return ValidationResult(passed=False, details=["segments_manifest.json must be a non-empty JSON list"])

    for idx, item in enumerate(items):
        sid = str(item.get("id", f"idx_{idx}"))
        st = item.get("start_sec", item.get("segment_start_sec"))
        en = item.get("end_sec", item.get("segment_end_sec"))
        if not isinstance(st, (int, float)) or isinstance(st, bool) or not isinstance(en, (int, float)) or isinstance(en, bool):
            errors.append(f"{sid}: missing numeric start_sec/end_sec")
            continue
        if st < 0.0 or en <= st:
            errors.append(f"{sid}: invalid segment span [{st}, {en}]")
        span = en - st
        if span < MIN_DUR_SEC - 0.25 or span > MAX_DUR_SEC + 0.25:
            errors.append(f"{sid}: segment span {span:.2f}s outside [15.0, 60.0]s (±0.25s)")
        dur_val = item.get("duration", item.get("duration_sec"))
        if isinstance(dur_val, (int, float)) and not isinstance(dur_val, bool):
            if abs(float(dur_val) - span) > 0.35:
                errors.append(f"{sid}: segment duration {dur_val} differs from span {span:.2f}s")
        for hint_key in ("card_name_hint", "card_name", "pho_hint", "pho"):
            h_val = item.get(hint_key)
            if isinstance(h_val, str) and h_val and not _is_nfc(h_val):
                errors.append(f"{sid}: {hint_key} is not Unicode NFC")
        bad_pat = _matches_excluded_pattern(f"{item.get('source_url', '')} {item.get('source_title', '')}")
        if bad_pat:
            errors.append(f"{sid}: segment matched excluded pattern '{bad_pat}'")

    return ValidationResult(passed=len(errors) == 0, details=errors, metrics={"segment_count": len(items)})


def validate_provenance(target_dir: Path, raw_sources_dir: Optional[Path] = None) -> ValidationResult:
    errors: List[str] = []
    json_records, _ = _load_records(target_dir)
    if not json_records:
        return ValidationResult(passed=False, details=["metadata.json is missing or empty"])

    source_by_url: Dict[str, Dict[str, Any]] = {}
    has_source_manifest = False
    if raw_sources_dir is not None:
        sm_path = Path(raw_sources_dir) / "source_manifest.json"
        if sm_path.is_file():
            has_source_manifest = True
            sm_items = json.loads(sm_path.read_text(encoding="utf-8"))
            for item in sm_items:
                source_by_url[str(item.get("source_url", ""))] = item

    for rec in json_records:
        rid = str(rec.get("id", "<unknown>"))
        url = str(rec.get("source_url", "")).strip()
        title = str(rec.get("source_title", "")).strip()
        card_name = str(rec.get("card_name", "")).strip()
        form = str(rec.get("form", "")).strip()
        src = str(rec.get("source", "")).strip()

        if not url:
            errors.append(f"{rid}: missing source_url")
        elif not re.match(r"^https?://\S+", url):
            errors.append(f"{rid}: source_url must be http(s) URL (got '{url}')")

        if len(title) < 5:
            errors.append(f"{rid}: missing or too short source_title ('{title}')")

        if not card_name or card_name.lower() in DISALLOWED_PLACEHOLDER_LABELS:
            errors.append(f"{rid}: invalid or placeholder card_name ('{card_name}')")
        elif not _is_nfc(card_name):
            errors.append(f"{rid}: card_name is not Unicode NFC")

        if form not in ALLOWED_FORM_ENUMS or form in DISALLOWED_PLACEHOLDER_LABELS:
            errors.append(f"{rid}: invalid form '{form}'")

        bad_pat = _matches_excluded_pattern(f"{url} {title} {src}")
        if bad_pat:
            errors.append(f"{rid}: matched blocklisted source pattern '{bad_pat}'")

        if has_source_manifest and url:
            if url not in source_by_url:
                errors.append(f"{rid}: source_url '{url}' not found in source_manifest.json")
            else:
                src_entry = source_by_url[url]
                if src_entry.get("is_excluded_ai_or_pop") is True:
                    errors.append(f"{rid}: references source_manifest entry with is_excluded_ai_or_pop=True")
                if src_entry.get("authenticity_verified") is not True:
                    errors.append(f"{rid}: references source_manifest entry with authenticity_verified!=True")

    return ValidationResult(passed=len(errors) == 0, details=errors, metrics={"record_count": len(json_records)})


# ---------------------------------------------------------------------------
# Feature 4: Zero-Bleed & Duration
# ---------------------------------------------------------------------------


def validate_wav_duration_file(wav_path: Path) -> ValidationResult:
    wav_path = Path(wav_path)
    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            nf = wf.getnframes()
        dur = nf / float(sr) if sr > 0 else 0.0
    except (wave.Error, EOFError, OSError, struct.error, ValueError) as exc:
        return ValidationResult(
            passed=False,
            details=[f"{wav_path.name}: unreadable WAV ({type(exc).__name__}: {exc})"],
            metrics={"duration_sec": 0.0},
        )
    passed = MIN_DUR_SEC <= dur <= MAX_DUR_SEC
    details = [] if passed else [f"{wav_path.name}: duration {dur:.4f}s outside [{MIN_DUR_SEC}, {MAX_DUR_SEC}]s"]
    return ValidationResult(passed=passed, details=details, metrics={"duration_sec": dur})


def validate_durations(target_dir: Path) -> ValidationResult:
    errors: List[str] = []
    data_dir = Path(target_dir) / "data"
    wavs = sorted(data_dir.glob("BC_*.wav"))
    mp3s = sorted(data_dir.glob("BC_*.mp3"))
    if not wavs or not mp3s:
        return ValidationResult(passed=False, details=["Missing WAV or MP3 files in data/"])

    wav_durs: Dict[str, float] = {}
    for w in wavs:
        res = validate_wav_duration_file(w)
        wav_durs[w.stem] = res.metrics["duration_sec"]
        if not res.passed:
            errors.extend(res.details)

    def _safe_probe(p: Path) -> Tuple[Path, Optional[Dict[str, Any]], Optional[str]]:
        try:
            return p, probe_audio_ffprobe(p), None
        except Exception as exc:
            return p, None, f"{p.name}: ffprobe failed ({type(exc).__name__}: {exc})"

    mp3_durs: Dict[str, float] = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        probes = list(ex.map(_safe_probe, mp3s))
    for p_path, info, err in probes:
        if err is not None or info is None:
            errors.append(err or f"{p_path.name}: ffprobe failed")
            continue
        dur = info["duration_sec"]
        mp3_durs[p_path.stem] = dur
        if not (MIN_DUR_SEC <= dur <= MAX_DUR_SEC):
            errors.append(f"{p_path.name}: MP3 duration {dur:.4f}s outside [{MIN_DUR_SEC}, {MAX_DUR_SEC}]s")

    return ValidationResult(
        passed=len(errors) == 0,
        details=errors,
        metrics={"wav_durations": wav_durs, "mp3_durations": mp3_durs},
    )


def validate_zero_bleed_boundaries(target_dir: Path) -> ValidationResult:
    errors: List[str] = []
    data_dir = Path(target_dir) / "data"
    wavs = sorted(data_dir.glob("BC_*.wav"))
    if not wavs:
        return ValidationResult(passed=False, details=["No BC_*.wav files found for Zero-Bleed scan"])

    scans = [scan_boundary(w, sample_id=w.stem) for w in wavs]
    fail_scans = [s for s in scans if s.overall_verdict == "FAIL"]
    warn_scans = [s for s in scans if s.overall_verdict == "WARN"]
    for s in fail_scans:
        errors.append(f"{s.id}: Zero-Bleed FAIL ({s.overall_code}: {'; '.join(s.reasons)})")

    return ValidationResult(
        passed=len(fail_scans) == 0,
        details=errors,
        metrics={
            "total": len(scans),
            "fail_count": len(fail_scans),
            "warn_count": len(warn_scans),
            "pass_count": len(scans) - len(fail_scans) - len(warn_scans),
            "scans": [s.to_dict() for s in scans],
        },
    )


# ---------------------------------------------------------------------------
# Feature 5: Dual Audio Format Normalization
# ---------------------------------------------------------------------------


def validate_audio_format(target_dir: Path, check_ffprobe_wav: bool = True) -> ValidationResult:
    errors: List[str] = []
    data_dir = Path(target_dir) / "data"
    wavs = sorted(data_dir.glob("BC_*.wav"))
    mp3s = sorted(data_dir.glob("BC_*.mp3"))
    if not wavs and not mp3s:
        return ValidationResult(passed=False, details=["No audio files found in data/"])

    for w in wavs:
        try:
            with wave.open(str(w), "rb") as wf:
                sr = wf.getframerate()
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
        except (wave.Error, EOFError, OSError, struct.error, ValueError) as exc:
            errors.append(f"{w.name}: unreadable or unsupported WAV header ({type(exc).__name__}: {exc})")
            continue
        if sr != TARGET_SR:
            errors.append(f"{w.name}: WAV sample rate {sr} != {TARGET_SR}")
        if ch != TARGET_CH:
            errors.append(f"{w.name}: WAV channels {ch} != {TARGET_CH}")
        if sw != TARGET_WAV_SAMPWIDTH:
            errors.append(f"{w.name}: WAV sample width {sw*8}-bit != {TARGET_WAV_BITS}-bit PCM")

    def _safe_probe_fmt(p: Path) -> Tuple[Path, Optional[Dict[str, Any]], Optional[str]]:
        try:
            return p, probe_audio_ffprobe(p), None
        except Exception as exc:
            return p, None, f"{p.name}: ffprobe failed ({type(exc).__name__}: {exc})"

    if check_ffprobe_wav and wavs:
        with ThreadPoolExecutor(max_workers=4) as ex:
            w_probes = list(ex.map(_safe_probe_fmt, wavs))
        for w, info, err in w_probes:
            if err is not None or info is None:
                errors.append(err or f"{w.name}: ffprobe failed")
                continue
            if info["codec_name"] != "pcm_s16le":
                errors.append(f"{w.name}: ffprobe codec_name '{info['codec_name']}' != 'pcm_s16le'")
            if info["sample_rate"] != TARGET_SR:
                errors.append(f"{w.name}: ffprobe sample_rate {info['sample_rate']} != {TARGET_SR}")
            if info["channels"] != TARGET_CH:
                errors.append(f"{w.name}: ffprobe channels {info['channels']} != {TARGET_CH}")
            if info["bits_per_sample"] != TARGET_WAV_BITS:
                errors.append(f"{w.name}: ffprobe bits_per_sample {info['bits_per_sample']} != {TARGET_WAV_BITS}")

    if mp3s:
        with ThreadPoolExecutor(max_workers=4) as ex:
            mp3_probes = list(ex.map(_safe_probe_fmt, mp3s))
        for m, info, err in mp3_probes:
            if err is not None or info is None:
                errors.append(err or f"{m.name}: ffprobe failed")
                continue
            if info["codec_name"] != "mp3":
                errors.append(f"{m.name}: codec_name '{info['codec_name']}' != 'mp3'")
            if info["sample_rate"] != TARGET_SR:
                errors.append(f"{m.name}: MP3 sample_rate {info['sample_rate']} != {TARGET_SR}")
            if info["channels"] != TARGET_CH:
                errors.append(f"{m.name}: MP3 channels {info['channels']} != {TARGET_CH}")
            br = info["stream_bit_rate"]
            if not (TARGET_MP3_BITRATE_MIN <= br <= TARGET_MP3_BITRATE_MAX):
                errors.append(
                    f"{m.name}: MP3 streams[0].bit_rate={br} bps outside 320 kbps [{TARGET_MP3_BITRATE_MIN}, {TARGET_MP3_BITRATE_MAX}]"
                )

    return ValidationResult(
        passed=len(errors) == 0,
        details=errors,
        metrics={"wav_count": len(wavs), "mp3_count": len(mp3s)},
    )


def validate_quad_completeness(target_dir: Path) -> ValidationResult:
    errors: List[str] = []
    data_dir = Path(target_dir) / "data"
    if not data_dir.is_dir():
        return ValidationResult(passed=False, details=[f"Missing data dir: {data_dir}"])

    wav_stems = {p.stem for p in data_dir.glob("BC_*.wav")}
    mp3_stems = {p.stem for p in data_dir.glob("BC_*.mp3")}
    prompt_stems = {p.name.replace("_prompt.txt", "") for p in data_dir.glob("BC_*_prompt.txt")}
    lyrics_stems = {p.name.replace("_lyrics.txt", "") for p in data_dir.glob("BC_*_lyrics.txt")}

    all_stems = sorted(wav_stems | mp3_stems | prompt_stems | lyrics_stems)
    if not all_stems:
        return ValidationResult(passed=False, details=["No BC_* quad files found in data/"])

    for sid in all_stems:
        for label, sset, fname in (
            (".wav", wav_stems, f"{sid}.wav"),
            (".mp3", mp3_stems, f"{sid}.mp3"),
            ("_prompt.txt", prompt_stems, f"{sid}_prompt.txt"),
            ("_lyrics.txt", lyrics_stems, f"{sid}_lyrics.txt"),
        ):
            if sid not in sset:
                errors.append(f"{sid}: missing {label} sibling ({fname})")
            elif (data_dir / fname).stat().st_size <= 0:
                errors.append(f"{sid}: empty {fname}")

    return ValidationResult(
        passed=len(errors) == 0,
        details=errors,
        metrics={"ids": all_stems, "count": len(all_stems)},
    )


# ---------------------------------------------------------------------------
# Feature 6: EBU R128 Loudness & Anti-Clipping
# ---------------------------------------------------------------------------


def validate_loudness(
    target_dir: Path,
    check_wav: bool = True,
    check_mp3: bool = True,
    check_mean: bool = True,
) -> ValidationResult:
    errors: List[str] = []
    data_dir = Path(target_dir) / "data"
    wavs = sorted(data_dir.glob("BC_*.wav"))
    mp3s = sorted(data_dir.glob("BC_*.mp3"))

    wav_lufs: Dict[str, float] = {}
    mp3_lufs: Dict[str, float] = {}

    if check_wav:
        if not wavs:
            errors.append("No BC_*.wav files found for loudness check")
        for w in wavs:
            info = inspect_wav_native(w)
            if info.get("error"):
                errors.append(f"{w.name}: unreadable WAV ({info['error']})")
                wav_lufs[w.stem] = float("-inf")
                continue
            val = info["lufs"]
            wav_lufs[w.stem] = val
            if not math.isfinite(val) or not (MIN_LUFS <= val <= MAX_LUFS):
                errors.append(f"{w.name}: WAV loudness {val:.2f} LUFS outside [{MIN_LUFS}, {MAX_LUFS}]")
        if check_mean and wav_lufs:
            finite_vals = [v for v in wav_lufs.values() if math.isfinite(v)]
            mean_val = sum(finite_vals) / len(finite_vals) if finite_vals else float("-inf")
            if not math.isfinite(mean_val) or abs(mean_val - TARGET_LUFS) > MEAN_LUFS_TOLERANCE:
                errors.append(
                    f"Dataset mean WAV loudness {mean_val:.2f} LUFS outside {TARGET_LUFS} ± {MEAN_LUFS_TOLERANCE} LU"
                )

    def _safe_ebur(p: Path) -> Tuple[Path, Optional[Dict[str, Any]], Optional[str]]:
        try:
            return p, measure_ebur128_ffmpeg(p), None
        except Exception as exc:
            return p, None, f"{p.name}: ffmpeg ebur128 failed ({type(exc).__name__}: {exc})"

    if check_mp3:
        if not mp3s:
            errors.append("No BC_*.mp3 files found for loudness check")
        else:
            with ThreadPoolExecutor(max_workers=4) as ex:
                results = list(ex.map(_safe_ebur, mp3s))
            for m, res, err in results:
                if err is not None or res is None:
                    errors.append(err or f"{m.name}: ffmpeg ebur128 failed")
                    continue
                val = res["lufs"]
                mp3_lufs[m.stem] = val
                if not math.isfinite(val) or not (MIN_LUFS <= val <= MAX_LUFS):
                    errors.append(f"{m.name}: MP3 loudness {val:.2f} LUFS outside [{MIN_LUFS}, {MAX_LUFS}]")

    return ValidationResult(
        passed=len(errors) == 0,
        details=errors,
        metrics={"wav_lufs": wav_lufs, "mp3_lufs": mp3_lufs},
    )


def validate_peak(target_dir: Path, check_wav: bool = True, check_mp3: bool = True) -> ValidationResult:
    errors: List[str] = []
    data_dir = Path(target_dir) / "data"
    wavs = sorted(data_dir.glob("BC_*.wav"))
    mp3s = sorted(data_dir.glob("BC_*.mp3"))
    wav_peaks: Dict[str, float] = {}
    mp3_peaks: Dict[str, float] = {}

    if check_wav:
        for w in wavs:
            info = inspect_wav_native(w, compute_lufs=False)
            if info.get("error"):
                errors.append(f"{w.name}: unreadable WAV ({info['error']})")
                wav_peaks[w.stem] = 0.0
                continue
            pk = info["sample_peak_dbfs"]
            wav_peaks[w.stem] = pk
            if pk >= MAX_PEAK_DBFS or info["clipped_int"]:
                errors.append(f"{w.name}: WAV clipped (peak={pk:.2f} dBFS, max_int={info['max_abs_int']})")

    def _safe_ebur_pk(p: Path) -> Tuple[Path, Optional[Dict[str, Any]], Optional[str]]:
        try:
            return p, measure_ebur128_ffmpeg(p), None
        except Exception as exc:
            return p, None, f"{p.name}: ffmpeg ebur128 failed ({type(exc).__name__}: {exc})"

    if check_mp3 and mp3s:
        with ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(_safe_ebur_pk, mp3s))
        for m, res, err in results:
            if err is not None or res is None:
                errors.append(err or f"{m.name}: ffmpeg ebur128 failed")
                continue
            pk = res["sample_peak_dbfs"]
            mp3_peaks[m.stem] = pk
            if pk >= MAX_PEAK_DBFS:
                errors.append(f"{m.name}: MP3 clipped (sample peak={pk:.2f} dBFS >= {MAX_PEAK_DBFS:.1f})")

    return ValidationResult(
        passed=len(errors) == 0,
        details=errors,
        metrics={"wav_peaks": wav_peaks, "mp3_peaks": mp3_peaks},
    )


# ---------------------------------------------------------------------------
# Feature 7: NFC Vietnamese Lyrics & Card Structure Tags
# ---------------------------------------------------------------------------


def validate_lyrics_text(text: str, label: str = "lyrics") -> ValidationResult:
    errors: List[str] = []
    if "\ufffd" in text:
        errors.append(f"{label}: contains UTF-8 replacement character \\ufffd")
    if not text.strip():
        return ValidationResult(passed=False, details=[f"{label}: lyrics text is empty"])

    if not _is_nfc(text):
        errors.append(f"{label}: lyrics text is not Unicode NFC normalized")

    if ".." in text:
        errors.append(f"{label}: contains disallowed ellipsis '..'")
    if "[]" in text:
        errors.append(f"{label}: contains empty tag '[]'")
    if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", text):
        errors.append(f"{label}: contains disallowed control characters")
    if re.search(r"\[\d+:\d+\]", text):
        errors.append(f"{label}: contains raw timestamp tag")

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 4:
        errors.append(f"{label}: expected >= 4 non-empty lines ([intro]/[verse]/[outro] + content), got {len(lines)}")

    tag_positions: Dict[str, int] = {}
    tag_counts: Dict[str, int] = {}
    sections: Dict[str, List[str]] = {}
    current_tag: Optional[str] = None
    seen_outro = False

    for idx, ln in enumerate(lines):
        if ln.startswith("[") or ln.endswith("]"):
            if ln not in ALLOWED_LYRICS_TAGS:
                errors.append(f"{label}: invalid structure tag line '{ln}'")
            else:
                if seen_outro:
                    errors.append(f"{label}: disallowed structure tag '{ln}' after [outro]")
                tag_counts[ln] = tag_counts.get(ln, 0) + 1
                if ln in REQUIRED_LYRICS_TAGS and tag_counts[ln] > 1:
                    errors.append(f"{label}: duplicate required structure tag '{ln}'")
                tag_positions.setdefault(ln, idx)
                current_tag = ln
                sections.setdefault(ln, [])
                if ln == "[outro]":
                    seen_outro = True
        else:
            if re.search(r"\b\d+\b", ln) or re.search(r"\d", ln):
                errors.append(f"{label}: unexpanded digit(s) found in lyric line '{ln}'")
            if current_tag is not None:
                sections.setdefault(current_tag, []).append(ln)

    for req_tag in REQUIRED_LYRICS_TAGS:
        if req_tag not in tag_positions:
            errors.append(f"{label}: missing required structure tag {req_tag}")

    if all(t in tag_positions for t in REQUIRED_LYRICS_TAGS):
        if not (tag_positions["[intro]"] < tag_positions["[verse]"] < tag_positions["[outro]"]):
            errors.append(
                f"{label}: tags out of chronological order ([intro]@{tag_positions['[intro]']}, "
                f"[verse]@{tag_positions['[verse]']}, [outro]@{tag_positions['[outro]']})"
            )

    for req_tag in REQUIRED_LYRICS_TAGS:
        if req_tag in sections and len(sections[req_tag]) == 0:
            errors.append(f"{label}: {req_tag} section has no lyric/cue lines")

    return ValidationResult(passed=len(errors) == 0, details=errors, metrics={"line_count": len(lines)})


def validate_lyrics(target_dir: Path) -> ValidationResult:
    errors: List[str] = []
    data_dir = Path(target_dir) / "data"
    files = sorted(data_dir.glob("BC_*_lyrics.txt"))
    if not files:
        return ValidationResult(passed=False, details=["No BC_*_lyrics.txt files found"])

    for p in files:
        try:
            raw = p.read_bytes()
            if raw.startswith(b"\xef\xbb\xbf"):
                errors.append(f"{p.name}: unexpected UTF-8 BOM in lyrics txt")
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            errors.append(f"{p.name}: invalid UTF-8: {exc}")
            continue
        res = validate_lyrics_text(text, label=p.name)
        if not res.passed:
            errors.extend(res.details)

    return ValidationResult(passed=len(errors) == 0, details=errors, metrics={"count": len(files)})


# ---------------------------------------------------------------------------
# Feature 8: ACE-Step Prompt Tags & convert2hf_dataset.py Contract
# ---------------------------------------------------------------------------


def validate_prompt_text(text: str, label: str = "prompt") -> ValidationResult:
    errors: List[str] = []
    if "\ufffd" in text:
        errors.append(f"{label}: contains replacement char \\ufffd")
    stripped = text.strip()
    if not stripped:
        return ValidationResult(passed=False, details=[f"{label}: prompt is empty"])
    if "\n" in stripped or "\r" in stripped:
        errors.append(f"{label}: prompt must be a single line")
    if not stripped.isascii():
        errors.append(f"{label}: prompt must be ASCII English tags")
    if stripped != stripped.lower():
        errors.append(f"{label}: prompt tags must be lowercase")
    if ";" in stripped or "|" in stripped:
        errors.append(f"{label}: disallowed ';' or '|' delimiter")
    if re.search(r",(?! )", stripped) or re.search(r", {2,}", stripped):
        errors.append(f"{label}: comma must be followed by single space ', '")
    if stripped.startswith(",") or stripped.endswith(","):
        errors.append(f"{label}: leading or trailing comma")

    raw_tags = stripped.split(", ")
    if any(t != t.strip() for t in raw_tags):
        errors.append(f"{label}: extra whitespace around tag delimiter ', '")
    tags = [t.strip() for t in raw_tags]
    if any(not t for t in tags):
        errors.append(f"{label}: empty tag token after splitting by ', '")
    if len(tags) < 6:
        errors.append(f"{label}: expected >= 6 tags across 5 groups, got {len(tags)}")

    if not any(g in tags for g in PROMPT_GROUP_ORIGIN):
        errors.append(f"{label}: missing group 1 origin/genre tag ({PROMPT_GROUP_ORIGIN})")
    if not any(g in tags for g in PROMPT_GROUP_INSTRUMENTS):
        errors.append(f"{label}: missing group 2 traditional instrument tag")
    if not any(g in tags for g in PROMPT_GROUP_VOCAL):
        errors.append(f"{label}: missing group 3 vocal/instrumental tag")
    bpm_matches = [m for t in tags for m in [re.match(r"^(\d{2,3}) bpm$", t)] if m is not None]
    if not bpm_matches:
        errors.append(f"{label}: missing group 4 '<N> bpm' tag")
    else:
        for m in bpm_matches:
            bpm_val = int(m.group(1))
            if not (MIN_BPM <= bpm_val <= MAX_BPM):
                errors.append(f"{label}: prompt bpm {bpm_val} outside [{MIN_BPM}, {MAX_BPM}]")
    if not any(g in tags for g in PROMPT_GROUP_ACOUSTIC):
        errors.append(f"{label}: missing group 5 acoustic/pentatonic tag")

    return ValidationResult(passed=len(errors) == 0, details=errors, metrics={"tags": tags})


def validate_prompt(target_dir: Path) -> ValidationResult:
    errors: List[str] = []
    data_dir = Path(target_dir) / "data"
    files = sorted(data_dir.glob("BC_*_prompt.txt"))
    if not files:
        return ValidationResult(passed=False, details=["No BC_*_prompt.txt files found"])

    for p in files:
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            errors.append(f"{p.name}: invalid UTF-8: {exc}")
            continue
        res = validate_prompt_text(text, label=p.name)
        if not res.passed:
            errors.extend(res.details)

    return ValidationResult(passed=len(errors) == 0, details=errors, metrics={"count": len(files)})


def simulate_convert2hf(data_dir: Path) -> ValidationResult:
    """Replicate ACE-Step convert2hf_dataset.py + Text2MusicDataset ingestion checks."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        return ValidationResult(passed=False, details=[f"Missing data_dir: {data_dir}"])

    mp3s = sorted(data_dir.glob("*.mp3"))
    if not mp3s:
        return ValidationResult(passed=False, details=[f"No *.mp3 files found in {data_dir}"])

    errors: List[str] = []
    rows: List[Dict[str, Any]] = []
    skipped = 0

    for mp3_path in mp3s:
        stem = mp3_path.stem
        if not re.match(r"^BC_\d{4}$", stem):
            errors.append(f"{mp3_path.name}: filename does not match BC_xxxx.mp3")
        prompt_path = data_dir / f"{stem}_prompt.txt"
        lyrics_path = data_dir / f"{stem}_lyrics.txt"
        if not prompt_path.is_file() or not lyrics_path.is_file():
            skipped += 1
            errors.append(f"{stem}: missing _prompt.txt or _lyrics.txt sibling (skipped by convert2hf)")
            continue
        prompt_str = prompt_path.read_text(encoding="utf-8").strip()
        lyrics_str = lyrics_path.read_text(encoding="utf-8").strip()
        if not prompt_str or not lyrics_str:
            skipped += 1
            errors.append(f"{stem}: empty prompt or lyrics (skipped by convert2hf)")
            continue
        tags = [t for t in prompt_str.split(", ") if t]
        tag_matches = re.findall(r"\[.*?\]", lyrics_str)
        if not tag_matches:
            errors.append(f"{stem}: Text2MusicDataset found 0 [tag] markers in norm_lyrics")
        rows.append(
            {
                "keys": stem,
                "filename": str(mp3_path),
                "tags": tags,
                "speaker_emb_path": "",
                "norm_lyrics": lyrics_str,
                "recaption": {},
            }
        )

    return ValidationResult(
        passed=len(errors) == 0 and skipped == 0 and len(rows) == len(mp3s),
        details=errors,
        metrics={"mp3_count": len(mp3s), "ingested": len(rows), "skipped": skipped, "rows": rows},
    )


# ---------------------------------------------------------------------------
# Feature 9: Tabular / JSON Metadata & Bijection
# ---------------------------------------------------------------------------


def validate_metadata_csv(target_dir: Path) -> ValidationResult:
    csv_path = Path(target_dir) / "metadata.csv"
    if not csv_path.is_file():
        return ValidationResult(passed=False, details=[f"Missing metadata.csv: {csv_path}"])

    raw = csv_path.read_bytes()
    errors: List[str] = []
    if not raw.startswith(b"\xef\xbb\xbf"):
        errors.append("metadata.csv missing UTF-8-SIG BOM (\\xef\\xbb\\xbf)")

    try:
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            rows = list(reader)
    except (UnicodeDecodeError, csv.Error) as exc:
        return ValidationResult(passed=False, details=[f"Invalid metadata.csv: {exc}"])

    missing_cols = [c for c in METADATA_COLUMNS if c not in fieldnames]
    if missing_cols:
        errors.append(f"metadata.csv missing required columns: {missing_cols}")

    if not rows:
        errors.append("metadata.csv has 0 rows")

    for r in rows:
        rid = r.get("id", "<unknown>")
        for k, v in r.items():
            if isinstance(v, str) and not _is_nfc(v):
                errors.append(f"metadata.csv {rid}.{k} is not Unicode NFC")

    return ValidationResult(
        passed=len(errors) == 0,
        details=errors,
        metrics={"row_count": len(rows), "columns": fieldnames},
    )


def validate_metadata(target_dir: Path) -> ValidationResult:
    target_dir = Path(target_dir)
    json_path = target_dir / "metadata.json"
    if not json_path.is_file():
        return ValidationResult(passed=False, details=[f"Missing metadata.json: {json_path}"])

    errors: List[str] = []
    try:
        records = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return ValidationResult(passed=False, details=[f"Invalid metadata.json: {exc}"])

    if not isinstance(records, list) or not records:
        return ValidationResult(passed=False, details=["metadata.json must be a non-empty JSON list"])

    csv_res = validate_metadata_csv(target_dir)
    if not csv_res.passed:
        errors.extend(csv_res.details)

    _, csv_rows = _load_records(target_dir)
    if csv_rows and len(csv_rows) != len(records):
        errors.append(f"Row count mismatch: metadata.json={len(records)} vs metadata.csv={len(csv_rows)}")

    json_by_id: Dict[str, Dict[str, Any]] = {}
    csv_by_id: Dict[str, Dict[str, str]] = {}

    for rec in records:
        rid = str(rec.get("id", "<unknown>"))
        if rid in json_by_id:
            errors.append(f"metadata.json duplicate id: {rid}")
        else:
            json_by_id[rid] = rec
        missing = [c for c in METADATA_COLUMNS if c not in rec]
        if missing:
            errors.append(f"metadata.json {rid}: missing fields {missing}")

        for k, v in rec.items():
            if isinstance(v, str) and not _is_nfc(v):
                errors.append(f"metadata.json {rid}.{k} is not Unicode NFC")

        fp = str(rec.get("file_path", ""))
        if not re.match(r"^data/BC_\d{4}\.wav$", fp):
            errors.append(f"metadata.json {rid}: file_path '{fp}' must match '^data/BC_\\d{{4}}\\.wav$'")
        else:
            if fp != f"data/{rid}.wav":
                errors.append(f"metadata.json {rid}: file_path '{fp}' does not match id '{rid}'")
            if not (target_dir / fp).is_file():
                errors.append(f"metadata.json {rid}: file_path target does not exist: {fp}")

        mp = str(rec.get("mp3_path", ""))
        if not re.match(r"^data/BC_\d{4}\.mp3$", mp):
            errors.append(f"metadata.json {rid}: mp3_path '{mp}' must match '^data/BC_\\d{{4}}\\.mp3$'")
        else:
            if mp != f"data/{rid}.mp3":
                errors.append(f"metadata.json {rid}: mp3_path '{mp}' does not match id '{rid}'")
            if not (target_dir / mp).is_file():
                errors.append(f"metadata.json {rid}: mp3_path target does not exist: {mp}")

        dur = rec.get("duration")
        if isinstance(dur, bool) or not isinstance(dur, (int, float)) or not (MIN_DUR_SEC <= float(dur) <= MAX_DUR_SEC):
            errors.append(f"metadata.json {rid}: invalid duration {dur}")

        bpm = rec.get("bpm")
        if not isinstance(bpm, int) or isinstance(bpm, bool) or not (MIN_BPM <= bpm <= MAX_BPM):
            errors.append(f"metadata.json {rid}: invalid bpm {bpm}")

        qual = rec.get("quality")
        if not isinstance(qual, int) or isinstance(qual, bool) or not (MIN_QUALITY <= qual <= MAX_QUALITY):
            errors.append(f"metadata.json {rid}: invalid quality {qual}")

        card_name = str(rec.get("card_name", "")).strip()
        if not card_name or card_name.lower() in DISALLOWED_PLACEHOLDER_LABELS:
            errors.append(f"metadata.json {rid}: invalid or placeholder card_name '{card_name}'")
        elif not _is_nfc(card_name):
            errors.append(f"metadata.json {rid}: card_name is not Unicode NFC")

        pho = str(rec.get("pho", "")).strip()
        if not pho or pho.lower() in DISALLOWED_PLACEHOLDER_LABELS:
            errors.append(f"metadata.json {rid}: invalid or placeholder pho '{pho}'")
        elif not _is_nfc(pho):
            errors.append(f"metadata.json {rid}: pho is not Unicode NFC")

        has_st = "segment_start_sec" in rec and rec["segment_start_sec"] is not None and rec["segment_start_sec"] != ""
        has_en = "segment_end_sec" in rec and rec["segment_end_sec"] is not None and rec["segment_end_sec"] != ""
        if has_st or has_en:
            if not (has_st and has_en):
                errors.append(f"metadata.json {rid}: segment_start_sec and segment_end_sec must both be set if provided")
            else:
                st_v, en_v = rec["segment_start_sec"], rec["segment_end_sec"]
                if (
                    isinstance(st_v, bool)
                    or isinstance(en_v, bool)
                    or not isinstance(st_v, (int, float))
                    or not isinstance(en_v, (int, float))
                ):
                    errors.append(f"metadata.json {rid}: non-numeric segment_start_sec/segment_end_sec")
                elif float(st_v) < 0.0 or float(st_v) >= float(en_v):
                    errors.append(f"metadata.json {rid}: invalid segment span [{st_v}, {en_v}]")

        melody = str(rec.get("melody", ""))
        form = str(rec.get("form", ""))
        vocal = str(rec.get("vocal", ""))
        if melody not in ALLOWED_MELODY_ENUMS or melody in DISALLOWED_PLACEHOLDER_LABELS:
            errors.append(f"metadata.json {rid}: invalid melody '{melody}'")
        if form not in ALLOWED_FORM_ENUMS or form in DISALLOWED_PLACEHOLDER_LABELS:
            errors.append(f"metadata.json {rid}: invalid form '{form}'")
        if vocal not in ALLOWED_VOCAL_ENUMS or vocal in DISALLOWED_PLACEHOLDER_LABELS:
            errors.append(f"metadata.json {rid}: invalid vocal '{vocal}'")

    for crow in csv_rows:
        cid = str(crow.get("id", "<unknown>"))
        if cid in csv_by_id:
            errors.append(f"metadata.csv duplicate id: {cid}")
        else:
            csv_by_id[cid] = crow

    if csv_rows:
        if set(json_by_id.keys()) != set(csv_by_id.keys()):
            errors.append(
                f"ID mismatch between metadata.json and metadata.csv: "
                f"json_only={sorted(set(json_by_id) - set(csv_by_id))}, "
                f"csv_only={sorted(set(csv_by_id) - set(json_by_id))}"
            )
        for rid, rec in json_by_id.items():
            crow = csv_by_id.get(rid)
            if crow is None:
                continue
            for col in METADATA_COLUMNS:
                if col not in rec or col not in crow:
                    continue
                jval = rec[col]
                cval = crow[col]
                if col == "duration":
                    try:
                        c_dur = float(cval)
                    except (TypeError, ValueError):
                        errors.append(f"CSV/JSON drift {rid}.duration: non-numeric csv value {cval!r}")
                        continue
                    if isinstance(jval, (int, float)) and not isinstance(jval, bool):
                        if abs(c_dur - float(jval)) > 0.01:
                            errors.append(f"CSV/JSON drift {rid}.duration: csv={c_dur} vs json={jval}")
                elif col in ("bpm", "quality"):
                    c_raw = str(cval).strip()
                    if not re.match(r"^-?\d+$", c_raw):
                        errors.append(f"CSV/JSON drift {rid}.{col}: non-integer csv value {cval!r}")
                        continue
                    c_int = int(c_raw)
                    if isinstance(jval, int) and not isinstance(jval, bool) and c_int != jval:
                        errors.append(f"CSV/JSON drift {rid}.{col}: csv={c_int} vs json={jval}")
                else:
                    c_str = str(cval).replace("\r\n", "\n")
                    j_str = str(jval).replace("\r\n", "\n")
                    if not _is_nfc(c_str):
                        errors.append(f"metadata.csv {rid}.{col} is not Unicode NFC")
                    if c_str != j_str:
                        errors.append(f"CSV/JSON drift {rid}.{col}: csv={c_str!r} vs json={j_str!r}")

    return ValidationResult(passed=len(errors) == 0, details=errors, metrics={"record_count": len(records)})


def validate_bijection(target_dir: Path) -> ValidationResult:
    target_dir = Path(target_dir)
    data_dir = target_dir / "data"
    errors: List[str] = []

    wav_ids = {p.stem for p in data_dir.glob("BC_*.wav")} if data_dir.is_dir() else set()
    mp3_ids = {p.stem for p in data_dir.glob("BC_*.mp3")} if data_dir.is_dir() else set()
    prompt_ids = {p.name.replace("_prompt.txt", "") for p in data_dir.glob("BC_*_prompt.txt")} if data_dir.is_dir() else set()
    lyrics_ids = {p.name.replace("_lyrics.txt", "") for p in data_dir.glob("BC_*_lyrics.txt")} if data_dir.is_dir() else set()
    json_records, csv_rows = _load_records(target_dir)
    json_ids = {str(r.get("id", "")) for r in json_records}
    csv_ids = {str(r.get("id", "")) for r in csv_rows}

    sets = {
        "wav": wav_ids,
        "mp3": mp3_ids,
        "prompt": prompt_ids,
        "lyrics": lyrics_ids,
        "metadata_json": json_ids,
        "metadata_csv": csv_ids,
    }
    ref = wav_ids
    if not ref:
        errors.append("No BC_*.wav IDs present on disk")
    for name, s in sets.items():
        if s != ref:
            extra = sorted(s - ref)
            missing = sorted(ref - s)
            errors.append(f"ID bijection mismatch for {name}: extra={extra}, missing={missing}")

    return ValidationResult(passed=len(errors) == 0, details=errors, metrics={k: sorted(v) for k, v in sets.items()})


# ---------------------------------------------------------------------------
# Feature 10: Colab ZIP Packaging & Notebook Simulation
# ---------------------------------------------------------------------------


def validate_zip(zip_path: Path, expected_target_dir: Optional[Path] = None) -> ValidationResult:
    zip_path = Path(zip_path)
    if not zip_path.is_file():
        return ValidationResult(passed=False, details=[f"Missing ZIP archive: {zip_path}"])
    if not zipfile.is_zipfile(zip_path):
        return ValidationResult(passed=False, details=[f"Not a valid ZIP archive: {zip_path}"])

    errors: List[str] = []
    allowed_zip_file_re = re.compile(r"^(?:metadata\.csv|metadata\.json|data/BC_\d{4}(?:\.wav|\.mp3|_prompt\.txt|_lyrics\.txt))$")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            bad_crc = zf.testzip()
            if bad_crc is not None:
                errors.append(f"ZIP CRC check failed at entry: {bad_crc}")
            infolist = zf.infolist()
            names = [zi.filename for zi in infolist if not zi.filename.endswith("/")]
            for zi in infolist:
                raw_orig = zi.orig_filename
                n = zi.filename
                if "\\" in raw_orig or "\\" in n:
                    errors.append(f"ZIP entry uses backslash instead of POSIX '/': {raw_orig}")
                if "\x00" in raw_orig or "\x00" in n:
                    errors.append(f"ZIP entry contains null byte: {n!r}")
                if n.startswith("/") or n.startswith("\\"):
                    errors.append(f"ZIP entry uses absolute path: {n}")
                if re.match(r"^[A-Za-z]:", n):
                    errors.append(f"ZIP entry uses Windows drive prefix: {n}")
                if ".." in n.replace("\\", "/").split("/"):
                    errors.append(f"ZIP entry contains Zip-Slip '..' traversal: {n}")
                if n.startswith("dataset_baichoi/"):
                    errors.append(f"ZIP has disallowed outer 'dataset_baichoi/' wrapper: {n}")
                for bad_tok in FORBIDDEN_TEMP_NAMES:
                    if bad_tok in n.split("/"):
                        errors.append(f"ZIP contains forbidden temp entry: {n}")
                if n.lower().endswith(FORBIDDEN_TEMP_EXTS):
                    errors.append(f"ZIP contains forbidden artifact extension: {n}")
                if zi.is_dir() or n.endswith("/"):
                    if n != "data/":
                        errors.append(f"ZIP contains unexpected directory entry: {n}")
                elif not allowed_zip_file_re.match(n):
                    errors.append(f"ZIP contains unexpected/non-whitelisted entry: {n}")
    except Exception as exc:
        return ValidationResult(passed=False, details=[f"Corrupt ZIP archive ({type(exc).__name__}): {exc}"])

    if not names:
        return ValidationResult(passed=False, details=["ZIP archive contains 0 files"])

    name_set = set(names)
    if "metadata.csv" not in name_set:
        errors.append("ZIP root missing metadata.csv")
    if "metadata.json" not in name_set:
        errors.append("ZIP root missing metadata.json")

    data_entries = [n for n in names if n.startswith("data/")]
    if not data_entries:
        errors.append("ZIP missing data/ entries")
    else:
        valid_data_re = re.compile(r"^data/BC_\d{4}(?:\.wav|\.mp3|_prompt\.txt|_lyrics\.txt)$")
        for n in data_entries:
            if not valid_data_re.match(n):
                errors.append(f"ZIP contains unexpected data/ entry: {n}")
        stems = sorted({n[len("data/") :].split(".")[0].replace("_prompt", "").replace("_lyrics", "") for n in data_entries if valid_data_re.match(n)})
        for sid in stems:
            for suf in (".wav", ".mp3", "_prompt.txt", "_lyrics.txt"):
                req = f"data/{sid}{suf}"
                if req not in name_set:
                    errors.append(f"ZIP missing quad member: {req}")
        if len(data_entries) != 4 * len(stems):
            errors.append(f"ZIP data/ file count {len(data_entries)} != 4 * {len(stems)}")

    if expected_target_dir is not None and not errors:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for n in names:
                disk_file = Path(expected_target_dir) / n
                if not disk_file.is_file():
                    errors.append(f"ZIP entry missing on disk: {n}")
                else:
                    zip_hash = hashlib.sha256(zf.read(n)).hexdigest()
                    disk_hash = _sha256_file(disk_file)
                    if zip_hash != disk_hash:
                        errors.append(f"SHA-256 mismatch between ZIP and disk for {n}")

    return ValidationResult(passed=len(errors) == 0, details=errors, metrics={"entry_count": len(names)})


def simulate_colab_notebook_cells(extracted_dir: Path) -> ValidationResult:
    """Replicate train_acestep_baichoi_colab.ipynb Cell 2 & Cell 3 checks on extracted_dir."""
    extracted_dir = Path(extracted_dir)
    errors: List[str] = []
    meta_path = extracted_dir / "metadata.json"
    data_dir = extracted_dir / "data"

    if not meta_path.is_file() or not data_dir.is_dir():
        return ValidationResult(passed=False, details=["Extracted dir missing metadata.json or data/"])

    records = json.loads(meta_path.read_text(encoding="utf-8"))
    if not records:
        return ValidationResult(passed=False, details=["metadata.json is empty"])

    # Cell 2: load_wav_16k + resample_poly(160, 441) + lyrics tag check
    for r in records:
        rid = str(r.get("id", "<unknown>"))
        fp = r.get("file_path", "")
        wav_path = extracted_dir / fp
        if not wav_path.is_file():
            errors.append(f"Cell 2: missing file_path {fp} for {rid}")
            continue
        if not str(r.get("form", "")):
            errors.append(f"Cell 2: empty form for {rid}")
        lyr = str(r.get("lyrics", ""))
        if not lyr.startswith("["):
            errors.append(f"Cell 2: lyrics does not start with '[' for {rid}")
        try:
            with wave.open(str(wav_path), "rb") as w:
                sr = w.getframerate()
                ch = w.getnchannels()
                sw = w.getsampwidth()
                if sw != 2:
                    errors.append(f"Cell 2: sampwidth={sw} != 2 (int16) for {rid}")
                    continue
                raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        except (wave.Error, EOFError, OSError, struct.error, ValueError) as exc:
            errors.append(f"Cell 2: unreadable WAV {fp} for {rid} ({type(exc).__name__}: {exc})")
            continue
        if ch > 1:
            raw = raw.reshape(-1, ch).mean(axis=1)
        g = math.gcd(16000, sr) if sr > 0 else 1
        resampled = (
            resample_poly(raw, 160, 441).astype(np.float32)
            if sr == 44100
            else resample_poly(raw, 16000 // g, max(1, sr // g)).astype(np.float32)
        )
        if resampled.size == 0 or not np.all(np.isfinite(resampled)):
            errors.append(f"Cell 2: non-finite 16 kHz resampled audio for {rid}")

    # Cell 3: pre-training consistency check
    wavs = sorted(data_dir.glob("BC_*.wav"))
    total_dur = 0.0
    for wpath in wavs:
        stem = wpath.stem
        for sib in (f"{stem}_prompt.txt", f"{stem}_lyrics.txt", f"{stem}.mp3"):
            if not (data_dir / sib).is_file():
                errors.append(f"Cell 3: {stem} missing sibling {sib}")
        try:
            with wave.open(str(wpath), "rb") as w:
                sr, ch, nf = w.getframerate(), w.getnchannels(), w.getnframes()
        except (wave.Error, EOFError, OSError, struct.error, ValueError) as exc:
            errors.append(f"Cell 3: {stem} unreadable WAV ({type(exc).__name__}: {exc})")
            continue
        dur = nf / sr if sr > 0 else 0.0
        total_dur += dur
        if sr != TARGET_SR or ch != TARGET_CH:
            errors.append(f"Cell 3: {stem} bad format ({sr}Hz, {ch}ch)")
        if not (MIN_DUR_SEC <= dur <= MAX_DUR_SEC):
            errors.append(f"Cell 3: {stem} duration {dur:.2f}s outside [15.0, 60.0]s")

    return ValidationResult(
        passed=len(errors) == 0,
        details=errors,
        metrics={"wav_count": len(wavs), "total_duration_sec": round(total_dur, 2)},
    )


# ---------------------------------------------------------------------------
# Feature 11: Master Aggregate Acceptance Gate
# ---------------------------------------------------------------------------


def validate_all(cfg: E2EConfig) -> Dict[str, Any]:
    """Run all opaque-box requirement gates and return aggregate report."""
    checks: Dict[str, ValidationResult] = {
        "F01_legacy_purge": validate_legacy_purge(cfg.base_dir, cfg.target_dir),
        "F01_legacy_isolation": validate_legacy_isolation(cfg.base_dir),
        "F01_no_db14_17_provenance": validate_no_db14_17_provenance(cfg.target_dir, cfg.base_dir, check_audio_sha256=True),
        "F02_workspace_hygiene": validate_workspace_hygiene(cfg.base_dir, cfg.target_dir, cfg.zip_path),
        "F02_data_dir_clean": validate_data_dir_clean(cfg.target_dir),
        "F02_id_contiguity": validate_id_contiguity(cfg.target_dir),
        "F02_runtime_tooling": validate_runtime_tooling(),
        "F03_source_manifest": validate_source_manifest(cfg.raw_sources_dir),
        "F03_segments_manifest": validate_segments_manifest(cfg.raw_sources_dir),
        "F03_provenance": validate_provenance(cfg.target_dir, cfg.raw_sources_dir),
        "F04_durations": validate_durations(cfg.target_dir),
        "F04_zero_bleed": validate_zero_bleed_boundaries(cfg.target_dir),
        "F05_audio_format": validate_audio_format(cfg.target_dir),
        "F05_quad_completeness": validate_quad_completeness(cfg.target_dir),
        "F06_loudness": validate_loudness(cfg.target_dir),
        "F06_peak": validate_peak(cfg.target_dir),
        "F07_lyrics": validate_lyrics(cfg.target_dir),
        "F08_prompt": validate_prompt(cfg.target_dir),
        "F08_convert2hf": simulate_convert2hf(cfg.target_dir / "data"),
        "F09_metadata": validate_metadata(cfg.target_dir),
        "F09_bijection": validate_bijection(cfg.target_dir),
        "F10_zip": validate_zip(cfg.zip_path, expected_target_dir=cfg.target_dir),
        "F10_colab_notebook": simulate_colab_notebook_cells(cfg.target_dir),
    }
    overall_pass = all(res.passed for res in checks.values())
    failing = [k for k, v in checks.items() if not v.passed]
    return {
        "overall_pass": overall_pass,
        "failing_checks": failing,
        "checks": {k: {"passed": v.passed, "details": v.details} for k, v in checks.items()},
    }
