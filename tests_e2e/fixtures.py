"""Isolated synthetic Bài Chòi workspace & surgical boundary mutators for tests_e2e."""

from __future__ import annotations

import atexit
import csv
import json
import math
import shutil
import subprocess
import tempfile
import unicodedata
import wave
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from tests_e2e.config import (
    COLAB_ZIP_NAME,
    LEGACY_PRESERVED_FILES,
    METADATA_COLUMNS,
    TARGET_CH,
    TARGET_LUFS,
    TARGET_SR,
    VOCAL_TO_PROMPT_TAG,
    E2EConfig,
)
from tests_e2e.validators import compute_bs1770_lufs


@dataclass
class ValidWorkspace:
    root_dir: Path
    target_dir: Path
    raw_sources_dir: Path
    zip_path: Path

    def to_config(self) -> E2EConfig:
        return E2EConfig(
            base_dir=self.root_dir,
            target_dir=self.target_dir,
            raw_sources_dir=self.raw_sources_dir,
            zip_path=self.zip_path,
            self_test=True,
        )


_CACHED_TEMP_DIR: Optional[tempfile.TemporaryDirectory[str]] = None
_CACHED_WORKSPACE: Optional[ValidWorkspace] = None


def cleanup_cached_workspace() -> None:
    global _CACHED_TEMP_DIR, _CACHED_WORKSPACE
    if _CACHED_TEMP_DIR is not None:
        try:
            _CACHED_TEMP_DIR.cleanup()
        except Exception:
            pass
        _CACHED_TEMP_DIR = None
        _CACHED_WORKSPACE = None


_cleanup_cached_workspace = cleanup_cached_workspace
atexit.register(cleanup_cached_workspace)


def generate_synthetic_baichoi_wav(
    out_path: Path,
    duration_sec: float = 18.0,
    target_lufs: float = TARGET_LUFS,
    sr: int = TARGET_SR,
    ch: int = TARGET_CH,
    sampwidth: int = 2,
    seed: int = 1,
) -> Path:
    """Synthesize calibrated stereo Bài Chòi WAV with clean nhạc lưu không edges."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Pentatonic Bài Chòi harmonic bed + vibrato phrasing + drum cadence
    f0_shift = 1.0 + 0.03 * ((seed % 5) - 2)
    vibrato = 1.0 + 0.008 * np.sin(2.0 * math.pi * 5.5 * t)
    intro_env = np.where((t >= 0.25) & (t < 2.5), 0.45, 0.0)
    verse_env = np.where((t >= 2.5) & (t < duration_sec - 3.0), 0.75 * (0.65 + 0.35 * np.sin(2.0 * math.pi * 0.32 * t)), 0.0)
    outro_env = np.where((t >= duration_sec - 3.0) & (t <= duration_sec - 0.25), 0.65, 0.0)

    # Smooth transitions & clean pre-roll / post-roll (nhạc lưu không floor ~ -38 dBFS)
    bed = 0.015 * np.sin(2.0 * math.pi * 293.66 * f0_shift * t)
    voice = (
        0.22 * np.sin(2.0 * math.pi * 369.99 * f0_shift * vibrato * t)
        + 0.14 * np.sin(2.0 * math.pi * 587.33 * f0_shift * vibrato * t)
        + 0.08 * np.sin(2.0 * math.pi * 880.00 * f0_shift * t)
    )
    drum_gate = np.maximum(0.0, np.sin(2.0 * math.pi * 1.5 * t)) ** 6
    drum = 0.18 * drum_gate * np.sin(2.0 * math.pi * 92.0 * t)

    sig = bed + (intro_env + outro_env) * (0.5 * voice + drum) + verse_env * voice

    # Edge envelopes: 250ms smooth raised-cosine pre-roll and 250ms smooth decay + 20ms tail zero
    edge_samples = min(n // 4, int(round(0.25 * sr)))
    if edge_samples > 0:
        ramp_in = 0.5 * (1.0 - np.cos(math.pi * np.arange(edge_samples) / edge_samples))
        sig[:edge_samples] *= 0.08 + 0.92 * (ramp_in ** 2)
        fade_20ms = min(edge_samples, int(round(0.020 * sr)))
        if fade_20ms > 0:
            sig[:fade_20ms] *= np.linspace(0.0, 1.0, fade_20ms)

        ramp_out = 0.5 * (1.0 + np.cos(math.pi * np.arange(edge_samples) / edge_samples))
        sig[-edge_samples:] *= 0.08 + 0.92 * (ramp_out ** 2)
        if fade_20ms > 0:
            sig[-fade_20ms:] *= np.linspace(1.0, 0.0, fade_20ms)

    # Stereo subtle phase width
    if ch == 2:
        right = np.roll(sig, 11) * 0.96 + sig * 0.04
        stereo = np.column_stack([sig, right])
    else:
        stereo = sig.reshape(-1, 1)

    cur_lufs = compute_bs1770_lufs(stereo, sr)
    if math.isfinite(cur_lufs):
        gain = 10.0 ** ((target_lufs - cur_lufs) / 20.0)
        stereo = stereo * gain

    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
    if peak >= 0.98 and target_lufs <= -15.0:
        stereo = stereo * (0.95 / peak)

    write_wav_pcm(out_path, stereo, sr=sr, sampwidth=sampwidth)
    return out_path


def write_wav_pcm(out_path: Path, samples: np.ndarray, sr: int = TARGET_SR, sampwidth: int = 2) -> None:
    """Write float [-1, 1] array to PCM WAV (16-bit or 24-bit)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if samples.ndim == 1:
        samples = samples.reshape(-1, 1)
    ch = samples.shape[1]

    if sampwidth == 2:
        clipped = np.clip(samples, -0.99996, 0.99996)
        pcm = np.round(clipped * 32767.0).astype(np.int16)
        raw = pcm.tobytes()
    elif sampwidth == 3:
        clipped = np.clip(samples, -0.99999, 0.99999)
        pcm32 = np.round(clipped * 8388607.0).astype(np.int32).reshape(-1)
        b = np.empty((pcm32.size, 3), dtype=np.uint8)
        b[:, 0] = pcm32 & 0xFF
        b[:, 1] = (pcm32 >> 8) & 0xFF
        b[:, 2] = (pcm32 >> 16) & 0xFF
        raw = b.tobytes()
    else:
        raise ValueError(f"Unsupported sampwidth {sampwidth}")

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sr)
        wf.writeframes(raw)


def encode_mp3_from_wav(
    wav_path: Path,
    mp3_path: Path,
    bitrate: str = "320k",
    sr: int = TARGET_SR,
    ch: int = TARGET_CH,
) -> Path:
    mp3_path = Path(mp3_path)
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(wav_path),
        "-ar",
        str(sr),
        "-ac",
        str(ch),
        "-c:a",
        "libmp3lame",
        "-b:a",
        bitrate,
        str(mp3_path),
    ]
    subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return mp3_path


def _sample_specs() -> List[Dict[str, Any]]:
    return [
        {
            "id": "BC_0001",
            "duration": 15.5,
            "source_id": "SRC_0001",
            "source_url": "https://www.youtube.com/watch?v=baichoi_authentic_01",
            "source_title": "Hội đánh Bài Chòi cổ Bình Định - Đêm hội Xuân",
            "card_name": "Ba Gà",
            "pho": "Phô Ba Gà",
            "seg_start": 12.5,
            "seg_end": 28.0,
            "melody": "xang_xe",
            "form": "ho_thai",
            "vocal": "nam",
            "bpm": 92,
            "mood": "storytelling",
            "lyrics": unicodedata.normalize(
                "NFC",
                "[intro]\nNhạc lưu không trống mở\n[verse]\nĐi đâu mà vội mà vàng\nHai mươi bốn nhịp trống vang đầu đình\n[outro]\nẤy là con Ba Gà",
            ),
        },
        {
            "id": "BC_0002",
            "duration": 25.5,
            "source_id": "SRC_0001",
            "source_url": "https://www.youtube.com/watch?v=baichoi_authentic_01",
            "source_title": "Hội đánh Bài Chòi cổ Bình Định - Đêm hội Xuân",
            "card_name": "Nhứt Trò",
            "pho": "Phô Nhứt Trò",
            "seg_start": 45.0,
            "seg_end": 70.5,
            "melody": "xuan_nu",
            "form": "ho_thai",
            "vocal": "nu",
            "bpm": 84,
            "mood": "melodic",
            "lyrics": unicodedata.normalize(
                "NFC",
                "[intro]\nĐàn nhị dạo khúc xuân nữ\n[verse]\nĐèn khuya thắp sáng bên song\nMười hai con chữ giữ lòng son sắt\n[outro]\nHô lên con Nhứt Trò",
            ),
        },
        {
            "id": "BC_0003",
            "duration": 30.0,
            "source_id": "SRC_0002",
            "source_url": "https://baichoikhanhhoa.org.vn/audio/hoi-bai-choi-khanh-hoa",
            "source_title": "Diễn xướng Bài Chòi dân gian Khánh Hòa",
            "card_name": "Tứ Cẳng",
            "pho": "Phô Tứ Cẳng",
            "seg_start": 102.0,
            "seg_end": 132.0,
            "melody": "co_ban",
            "form": "ho_thai",
            "vocal": "song_ca",
            "bpm": 96,
            "mood": "lively",
            "lyrics": unicodedata.normalize(
                "NFC",
                "[intro]\nSong loan nhịp phách mở màn\n[verse]\nBước chân qua cầu bắc ngang\nBa mươi sáu chặng đường làng quê hương\n[outro]\nChốt ngay con Tứ Cẳng",
            ),
        },
        {
            "id": "BC_0004",
            "duration": 45.5,
            "source_id": "SRC_0002",
            "source_url": "https://baichoikhanhhoa.org.vn/audio/hoi-bai-choi-khanh-hoa",
            "source_title": "Diễn xướng Bài Chòi dân gian Khánh Hòa",
            "card_name": "Bạch Huệ",
            "pho": "Phô Bạch Huệ",
            "seg_start": 210.0,
            "seg_end": 255.5,
            "melody": "ho_quang",
            "form": "ho_thai",
            "vocal": "nam",
            "bpm": 88,
            "mood": "storytelling",
            "lyrics": unicodedata.normalize(
                "NFC",
                "[intro]\nSáo trúc hòa tấu lưu không\n[verse]\nHoa thơm nở rộ đầu cành\nTrăm năm giữ trọn ân tình nước non\n[outro]\nXướng tên con Bạch Huệ",
            ),
        },
    ]


def build_valid_workspace(root_dir: Path) -> ValidWorkspace:
    """Build a complete, spec-compliant synthetic workspace inside root_dir."""
    root_dir = Path(root_dir)
    target_dir = root_dir / "dataset_baichoi"
    data_dir = target_dir / "data"
    raw_dir = root_dir / "_raw_sources"
    zip_path = root_dir / "dataset_baichoi_colab.zip"

    data_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "audio").mkdir(parents=True, exist_ok=True)

    # Clean DB14..DB17 with exact 16 preserved files, 0 WAVs
    for db, files in LEGACY_PRESERVED_FILES.items():
        db_dir = root_dir / db
        db_dir.mkdir(parents=True, exist_ok=True)
        for fname in files:
            fpath = db_dir / fname
            if fname.endswith(".mp3"):
                fpath.write_bytes(f"ID3-RAW-LEGACY-{db}-{fname}".encode("utf-8"))
            else:
                fpath.write_text(f"Legacy raw text {db}/{fname}\n", encoding="utf-8")

    # _raw_sources/source_manifest.json
    source_manifest = [
        {
            "source_id": "SRC_0001",
            "source_url": "https://www.youtube.com/watch?v=baichoi_authentic_01",
            "source_title": "Hội đánh Bài Chòi cổ Bình Định - Đêm hội Xuân",
            "channel_or_portal": "Di Sản Dân Ca Miền Trung",
            "platform": "youtube",
            "region": "Binh Dinh",
            "source_type": "chaptered_game",
            "local_audio_path": str(raw_dir / "audio" / "SRC_0001.wav"),
            "duration_sec": 320.0,
            "authenticity_verified": True,
            "is_excluded_ai_or_pop": False,
            "chapters": [{"title": "Ba Gà", "start_time": 12.5, "end_time": 30.5}],
        },
        {
            "source_id": "SRC_0002",
            "source_url": "https://baichoikhanhhoa.org.vn/audio/hoi-bai-choi-khanh-hoa",
            "source_title": "Diễn xướng Bài Chòi dân gian Khánh Hòa",
            "channel_or_portal": "baichoikhanhhoa.org.vn",
            "platform": "web_archive",
            "region": "Khanh Hoa",
            "source_type": "portal_archive",
            "local_audio_path": str(raw_dir / "audio" / "SRC_0002.wav"),
            "duration_sec": 410.0,
            "authenticity_verified": True,
            "is_excluded_ai_or_pop": False,
            "chapters": [],
        },
    ]
    (raw_dir / "source_manifest.json").write_text(
        json.dumps(source_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    specs = _sample_specs()

    def _build_audio_pair(args: Tuple[int, Dict[str, Any]]) -> Tuple[str, float]:
        idx, spec = args
        sid = spec["id"]
        wav_path = data_dir / f"{sid}.wav"
        mp3_path = data_dir / f"{sid}.mp3"
        generate_synthetic_baichoi_wav(wav_path, duration_sec=spec["duration"], target_lufs=-16.0, seed=idx)
        encode_mp3_from_wav(wav_path, mp3_path, bitrate="320k")
        with wave.open(str(wav_path), "rb") as wf:
            actual_dur = round(wf.getnframes() / float(wf.getframerate()), 2)
        return sid, actual_dur

    with ThreadPoolExecutor(max_workers=4) as ex:
        dur_map = dict(ex.map(_build_audio_pair, enumerate(specs, start=1)))

    records: List[Dict[str, Any]] = []
    segments_manifest: List[Dict[str, Any]] = []

    for spec in specs:
        sid = spec["id"]
        prompt_path = data_dir / f"{sid}_prompt.txt"
        lyrics_path = data_dir / f"{sid}_lyrics.txt"
        actual_dur = dur_map[sid]

        vocal_tag = VOCAL_TO_PROMPT_TAG[spec["vocal"]]
        prompt_str = (
            f"vietnamese folk, bai choi, central vietnam folk song, traditional instruments, "
            f"dan nhi, moon lute, bamboo flute, wooden clapper, folk drum, "
            f"{vocal_tag}, {spec['mood']}, pentatonic, {spec['bpm']} bpm, acoustic"
        )
        prompt_path.write_text(prompt_str + "\n", encoding="utf-8")
        lyrics_path.write_text(spec["lyrics"] + "\n", encoding="utf-8")

        records.append(
            {
                "id": sid,
                "file_path": f"data/{sid}.wav",
                "mp3_path": f"data/{sid}.mp3",
                "duration": actual_dur,
                "source": f"{spec['source_id']} ({spec['seg_start']:.1f}s-{spec['seg_end']:.1f}s)",
                "source_url": spec["source_url"],
                "source_title": spec["source_title"],
                "license": "research_only_public_source",
                "card_name": spec["card_name"],
                "pho": spec["pho"],
                "melody": spec["melody"],
                "form": spec["form"],
                "vocal": spec["vocal"],
                "instruments": "dan nhi, moon lute, bamboo flute, wooden clapper, folk drum",
                "bpm": spec["bpm"],
                "mood": spec["mood"],
                "tags": prompt_str,
                "lyrics": spec["lyrics"],
                "quality": 5,
                "status": "da_kiem_tra",
            }
        )

        segments_manifest.append(
            {
                "id": sid,
                "wav_path": f"data/{sid}.wav",
                "mp3_path": f"data/{sid}.mp3",
                "source_id": spec["source_id"],
                "source_url": spec["source_url"],
                "source_title": spec["source_title"],
                "card_name_hint": spec["card_name"],
                "pho_hint": spec["pho"],
                "start_sec": spec["seg_start"],
                "end_sec": spec["seg_end"],
                "duration": actual_dur,
                "integrated_lufs": -16.0,
                "sample_peak_dbfs": -3.5,
            }
        )

    (raw_dir / "segments_manifest.json").write_text(
        json.dumps(segments_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    csv_path = target_dir / "metadata.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(METADATA_COLUMNS))
        writer.writeheader()
        writer.writerows(records)

    json_path = target_dir / "metadata.json"
    json_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    repack_zip_from_target(target_dir, zip_path)
    shutil.copy2(zip_path, target_dir / COLAB_ZIP_NAME)
    return ValidWorkspace(
        root_dir=root_dir,
        target_dir=target_dir,
        raw_sources_dir=raw_dir,
        zip_path=zip_path,
    )


def repack_zip_from_target(target_dir: Path, zip_path: Path, prefix: str = "") -> Path:
    """Create dataset_baichoi_colab.zip from target_dir using POSIX '/' archive paths."""
    target_dir = Path(target_dir)
    zip_path = Path(zip_path)
    target_colab_zip = (target_dir / COLAB_ZIP_NAME).resolve()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for file_path in sorted(target_dir.rglob("*")):
            if (
                file_path.is_file()
                and file_path.resolve() != zip_path.resolve()
                and file_path.resolve() != target_colab_zip
            ):
                rel = file_path.relative_to(target_dir).as_posix()
                arc = f"{prefix}{rel}" if prefix else rel
                zf.write(file_path, arcname=arc)
    return zip_path


def get_cached_valid_workspace() -> ValidWorkspace:
    """Return session-cached ValidWorkspace in an isolated TemporaryDirectory."""
    global _CACHED_TEMP_DIR, _CACHED_WORKSPACE
    if _CACHED_WORKSPACE is None:
        _CACHED_TEMP_DIR = tempfile.TemporaryDirectory(prefix="baichoi_e2e_selftest_")
        _CACHED_WORKSPACE = build_valid_workspace(Path(_CACHED_TEMP_DIR.name))
    return _CACHED_WORKSPACE


def resolve_test_config() -> E2EConfig:
    """Return active E2EConfig, auto-binding to cached self-test workspace when self_test is enabled."""
    from tests_e2e.config import DEFAULT_BASE_DIR, get_active_config, set_active_config

    cfg = get_active_config()
    if cfg.self_test and cfg.base_dir == DEFAULT_BASE_DIR:
        cfg = get_cached_valid_workspace().to_config()
        set_active_config(cfg)
    return cfg


def clone_workspace(
    src: ValidWorkspace,
    dst_root: Path,
    copy_zip: bool = True,
    copy_audio: bool = True,
) -> ValidWorkspace:
    """Clone a ValidWorkspace into an isolated dst_root for safe mutation testing."""
    dst_root = Path(dst_root)
    for sub in ("DB14", "DB15", "DB16", "DB17", "_raw_sources"):
        s_path = src.root_dir / sub
        if s_path.exists():
            shutil.copytree(s_path, dst_root / sub)

    dst_target = dst_root / "dataset_baichoi"
    dst_data = dst_target / "data"
    dst_data.mkdir(parents=True, exist_ok=True)
    for fname in ("metadata.csv", "metadata.json"):
        src_meta = src.target_dir / fname
        if src_meta.is_file():
            shutil.copy2(src_meta, dst_target / fname)

    src_data = src.target_dir / "data"
    if src_data.is_dir():
        for p in sorted(src_data.iterdir()):
            if p.is_file():
                if not copy_audio and p.suffix in (".wav", ".mp3"):
                    continue
                shutil.copy2(p, dst_data / p.name)

    dst_zip = dst_root / COLAB_ZIP_NAME
    if copy_zip and src.zip_path.is_file():
        shutil.copy2(src.zip_path, dst_zip)
        src_target_zip = src.target_dir / COLAB_ZIP_NAME
        if src_target_zip.is_file():
            shutil.copy2(src_target_zip, dst_target / COLAB_ZIP_NAME)
    return ValidWorkspace(
        root_dir=dst_root,
        target_dir=dst_target,
        raw_sources_dir=dst_root / "_raw_sources",
        zip_path=dst_zip,
    )


def rewrite_metadata_from_json(target_dir: Path, records: List[Dict[str, Any]], csv_bom: bool = True) -> None:
    """Persist updated records to both metadata.json and metadata.csv."""
    (target_dir / "metadata.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    enc = "utf-8-sig" if csv_bom else "utf-8"
    fieldnames = list(records[0].keys()) if records else list(METADATA_COLUMNS)
    with open(target_dir / "metadata.csv", "w", encoding=enc, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def make_hot_edge_samples(
    side: str = "head",
    edge_dbfs: float = -9.9,
    duration_sec: float = 16.0,
    sr: int = TARGET_SR,
) -> np.ndarray:
    """Synthesize -16 LUFS stereo audio with a hot vocal-band edge cut."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Normal body near -16 LUFS
    sig = 0.14 * np.sin(2.0 * math.pi * 440.0 * t)
    edge_len = int(round(0.200 * sr))
    amp = (10.0 ** (edge_dbfs / 20.0)) * math.sqrt(2.0)
    hot = amp * np.sin(2.0 * math.pi * 600.0 * t[:edge_len])
    if side == "head":
        sig[:edge_len] = hot
    else:
        sig[-edge_len:] = hot
    return np.column_stack([sig, sig])


def make_masked_fade_tail_samples(duration_sec: float = 16.0, sr: int = TARGET_SR) -> np.ndarray:
    """Synthesize mid-word -15.5 dBFS 600 Hz vocal tone at -250ms..-40ms with a fade to 0."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = 0.12 * np.sin(2.0 * math.pi * 440.0 * t)
    # Quiet head so head passes cleanly
    edge_len = int(round(0.250 * sr))
    sig[:edge_len] *= np.linspace(0.0, 0.05, edge_len)
    # Tail: -250ms..-50ms sustained -15.5 dBFS 600 Hz tone, -50ms..0ms fade down to 0
    s_250 = int(round(0.250 * sr))
    s_50 = int(round(0.050 * sr))
    amp = (10.0 ** (-15.5 / 20.0)) * math.sqrt(2.0)
    tail_t = np.arange(s_250, dtype=np.float64) / float(sr)
    tone = amp * np.sin(2.0 * math.pi * 600.0 * tail_t)
    env = np.ones(s_250, dtype=np.float64)
    env[-s_50:] = np.linspace(1.0, 0.0, s_50) ** 2
    sig[-s_250:] = tone * env
    return np.column_stack([sig, sig])
