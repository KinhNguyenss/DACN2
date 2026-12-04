"""Configuration, thresholds, blocklists, and canonical schemas for tests_e2e."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple


DEFAULT_BASE_DIR = Path(r"d:\Workspace\DACN2")

LEGACY_DIRS: Tuple[str, ...] = ("DB14", "DB15", "DB16", "DB17")
LEGACY_FORBIDDEN_WAV_GLOBS: Tuple[str, ...] = (
    "*_OPEN.wav",
    "*_BODY.wav",
    "*_END.wav",
    "*_HOCON.wav",
)

LEGACY_PRESERVED_FILES: Dict[str, Tuple[str, ...]] = {
    "DB14": (
        "Dan-ca-bai-da-nang-que-em.mp3",
        "DB14 BODY.txt",
        "DB14 END.txt",
        "DB14 HOCON.txt",
    ),
    "DB15": (
        "Dan-ca-bai-hoi-an-mua-nuoc-lu.mp3",
        "DB15 BODY.txt",
        "DB15 END.txt",
        "DB15 HOCON.txt",
    ),
    "DB16": (
        "Dan-ca-bai-khuc-tinh-da-nang.mp3",
        "DB16 BODY.txt",
        "DB16 END.txt",
        "DB16 HOCON.txt",
    ),
    "DB17": (
        "dan-ca-nhac-choi.mp3",
        "DB17 BODY.txt",
        "DB17 END.txt",
        "DB17 HOCON.txt",
    ),
}
EXPECTED_PRESERVED_RAW_COUNT = 16

LEGACY_SOURCE_MP3_NAMES: Tuple[str, ...] = (
    "dan-ca-bai-da-nang-que-em.mp3",
    "dan-ca-bai-hoi-an-mua-nuoc-lu.mp3",
    "dan-ca-bai-khuc-tinh-da-nang.mp3",
    "dan-ca-nhac-choi.mp3",
)
LEGACY_SOURCE_TITLES: Tuple[str, ...] = (
    "đà nẵng quê em",
    "da nang que em",
    "hội an mùa nước lũ",
    "hoi an mua nuoc lu",
    "khúc tình đà nẵng",
    "khuc tinh da nang",
    "nhạc chòi",
    "nhac choi",
)

# Audio technical specifications (R3 / AC3)
TARGET_SR = 44100
TARGET_CH = 2
TARGET_WAV_SAMPWIDTH = 2
TARGET_WAV_BITS = 16
TARGET_MP3_BITRATE_NOMINAL = 320_000
TARGET_MP3_BITRATE_MIN = 310_000
TARGET_MP3_BITRATE_MAX = 330_000

MIN_DUR_SEC = 15.0
MAX_DUR_SEC = 60.0
WAV_MP3_DUR_DIFF_MAX_SEC = 0.15

TARGET_LUFS = -16.0
MIN_LUFS = -17.0
MAX_LUFS = -15.0
MEAN_LUFS_TOLERANCE = 0.5
MAX_PEAK_DBFS = 0.0
WAV_MP3_LUFS_DIFF_MAX = 0.6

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

# Public provenance & AI/pop/ca-kich exclusion blocklist (R2 / AC2)
EXCLUDED_SOURCE_PATTERNS: Tuple[str, ...] = (
    "plprixinips3u",
    "0xezpvdd6f0",
    "uckolqkkbdhy1ygf-9hu6-pa",
    "pop fusion",
    "ai cover",
    "suno ai",
    "udio ai",
)

EXCLUDED_WORD_REGEXES: Tuple[str, ...] = (
    r"\bdb1[4567]\b",
    r"\bai\s+hat\b",
    r"\bai\s+hát\b",
)

ALLOWED_PLATFORMS: Tuple[str, ...] = ("youtube", "web_archive", "portal_archive", "gdrive")
ALLOWED_SOURCE_TYPES: Tuple[str, ...] = (
    "single_card",
    "chaptered_game",
    "staged_simulation",
    "festival_session",
    "portal_archive",
)

# Lyrics & prompt contracts (R4 / AC5-AC6)
REQUIRED_LYRICS_TAGS: Tuple[str, ...] = ("[intro]", "[verse]", "[outro]")
ALLOWED_LYRICS_TAGS: Tuple[str, ...] = (
    "[intro]",
    "[verse]",
    "[outro]",
    "[chorus]",
    "[bridge]",
    "[instrumental]",
)

PROMPT_GROUP_ORIGIN: Tuple[str, ...] = ("vietnamese folk", "bai choi")
PROMPT_GROUP_INSTRUMENTS: Tuple[str, ...] = (
    "dan nhi",
    "moon lute",
    "bamboo flute",
    "wooden clapper",
    "folk drum",
    "dan bau",
    "song loan",
)
PROMPT_GROUP_VOCAL: Tuple[str, ...] = (
    "male vocal",
    "female vocal",
    "duet vocal",
    "folk vocal",
    "instrumental",
)
PROMPT_GROUP_ACOUSTIC: Tuple[str, ...] = ("acoustic", "pentatonic")

# 20-column metadata schema (PROJECT.md:65 + Table 2.3)
METADATA_COLUMNS: Tuple[str, ...] = (
    "id",
    "file_path",
    "mp3_path",
    "duration",
    "source",
    "source_url",
    "source_title",
    "license",
    "card_name",
    "pho",
    "melody",
    "form",
    "vocal",
    "instruments",
    "bpm",
    "mood",
    "tags",
    "lyrics",
    "quality",
    "status",
)

ALLOWED_MELODY_ENUMS: Tuple[str, ...] = (
    "xuan_nu",
    "co_ban",
    "xang_xe",
    "ho_quang",
    "noi_tho",
    "khac",
)
ALLOWED_FORM_ENUMS: Tuple[str, ...] = ("ho_thai", "hat", "ca_kich", "hoa_tau")
ALLOWED_VOCAL_ENUMS: Tuple[str, ...] = ("nam", "nu", "song_ca", "khong_loi")
DISALLOWED_PLACEHOLDER_LABELS: Tuple[str, ...] = (
    "bai_choi_can_gan_nhan",
    "can_gan_nhan",
    "unknown",
    "nhap",
)

VOCAL_TO_PROMPT_TAG: Dict[str, str] = {
    "nam": "male vocal",
    "nu": "female vocal",
    "song_ca": "duet vocal",
    "khong_loi": "instrumental",
}

MIN_BPM = 50
MAX_BPM = 160
MIN_QUALITY = 1
MAX_QUALITY = 5

# Prohibited temporary / artifact files inside dataset_baichoi/ or ZIP
COLAB_ZIP_NAME = "dataset_baichoi_colab.zip"
FORBIDDEN_TEMP_NAMES: Tuple[str, ...] = (
    "_tmp",
    "__MACOSX",
    ".DS_Store",
    "Thumbs.db",
)
FORBIDDEN_TEMP_EXTS: Tuple[str, ...] = (".zip", ".part", ".ytdl", ".tmp", ".m4a", ".webm", ".opus")


def _truthy_env(name: str) -> bool:
    val = os.environ.get(name, "").strip().lower()
    return val in ("1", "true", "yes", "on")


@dataclass
class E2EConfig:
    """Runtime configuration for opaque-box E2E validation."""

    base_dir: Path = field(default_factory=lambda: Path(os.environ.get("E2E_BASE_DIR", str(DEFAULT_BASE_DIR))))
    target_dir: Path | None = None
    raw_sources_dir: Path | None = None
    zip_path: Path | None = None
    self_test: bool = field(default_factory=lambda: _truthy_env("E2E_SELF_TEST") or _truthy_env("TEST_E2E_SELF_TEST"))
    max_workers: int = 4

    def __post_init__(self) -> None:
        self.base_dir = Path(self.base_dir)
        if self.target_dir is None:
            env_target = os.environ.get("E2E_TARGET_DIR")
            self.target_dir = Path(env_target) if env_target else (self.base_dir / "dataset_baichoi")
        else:
            self.target_dir = Path(self.target_dir)

        if self.raw_sources_dir is None:
            env_raw = os.environ.get("E2E_RAW_SOURCES_DIR")
            self.raw_sources_dir = Path(env_raw) if env_raw else (self.base_dir / "_raw_sources")
        else:
            self.raw_sources_dir = Path(self.raw_sources_dir)

        if self.zip_path is None:
            env_zip = os.environ.get("E2E_ZIP_PATH")
            self.zip_path = Path(env_zip) if env_zip else (self.base_dir / "dataset_baichoi_colab.zip")
        else:
            self.zip_path = Path(self.zip_path)


_ACTIVE_CONFIG: E2EConfig | None = None


def set_active_config(cfg: E2EConfig) -> None:
    """Register active E2EConfig for unittest suite discovery."""
    global _ACTIVE_CONFIG
    _ACTIVE_CONFIG = cfg


def get_active_config() -> E2EConfig:
    """Return active E2EConfig, initializing from environment if unset."""
    global _ACTIVE_CONFIG
    if _ACTIVE_CONFIG is None:
        _ACTIVE_CONFIG = E2EConfig()
    return _ACTIVE_CONFIG
