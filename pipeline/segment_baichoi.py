"""Zero-Bleed Whole-Card Segmentation Pipeline for Hoi danh Bai Choi (Milestone M3).

Implements a 4-stage acoustic-first + LUFS-projected + faster-whisper ASR pipeline:
  Stage 1: Streaming 16 kHz acoustic envelope, stereo-equivalent BS.1770 gated local LUFS,
           300-3500 Hz vocal-band RMS, and candidate valley / active-window extraction.
  Stage 2: Resumable single-model faster-whisper base (int8, vad_filter=False, beam_size=1)
           ASR on active candidate chunks with atomic per-source caching in _raw_sources/asr_cache/.
  Stage 3: Whole-card [intro] + [verse] + [outro] span pairing via canonical & dialectal
           lexicon matching + medley/speech/ca-kich rejection guards.
  Stage 4: 10 ms fine boundary snapping with chu ngan decay verification, self-contained
           Zero-Bleed boundary audit, dual WAV/MP3 standardization, and UTF-8 NFC manifest emission.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
import gc
import hashlib
import json
import math
import re
import subprocess
import sys
import time
import unicodedata
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
from scipy.signal import butter, lfilter, sosfilt

from pipeline.audio_standardize import (
    TARGET_SR,
    _apply_micro_taper,
    compute_bs1770_lufs,
    decode_segment_stereo_44k,
    scan_boundary_samples,
    scan_wav_boundary,
    standardize_segment_pair,
)

DEFAULT_BASE_DIR = Path(r"d:\Workspace\DACN2")
SOURCE_MANIFEST_REL = Path("_raw_sources/source_manifest.json")
LEXICON_REL = Path("_raw_sources/scripts/canonical_cards_lexicon.json")
ASR_CACHE_REL = Path("_raw_sources/asr_cache")
SEGMENTS_MANIFEST_REL = Path("_raw_sources/segments_manifest.json")
OUT_DATA_REL = Path("dataset_baichoi/data")

EXCLUDED_PATTERNS: Tuple[str, ...] = (
    "plprixinips3u",
    "0xezpvdd6f0",
    "uckolqkkbdhy1ygf-9hu6-pa",
    "pop fusion",
    "ai cover",
    "suno ai",
    "udio ai",
    "đà nẵng quê em",
    "da nang que em",
    "hội an mùa nước lũ",
    "hoi an mua nuoc lu",
    "khúc tình đà nẵng",
    "khuc tinh da nang",
    "nhạc chòi",
    "nhac choi",
)

EXCLUDED_WORD_REGEXES: Tuple[str, ...] = (
    r"\bdb1[4567]\b",
    r"\bai\s+hat\b",
    r"\bai\s+hát\b",
)

PHO_CANONICAL_LABELS: Dict[str, str] = {
    "pho_van": "Pho Văn",
    "pho_van_van": "Pho Vạn",
    "pho_sach": "Pho Sách",
    "special_black_cards_33_deck": "Quân Đen đặc biệt",
}

BAICHOI_INITIAL_PROMPT = "Hội đánh Bài Chòi miền Trung, chính chòi lẳng lặng mà nghe, ơ là con."

# Dialectal / ASR phonetic drift equivalents -> canonical card ID
EXTRA_PHONETIC_ALIASES: Dict[str, str] = {
    "thai tu": "ong_tu",
    "tu cang": "ong_tu",
    "ong am do": "ong_am",
    "ba ga": "ba_ga",
    "bac ga": "ba_ga",
    "con ba ga": "ba_ga",
    "tam ga": "ba_ga",
    "tu sac": "tu_sach",
    "tu xach": "tu_sach",
    "bon sach": "tu_sach",
    "bat que": "bach_hue",
    "bach hoa": "bach_hue",
    "bach tuyet": "bach_hue",
    "nhut bach": "bach_hue",
    "nho ngheu": "nhi_ngheo",
    "nhi ngheu": "nhi_ngheo",
    "con nhi ngheo": "nhi_ngheo",
    "ong ong": "ong_am",
    "am am": "ong_am",
    "chinh la goi": "chin_goi",
    "cuu goi": "chin_goi",
    "ngu tro": "ngu_trot",
    "nam trot": "ngu_trot",
    "tu moc": "tu_moc",
    "bon moc": "tu_moc",
    "ban hai": "banh_hai",
    "trang hai": "banh_hai",
    "nhi trang": "banh_hai",
    "cuu dieu": "cuu_dieu",
    "chin dieu": "cuu_dieu",
    "chin cu": "chin_cu",
    "cuu cu": "chin_cu",
    "tam cu": "chin_cu",
    "nhut noc": "nhut_noc",
    "nhat noc": "nhut_noc",
    "nhung noc": "nhut_noc",
    "con noc": "nhut_noc",
    "ban bong": "bat_bong",
    "bat bong": "bat_bong",
    "luc cho": "luc_chang",
    "sau chang": "luc_chang",
    "tac mieng": "tam_mieng",
    "bat mieng": "tam_mieng",
    "bay thua": "bay_thua",
    "that thua": "bay_thua",
    "cuu chua": "cuu_chua",
    "chin chua": "cuu_chua",
    "cu chua": "cuu_chua",
    "that vung": "that_vung",
    "bay vung": "that_vung",
    "ngu dum": "ngu_dum",
    "nam dum": "ngu_dum",
    "ngu ruot": "ngu_ruot",
    "nam ruot": "ngu_ruot",
    "ngu rui": "ngu_ruot",
    "nhut tro": "nhut_tro",
    "nhat tro": "nhut_tro",
    "nhi bi": "nhi_bi",
    "thang bi": "nhi_bi",
    "tam quang": "tam_quang",
    "ba quang": "tam_quang",
    "tu tuong": "tu_tuong",
    "bon tuong": "tu_tuong",
    "ba bung": "ba_bung",
    "tam bung": "ba_bung",
    "sau buong": "sau_buong",
    "luc buong": "sau_buong",
    "sau mieng": "sau_mieng",
    "luc mieng": "sau_mieng",
    "la lieu": "la_lieu",
    "that lieu": "la_lieu",
    "tam day": "tam_day",
    "bat day": "tam_day",
    "ong am muc": "ong_am_den",
    "ong tu den": "tu_cang_den",
}

COLLISION_PRIORS: Dict[str, Tuple[str, str]] = {
    # ambiguous folded phrase -> (southern/binh_dinh/khanh_hoa ID, quang_nam/hoi_an/da_nang ID)
    "sau ghe": ("sau_mieng", "sau_buong"),
    "bay lieu": ("la_lieu", "bay_thua"),
    "tam bong": ("tam_mieng", "bat_bong"),
}

CLOSING_CUES: Tuple[str, ...] = (
    "o la con",
    "oi con",
    "la con",
    "la cay",
    "ay la",
    "chinh la",
    "ho la con",
    "ay la con",
    "day la con",
    "ten con",
)

OPENING_CUES: Tuple[str, ...] = (
    "lang lang ma nghe",
    "chinh choi",
    "ho thai",
    "con gi",
    "day la con",
    "chieu chieu",
    "ai oi",
    "ba con oi",
    "nghe choi",
)

SPEECH_LESSON_MARKERS: Tuple[str, ...] = (
    "hoc hat",
    "cac em",
    "tap hat",
    "bai hoc",
    "huong dan",
    "xin chao quy vi",
    "kinh thua quy vi",
    "chuong trinh xin",
    "gioi thieu ve",
    "chuc mung",
    "giai thuong",
    "ban giam khao",
    "ket thuc chuong trinh",
)

HALLUCINATED_VTT_MARKERS: Tuple[str, ...] = (
    "squishy berserker",
    "dieu hoa khong khi",
    "khong a khong a",
)

# 16 kHz filter constants for fast streaming Stage 1
SR_16K = 16000
HOP_16K = 800  # 50 ms
SOS_VOC_16K = butter(4, [300.0, 3500.0], btype="bandpass", fs=SR_16K, output="sos")


def _kweight_coeffs(sr: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    f0, G, Q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    K = math.tan(math.pi * f0 / sr)
    Vh = 10.0 ** (G / 20.0)
    Vb = Vh ** 0.4996667741545416
    a0 = 1.0 + K / Q + K * K
    b1 = np.array([(Vh + Vb * K / Q + K * K) / a0, 2.0 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0])
    a1 = np.array([1.0, 2.0 * (K * K - 1.0) / a0, (1.0 - K / Q + K * K) / a0])

    f0_2, Q_2 = 38.13547087602444, 0.5003270373238773
    K2 = math.tan(math.pi * f0_2 / sr)
    a0_2 = 1.0 + K2 / Q_2 + K2 * K2
    b2 = np.array([1.0 / a0_2, -2.0 / a0_2, 1.0 / a0_2])
    a2 = np.array([1.0, 2.0 * (K2 * K2 - 1.0) / a0_2, (1.0 - K2 / Q_2 + K2 * K2) / a0_2])
    return b1, a1, b2, a2


KB1_16K, KA1_16K, KB2_16K, KA2_16K = _kweight_coeffs(SR_16K)


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text or "")


def fold_vi(text: str) -> str:
    s = nfc(text).replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", s)
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", stripped)).strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1048576)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def is_excluded_source(entry: Dict[str, Any]) -> Optional[str]:
    if entry.get("authenticity_verified") is not True:
        return "authenticity_verified!=True"
    if entry.get("is_excluded_ai_or_pop") is True:
        return "is_excluded_ai_or_pop==True"
    combined = " ".join(
        str(entry.get(k, "")) for k in ("source_id", "source_url", "source_title", "channel_or_portal", "local_audio_path")
    )
    low = combined.lower()
    folded = fold_vi(combined)
    for pat in EXCLUDED_PATTERNS:
        if pat in low or pat in folded:
            return f"matched_blocklist:{pat}"
    for rx in EXCLUDED_WORD_REGEXES:
        if re.search(rx, low) or re.search(rx, folded):
            return f"matched_blocklist:{rx}"
    return None


@dataclass
class CardInfo:
    card_id: str
    canonical: str
    pho_key: str
    pho_label: str
    aliases: List[str]
    is_black_card: bool


class CardLexiconMatcher:
    """Canonical + dialectal card matcher prioritizing canonical exact > unique alias > regional prior."""

    def __init__(self, lexicon_path: Path) -> None:
        raw = json.loads(lexicon_path.read_text(encoding="utf-8"))
        self.cards: Dict[str, CardInfo] = {}
        self.exact_canonical_folded: Dict[str, str] = {}
        self.exact_canonical_raw: Dict[str, str] = {}
        self.unique_aliases: Dict[str, str] = {}
        self.ambiguous_aliases: Dict[str, List[str]] = {}

        pho_map = raw.get("pho", {})
        for pho_key, entries in pho_map.items():
            pho_label = PHO_CANONICAL_LABELS.get(pho_key, "Pho Văn")
            is_black = pho_key == "special_black_cards_33_deck"
            for item in entries:
                cid = str(item["id"])
                canon = nfc(str(item["canonical"]))
                aliases = [nfc(str(a)) for a in item.get("aliases", [])]
                ci = CardInfo(
                    card_id=cid,
                    canonical=canon,
                    pho_key=pho_key,
                    pho_label=pho_label,
                    aliases=aliases,
                    is_black_card=is_black,
                )
                self.cards[cid] = ci
                self.exact_canonical_raw[canon.lower()] = cid
                self.exact_canonical_folded[fold_vi(canon)] = cid

        # Register aliases without overriding canonical matches
        alias_candidates: Dict[str, List[str]] = {}
        for cid, ci in self.cards.items():
            for al in ci.aliases:
                fal = fold_vi(al)
                if fal and fal not in self.exact_canonical_folded:
                    alias_candidates.setdefault(fal, []).append(cid)
        for fal, cid_list in alias_candidates.items():
            uniq = sorted(set(cid_list))
            if len(uniq) == 1:
                self.unique_aliases[fal] = uniq[0]
            else:
                self.ambiguous_aliases[fal] = uniq

        for fal, cid in EXTRA_PHONETIC_ALIASES.items():
            if cid in self.cards and fal not in self.exact_canonical_folded and fal not in self.ambiguous_aliases:
                self.unique_aliases.setdefault(fal, cid)

    def match_text(
        self,
        text: str,
        region: str = "",
        card_hints: Sequence[str] = (),
    ) -> List[Tuple[str, str, int]]:
        """Return list of (card_id, matched_phrase_folded, char_pos) sorted by char_pos."""
        if not text or not text.strip():
            return []
        low = nfc(text).lower()
        folded = fold_vi(text)
        # Collapse isolated split single-letter tokens (e.g. "ba g a" -> "ba ga")
        folded_compact = re.sub(r"\b([a-z])\s+([a-z])\b", r"\1\2", folded)
        has_black_cue = ("den" in folded.split()) or ("muc" in folded.split()) or ("đen" in low)
        hits: List[Tuple[str, str, int, int]] = []  # (cid, phrase, pos, priority)

        # Priority 1: Exact canonical accented match mapped into folded coordinate space
        for phrase, cid in self.exact_canonical_raw.items():
            if self.cards[cid].is_black_card and not has_black_cue:
                continue
            for m in re.finditer(rf"(?<!\w){re.escape(phrase)}(?!\w)", low):
                prefix_fold = fold_vi(low[: m.start()])
                pos_fold = len(prefix_fold) + (1 if prefix_fold else 0)
                hits.append((cid, fold_vi(phrase), pos_fold, 0))

        # Priority 2: Canonical folded match
        for target_fold in (folded, folded_compact) if folded_compact != folded else (folded,):
            for phrase, cid in self.exact_canonical_folded.items():
                if self.cards[cid].is_black_card and not has_black_cue:
                    continue
                for m in re.finditer(rf"\b{re.escape(phrase)}\b", target_fold):
                    hits.append((cid, phrase, m.start(), 1))

            # Priority 3: Unique alias & dialectal phonetic drift match
            for phrase, cid in self.unique_aliases.items():
                if self.cards[cid].is_black_card and not has_black_cue:
                    continue
                for m in re.finditer(rf"\b{re.escape(phrase)}\b", target_fold):
                    hits.append((cid, phrase, m.start(), 2))

            # Priority 4: Ambiguous alias collision tie-break
            for phrase, cids in self.ambiguous_aliases.items():
                for m in re.finditer(rf"\b{re.escape(phrase)}\b", target_fold):
                    chosen = self._tie_break(phrase, cids, region, card_hints)
                    hits.append((chosen, phrase, m.start(), 3))

        # Deduplicate overlapping hits, preferring higher priority (smaller int)
        hits.sort(key=lambda x: (x[2], x[3], -len(x[1])))
        deduped: List[Tuple[str, str, int]] = []
        seen_spans: List[Tuple[int, int]] = []
        for cid, phrase, pos, _prio in hits:
            end_pos = pos + len(phrase)
            if any(not (end_pos <= s0 or pos >= s1) for s0, s1 in seen_spans):
                continue
            seen_spans.append((pos, end_pos))
            deduped.append((cid, phrase, pos))
        return deduped

    def _tie_break(self, phrase: str, cids: List[str], region: str, card_hints: Sequence[str]) -> str:
        for h in card_hints:
            if h in cids:
                return h
        if phrase in COLLISION_PRIORS:
            south_id, north_id = COLLISION_PRIORS[phrase]
            if region in ("quang_nam", "hoi_an", "da_nang", "quang_ngai"):
                return north_id
            return south_id
        return cids[0]


def _gated_lufs_stereo_equiv(pk_50ms: np.ndarray) -> float:
    if len(pk_50ms) < 8:
        return -23.0
    cs = np.concatenate([[0.0], np.cumsum(2.0 * pk_50ms)])
    z = (cs[8:] - cs[:-8]) / 8.0
    lj = -0.691 + 10.0 * np.log10(np.maximum(1e-20, z))
    m1 = lj > -70.0
    if not np.any(m1):
        return -70.0
    g1 = -0.691 + 10.0 * math.log10(max(1e-20, float(np.mean(z[m1])))) - 10.0
    m2 = m1 & (lj > g1)
    if not np.any(m2):
        return -70.0
    return -0.691 + 10.0 * math.log10(max(1e-20, float(np.mean(z[m2]))))


def stage1_acoustic_scan(audio_path: Path) -> Dict[str, Any]:
    """Stream 16 kHz mono audio in 30s chunks to compute LUFS-projected valleys & active windows."""
    chunk_frames = 600  # 30s
    chunk_bytes = chunk_frames * HOP_16K * 2
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-i", str(audio_path), "-ar", str(SR_16K), "-ac", "1", "-f", "s16le", "pipe:1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    zi_v = np.zeros((SOS_VOC_16K.shape[0], 2), dtype=np.float64)
    zi_1 = np.zeros(2, dtype=np.float64)
    zi_2 = np.zeros(2, dtype=np.float64)
    rf_list, rv_list, pk_list = [], [], []
    total_samples = 0
    rem = b""
    assert proc.stdout is not None
    while True:
        buf = proc.stdout.read(chunk_bytes)
        if not buf:
            break
        data = rem + buf
        usable = (len(data) // (HOP_16K * 2)) * (HOP_16K * 2)
        rem = data[usable:]
        if usable == 0:
            continue
        x = np.frombuffer(data[:usable], dtype="<i2").astype(np.float64) / 32768.0
        total_samples += len(x)
        xv, zi_v = sosfilt(SOS_VOC_16K, x, zi=zi_v)
        x1, zi_1 = lfilter(KB1_16K, KA1_16K, x, zi=zi_1)
        xk, zi_2 = lfilter(KB2_16K, KA2_16K, x1, zi=zi_2)
        nf = len(x) // HOP_16K
        xf = x.reshape(nf, HOP_16K)
        xvf = xv.reshape(nf, HOP_16K)
        xkf = xk.reshape(nf, HOP_16K)
        rf_list.append(10.0 * np.log10(np.maximum(1e-12, np.mean(xf * xf, axis=1))))
        rv_list.append(10.0 * np.log10(np.maximum(1e-12, np.mean(xvf * xvf, axis=1))))
        pk_list.append(np.mean(xkf * xkf, axis=1))
    proc.wait()

    if not rf_list:
        return {
            "duration_sec": 0.0,
            "file_lufs": -70.0,
            "valleys": [],
            "soft_valleys": [],
            "candidate_windows": [],
            "r_full_proj": [],
            "r_voc_proj": [],
        }

    r_full = np.concatenate(rf_list)
    r_voc = np.concatenate(rv_list)
    pk = np.concatenate(pk_list)
    nf = len(r_full)
    dur = total_samples / float(SR_16K)
    file_lufs = _gated_lufs_stereo_equiv(pk)

    loc = np.full(nf, file_lufs, dtype=np.float64)
    for c in range(0, nf, 100):  # 5s step, 25s window
        gl = _gated_lufs_stereo_equiv(pk[max(0, c - 250) : min(nf, c + 250)])
        if gl < -50.0:
            gl = file_lufs
        loc[max(0, c - 50) : min(nf, c + 50)] = gl

    shift = np.clip(-16.0 - loc, -15.0, 18.0)
    rf_p = r_full + shift
    rv_p = r_voc + shift

    def _find_valleys(rf_thr: float, rv_thr: float, min_frames: int) -> List[float]:
        mask = (rf_p <= rf_thr) & (rv_p <= rv_thr)
        out: List[float] = []
        i = 0
        while i < nf:
            if mask[i]:
                j = i
                while j < nf and mask[j]:
                    j += 1
                if j - i >= min_frames:
                    k = i + int(np.argmin(rf_p[i:j]))
                    out.append(round(k * 0.05, 2))
                i = j
            else:
                i += 1
        if nf >= 3 and np.mean(rf_p[:3]) <= rf_thr and np.mean(rv_p[:3]) <= rv_thr:
            if not out or out[0] > 0.25:
                out.insert(0, 0.0)
        if nf >= 3 and np.mean(rf_p[-3:]) <= rf_thr and np.mean(rv_p[-3:]) <= rv_thr:
            if not out or (dur - out[-1]) > 0.25:
                out.append(round(dur, 2))
        return out

    valleys = _find_valleys(-24.5, -26.0, 5)  # >= 250 ms
    soft_valleys = _find_valleys(-22.0, -24.5, 4)  # >= 200 ms fallback

    # Build candidate active windows from valley pairs spanning [15.0, 60.0]s
    # where interior has real vocal/musical activity and >= 5.5 dB contrast over edges.
    all_v = sorted(set(valleys + soft_valleys))
    cs_lin = np.concatenate([[0.0], np.cumsum(10.0 ** (rf_p / 10.0))])
    cs_voc = np.concatenate([[0], np.cumsum((rv_p > -28.0).astype(np.int64))])
    raw_intervals: List[Tuple[float, float]] = []
    for ii in range(len(all_v)):
        a = all_v[ii]
        ia = min(nf - 1, max(0, int(round(a / 0.05))))
        for jj in range(ii + 1, len(all_v)):
            b = all_v[jj]
            d = b - a
            if d < 15.0:
                continue
            if d > 60.5:
                break
            ib = min(nf, max(ia + 1, int(round(b / 0.05))))
            i0 = min(ib - 1, ia + 10)
            i1 = max(ia + 1, ib - 10)
            cnt = i1 - i0
            if cnt < 20:
                continue
            body_rms = 10.0 * math.log10(max(1e-12, float((cs_lin[i1] - cs_lin[i0]) / cnt)))
            vocal_ratio = float(cs_voc[i1] - cs_voc[i0]) / cnt
            edge_max = max(float(rf_p[ia]), float(rf_p[min(nf - 1, ib - 1)]))
            if body_rms >= -23.0 and (body_rms - edge_max) >= 5.5 and vocal_ratio >= 0.25:
                raw_intervals.append((max(0.0, a - 1.5), min(dur, b + 1.5)))

    merged_raw: List[List[float]] = []
    for s0, s1 in raw_intervals:
        if merged_raw and s0 <= merged_raw[-1][1] + 2.0:
            merged_raw[-1][1] = max(merged_raw[-1][1], s1)
        else:
            merged_raw.append([round(s0, 2), round(s1, 2)])

    merged: List[List[float]] = []
    for s0, s1 in merged_raw:
        cur = s0
        while cur < s1:
            nxt = min(s1, cur + 240.0)
            merged.append([round(cur, 2), round(nxt, 2)])
            if nxt >= s1:
                break
            cur = nxt - 3.0

    return {
        "duration_sec": round(dur, 3),
        "file_lufs": round(file_lufs, 2),
        "valleys": valleys,
        "soft_valleys": soft_valleys,
        "candidate_windows": merged,
        "r_full_proj": [round(float(v), 1) for v in rf_p],
        "r_voc_proj": [round(float(v), 1) for v in rv_p],
    }


def decode_chunk_16k_mono(audio_path: Path, start_sec: float, end_sec: float) -> np.ndarray:
    dur = max(0.1, end_sec - start_sec)
    cmd = ["ffmpeg", "-hide_banner", "-nostats"]
    if start_sec > 2.0:
        cmd.extend(["-ss", f"{start_sec - 2.0:.3f}", "-i", str(audio_path), "-ss", "2.000"])
    else:
        cmd.extend(["-i", str(audio_path), "-ss", f"{start_sec:.3f}"])
    cmd.extend(["-t", f"{dur:.3f}", "-ar", str(SR_16K), "-ac", "1", "-f", "f32le", "pipe:1"])
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype="<f4").copy()


def load_vtt_cues(vtt_path_str: str) -> List[Dict[str, Any]]:
    """Parse VTT lines strictly as weak non-ground-truth card-name priors (discarding hallucinations)."""
    if not vtt_path_str:
        return []
    p = Path(vtt_path_str)
    if not p.is_file():
        return []
    raw_txt = p.read_text(encoding="utf-8", errors="replace")
    folded_all = fold_vi(raw_txt)
    for bad in HALLUCINATED_VTT_MARKERS:
        if bad in folded_all:
            return []

    def _ts(s: str) -> float:
        parts = s.replace(",", ".").split(":")
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        return 0.0

    cues: List[Dict[str, Any]] = []
    blocks = re.split(r"\r?\n\r?\n", raw_txt)
    ts_re = re.compile(r"(\d{1,2}:\d{2}:\d{2}[.,]\d{3}|\d{1,2}:\d{2}[.,]\d{3})\s*-->\s*(\d{1,2}:\d{2}:\d{2}[.,]\d{3}|\d{1,2}:\d{2}[.,]\d{3})")
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if not lines:
            continue
        m = ts_re.search(lines[0])
        if not m and len(lines) > 1:
            m = ts_re.search(lines[1])
            txt_lines = lines[2:]
        else:
            txt_lines = lines[1:]
        if not m:
            continue
        clean = re.sub(r"<[^>]+>", " ", " ".join(txt_lines))
        clean = re.sub(r"\s+", " ", clean).strip()
        if clean:
            cues.append({"start": _ts(m.group(1)), "end": _ts(m.group(2)), "text": nfc(clean)})
    return cues


def _find_valleys_in_arrays(
    rf_p: np.ndarray,
    rv_p: np.ndarray,
    dur: float,
    rf_thr: float,
    rv_thr: float,
    min_frames: int,
) -> List[float]:
    nf = len(rf_p)
    if nf == 0:
        return []
    mask = (rf_p <= rf_thr) & (rv_p <= rv_thr)
    out: List[float] = []
    i = 0
    while i < nf:
        if mask[i]:
            j = i
            while j < nf and mask[j]:
                j += 1
            if j - i >= min_frames:
                k = i + int(np.argmin(rf_p[i:j]))
                out.append(round(k * 0.05, 2))
            i = j
        else:
            i += 1
    if nf >= 3 and np.mean(rf_p[:3]) <= rf_thr and np.mean(rv_p[:3]) <= rv_thr:
        if not out or out[0] > 0.25:
            out.insert(0, 0.0)
    if nf >= 3 and np.mean(rf_p[-3:]) <= rf_thr and np.mean(rv_p[-3:]) <= rv_thr:
        if not out or (dur - out[-1]) > 0.25:
            out.append(round(dur, 2))
    return out


def _is_asr_cache_usable(cached: Dict[str, Any], audio_sha: str, whisper_model: str) -> bool:
    if (
        cached.get("audio_sha256") != audio_sha
        or cached.get("model_name") != whisper_model
        or cached.get("temperature") != 0.0
        or cached.get("stage", "asr_complete") != "asr_complete"
    ):
        return False
    dur = float(cached.get("duration_sec", 0.0))
    cov = sum(w[1] - w[0] for w in cached.get("candidate_windows", []))
    if dur > 0.0 and dur <= 1800.0 and cov < 0.75 * dur and cached.get("asr_full_cov") is not True:
        return False
    return True


def transcribe_or_load_cache(
    entry: Dict[str, Any],
    cache_dir: Path,
    model_holder: List[Any],
    resume: bool = True,
    cpu_threads: int = 2,
    whisper_model: str = "base",
    device: str = "cpu",
) -> Dict[str, Any]:
    """Run Stage 1 + Stage 2 ASR on active candidate windows, with atomic per-source caching."""
    sid = str(entry["source_id"])
    audio_path = Path(entry["local_audio_path"])
    cache_path = cache_dir / f"{sid}.json"
    audio_sha = sha256_file(audio_path)

    if resume and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if _is_asr_cache_usable(cached, audio_sha, whisper_model):
                return cached
        except Exception:
            pass

    s1 = None
    if resume and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                cached.get("audio_sha256") == audio_sha
                and cached.get("stage") in ("stage1_only", "asr_complete")
                and cached.get("stage1_ver") == 2
            ):
                s1 = cached
        except Exception:
            s1 = None

    if s1 is None:
        s1 = stage1_acoustic_scan(audio_path)

    dur_sec = float(s1["duration_sec"])
    raw_windows = list(s1["candidate_windows"])
    cov_sec = sum(w[1] - w[0] for w in raw_windows)
    asr_full_cov = False
    if dur_sec > 0.0 and dur_sec <= 1800.0 and cov_sec < 0.75 * dur_sec:
        raw_windows = [[0.0, round(dur_sec, 2)]]
        asr_full_cov = True

    windows: List[List[float]] = []
    for raw_s, raw_e in raw_windows:
        cur = float(raw_s)
        end_lim = float(raw_e)
        while cur < end_lim:
            nxt = min(end_lim, cur + 60.0)
            windows.append([round(cur, 2), round(nxt, 2)])
            if nxt >= end_lim:
                break
            cur = nxt - 2.0
    asr_segments: List[Dict[str, Any]] = []
    skip_reason = ""

    if not windows:
        skip_reason = "no_viable_zero_bleed_valleys"
    else:
        if model_holder[0] is None:
            from faster_whisper import WhisperModel

            compute_type = "float16" if device == "cuda" else "int8"
            model_holder[0] = WhisperModel(
                whisper_model,
                device=device,
                compute_type=compute_type,
                cpu_threads=cpu_threads,
                local_files_only=True,
            )
        model = model_holder[0]
        prev_end_covered = -1.0
        for ci, (w_start, w_end) in enumerate(windows, 1):
            chunk = decode_chunk_16k_mono(audio_path, w_start, w_end)
            if chunk.size < SR_16K * 2:
                continue
            t_c = time.time()
            try:
                segs, _ = model.transcribe(
                    chunk,
                    language="vi",
                    beam_size=1,
                    best_of=1,
                    temperature=0.0,
                    vad_filter=False,
                    condition_on_previous_text=False,
                    hallucination_silence_threshold=1.5,
                    no_repeat_ngram_size=3,
                    word_timestamps=True,
                    initial_prompt=BAICHOI_INITIAL_PROMPT,
                    no_speech_threshold=0.85,
                    log_prob_threshold=-1.8,
                )
                seg_list = list(segs)
            except RuntimeError as exc:
                if "mkl_malloc" in str(exc).lower():
                    model_holder[0] = None
                    gc.collect()
                    from faster_whisper import WhisperModel

                    compute_type = "float16" if device == "cuda" else "int8"
                    model_holder[0] = WhisperModel(
                        whisper_model,
                        device=device,
                        compute_type=compute_type,
                        cpu_threads=cpu_threads,
                        local_files_only=True,
                    )
                    model = model_holder[0]
                    segs, _ = model.transcribe(
                        chunk,
                        language="vi",
                        beam_size=1,
                        best_of=1,
                        temperature=0.0,
                        vad_filter=False,
                        condition_on_previous_text=False,
                        hallucination_silence_threshold=1.5,
                        no_repeat_ngram_size=3,
                        word_timestamps=True,
                        initial_prompt=BAICHOI_INITIAL_PROMPT,
                        no_speech_threshold=0.85,
                        log_prob_threshold=-1.8,
                    )
                    seg_list = list(segs)
                else:
                    raise
            print(f"  [{sid}] chunk {ci}/{len(windows)} [{w_start:.1f}-{w_end:.1f}s] -> {len(seg_list)} segs ({time.time()-t_c:.1f}s)", flush=True)
            for s in seg_list:
                txt = nfc(s.text.strip())
                if not txt:
                    continue
                s_abs = round(w_start + float(s.start), 3)
                e_abs = round(w_start + float(s.end), 3)
                if 0.5 * (s_abs + e_abs) <= prev_end_covered - 0.5:
                    continue
                words = []
                for w in (s.words or []):
                    wt = nfc(w.word.strip())
                    if wt:
                        ws = round(w_start + float(w.start), 3)
                        we = round(w_start + float(w.end), 3)
                        if 0.5 * (ws + we) <= prev_end_covered - 0.2:
                            continue
                        words.append(
                            {
                                "word": wt,
                                "start": ws,
                                "end": we,
                                "prob": round(float(getattr(w, "probability", 0.0)), 3),
                            }
                        )
                asr_segments.append(
                    {
                        "start": s_abs,
                        "end": e_abs,
                        "text": txt,
                        "words": words,
                    }
                )
            prev_end_covered = max(prev_end_covered, w_end)
        gc.collect()

    payload = {
        "source_id": sid,
        "audio_sha256": audio_sha,
        "model_name": whisper_model,
        "temperature": 0.0,
        "stage": "asr_complete",
        "stage1_ver": 2,
        "asr_full_cov": asr_full_cov,
        "duration_sec": s1["duration_sec"],
        "file_lufs": s1["file_lufs"],
        "valleys": s1["valleys"],
        "soft_valleys": s1["soft_valleys"],
        "candidate_windows": windows if asr_full_cov else s1["candidate_windows"],
        "r_full_proj": s1["r_full_proj"],
        "r_voc_proj": s1["r_voc_proj"],
        "asr_segments": asr_segments,
        "skip_reason": skip_reason,
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_cache = cache_path.with_name(f".{sid}_{uuid.uuid4().hex[:8]}.tmp.json")
    tmp_cache.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_cache, cache_path)
    return payload


def _words_in_span(asr_segments: List[Dict[str, Any]], t0: float, t1: float) -> Tuple[str, List[Dict[str, Any]]]:
    texts: List[str] = []
    words: List[Dict[str, Any]] = []
    for seg in asr_segments:
        if seg["end"] <= t0 or seg["start"] >= t1:
            continue
        seg_words = [w for w in seg.get("words", []) if (w["start"] + w["end"]) * 0.5 >= t0 and (w["start"] + w["end"]) * 0.5 <= t1]
        if seg_words:
            words.extend(seg_words)
            texts.append(" ".join(w["word"] for w in seg_words))
        elif seg["start"] >= t0 - 0.5 and seg["end"] <= t1 + 0.5:
            texts.append(seg["text"])
    return nfc(re.sub(r"\s+", " ", " ".join(texts)).strip()), words


def _find_card_anchors_in_source(
    entry: Dict[str, Any],
    cache: Dict[str, Any],
    matcher: CardLexiconMatcher,
) -> List[Dict[str, Any]]:
    """Identify candidate card reveals (closing anchors) with timestamps."""
    asr_segments: List[Dict[str, Any]] = cache.get("asr_segments", [])
    if not asr_segments:
        return []

    region = str(entry.get("region", ""))
    card_hints = entry.get("card_hints", [])
    chapters = entry.get("chapters", [])
    vtt_cues = load_vtt_cues(str(entry.get("subtitles_path", "")))

    # Build chapter prior map (skip intro/mc chapters like "Giới thiệu", "Vào hội")
    chapter_priors: List[Tuple[float, float, str]] = []
    for ch in chapters:
        hits = matcher.match_text(str(ch.get("title", "")), region=region, card_hints=card_hints)
        if hits:
            chapter_priors.append((float(ch["start_time"]), float(ch["end_time"]), hits[0][0]))

    anchors: List[Dict[str, Any]] = []
    # 1) Direct ASR closing / card anchors
    for idx, seg in enumerate(asr_segments):
        seg_txt = seg["text"]
        prev_txt = asr_segments[idx - 1]["text"] if idx > 0 and (seg["start"] - asr_segments[idx - 1]["end"]) < 3.5 else ""
        comb = f"{prev_txt} {seg_txt}".strip()
        f_comb = fold_vi(comb)
        hits = matcher.match_text(seg_txt, region=region, card_hints=card_hints)
        if not hits:
            continue
        has_closing_cue = any(cue in f_comb for cue in CLOSING_CUES)
        for cid, phrase, _pos in hits:
            # Estimate timestamp of hit inside segment words
            t_hit_start = float(seg["start"])
            t_hit_end = float(seg["end"])
            for w in seg.get("words", []):
                if phrase.split()[-1] in fold_vi(w["word"]):
                    t_hit_end = float(w["end"])
                    t_hit_start = min(t_hit_start, float(w["start"]))
            anchors.append(
                {
                    "card_id": cid,
                    "t_start": t_hit_start,
                    "t_end": t_hit_end,
                    "has_closing_cue": has_closing_cue,
                    "origin": "asr",
                }
            )

    # 2) Weak VTT/chapter corroboration ONLY where ASR found sung words in the same window
    #    (helps reverberant live recordings where Whisper base drifted on the card name)
    for cue in vtt_cues:
        hits = matcher.match_text(cue["text"], region=region, card_hints=card_hints)
        if not hits:
            continue
        f_cue = fold_vi(cue["text"])
        has_close = any(c in f_cue for c in CLOSING_CUES)
        t_mid = 0.5 * (cue["start"] + cue["end"])
        # Verify ASR actually has active voiced speech near t_mid
        _, nearby_words = _words_in_span(asr_segments, max(0.0, t_mid - 15.0), t_mid + 3.0)
        if len(nearby_words) < 6:
            continue
        for cid, _phrase, _pos in hits:
            already = any(a["card_id"] == cid and abs(a["t_end"] - cue["end"]) < 8.0 for a in anchors)
            if not already:
                anchors.append(
                    {
                        "card_id": cid,
                        "t_start": float(cue["start"]),
                        "t_end": float(cue["end"]),
                        "has_closing_cue": has_close,
                        "origin": "vtt_asr_corroborated",
                    }
                )

    for c0, c1, cid in chapter_priors:
        # Check if an ASR-detected closing/end pause exists inside the chapter
        _, ch_words = _words_in_span(asr_segments, c0, c1)
        if len(ch_words) < 10:
            continue
        already = any(a["card_id"] == cid and c0 <= a["t_end"] <= c1 for a in anchors)
        if not already:
            t_last = float(ch_words[-1]["end"])
            anchors.append(
                {
                    "card_id": cid,
                    "t_start": max(c0, t_last - 3.0),
                    "t_end": t_last,
                    "has_closing_cue": True,
                    "origin": "chapter_asr_corroborated",
                }
            )

    anchors.sort(key=lambda a: a["t_end"])
    return anchors


def _detect_medley_zones(anchors: List[Dict[str, Any]]) -> List[Tuple[float, float]]:
    """Identify rapid-fire multi-card medley zones (>= 4 distinct cards inside 45s) like SRC_0009."""
    asr_anchors = [a for a in anchors if a["origin"] == "asr"]
    zones: List[Tuple[float, float]] = []
    n = len(asr_anchors)
    for i in range(n):
        t0 = asr_anchors[i]["t_start"]
        distinct = {asr_anchors[i]["card_id"]}
        t1 = asr_anchors[i]["t_end"]
        for j in range(i + 1, n):
            if asr_anchors[j]["t_end"] - t0 > 45.0:
                break
            distinct.add(asr_anchors[j]["card_id"])
            t1 = asr_anchors[j]["t_end"]
        if len(distinct) >= 4:
            zones.append((max(0.0, t0 - 2.0), t1 + 2.0))
    # Merge zones
    merged: List[Tuple[float, float]] = []
    for a, b in sorted(zones):
        if merged and a <= merged[-1][1] + 5.0:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def _fine_snap_boundaries(
    raw_audio_path: Path,
    v_start: float,
    v_end: float,
    t_last_word_end: float,
    duration_total: float,
    edge_fade_ms: float = 12.0,
) -> Optional[Tuple[float, float]]:
    """Refine [v_start, v_end] at 10ms resolution with chu ngan decay, 5ms click guard, and Zero-Bleed check."""
    min_end = min(duration_total, t_last_word_end + 0.35)
    if v_end < min_end:
        v_end = min_end

    win0 = max(0.0, v_start - 1.5)
    win1 = min(duration_total, v_end + 2.5)
    if win1 - win0 < 15.2:
        return None
    try:
        pcm = decode_segment_stereo_44k(raw_audio_path, win0, win1)
    except Exception:
        return None

    n = pcm.shape[0]
    step = int(round(0.010 * TARGET_SR))  # 10 ms
    w5 = max(1, int(round(0.005 * TARGET_SR)))
    w100 = int(round(0.100 * TARGET_SR))
    w250 = int(round(0.250 * TARGET_SR))
    w500 = int(round(0.500 * TARGET_SR))
    fade_n = max(1, int(round((edge_fade_ms / 1000.0) * TARGET_SR)))

    # Precompute half-cosine taper weights for the first 5 ms to avoid BOUNDARY_CLICK_OR_NONZERO
    t_fade = np.linspace(0.0, math.pi, fade_n, endpoint=False, dtype=np.float64)
    ramp_in_5ms = (0.5 * (1.0 - np.cos(t_fade[:w5])))[:, None]
    ramp_out_5ms = ramp_in_5ms[::-1].copy()

    body_mid = pcm[min(n - 1, TARGET_SR) : max(TARGET_SR + 1, n - TARGET_SR)]
    if body_mid.size == 0:
        return None
    lufs_mid = compute_bs1770_lufs(body_mid, TARGET_SR)
    approx_shift = (-16.0 - lufs_mid) if math.isfinite(lufs_mid) else (-18.0 - 20.0 * math.log10(max(1e-9, float(np.sqrt(np.mean(body_mid * body_mid))))))
    approx_lin = 10.0 ** (approx_shift / 20.0)

    # Candidate head offsets relative to win0 inside [v_start - 1.2, v_start + 1.2]
    h_lo = max(0, int(round((max(0.0, v_start - 1.2) - win0) * TARGET_SR)))
    h_hi = min(n - int(15.2 * TARGET_SR), int(round((v_start + 1.2 - win0) * TARGET_SR)))
    h_cands: List[Tuple[float, int]] = []
    for idx in range(h_lo, max(h_lo + 1, h_hi + 1), step):
        if idx + w250 >= n:
            break
        rms100 = 20.0 * math.log10(max(1e-9, float(np.sqrt(np.mean(pcm[idx : idx + w100] ** 2))))) + approx_shift
        pk5 = 20.0 * math.log10(max(1e-9, float(np.max(np.abs(pcm[idx : idx + w5] * approx_lin * ramp_in_5ms)))))
        click_pen = 20.0 if pk5 > -24.5 else max(0.0, (pk5 + 26.0) * 1.5)
        h_cands.append((rms100 + click_pen, idx))
    if not h_cands:
        h_cands = [(0.0, int(round((v_start - win0) * TARGET_SR)))]
    h_cands.sort(key=lambda x: x[0])

    min_head = h_cands[0][1]
    t_lo = max(min_head + int(15.20 * TARGET_SR), int(round((max(min_end, v_end - 1.0) - win0) * TARGET_SR)))
    t_hi = min(n, min_head + int(59.45 * TARGET_SR), int(round((min(win1, v_end + 2.2) - win0) * TARGET_SR)))
    if t_hi <= t_lo:
        return None

    ref_lo = max(0, int(round((t_last_word_end - 3.0 - win0) * TARGET_SR)))
    ref_hi = min(n, int(round((t_last_word_end + 0.3 - win0) * TARGET_SR)))
    close_peak_db = (
        20.0 * math.log10(max(1e-9, float(np.sqrt(np.mean(pcm[ref_lo:ref_hi] ** 2))))) + approx_shift
        if ref_hi > ref_lo + w100
        else -16.0
    )

    t_cands: List[Tuple[float, int]] = []
    for idx in range(t_lo, t_hi + 1, step):
        if idx < w500:
            continue
        rms100 = 20.0 * math.log10(max(1e-9, float(np.sqrt(np.mean(pcm[idx - w100 : idx] ** 2))))) + approx_shift
        prev250 = 20.0 * math.log10(max(1e-9, float(np.sqrt(np.mean(pcm[idx - w500 : idx - w250] ** 2))))) + approx_shift
        pk5 = 20.0 * math.log10(max(1e-9, float(np.max(np.abs(pcm[idx - w5 : idx] * approx_lin * ramp_out_5ms)))))
        penalty = 15.0 if (rms100 > prev250 + 1.5 and rms100 > -32.0) else 0.0
        click_pen = 20.0 if pk5 > -24.5 else max(0.0, (pk5 + 26.0) * 1.5)
        decay_bonus = 0.0 if (close_peak_db - rms100) >= 8.0 else 4.0
        t_cands.append((rms100 + penalty + click_pen + decay_bonus, idx))
    if not t_cands:
        return None
    t_cands.sort(key=lambda x: x[0])

    zc_win = int(round(0.002 * TARGET_SR))
    mono = np.mean(pcm, axis=1)
    pairs = sorted(
        ((hs + ts, h_i, t_i) for hs, h_i in h_cands[:5] for ts, t_i in t_cands[:5]),
        key=lambda x: x[0],
    )
    for _score, raw_h, raw_t in pairs:
        h_a, h_b = max(0, raw_h - zc_win), min(n - 1, raw_h + zc_win)
        best_h = (h_a + int(np.argmin(np.abs(mono[h_a:h_b])))) if h_b > h_a else raw_h
        t_a, t_b = max(best_h + int(15.18 * TARGET_SR), raw_t - zc_win), min(n, raw_t + zc_win)
        best_t = (t_a + int(np.argmin(np.abs(mono[t_a:t_b])))) if t_b > t_a else raw_t

        span_sec = (best_t - best_h) / float(TARGET_SR)
        if span_sec < 15.15 or span_sec > 59.55:
            continue
        sub = pcm[best_h:best_t]
        lufs_sub = compute_bs1770_lufs(sub, TARGET_SR)
        if not math.isfinite(lufs_sub) or lufs_sub < -65.0:
            continue
        sub_norm = np.clip(_apply_micro_taper(sub * (10.0 ** ((-16.0 - lufs_sub) / 20.0)), TARGET_SR, edge_fade_ms), -0.95, 0.95)
        bscan = scan_boundary_samples(sub_norm, TARGET_SR)
        if bscan.overall_verdict != "FAIL":
            return round(win0 + best_h / float(TARGET_SR), 3), round(win0 + best_t / float(TARGET_SR), 3)

    return None


def propose_candidates_for_source(
    entry: Dict[str, Any],
    cache: Dict[str, Any],
    matcher: CardLexiconMatcher,
) -> Tuple[List[Dict[str, Any]], str]:
    """Form non-overlapping whole-card candidate spans [start, end] for one source."""
    asr_segments: List[Dict[str, Any]] = cache.get("asr_segments", [])
    if not asr_segments:
        return [], cache.get("skip_reason") or "no_asr_segments"

    rf_p = np.asarray(cache.get("r_full_proj", []), dtype=np.float64)
    rv_p = np.asarray(cache.get("r_voc_proj", []), dtype=np.float64)
    dur_total = float(cache.get("duration_sec", entry.get("duration_sec", 0.0)))

    valleys: List[float] = list(cache.get("valleys", []))
    soft_valleys: List[float] = list(cache.get("soft_valleys", []))
    if len(valleys) + len(soft_valleys) < max(4, int(dur_total / 45.0)) and rf_p.size > 0 and rv_p.size > 0:
        extra_v = _find_valleys_in_arrays(rf_p, rv_p, dur_total, -19.5, -21.0, 3)
        soft_valleys = sorted(set(soft_valleys) | set(extra_v))

    all_valleys = sorted(set(valleys + soft_valleys))
    if len(all_valleys) < 2:
        return [], "insufficient_valleys"

    region = str(entry.get("region", ""))
    card_hints = entry.get("card_hints", [])

    anchors = _find_card_anchors_in_source(entry, cache, matcher)
    if not anchors:
        return [], "no_card_anchors_detected"

    medley_zones = _detect_medley_zones(anchors)

    # Precompute lexicon hits once per ASR segment to avoid O(anchors * valleys) regex scanning
    seg_meta: List[Tuple[float, float, List[Tuple[str, str, int]]]] = []
    for seg in asr_segments:
        s0 = float(seg["start"])
        s1 = float(seg["end"])
        shits = matcher.match_text(seg["text"], region=region, card_hints=card_hints)
        seg_meta.append((s0, s1, shits))

    raw_candidates: List[Dict[str, Any]] = []
    for anc in anchors:
        t_close_end = float(anc["t_end"])
        cid = anc["card_id"]
        if any(z0 <= t_close_end <= z1 for z0, z1 in medley_zones):
            continue

        end_cands = [v for v in all_valleys if t_close_end + 0.35 <= v <= min(dur_total, t_close_end + 6.5)]
        if not end_cands:
            continue
        primary_set = set(valleys)
        ordered_ends = [v for v in end_cands if v in primary_set] + [v for v in end_cands if v not in primary_set]

        scored_pairs: List[Tuple[float, float, float, str, List[Dict[str, Any]]]] = []
        for v_end in ordered_ends[:4]:
            start_cands = [v for v in all_valleys if max(0.0, v_end - 59.0) <= v <= v_end - 15.3]
            if not start_cands:
                continue

            for v_start in start_cands:
                span = v_end - v_start
                asr_txt, words = _words_in_span(asr_segments, v_start, v_end)
                if len(words) < 12:
                    continue

                f_txt = fold_vi(asr_txt)
                speech_hits = [sm for sm in SPEECH_LESSON_MARKERS if sm in f_txt]
                if len(speech_hits) >= 2:
                    continue
                if len(speech_hits) == 1 and not anc["has_closing_cue"]:
                    continue

                distinct_cids: Dict[str, List[float]] = {}
                for s0, s1, shits in seg_meta:
                    if s1 <= v_start or s0 >= v_end:
                        continue
                    for h_cid, _hp, _hpos in shits:
                        distinct_cids.setdefault(h_cid, []).append(0.5 * (s0 + s1))
                other_cids = [k for k in distinct_cids if k != cid]
                if other_cids:
                    if len(distinct_cids) >= 3:
                        continue
                    if len(distinct_cids) >= 2 and any(
                        abs(t1 - t2) > 12.0 for t1 in distinct_cids.get(cid, [t_close_end]) for oc in other_cids for t2 in distinct_cids[oc]
                    ):
                        continue

                ia = min(len(rf_p) - 1, max(0, int(round(v_start / 0.05))))
                ib = min(len(rf_p), max(ia + 1, int(round(v_end / 0.05))))
                if ib - ia < 100:
                    continue
                seg_rf = rf_p[ia:ib]
                seg_rv = rv_p[ia:ib]
                vocal_ratio = float(np.mean(seg_rv > -28.0))
                silence_ratio = float(np.mean(seg_rf < -35.0))
                if vocal_ratio < 0.32 or silence_ratio > 0.50:
                    continue

                last_word_t = float(words[-1]["end"])
                if v_end - last_word_t > 8.5:
                    continue

                score = 0.0
                if v_start in primary_set:
                    score += 2.0
                if v_end in primary_set:
                    score += 2.0
                if 22.0 <= span <= 52.0:
                    score += 2.5
                elif 16.0 <= span <= 58.0:
                    score += 1.0
                if anc["has_closing_cue"]:
                    score += 3.0
                if anc["origin"] == "asr":
                    score += 2.0
                if any(oc in f_txt[: max(80, len(f_txt) // 3)] for oc in OPENING_CUES):
                    score += 1.5
                score += min(2.0, len(words) / 40.0)
                scored_pairs.append((score, v_start, v_end, asr_txt, words))

        if scored_pairs:
            scored_pairs.sort(key=lambda x: -x[0])
            best_score, v_start, v_end, asr_txt, words = scored_pairs[0]
            ci = matcher.cards[cid]
            raw_candidates.append(
                {
                    "score": best_score,
                    "source_id": str(entry["source_id"]),
                    "v_start": v_start,
                    "v_end": v_end,
                    "last_word_end": max(float(words[-1]["end"]), t_close_end),
                    "span_options": [
                        (p_vs, p_ve, max(float(p_w[-1]["end"]), t_close_end), p_txt, p_w)
                        for _ps, p_vs, p_ve, p_txt, p_w in scored_pairs[:3]
                    ],
                    "card_id": cid,
                    "card_name_hint": ci.canonical,
                    "pho_hint": ci.pho_label,
                    "asr_text": asr_txt,
                    "word_timestamps": words,
                }
            )

    # Greedy non-overlapping selection by highest score
    raw_candidates.sort(key=lambda c: (-c["score"], c["v_start"]))
    selected: List[Dict[str, Any]] = []
    for cand in raw_candidates:
        overlap = any(
            not (cand["v_end"] <= s["v_start"] + 0.5 or cand["v_start"] >= s["v_end"] - 0.5)
            for s in selected
        )
        if not overlap:
            selected.append(cand)
    selected.sort(key=lambda c: c["v_start"])

    if not selected:
        reason = "medley_or_speech_rejected" if medley_zones else "no_valid_whole_card_span"
        return [], reason
    return selected, ""


def _run_asr_worker_subprocess(
    base_dir: Path,
    sid: str,
    resume: bool,
    cpu_threads: int,
    whisper_model: str = "base",
    device: str = "cpu",
) -> None:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--base-dir",
        str(base_dir),
        "--asr-worker-sid",
        sid,
        "--worker-threads",
        str(cpu_threads),
        "--whisper-model",
        whisper_model,
        "--device",
        device,
    ]
    if not resume:
        cmd.append("--no-resume")
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(cpu_threads)
    env["MKL_NUM_THREADS"] = str(cpu_threads)
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"ASR worker failed for {sid} (rc={proc.returncode}): {proc.stderr[-600:]}")


def run_pipeline(
    base_dir: Path,
    resume: bool = True,
    stage1_only: bool = False,
    asr_only: bool = False,
    max_sources: Optional[int] = None,
    tiers: Optional[Sequence[str]] = None,
    source_ids: Optional[Sequence[str]] = None,
    max_workers: int = 3,
    out_data_dir: Optional[Path] = None,
    out_manifest_path: Optional[Path] = None,
    whisper_model: str = "base",
    device: str = "cpu",
    worker_threads: int = 2,
) -> Dict[str, Any]:
    sm_path = base_dir / SOURCE_MANIFEST_REL
    lex_path = base_dir / LEXICON_REL
    cache_dir = base_dir / ASR_CACHE_REL
    out_data_dir = out_data_dir or (base_dir / OUT_DATA_REL)
    seg_manifest_path = out_manifest_path or (base_dir / SEGMENTS_MANIFEST_REL)

    sources_raw = json.loads(sm_path.read_text(encoding="utf-8"))
    matcher = CardLexiconMatcher(lex_path)

    tier_rank = {"tier_a": 0, "tier_b": 1, "tier_c": 2}
    verified_sources: List[Dict[str, Any]] = []
    excluded_sources: List[Tuple[str, str]] = []
    wanted_sids = set(source_ids) if source_ids else None
    for entry in sources_raw:
        reason = is_excluded_source(entry)
        if reason:
            excluded_sources.append((str(entry.get("source_id")), reason))
            continue
        if wanted_sids is not None and str(entry.get("source_id")) not in wanted_sids:
            continue
        if tiers and entry.get("priority") not in tiers:
            continue
        if not Path(entry["local_audio_path"]).is_file():
            excluded_sources.append((str(entry.get("source_id")), "missing_local_audio"))
            continue
        verified_sources.append(entry)

    verified_sources.sort(key=lambda e: (tier_rank.get(str(e.get("priority")), 9), str(e.get("source_id"))))
    if max_sources is not None:
        verified_sources = verified_sources[:max_sources]

    print(f"[M3] Loaded {len(verified_sources)} verified sources (excluded={len(excluded_sources)})", flush=True)

    if stage1_only:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tot_dur = 0.0
        tot_cand = 0.0
        zero_srcs = []
        for idx, entry in enumerate(verified_sources, 1):
            sid = str(entry["source_id"])
            cache_path = cache_dir / f"{sid}.json"
            audio_path = Path(entry["local_audio_path"])
            audio_sha = sha256_file(audio_path)
            s1 = None
            if resume and cache_path.is_file():
                try:
                    cached = json.loads(cache_path.read_text(encoding="utf-8"))
                    if cached.get("audio_sha256") == audio_sha and cached.get("stage1_ver") == 2:
                        s1 = cached
                except Exception:
                    s1 = None
            if s1 is None:
                s1 = stage1_acoustic_scan(audio_path)
                payload = {
                    "source_id": sid,
                    "audio_sha256": audio_sha,
                    "model_name": "base",
                    "temperature": 0.0,
                    "stage": "stage1_only",
                    "stage1_ver": 2,
                    **s1,
                    "asr_segments": [],
                    "skip_reason": "" if s1["candidate_windows"] else "no_viable_zero_bleed_valleys",
                }
                tmp_c = cache_path.with_name(f".{sid}_{uuid.uuid4().hex[:8]}.tmp.json")
                tmp_c.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp_c, cache_path)
            tot_dur += s1["duration_sec"]
            tot_cand += sum(w[1] - w[0] for w in s1["candidate_windows"])
            if not s1["candidate_windows"]:
                zero_srcs.append(sid)
            if idx % 10 == 0 or idx == len(verified_sources):
                print(
                    f"[Stage1] {idx}/{len(verified_sources)} | total={tot_dur/3600:.2f}h | cand_windows={tot_cand/3600:.2f}h | zero_cand={len(zero_srcs)}",
                    flush=True,
                )
        return {"total_hours": tot_dur / 3600.0, "candidate_hours": tot_cand / 3600.0, "zero_cand_sources": zero_srcs}

    # Stage 1 + 2: Populate/verify ASR caches via isolated worker subprocesses (MKL leak-proof)
    cache_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    caches_by_sid: Dict[str, Dict[str, Any]] = {}
    pending_sids: List[str] = []
    for entry in verified_sources:
        sid = str(entry["source_id"])
        cache_path = cache_dir / f"{sid}.json"
        audio_sha = sha256_file(Path(entry["local_audio_path"]))
        loaded = None
        if resume and cache_path.is_file():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if _is_asr_cache_usable(cached, audio_sha, whisper_model):
                    loaded = cached
            except Exception:
                loaded = None
        if loaded is not None:
            caches_by_sid[sid] = loaded
        else:
            pending_sids.append(sid)

    print(
        f"[M3] Stage 1+2 ASR cache ({whisper_model}/{device}): {len(caches_by_sid)} hit, {len(pending_sids)} pending (max_workers={max_workers})",
        flush=True,
    )
    asr_errors: Dict[str, str] = {}
    if pending_sids:
        entry_by_sid = {str(e["source_id"]): e for e in verified_sources}
        if max_workers <= 1:
            model_holder: List[Any] = [None]
            for done_n, sid in enumerate(pending_sids, 1):
                try:
                    cached = transcribe_or_load_cache(
                        entry=entry_by_sid[sid],
                        cache_dir=cache_dir,
                        model_holder=model_holder,
                        resume=resume,
                        cpu_threads=max(worker_threads, 4),
                        whisper_model=whisper_model,
                        device=device,
                    )
                    caches_by_sid[sid] = cached
                    n_segs = len(cached.get("asr_segments", []))
                    print(f"  [ASR {done_n}/{len(pending_sids)}] {sid}: {n_segs} segs ({time.time()-t_start:.1f}s)", flush=True)
                except Exception as exc:
                    asr_errors[sid] = f"{type(exc).__name__}: {exc}"
                    print(f"  [ASR {done_n}/{len(pending_sids)}] {sid} ERROR: {asr_errors[sid]}", flush=True)
        else:
            cpu_per_worker = max(1, worker_threads)
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = {
                    pool.submit(_run_asr_worker_subprocess, base_dir, sid, resume, cpu_per_worker, whisper_model, device): sid
                    for sid in pending_sids
                }
                done_n = 0
                for fut in as_completed(futs):
                    sid = futs[fut]
                    done_n += 1
                    try:
                        fut.result()
                        c_path = cache_dir / f"{sid}.json"
                        caches_by_sid[sid] = json.loads(c_path.read_text(encoding="utf-8"))
                        n_segs = len(caches_by_sid[sid].get("asr_segments", []))
                        print(f"  [ASR {done_n}/{len(pending_sids)}] {sid}: {n_segs} segs ({time.time()-t_start:.1f}s)", flush=True)
                    except Exception as exc:
                        asr_errors[sid] = f"{type(exc).__name__}: {exc}"
                        print(f"  [ASR {done_n}/{len(pending_sids)}] {sid} ERROR: {asr_errors[sid]}", flush=True)

    if asr_only:
        return {"total_sources_processed": len(caches_by_sid), "asr_errors": asr_errors}

    out_data_dir.mkdir(parents=True, exist_ok=True)
    # Clean all stale BC_* quad files before contiguous regeneration
    for pat in ("BC_*.wav", "BC_*.mp3", "BC_*_prompt.txt", "BC_*_lyrics.txt"):
        for old_f in out_data_dir.glob(pat):
            old_f.unlink()

    manifest_records: List[Dict[str, Any]] = []
    source_stats: Dict[str, Dict[str, Any]] = {}
    bc_idx = 0

    for s_num, entry in enumerate(verified_sources, 1):
        sid = str(entry["source_id"])
        t_src = time.time()
        cache = caches_by_sid.get(sid)
        if cache is None:
            source_stats[sid] = {
                "exported": 0,
                "rejected_boundary": 0,
                "skip_reason": asr_errors.get(sid, "asr_failed"),
                "elapsed_sec": 0.0,
            }
            continue
        cands, skip_reason = propose_candidates_for_source(entry, cache, matcher)

        exported_for_src = 0
        rejected_boundary = 0
        for cand in cands:
            span_opts = cand.get("span_options") or [
                (cand["v_start"], cand["v_end"], cand["last_word_end"], cand["asr_text"], cand["word_timestamps"])
            ]
            exported_one = False
            for opt_vs, opt_ve, opt_lw, opt_txt, opt_words in span_opts:
                snapped = _fine_snap_boundaries(
                    raw_audio_path=Path(entry["local_audio_path"]),
                    v_start=opt_vs,
                    v_end=opt_ve,
                    t_last_word_end=opt_lw,
                    duration_total=float(cache["duration_sec"]),
                    edge_fade_ms=12.0,
                )
                if snapped is None:
                    continue
                st_sec, en_sec = snapped

                next_id = f"BC_{bc_idx + 1:04d}"
                wav_out = out_data_dir / f"{next_id}.wav"
                mp3_out = out_data_dir / f"{next_id}.mp3"
                try:
                    metrics = standardize_segment_pair(
                        raw_audio_path=Path(entry["local_audio_path"]),
                        start_sec=st_sec,
                        end_sec=en_sec,
                        out_wav_path=wav_out,
                        out_mp3_path=mp3_out,
                        target_lufs=-16.0,
                        max_true_peak_dbtp=-1.5,
                        edge_fade_ms=12.0,
                    )
                except Exception as exc:
                    for p in (wav_out, mp3_out):
                        if p.exists():
                            p.unlink()
                    print(f"  [{sid}] standardization reject ({st_sec:.2f}-{en_sec:.2f}): {exc}", flush=True)
                    continue

                bscan_out = scan_wav_boundary(wav_out, sample_id=next_id)
                head_perc = (
                    bscan_out.head_50ms_rms_dbfs <= -30.0
                    and bscan_out.head_crest_100ms_db >= 10.0
                    and bscan_out.head_5ms_peak_dbfs <= -24.0
                )
                tail_perc = (
                    bscan_out.tail_50ms_rms_dbfs <= -30.0
                    and bscan_out.tail_crest_100ms_db >= 10.0
                    and bscan_out.tail_5ms_peak_dbfs <= -24.0
                )
                low_head_contrast = (not head_perc) and (bscan_out.body_rms_dbfs - bscan_out.head_100ms_rms_dbfs) < 6.0
                low_tail_contrast = (not tail_perc) and (bscan_out.body_rms_dbfs - bscan_out.tail_100ms_rms_dbfs) < 6.0
                if metrics.boundary_verdict == "FAIL" or low_head_contrast or low_tail_contrast:
                    wav_out.unlink(missing_ok=True)
                    mp3_out.unlink(missing_ok=True)
                    continue
                if metrics.boundary_verdict == "WARN" and max(bscan_out.head_100ms_rms_dbfs, bscan_out.tail_100ms_rms_dbfs) > -22.5:
                    wav_out.unlink(missing_ok=True)
                    mp3_out.unlink(missing_ok=True)
                    continue

                bc_idx += 1
                exported_for_src += 1
                exported_one = True
                asr_final, words_final = _words_in_span(cache.get("asr_segments", []), st_sec, en_sec)
                if not asr_final:
                    asr_final = opt_txt
                    words_final = opt_words
                rel_words = [
                    {
                        "word": nfc(str(w["word"])),
                        "start": round(max(0.0, float(w["start"]) - st_sec), 3),
                        "end": round(max(0.0, float(w["end"]) - st_sec), 3),
                        "prob": float(w.get("prob", 0.0)),
                    }
                    for w in words_final
                ]

                manifest_records.append(
                    {
                        "id": next_id,
                        "wav_path": f"data/{next_id}.wav",
                        "mp3_path": f"data/{next_id}.mp3",
                        "duration": metrics.duration_wav_sec,
                        "integrated_lufs": metrics.integrated_lufs_wav,
                        "sample_peak_dbfs": metrics.sample_peak_wav_dbfs,
                        "true_peak_dbtp": metrics.true_peak_wav_dbtp,
                        "head_150ms_rms_dbfs": metrics.head_150ms_rms_dbfs,
                        "tail_150ms_rms_dbfs": metrics.tail_150ms_rms_dbfs,
                        "source_id": sid,
                        "source_url": nfc(str(entry.get("source_url", ""))),
                        "source_title": nfc(str(entry.get("source_title", ""))),
                        "channel_or_portal": nfc(str(entry.get("channel_or_portal", ""))),
                        "start_sec": st_sec,
                        "end_sec": en_sec,
                        "card_name_hint": nfc(cand["card_name_hint"]),
                        "pho_hint": nfc(cand["pho_hint"]),
                        "asr_text": nfc(asr_final),
                        "word_timestamps": rel_words,
                        "lyrics_hint": nfc(str(entry.get("lyrics_hint", ""))),
                        "mp3_lufs": metrics.integrated_lufs_mp3,
                        "mp3_peak_dbfs": metrics.sample_peak_mp3_dbfs,
                        "region": nfc(str(entry.get("region", ""))),
                        "source_type": nfc(str(entry.get("source_type", ""))),
                        "boundary_verdict": metrics.boundary_verdict,
                    }
                )
                break
            if not exported_one:
                rejected_boundary += 1

        if exported_for_src == 0 and not skip_reason:
            skip_reason = "boundary_audit_rejected_all" if rejected_boundary > 0 else "no_valid_candidates"
        source_stats[sid] = {
            "exported": exported_for_src,
            "rejected_boundary": rejected_boundary,
            "skip_reason": skip_reason,
            "elapsed_sec": round(time.time() - t_src, 1),
        }
        print(
            f"[{s_num}/{len(verified_sources)}] {sid} ({entry.get('priority')}): exported={exported_for_src}, rej={rejected_boundary}, skip='{skip_reason}' | total_BC={bc_idx} | elapsed={time.time()-t_start:.1f}s",
            flush=True,
        )

    seg_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_man = seg_manifest_path.with_name(f".segments_manifest_{uuid.uuid4().hex[:8]}.tmp.json")
    tmp_man.write_text(json.dumps(manifest_records, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_man, seg_manifest_path)

    return {
        "total_sources_processed": len(verified_sources),
        "total_exported": len(manifest_records),
        "source_stats": source_stats,
        "manifest_path": str(seg_manifest_path),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-Bleed Whole-Card Segmentation & Dual Audio Export (M3).")
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing asr_cache and recompute ASR")
    parser.add_argument("--stage1-only", action="store_true", help="Run acoustic valley pre-scan only")
    parser.add_argument("--asr-only", action="store_true", help="Run Stage 1+2 ASR caching only")
    parser.add_argument("--asr-worker-sid", type=str, default=None, help="Internal subprocess ASR worker for 1 source_id")
    parser.add_argument("--worker-threads", type=int, default=2, help="CPU threads inside ASR worker")
    parser.add_argument("--max-sources", type=int, default=None)
    parser.add_argument("--tiers", nargs="*", default=None, help="Filter priority tiers, e.g. tier_a tier_b")
    parser.add_argument("--sources", nargs="*", default=None, help="Optional subset of source_ids")
    parser.add_argument("--max-workers", type=int, default=3, help="Concurrent ASR subprocess workers")
    parser.add_argument("--whisper-model", type=str, default="base", help="Whisper model size (tiny/base/small)")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Whisper compute device")
    parser.add_argument("--out-data-dir", type=Path, default=None)
    parser.add_argument("--out-manifest", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.asr_worker_sid is not None:
        sm_path = args.base_dir / SOURCE_MANIFEST_REL
        cache_dir = args.base_dir / ASR_CACHE_REL
        sources_raw = json.loads(sm_path.read_text(encoding="utf-8"))
        entry = next((e for e in sources_raw if str(e.get("source_id")) == args.asr_worker_sid), None)
        if entry is None:
            raise ValueError(f"Unknown source_id: {args.asr_worker_sid}")
        transcribe_or_load_cache(
            entry=entry,
            cache_dir=cache_dir,
            model_holder=[None],
            resume=not args.no_resume,
            cpu_threads=args.worker_threads,
            whisper_model=args.whisper_model,
            device=args.device,
        )
        return 0

    summary = run_pipeline(
        base_dir=args.base_dir,
        resume=not args.no_resume,
        stage1_only=args.stage1_only,
        asr_only=args.asr_only,
        max_sources=args.max_sources,
        tiers=args.tiers,
        source_ids=args.sources,
        max_workers=args.max_workers,
        out_data_dir=args.out_data_dir,
        out_manifest_path=args.out_manifest,
        whisper_model=args.whisper_model,
        device=args.device,
        worker_threads=args.worker_threads,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "source_stats"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
