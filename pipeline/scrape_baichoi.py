#!/usr/bin/env python3
"""Public Bài Chòi audio & metadata acquisition pipeline (Milestone M2).

Crawls authentic Hội đánh Bài Chòi recordings and metadata from:
  1. Curated Tier A & Tier B YouTube IDs + dynamic ytsearch discovery
  2. baichoikhanhhoa.org.vn (/tu-lieu-video MP4s, Google Drive embeds, YouTube embeds,
     plus /tu-lieu-van-ban/kich-ban catalog metadata)
  3. nhacdanca.net (YouTube embeds + optional --include-secondary radio MP3s)

Enforces deterministic AI/pop/ca-kịch/DB14-DB17 exclusion guardrails, validates
every downloaded file with ffprobe, and atomically persists:
  - _raw_sources/source_manifest.json
  - _raw_sources/excluded_log.json
  - _raw_sources/scrape_errors.json
  - _raw_sources/scripts/canonical_cards_lexicon.json
  - _raw_sources/scripts/baichoikhanhhoa_kichban_catalog.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
import urllib.parse
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import requests
import urllib3
import yt_dlp

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

DEFAULT_OUT_DIR = Path(r"d:\Workspace\DACN2\_raw_sources")
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

# ---------------------------------------------------------------------------
# Unicode / Text Normalization Helpers
# ---------------------------------------------------------------------------


def nfc(text: str | None) -> str:
    if not text:
        return ""
    return unicodedata.normalize("NFC", str(text))


def strip_accents(text: str | None) -> str:
    s = nfc(text).lower()
    s = s.replace("đ", "d").replace("Đ", "d")
    decomposed = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def normalize_for_match(text: str | None) -> tuple[str, str]:
    c = nfc(text).lower()
    a = strip_accents(c)
    return c, a


def slugify_title(text: str) -> str:
    a = strip_accents(text)
    a = re.sub(r"[^a-z0-9]+", "-", a).strip("-")
    return a[:120]


# ---------------------------------------------------------------------------
# Guardrails & Blocklists (Pre-download & Post-metadata)
# ---------------------------------------------------------------------------

BLOCKED_CHANNEL_IDS: set[str] = {
    "UCKOLQKKbDHY1yGf-9HU6-pA",  # Bài Chòi Xứ Quảng (15 formulaic AI-style uploads + PLPrIxinipS3U)
    "UCNShoMjrGQrUTNOLeeDDJtw",  # Tố My (pop/bolero fusions)
}

BLOCKED_PLAYLIST_IDS: set[str] = {
    "PLPrIxinipS3U",  # "AI hat"
}

BLOCKED_VIDEO_IDS: set[str] = {
    # Explicit non-card / ca kịch / drama / competition exclusions
    "7cqHklEAY-4",  # Ca kịch: Nỗi đau tình mẹ
    "-UTeEAYSKCg",  # Ca kịch excerpt
    "cFhycpiZK14",  # Ca kịch
    "TrcymC7Wbug",  # Trích đoạn Thoại Khanh Châu Tuấn (Trần Rí)
    "Ixy6pVXAtnc",  # Competition song: Kể về Bình Định quê tôi
    "P7NGs7douoI",  # Composed folk song: Beloved Son Hai (Vũ Thanh)
    "L_c7l14-ksw",  # Cơn lốc đời người P1
    "4nZy0K80ans",  # Cơn lốc đời người P2
    "lERizPkMUCg",  # Cơn lốc đời người P3
    "4jEM5xcFth4",  # Cơn lốc đời người P4
    "mbICyp6HcbY",  # Cơn lốc đời người P5
    "uvhwrPw8rAE",  # Trích đoạn Quan Công phò nhị Tẩu
    "YPZ_DCB9GWY",  # Vở tuồng Trịnh Phong 2
    "dbJmBhCjLqo",  # Hội thảo Đề đốc Trịnh Phong
    "rYxnvl8fp7Q",  # Lễ viếng thăm miếu
    # AI / Pop / TV / Karaoke / Reuploads
    "0xEZpvdD6F0",
    "1RaC-mAgSZM",
    "gew_B3LW8rk",
    "-YYtjcmXVfA",
    "mjm7Tt4deso",
    "ULqX5HvK_ZA",
    "GhsafT_H9OQ",
    "kpPpKmp6Y_c",
    "MLfBh-j-NGU",
    "mVv3j85RBYs",
    "1C7gYvjj0tQ",
    "3t1_YRkYyZ8",
    "bYxUZ3BIUM0",
    "CYwbXnXIS9s",
    "-CUBLhBE7mY",
    "BEG1S_0IXbs",
    "GnmAlEChJh0",  # TV variety 2 Ngày 1 Đêm
    "ybeuYa3sWmM",  # Karaoke
    "Dd9e_sOrQxE",  # Karaoke/Beat
    "1ZDwbSRwNcc",  # Pop reupload
    "epmLQ0QU-Bg",  # Pop reupload
    "bKMHzuauAN0",  # Pop reupload
    "-SsMkMso9eY",  # Tố My
    "VsPo_NDI2qw",  # Tố My
    # KH language intros (non-card)
    "_T_fEnpebpo",
    "Szijmxo4Lgo",
    "3jI2dNvJHg8",
    "DcT5oy-7DqA",
    "YIlpLyekNag",
    # Promo trailers on Quảng Nam - miền ký ức
    "jepsCO9QDbE",
    "kIIQkSOnVFk",
    "dmbxhxqW4LI",
    "NMBBwrrN0gY",
    "dnyfXcHf3WM",
    "VxBMnFRuofM",
    "XP8Tt91WpI0",
    # Dead/unavailable known IDs
    "6oR4kIBytjw",
    "FZF2bPUNLos",
    # Non-card ytsearch dramas / composed folk albums / TV news & talk shows
    "w7xhnbJT5qo",  # Bài chòi lớp: Tam Hạ Nam Đường excerpt
    "ILv_exrvpSU",  # Composed folk song album (Tác giả: Nguyễn Hữu Ninh, Nguyễn Phụng Kỳ...)
    "dWvyJuuYIYE",  # Composed folk song album (sáng tác Bình Thảng, Vũ Hoài)
    "bGI5dwi06A4",  # Talk/lecture: Thế Kỷ nói về Bài chòi và Hát hố
    "OBUQtC6HB7E",  # TUUS Studio explainer/documentary
    "OEg7Gv1IlHo",  # Truyền hình Khánh Hòa morning news talk show
    "bIasiipNRSM",  # VietNam Parliament TV news report
    "7tolM0hsR6U",  # Báo Nhân Dân TV news bulletin (non-card spoken news)
    "PV35kcAp0y0",  # Stage piece: Thiêng liêng tình mẹ
    # Verified audio-identical duplicate uploads (dot_corr >= 0.9998)
    "PtyRaqk7Oms",  # Exact audio duplicate of PHueFnkl7RQ on Dân Ca Xứ Nẫu
    "StOAJr-Jh9A",  # Exact audio duplicate of 0XqBRKZWRBo on Quảng Nam - miền ký ức
}

AI_POP_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bai\s*h[aá]t\b",
        r"\bnh[aạ]c\s*ai\b",
        r"\bsuno\b",
        r"\budio\b",
        r"\bremix\b",
        r"\blofi\b",
        r"\bedm\b",
        r"\bmashup\b",
        r"\bcover\s*pop\b",
        r"ph[uư][oơ]ng\s*m[yỹ]\s*chi",
        r"\bdtap\b",
        r"\bt[oố]\s*my\b",
        r"nh[aạ]c\s*n[eề]n",
        r"088\.68\.00009",
        r"gi[oó]\s*xu[aâ]n\s*ph[aả]ng\s*ph[aấ]t\s*c[aà]nh\s*tre",
        r"tr[oợ]t\s*con\s*m[eẹ]\s*m[iì]n",
    ]
]

TV_NEWS_META_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bb[aá]o\s*nh[aâ]n\s*d[aâ]n\b",
        r"truy[eề]n\s*h[iì]nh\s*nh[aâ]n\s*d[aâ]n",
        r"k[eê]nh\s*tin\s*b[aá]o",
        r"\bb[aả]n\s*tin\s*(?:s[aá]ng|tr[uư]a|t[oố]i)\b",
        r"\bth[oờ]i\s*s[uự]\b",
    ]
]

DRAMA_TALK_TITLE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bca\s*k[iị]ch\b",
        r"\btr[ií]ch\s*[dđ]o[aạ]n\b",
        r"\bv[oở]\s*tu[oồ]ng\b",
        r"\bv[oở]\s*di[eễ]n\b",
        r"\bv[oở]\s*b[aà]i\s*ch[oò]i\b",
        r"\bc[aả]i\s*l[uư][oơ]ng\b",
        r"\bh[oộ]i\s*th[aả]o\b",
        r"\bt[oọ]a\s*[dđ][aà]m\b",
        r"\bl[eễ]\s*vi[eế]ng\b",
        r"l[eễ]\s*[dđ][oó]n\s*b[aằ]ng",
        r"c[oơ]n\s*l[oố]c\s*[dđ][oờ]i\s*ng[uư][oơờ]i",
        r"tho[aạ]i\s*khanh",
        r"n[oỗ]i\s*[dđ]au\s*t[iì]nh\s*m[eẹ]",
        r"v[uụ]\s*[aá]n\s*sau\s*20\s*n[aă]m",
        r"\bt[iì]nh\s*cha\b",
        r"\bquan\s*c[oô]ng\b",
        r"tam\s*h[aạ]\s*nam\s*[dđ][aà]n",
        r"tam\s*h[aạ]\s*nam\s*[dđ][uư][oơờ]ng",
        r"l[aâ]m\s*khanh\s*xu[aâ]n\s*n[uư][oơ]ng",
        r"l[aâ]m\s*sanh\s*xu[aâ]n\s*n[uư][oơ]ng",
        r"c[aá]ch\s*m[aạ]ng\s*n[uữ]\s*anh\s*h[uù]ng",
        r"t[oố]ng\s*di[eễ]n\s*phi\s*long",
        r"ho[aà]ng\s*l[aâ]m\s*t[oò]ng",
        r"l[uư]u\s*b[iì]nh",
        r"lang\s*ch[aâ]u",
        r"ph[aạ]m\s*c[oô]ng\s*c[uú]c\s*hoa",
        r"tr[aả]m\s*tr[iị]nh\s*[aâ]n",
        r"s[aá]ng\s*t[aá]c\s*:",
        r"t[aá]c\s*gi[aả]\s*:",
        r"\bt[aâ]n\s*c[oổ]\b",
        r"gi[oớ]i\s*thi[eệ]u\s*(?:v[eề]\s*)?b[aà]i\s*ch[oò]i",
        r"k[eể]\s*v[eề]\s*b[iì]nh\s*[dđ][iị]nh\s*qu[eê]\s*t[oô]i",
        r"h[oò]a\s*gi[aả]i\s*vi[eê]n\s*gi[oỏ]i",
        r"\bb[aá]\s*ngh[eệ]\b",
        r"\bb[aã]o\s*(?:c[aà]|v[aà])\s*n[aá]\b",
    ]
]

DB14_17_META_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"dan-ca-bai-da-nang-que-em",
        r"dan-ca-bai-hoi-an-mua-nuoc-lu",
        r"dan-ca-bai-khuc-tinh-da-nang",
        r"dan-ca-nhac-choi",
        r"qu[eê]\s*em\s*[dđ][aà]\s*n[aẵ]ng",
        r"h[oộ]i\s*an\s*m[uù]a\s*n[uư][oơớ]c\s*l[uũ]",
        r"kh[uú]c\s*(?:t[aâ]m\s*)?t[iì]nh\s*[dđ][aà]\s*n[aẵ]ng",
        r"cao\s*v[aă]n\s*minh",
        r"\bdb1[4567]\b",
        r"_(?:open|body|end|hocon)\b",
    ]
]

DB14_17_LYRIC_SIGNATURES: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"[dđ][aâ]y\s*[dđ][aà]\s*n[aẵ]ng[, ]+th[aà]nh\s*ph[oố]\s*qu[eê]\s*em",
        r"anh\s*[oơ]i\s*[dđ][aà]\s*n[aẵ]ng\s*qu[eê]\s*em",
        r"[dđ][aà]\s*n[aẵ]ng\s*qu[eê]\s*em[, ]+[dđ][oò]n\s*g[aá]nh",
        r"ph[oố]\s*tu[oổ]i\s*bao\s*nhi[eê]u\s*g[oọ]i\s*ph[oố]\s*gi[aà]",
        r"b[uù]\s*l[aạ]i\s*cho\s*nh[uữ]ng\s*ng[aà]y\s*m[uư]a\s*l[uũuù]",
        r"s[oô]ng\s*thu\s*b[aã]o\s*l[uụ]t\s*s[eẽ]\s*qua",
        r"ch[uư]a\s*c[uù]ng\s*t[oô]i\s*t[aắ]m\s*b[aá]t\s*c[oơ]n\s*m[uư]a\s*[dđ][aầ]u\s*m[uù]a",
        r"[dđ][aấ]t\s*qu[eê]\s*ta\s*lung\s*linh\s*ng[aà]n\s*t[uư][oơ]i\s*th[aắ]m",
        r"l[oò]ng[\.\s]*[dđ][aấ]t\s*qu[eê]\s*t[oô]i\s*ch[uư]a\s*m[uư]a\s*[dđ][aà]\s*th[aấ]m",
        r"ai\s*c[uũ]ng\s*c[oó]\s*m[oộ]t\s*ni[eề]m\s*qu[eê]\s*y[eê]u\s*d[aấ]u",
        r"ch[aạ]c\s*chi[eề]u\s*th[oơ]m\s*bu[oổ]i\s*tr[aă]ng\s*t[aà]",
        r"s[oố]ng\s*n[oơ]i\s*bom\s*[dđ][aạ]n\s*mong\s*nh[aà]\s*b[iì]nh\s*y[eê]n",
    ]
]


def check_exclusion(
    *,
    url: str = "",
    video_id: str = "",
    channel_id: str = "",
    playlist_id: str = "",
    title: str = "",
    channel: str = "",
    description: str = "",
    subtitles_text: str = "",
    is_curated: bool = False,
) -> tuple[bool, str]:
    """Return (is_excluded, reason) on NFC lowercase + unaccented text."""
    if video_id and video_id in BLOCKED_VIDEO_IDS:
        return True, f"blocked_video_id:{video_id}"
    if channel_id and channel_id in BLOCKED_CHANNEL_IDS:
        return True, f"blocked_channel_id:{channel_id}"
    if playlist_id and playlist_id in BLOCKED_PLAYLIST_IDS:
        return True, f"blocked_playlist_id:{playlist_id}"
    for pid in BLOCKED_PLAYLIST_IDS:
        if pid and pid in url:
            return True, f"blocked_playlist_id:{pid}"

    # Check DB14-DB17 across all fields
    all_fields = " ".join([url, title, channel, description, subtitles_text])
    c_all, a_all = normalize_for_match(all_fields)
    for pat in DB14_17_META_PATTERNS:
        if pat.search(c_all) or pat.search(a_all):
            return True, f"db14_17_overlap_meta:{pat.pattern}"
    for pat in DB14_17_LYRIC_SIGNATURES:
        if pat.search(c_all) or pat.search(a_all):
            return True, f"db14_17_overlap_lyrics:{pat.pattern}"

    # Check AI / Pop across title, channel, url, description, subtitles_text
    ai_fields = " ".join([url, title, channel, description, subtitles_text])
    c_ai, a_ai = normalize_for_match(ai_fields)
    for pat in AI_POP_PATTERNS:
        if pat.search(c_ai) or pat.search(a_ai):
            return True, f"ai_or_pop_excluded:{pat.pattern}"

    # Check karaoke & unconditional TV-news rules on metadata fields (not noisy auto-captions)
    meta_fields = " ".join([url, title, channel, description])
    c_meta, a_meta = normalize_for_match(meta_fields)
    if re.search(r"\bkaraoke\b", c_meta) or re.search(r"\bkaraoke\b", a_meta):
        return True, r"ai_or_pop_excluded:\bkaraoke\b"
    for pat in TV_NEWS_META_PATTERNS:
        if pat.search(c_meta) or pat.search(a_meta):
            return True, f"non_card_tv_news:{pat.pattern}"

    # Check non-card drama / talk / conference / beat on title + channel (+ url slug)
    title_fields = " ".join([title, channel, url])
    c_tit, a_tit = normalize_for_match(title_fields)
    if re.search(r"\bbeat\b", c_tit) or re.search(r"\bbeat\b", a_tit):
        return True, r"ai_or_pop_excluded:\bbeat\b"
    for pat in DRAMA_TALK_TITLE_PATTERNS:
        if pat.search(c_tit) or pat.search(a_tit):
            return True, f"non_card_drama_or_talk:{pat.pattern}"

    # Additional gate for uncurated ytsearch results
    if not is_curated:
        has_baichoi_signal = any(
            kw in a_tit or kw in a_meta
            for kw in ["bai choi", "ho thai", "cau thai", "quan bai", "hoi danh", "hat choi"]
        )
        if not has_baichoi_signal:
            return True, "uncurated_missing_baichoi_signal"
        for noise in ["phong su", "ban tin", "thoi su", "tin tuc", "du lich", "review am thuc", "khoi dong ngay moi", "truyen hinh quoc hoi"]:
            if noise in a_tit or noise in a_meta:
                return True, f"uncurated_news_or_vlog:{noise}"
        for desc_noise_pat in [
            r"tam\s*h[aạ]\s*nam\s*[dđ][uư][oơờ]ng",
            r"\bt[aá]c\s*gi[aả]\s*:",
            r"nh[uữ]ng\s*s[aá]ng\s*t[aá]c\s*c[uủ]a",
            r"n[oó]i\s*v[eề]\s*b[aà]i\s*ch[oò]i",
        ]:
            if re.search(desc_noise_pat, c_meta) or re.search(desc_noise_pat, a_meta):
                return True, f"uncurated_desc_non_card:{desc_noise_pat}"

    return False, ""


# ---------------------------------------------------------------------------
# Curated YouTube Inventory (Verified by Explorer 1 & Explorer 2)
# ---------------------------------------------------------------------------


@dataclass
class Candidate:
    url: str
    canonical_key: str
    platform: str
    region: str
    source_type: str
    priority: str
    title_hint: str = ""
    channel_hint: str = ""
    portal_page_url: str = ""
    card_hints: list[str] = field(default_factory=list)
    is_curated: bool = True
    is_secondary: bool = False


def yt_candidate(
    vid: str,
    region: str,
    source_type: str,
    priority: str,
    title_hint: str = "",
    channel_hint: str = "",
    card_hints: list[str] | None = None,
) -> Candidate:
    return Candidate(
        url=f"https://www.youtube.com/watch?v={vid}",
        canonical_key=f"yt:{vid}",
        platform="youtube",
        region=region,
        source_type=source_type,
        priority=priority,
        title_hint=nfc(title_hint),
        channel_hint=nfc(channel_hint),
        card_hints=card_hints or [],
        is_curated=True,
        is_secondary=False,
    )


CURATED_YOUTUBE_CANDIDATES: list[Candidate] = [
    # --- Tier A (Verified single card, chaptered, or clean high-yield card-calling) ---
    yt_candidate("Pdprp0-ybEU", "khanh_hoa", "single_card", "tier_a", "BA GÀ - Số hóa Bài chòi Khánh Hòa", "TRUNG TÂM VĂN HÓA KHÁNH HÒA", ["ba_ga"]),
    yt_candidate("hkkNZef02xU", "binh_dinh", "chaptered_hoi", "tier_a", "BÀI CHÒI BÌNH ĐỊNH/ Xuân Ất Tỵ/ Hội người Bình Định tại TP. HCM năm 2025", "Trương Xuân Quốc", ["cuu_chua", "ong_am", "ba_bung", "banh_hai", "bach_hue", "bat_bong", "ba_ga", "chin_cu", "tu_tuong", "nhut_noc", "sau_ghe"]),
    yt_candidate("2u9UxB7ULfY", "binh_dinh", "staged_hoi", "tier_a", "Bài Chòi Bình Định (Mô phỏng 1 ván chơi bài chòi)", "VHNT GIA LAI"),
    yt_candidate("WJQshaURflE", "binh_dinh", "staged_hoi", "tier_a", "Bài Chòi Bình Định - NNND Minh Đức & NNUT Nguyễn Phú - Hướng Dẫn & Tổ Chức Hội Đánh Bài Chòi Dân Gian", "Nguyễn Thanh Thiện"),
    yt_candidate("MSuXy0Ny4F0", "binh_dinh", "staged_hoi", "tier_a", "Những Câu Thai Bài Chòi - 6 Ghe - 3 Bụng - 8 Cu - 9 Cu", "Nguyễn Thanh Thiện", ["sau_ghe", "ba_bung", "tam_cu", "chin_cu"]),
    yt_candidate("pyuPWNW_TRs", "binh_dinh", "staged_hoi", "tier_a", "Vui Hội Bài Chòi 9 Chòi (Câu Thai Con Nhì Nghèo)", "Nguyễn Thanh Thiện", ["nhi_ngheo"]),
    yt_candidate("LxoauRtcoFI", "binh_dinh", "staged_hoi", "tier_a", "Những Câu Thai Bài Chòi Bất Hũ - Phan Sanh, Nguyễn Diệu & Như Thường", "Nguyễn Thanh Thiện"),
    yt_candidate("Q7bammyXqIM", "binh_dinh", "staged_hoi", "tier_a", "Chị Hiệu Như Thường, Nguyễn Diệu & Anh Hiệu Phan Sanh - Hô Những Câu Thai", "Nguyễn Thanh Thiện"),
    yt_candidate("HxjTSdmIs78", "binh_dinh", "staged_hoi", "tier_a", "HÔ BÀI THAI", "Bài Chòi Tv"),
    yt_candidate("MF3gXEkaVt8", "binh_dinh", "staged_hoi", "tier_a", "RỦ NHAU ĐI ĐÁNH BÀI CHÒI", "Bài Chòi Tv"),
    # --- Tier B: Bình Định ---
    yt_candidate("pVXZG7CbmjU", "binh_dinh", "live_festival", "tier_b", "BÀI CHÒI BÌNH ĐỊNH", "Trương Xuân Quốc"),
    yt_candidate("KcWDqpzh2Pc", "binh_dinh", "live_festival", "tier_b", "Hội Đánh Bài Chòi Dân Gian Nhơn Hải - Lễ hội cầu ngư | Số 01", "VHNT GIA LAI"),
    yt_candidate("1JMdmWsqh4w", "binh_dinh", "live_festival", "tier_b", "Hội Đánh Bài Chòi Dân Gian Tuy Phước | Số 07", "VHNT GIA LAI"),
    yt_candidate("lI4BnGEKBSw", "binh_dinh", "live_festival", "tier_b", "Hội Đánh Bài Chòi Dân Gian Tuy Phước | Số 08", "VHNT GIA LAI"),
    yt_candidate("wxSuXrUgbXg", "binh_dinh", "live_festival", "tier_b", "Lễ hội người Bình Định 2019", "Xuân Dương"),
    yt_candidate("x006FwPFk_o", "binh_dinh", "live_festival", "tier_b", "Đầu năm hô thai Bài Chòi", "VĂN NGHỆ GIẢI TRÍ BÌNH ĐỊNH"),
    yt_candidate("BVAQewriLZI", "binh_dinh", "live_festival", "tier_b", "Nghệ nhân Lý Thành Long - câu thai Bài Chòi", "VĂN NGHỆ GIẢI TRÍ BÌNH ĐỊNH"),
    yt_candidate("-AE65Ld0xms", "binh_dinh", "live_festival", "tier_b", "Lễ hội hát bài chòi", "du lich binh dinh"),
    yt_candidate("bpXpWXTrWks", "binh_dinh", "live_festival", "tier_b", "Nghe hat bai choi p1", "du lich binh dinh"),
    yt_candidate("73648Qbocf8", "binh_dinh", "staged_hoi", "tier_b", "Bài chòi cổ - Chào mừng ngày Giỗ Tổ Sân Khấu", "VHNT GIA LAI"),
    yt_candidate("CgAfRFktfvE", "binh_dinh", "staged_hoi", "tier_b", "NGHỆ NHÂN NHÂN DÂN MINH ĐỨC VỚI BÀI CHÒI CỔ", "VÂN TRẦN"),
    yt_candidate("e1jUNwBOZAI", "binh_dinh", "staged_hoi", "tier_b", "Diễn xướng Bài chòi cổ Dân gian Bình Định - NN Minh Đức", "huethien tran"),
    yt_candidate("V3KFnrGWoVQ", "binh_dinh", "staged_hoi", "tier_b", "Anh học làm chi cái nghệ bài chòi - NN Minh Đức", "BÀI CHÒI"),
    yt_candidate("8KWK9cybpDM", "binh_dinh", "staged_hoi", "tier_b", "Nghệ thuật Bài chòi và Hô thai", "vietthang do"),
    yt_candidate("gpegR2Tk5VU", "binh_dinh", "live_festival", "tier_b", "Dân Ca Chòi Cổ Dân Gian Bình Định", "Nhạc Trữ Tình Chọn Lọc"),
    yt_candidate("P-dv6v-Lo6c", "binh_dinh", "live_festival", "tier_b", "Hội đánh Bài Chòi Tuy Phước Bắc", "Nguyễn Thanh Thiện"),
    yt_candidate("BkTlBIl2YEE", "binh_dinh", "live_festival", "tier_b", "Hội đánh Bài Chòi Tuy Phước", "Nguyễn Thanh Thiện"),
    yt_candidate("44suVxzAOyI", "binh_dinh", "live_festival", "tier_b", "Hội đánh Bài Chòi Chợ Gò Tết 2025", "Nguyễn Thanh Thiện"),
    yt_candidate("H5Enoat24c4", "binh_dinh", "staged_hoi", "tier_b", "Hô bài thai Bài Chòi", "Bài Chòi Tv"),
    yt_candidate("gDaSnaDjOIs", "binh_dinh", "staged_hoi", "tier_b", "Hô bài thai Bài Chòi", "Bài Chòi Tv"),
    yt_candidate("3KWGjRsjbSw", "binh_dinh", "staged_hoi", "tier_b", "Tập huấn hô bài thai", "Bài Chòi Tv"),
    yt_candidate("eBE7-b8LPKc", "binh_dinh", "staged_hoi", "tier_b", "Hô bài thai", "Bài Chòi Tv"),
    yt_candidate("77wLV-237AA", "binh_dinh", "staged_hoi", "tier_b", "Hô bài thai", "Bài Chòi Tv"),
    yt_candidate("p5NpJG-q1_I", "khanh_hoa", "live_festival", "tier_b", "Tập huấn bài chòi Ninh Hòa năm 2012", "Bài Chòi Tv"),
    # --- Tier B: Quảng Nam / Hội An / Đà Nẵng ---
    yt_candidate("CSAj8vhHjVk", "hoi_an", "live_festival", "tier_b", "Hô hát bài chòi, Hội An", "Thanh Binh QRT"),
    yt_candidate("tqU5s8IRoC8", "quang_nam", "live_festival", "tier_b", "Bài Chòi Xứ Quảng", "Thanh Binh QRT"),
    yt_candidate("rtnuT_8RMF4", "quang_nam", "live_festival", "tier_b", "BÀI CHÒI XỨ QUẢNG", "Thanh Binh QRT"),
    yt_candidate("HDzjkc-VJxs", "hoi_an", "live_festival", "tier_b", "Bài Chòi Hội An (Nam Hội An)", "Dancer Long Hiếu Võ Official"),
    yt_candidate("wRfLEweUJWw", "hoi_an", "live_festival", "tier_b", "Bài Chòi Hội An", "Mộc"),
    yt_candidate("yrzI5MWz-_g", "hoi_an", "live_festival", "tier_b", "Bài Chòi Hội An", "Nguyễn Thành Long"),
    yt_candidate("0XqBRKZWRBo", "hoi_an", "live_festival", "tier_b", "NƠI NÀY CÓ BÀI CHÒI HỘI AN", "Quảng Nam - miền ký ức"),
    yt_candidate("Z2XHgIuSPio", "hoi_an", "live_festival", "tier_b", "Bài Chòi Hội An Online", "Quảng Nam - miền ký ức"),
    yt_candidate("nCNH82wy8t4", "hoi_an", "live_festival", "tier_b", "BÀI CHÒI HỘI AN SÂN KHẤU RỘN TIẾNG HÁT, TIẾNG CƯỜI", "Quảng Nam - miền ký ức"),
    yt_candidate("WqNdSZR65yQ", "hoi_an", "live_festival", "tier_b", "Bài Chòi Hội An round", "Quảng Nam - miền ký ức"),
    yt_candidate("StOAJr-Jh9A", "hoi_an", "live_festival", "tier_b", "ĐỐ EM BIẾT ANH BỐC TRÚNG QUÂN BÀI CHÒI GÌ?", "Quảng Nam - miền ký ức"),
    yt_candidate("KTpcVAARkkQ", "hoi_an", "live_festival", "tier_b", "Bài Chòi Hội An round", "Quảng Nam - miền ký ức"),
    yt_candidate("B2YkI5NzF9E", "hoi_an", "live_festival", "tier_b", "PHÚT GIÂY THƯ GIÃN CÙNG BÀI CHÒI", "Quảng Nam - miền ký ức"),
    yt_candidate("NweSXo7Lv30", "hoi_an", "live_festival", "tier_b", "NGHỆ THUẬT BÀI CHÒI – KẾT TINH VĂN HÓA DÂN GIAN", "Quảng Nam - miền ký ức"),
    yt_candidate("xf7oONbCuPc", "hoi_an", "live_festival", "tier_b", "ĐƯA TAY ĐÂY NÀO MÃI CHƠI BÀI CHÒI BẠN NHÉ!", "Quảng Nam - miền ký ức"),
    yt_candidate("JKaVbg6R4-k", "hoi_an", "live_festival", "tier_b", "Bài Chòi Hội An round", "Quảng Nam - miền ký ức"),
    yt_candidate("XqvreChzMz0", "hoi_an", "live_festival", "tier_b", "BÀI CHÒI HỘI AN – NÉT VĂN HÓA KHÔNG THỂ BỎ LỠ", "Quảng Nam - miền ký ức"),
    yt_candidate("dVXFv9mweHo", "hoi_an", "live_festival", "tier_b", "BÀN TAY VÀNG TRONG LÀNG CHƠI BÀI CHÒI HỘI AN", "Quảng Nam - miền ký ức"),
    yt_candidate("P0binBA3AJQ", "da_nang", "live_festival", "tier_b", "Bài Chòi Đà Nẵng - NNƯT Thanh Châu & Huyền Tân", "Huyền Tân Bài Chòi"),
    yt_candidate("Iew2UTUj2AY", "da_nang", "live_festival", "tier_b", "CLB Bài chòi Sông Hàn live 2023", "Huyền Tân Bài Chòi"),
    yt_candidate("-b0X4WQqUfU", "da_nang", "clb_activity", "tier_b", "Hội Bài chòi Lớp tập huấn phường Thanh Khê", "Huyền Tân Bài Chòi"),
    yt_candidate("D1xM58Yq_gw", "da_nang", "clb_activity", "tier_b", "Hội bài chòi của các ACE học viên lớp Bài chòi K2", "Huyền Tân Bài Chòi"),
    yt_candidate("fRBG-H2TwQ8", "da_nang", "staged_hoi", "tier_b", "Hô hát Bài chòi cùng NNUT Thanh Châu và Kim Cương", "Huyền Tân Bài Chòi"),
    yt_candidate("1PCzLYgRneY", "da_nang", "staged_hoi", "tier_b", "Hô hát bài chòi cùng NNUT Thanh Châu - Huyền Tân và Kim Cương", "Huyền Tân Bài Chòi"),
    yt_candidate("6TJSK1H7gRs", "da_nang", "clb_activity", "tier_b", "Hô hát Bài Chòi Sông Hàn", "Huyền Tân Bài Chòi"),
    yt_candidate("pm-vCBCQ1b4", "da_nang", "clb_activity", "tier_b", "Hô hát Bài Chòi", "Huyền Tân Bài Chòi"),
    yt_candidate("-aAt92K9_Vw", "da_nang", "clb_activity", "tier_b", "Hô hát Bài Chòi", "Huyền Tân Bài Chòi"),
    yt_candidate("v_6ZaoRAo4w", "da_nang", "clb_activity", "tier_b", "Hô hát Bài Chòi", "Huyền Tân Bài Chòi"),
    yt_candidate("ik3P67q2_Sg", "da_nang", "clb_activity", "tier_b", "Hô hát Bài Chòi", "Huyền Tân Bài Chòi"),
    yt_candidate("Q6vWqyGYm70", "quang_nam", "live_festival", "tier_b", "BÀI CHÒI - ĐẶC SẢN XỨ QUẢNG", "Xứ Quảng Media"),
    yt_candidate("s0SNFND_0Bk", "quang_nam", "live_festival", "tier_b", "DÂN CA BÀI CHÒI", "Nguyễn Trọng Tâm"),
    yt_candidate("h59n85uE88E", "hoi_an", "live_festival", "tier_b", "Nghe Hô Bài Chòi Hội An", "Hung Duong"),
    yt_candidate("wDnG-JEWnmU", "hoi_an", "live_festival", "tier_b", "Về Phố Cổ Hội An Nghe Hát Bài Chòi", "Tu Le Ngoc"),
    yt_candidate("65FuZPqkowo", "quang_nam", "staged_hoi", "tier_b", "Hát Bài Chòi - Dân ca Miền Trung", "Chơi đàn cùng Vivian"),
    yt_candidate("XRKMklvMKwY", "quang_nam", "staged_hoi", "tier_b", "Hô Hát Bài Chòi con quân bài: Âm Ầm, Bạch Huê", "GIẢI TRÍ-Lão Say", ["ong_am", "bach_hue"]),
    yt_candidate("p1vaFVN0m3k", "quang_nam", "staged_hoi", "tier_b", "HÔ HÁT BÀI CHÒI MỘC NGHỆ SĨ HUYỀN TÂN - ĐỖ TRINH", "Xứ Quảng Media"),
    yt_candidate("jvZFgVWWuoA", "quang_nam", "staged_hoi", "tier_b", "BÀI CHÒI ĐẶC SẢN XỨ QUẢNG - NS Huyền Tân", "Lê Nga"),
    yt_candidate("GwqJqQr3YE8", "hoi_an", "live_festival", "tier_b", "Hát bài chòi ở phố cổ Hội AN", "Nhạc dân ca Việt Nam"),
    yt_candidate("WlQXifCmbDg", "hoi_an", "live_festival", "tier_b", "Hat Bai Choi - Hát Bài Chòi Đất Hội", "Vietnam Discovery"),
    # --- Tier B: Phú Yên ---
    yt_candidate("PHueFnkl7RQ", "phu_yen", "live_festival", "tier_b", "BÀI CHÒI DÂN GIAN PHÚ YÊN NĂM 2022", "Dân Ca Xứ Nẫu"),
    yt_candidate("I5xiFqpe4UQ", "phu_yen", "live_festival", "tier_b", "Trực tiếp Bài chòi Phú yên 2020", "binhloi Nguyen"),
    yt_candidate("szKsxrx8n-s", "phu_yen", "live_festival", "tier_b", "Hội đánh bài chòi phú yên", "Lương Văn Thu"),
    yt_candidate("PDoisom_Ekw", "phu_yen", "live_festival", "tier_b", "Bài chòi Phú Yên", "Đất Phú Trời Yên"),
    yt_candidate("QclwvksIb9U", "phu_yen", "live_festival", "tier_b", "Bài chòi Phú Yên", "Phú Yên"),
    yt_candidate("PtyRaqk7Oms", "phu_yen", "live_festival", "tier_b", "Bài chòi dân gian Phú Yên", "Phú Yên"),
    # --- Tier B: Quảng Ngãi ---
    yt_candidate("gemRhjPpMKQ", "quang_ngai", "live_festival", "tier_b", "Hô hát bài chòi Quảng Ngãi", "Thanh Binh QRT"),
    yt_candidate("U1yp77SSTS8", "quang_ngai", "clb_activity", "tier_b", "HÔ HÁT BÀI CHÒI QUẢNG NGÃI || CLB BÀI CHÒI MỘ ĐỨC", "Dancer Long Hiếu Võ Official"),
    yt_candidate("MGiNNnhsn94", "quang_ngai", "staged_hoi", "tier_b", "Học hát bài chòi | TUỔI THƠ", "Truyền hình Quảng Ngãi"),
    yt_candidate("LNxpAosA16s", "quang_ngai", "staged_hoi", "tier_b", "Các nghệ nhân Quảng Ngãi với dân ca bài chòi", "Nhạc dân ca Việt Nam"),
    # --- Tier B: Khánh Hòa YouTube embeds ---
    yt_candidate("9uoMC8jk1Tw", "khanh_hoa", "live_festival", "tier_b", "Liên hoan Nghệ thuật Bài chòi năm 2022 - Đêm 02-05", "Bài Chòi Khánh Hòa"),
]

CURATED_YOUTUBE_KEYS: set[str] = {c.canonical_key for c in CURATED_YOUTUBE_CANDIDATES}

YTSEARCH_QUERIES: list[tuple[str, str]] = [
    ("ytsearch8:hô quân bài bài chòi", "multi_region"),
    ("ytsearch8:hội đánh bài chòi bình định", "binh_dinh"),
    ("ytsearch8:hô thai bài chòi phú yên", "phu_yen"),
    ("ytsearch8:hô hát bài chòi quảng ngãi", "quang_ngai"),
    ("ytsearch8:hội bài chòi khánh hòa", "khanh_hoa"),
    ("ytsearch8:hô bài chòi hội an", "hoi_an"),
]

# ---------------------------------------------------------------------------
# Canonical 30/33-Card Reference Lexicon (for downstream M3/M4)
# ---------------------------------------------------------------------------

CANONICAL_CARDS_LEXICON: dict[str, Any] = {
    "schema_version": "1.0",
    "description": nfc(
        "Từ điển chuẩn 30/33 quân bài Hội đánh Bài Chòi (3 pho: Pho Văn, Pho Vạn, Pho Sách "
        "cộng 3 quân đen đặc biệt trong bộ bài 33 lá) tổng hợp từ Pdprp0-ybEU, hkkNZef02xU, "
        "wDnG-JEWnmU, 65FuZPqkowo, yrzI5MWz-_g và tư liệu dân gian miền Trung."
    ),
    "sources": [
        "https://www.youtube.com/watch?v=Pdprp0-ybEU",
        "https://www.youtube.com/watch?v=hkkNZef02xU",
        "https://www.youtube.com/watch?v=wDnG-JEWnmU",
        "https://www.youtube.com/watch?v=65FuZPqkowo",
        "https://www.youtube.com/watch?v=yrzI5MWz-_g",
    ],
    "pho": {
        "pho_van": [
            {"id": "ong_am", "canonical": "Ông Ầm", "aliases": ["Âm Ầm", "Ông Ầm Đỏ"]},
            {"id": "banh_hai", "canonical": "Bánh Hai", "aliases": ["Tráng Hai", "Nhì Tráng"]},
            {"id": "ba_bung", "canonical": "Ba Bụng", "aliases": ["Tam Bụng"]},
            {"id": "tu_tuong", "canonical": "Tứ Tượng", "aliases": ["Bốn Tượng"]},
            {"id": "ngu_ruot", "canonical": "Ngũ Ruột", "aliases": ["Năm Ruột", "Ngũ Rụi"]},
            {"id": "sau_mieng", "canonical": "Sáu Miếng", "aliases": ["Lục Miếng", "Sáu Ghe"]},
            {"id": "la_lieu", "canonical": "Lá Liễu", "aliases": ["Bảy Liễu", "Thất Liễu"]},
            {"id": "tam_mieng", "canonical": "Tám Miếng", "aliases": ["Bát Miếng", "Tám Bồng"]},
            {"id": "chin_cu", "canonical": "Chín Cu", "aliases": ["Cửu Cu", "Tám Cu"]},
            {"id": "chin_goi", "canonical": "Chín Gối", "aliases": ["Cửu Gối", "Cửu Chùa"]},
        ],
        "pho_van_van": [
            {"id": "bach_hue", "canonical": "Bạch Huê", "aliases": ["Bạch Tuyết", "Nhứt Bạch"]},
            {"id": "nhut_tro", "canonical": "Nhứt Trò", "aliases": ["Nhất Trò"]},
            {"id": "nhi_bi", "canonical": "Nhì Bí", "aliases": ["Thằng Bí"]},
            {"id": "tam_quang", "canonical": "Tam Quăng", "aliases": ["Ba Quăng"]},
            {"id": "tu_moc", "canonical": "Tứ Móc", "aliases": ["Bốn Móc"]},
            {"id": "ngu_trot", "canonical": "Ngũ Trợt", "aliases": ["Năm Trợt"]},
            {"id": "luc_chang", "canonical": "Lục Chạng", "aliases": ["Sáu Chạng"]},
            {"id": "that_vung", "canonical": "Thất Vung", "aliases": ["Bảy Vung"]},
            {"id": "bat_bong", "canonical": "Bát Bồng", "aliases": ["Tám Bồng"]},
            {"id": "cuu_dieu", "canonical": "Cửu Điều", "aliases": ["Chín Điều"]},
        ],
        "pho_sach": [
            {"id": "ong_tu", "canonical": "Ông Tử", "aliases": ["Tử Cẳng"]},
            {"id": "nhut_noc", "canonical": "Nhứt Nọc", "aliases": ["Nhất Nọc", "Con Nọc"]},
            {"id": "nhi_ngheo", "canonical": "Nhì Nghèo", "aliases": ["Con Nhì Nghèo"]},
            {
                "id": "ba_ga",
                "canonical": "Ba Gà",
                "aliases": ["Tam Gà", "Con Ba Gà"],
                "sample_cau_thai": (
                    "Chiều chiều quạ nói với diều / Bầy gà kia đẻ nhiều con quá trời / "
                    "Mùa này nhiều thóc rơi / Con ăn cho béo lớn lên cho nhanh / "
                    "Bầy con kêu mẹ quá chừng / Ôi con... ba gà! Ba gà!"
                ),
            },
            {"id": "tu_sach", "canonical": "Tứ Sách", "aliases": ["Tứ Xách", "Bốn Sách"]},
            {"id": "ngu_dum", "canonical": "Ngũ Dụm", "aliases": ["Năm Dụm"]},
            {"id": "sau_buong", "canonical": "Sáu Bưởng", "aliases": ["Lục Bưởng", "Sáu Ghe"]},
            {"id": "bay_thua", "canonical": "Bảy Thưa", "aliases": ["Thất Thưa", "Bảy Liễu"]},
            {"id": "tam_day", "canonical": "Tám Dây", "aliases": ["Bát Dây"]},
            {"id": "cuu_chua", "canonical": "Cửu Chùa", "aliases": ["Chín Chùa", "Cửu Điều Sách"]},
        ],
        "special_black_cards_33_deck": [
            {"id": "ong_am_den", "canonical": "Ông Ầm Đen", "aliases": ["Ông Ầm mực"]},
            {"id": "tu_cang_den", "canonical": "Tử Cẳng Đen", "aliases": ["Ông Tử đen"]},
            {"id": "cuu_dieu_den", "canonical": "Cửu Điều Đen", "aliases": ["Chín Điều đen"]},
        ],
    },
}


# ---------------------------------------------------------------------------
# HTML Parsers (Python stdlib html.parser — zero bs4 hard dependency)
# ---------------------------------------------------------------------------


class AnchorEmbedParser(HTMLParser):
    """Extracts <a> links (href + text), <iframe>/<video>/<source> src, and <title>/<h1>."""

    def __init__(self) -> None:
        super().__init__()
        self.anchors: list[tuple[str, str]] = []
        self.media_srcs: list[str] = []
        self.title_parts: list[str] = []
        self.h1_parts: list[str] = []
        self._cur_href: str | None = None
        self._cur_anchor_text: list[str] = []
        self._in_title = False
        self._in_h1 = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        d = {k.lower(): (v or "") for k, v in attrs}
        t = tag.lower()
        if t == "a" and "href" in d:
            self._cur_href = d["href"]
            self._cur_anchor_text = []
        if t in ("iframe", "video", "audio", "source", "embed"):
            for key in ("src", "data-src", "href"):
                if d.get(key):
                    self.media_srcs.append(d[key])
        if t == "title":
            self._in_title = True
        if t == "h1":
            self._in_h1 = True

    def handle_data(self, data: str) -> None:
        if self._cur_href is not None:
            self._cur_anchor_text.append(data)
        if self._in_title:
            self.title_parts.append(data)
        if self._in_h1:
            self.h1_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "a" and self._cur_href is not None:
            txt = " ".join("".join(self._cur_anchor_text).split())
            self.anchors.append((self._cur_href, txt))
            self._cur_href = None
            self._cur_anchor_text = []
        if t == "title":
            self._in_title = False
        if t == "h1":
            self._in_h1 = False


class TagStripper(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.chunks: list[str] = []

    def handle_data(self, data: str) -> None:
        self.chunks.append(data)

    def text(self) -> str:
        return nfc(" ".join("".join(self.chunks).split()))


def strip_html(raw_html: str) -> str:
    p = TagStripper()
    p.feed(raw_html)
    return p.text()


# ---------------------------------------------------------------------------
# Portal Crawlers: baichoikhanhhoa.org.vn & nhacdanca.net
# ---------------------------------------------------------------------------


def fetch_html(session: requests.Session, url: str, timeout: int = 25) -> str:
    resp = session.get(
        url,
        verify=("baichoikhanhhoa.org.vn" not in url),
        timeout=timeout,
        headers={"User-Agent": USER_AGENT},
    )
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding or "utf-8"
    return resp.text


def extract_youtube_id(url: str) -> str | None:
    patterns = [
        r"(?:youtube\.com/watch\?.*?v=|youtu\.be/|youtube\.com/embed/|youtube\.com/shorts/)([A-Za-z0-9_-]{11})",
    ]
    for pat in patterns:
        m = re.search(pat, url)
        if m:
            return m.group(1)
    return None


def extract_gdrive_id(url: str) -> str | None:
    m = re.search(r"drive\.google\.com/(?:file/d/|open\?id=|uc\?.*?id=)([A-Za-z0-9_-]{15,})", url)
    return m.group(1) if m else None


def guess_khanhhoa_type_and_region(page_url: str, title: str) -> tuple[str, str, str]:
    """Return (region, source_type, priority) for baichoikhanhhoa.org.vn items."""
    _, a_all = normalize_for_match(f"{page_url} {title}")
    region = "khanh_hoa"
    if "binh dinh" in a_all:
        region = "binh_dinh"
    elif "hoi an" in a_all:
        region = "hoi_an"
    elif "quang nam" in a_all or "bao hien" in a_all or "xu quang" in a_all:
        region = "quang_nam"
    elif "phu yen" in a_all:
        region = "phu_yen"
    elif "quang ngai" in a_all:
        region = "quang_ngai"
    elif "thua thien hue" in a_all or "hue" in a_all:
        region = "hue"
    elif "quang binh" in a_all:
        region = "quang_binh"

    if "cau-lac-bo" in a_all or "cau lac bo" in a_all:
        return region, "clb_activity", "tier_b"
    if "tap-huan" in a_all or "tap huan" in a_all:
        return region, "training", "tier_b"
    return region, "live_festival", "tier_b"


def crawl_baichoikhanhhoa(
    session: requests.Session,
    scripts_dir: Path,
    excluded_log: list[dict[str, Any]],
    dry_run: bool = False,
) -> tuple[list[Candidate], list[dict[str, Any]]]:
    """Crawl /tu-lieu-video (media) and /tu-lieu-van-ban/kich-ban (catalog metadata)."""
    base = "https://baichoikhanhhoa.org.vn"
    listing_roots = [
        f"{base}/tu-lieu-video",
        f"{base}/tu-lieu-video/video-hoat-dong-cho-clb",
        f"{base}/tu-lieu-video/video-tap-huan-cho-clb",
        f"{base}/tu-lieu-video/tu-lieu-video-khac",
    ]
    category_slugs = {
        "video-hoat-dong-cho-clb",
        "video-tap-huan-cho-clb",
        "tu-lieu-video-khac",
    }

    visited_listings: set[str] = set()
    queue_listings: list[str] = list(listing_roots)
    detail_pages: dict[str, str] = {}

    while queue_listings:
        url = queue_listings.pop(0)
        if url in visited_listings:
            continue
        visited_listings.add(url)
        try:
            page_html = fetch_html(session, url)
        except Exception as exc:
            logging.warning("Failed listing %s: %s", url, exc)
            continue
        parser = AnchorEmbedParser()
        parser.feed(page_html)
        for href, text in parser.anchors:
            abs_url = urllib.parse.urljoin(url, html.unescape(href))
            parsed = urllib.parse.urlparse(abs_url)
            if parsed.netloc != "baichoikhanhhoa.org.vn":
                continue
            if parsed.path.startswith("/tu-lieu-video") and "page=" in parsed.query:
                clean_q = f"{parsed.scheme}://{parsed.netloc}{parsed.path}?{parsed.query}"
                if clean_q not in visited_listings and clean_q not in queue_listings:
                    queue_listings.append(clean_q)
            elif parsed.path.startswith("/tu-lieu-video/") and not parsed.query:
                slug = parsed.path.rstrip("/").split("/")[-1]
                if slug and slug not in category_slugs and abs_url not in detail_pages:
                    detail_pages[abs_url] = nfc(text)

    logging.info("baichoikhanhhoa.org.vn: discovered %d unique detail video pages", len(detail_pages))

    candidates: list[Candidate] = []
    for detail_url, anchor_title in sorted(detail_pages.items()):
        try:
            page_html = fetch_html(session, detail_url)
        except Exception as exc:
            logging.warning("Failed detail page %s: %s", detail_url, exc)
            continue

        parser = AnchorEmbedParser()
        parser.feed(page_html)
        h1_title = nfc(" ".join("".join(parser.h1_parts).split()))
        page_title = h1_title or anchor_title or nfc(" ".join("".join(parser.title_parts).split()).split(" - ")[0])

        is_excl, reason = check_exclusion(url=detail_url, title=page_title, is_curated=True)
        if is_excl:
            excluded_log.append(
                {
                    "candidate_url": detail_url,
                    "title": page_title,
                    "platform": "baichoikhanhhoa_page",
                    "reason": reason,
                    "matched_rule": reason.split(":")[0],
                    "logged_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
            )
            continue

        # Collect embedded GDrive, YouTube, or direct MP4 URLs
        raw_embeds = list(parser.media_srcs)
        raw_embeds.extend(re.findall(r"https?://[^\s\"'<>]+storage/uploads/videos/[^\s\"'<>]+\.mp4", page_html))
        raw_embeds.extend(re.findall(r"https?://drive\.google\.com/file/d/[A-Za-z0-9_-]+/[^\s\"'<>]+", page_html))
        raw_embeds.extend(re.findall(r"https?://(?:www\.)?(?:youtube\.com|youtu\.be)/[^\s\"'<>]+", page_html))

        seen_page_embeds: set[str] = set()
        region, source_type, priority = guess_khanhhoa_type_and_region(detail_url, page_title)

        for raw_src in raw_embeds:
            src = html.unescape(raw_src).strip()
            if not src or src in seen_page_embeds:
                continue
            seen_page_embeds.add(src)

            gd_id = extract_gdrive_id(src)
            if gd_id:
                norm_url = f"https://drive.google.com/file/d/{gd_id}/view"
                candidates.append(
                    Candidate(
                        url=norm_url,
                        canonical_key=f"gdrive:{gd_id}",
                        platform="gdrive",
                        region=region,
                        source_type=source_type,
                        priority=priority,
                        title_hint=page_title,
                        channel_hint="Cổng thông tin Bài Chòi Khánh Hòa (Google Drive)",
                        portal_page_url=detail_url,
                        is_curated=True,
                    )
                )
                continue

            yt_id = extract_youtube_id(src)
            if yt_id:
                yt_excl, yt_reason = check_exclusion(url=src, video_id=yt_id, title=page_title, is_curated=True)
                if yt_excl:
                    excluded_log.append(
                        {
                            "candidate_url": f"https://www.youtube.com/watch?v={yt_id}",
                            "title": page_title,
                            "platform": "baichoikhanhhoa_youtube",
                            "reason": yt_reason,
                            "matched_rule": yt_reason.split(":")[0],
                            "logged_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        }
                    )
                else:
                    candidates.append(
                        Candidate(
                            url=f"https://www.youtube.com/watch?v={yt_id}",
                            canonical_key=f"yt:{yt_id}",
                            platform="youtube",
                            region=region,
                            source_type=source_type,
                            priority=priority,
                            title_hint=page_title,
                            channel_hint="Cổng thông tin Bài Chòi Khánh Hòa (YouTube)",
                            portal_page_url=detail_url,
                            is_curated=True,
                        )
                    )
                continue

            if "storage/uploads/videos/" in src and src.lower().endswith(".mp4"):
                abs_mp4 = urllib.parse.urljoin(detail_url, src)
                candidates.append(
                    Candidate(
                        url=abs_mp4,
                        canonical_key=f"url:{urllib.parse.urlparse(abs_mp4).netloc}{urllib.parse.urlparse(abs_mp4).path}",
                        platform="portal_archive",
                        region=region,
                        source_type=source_type,
                        priority=priority,
                        title_hint=page_title,
                        channel_hint="Cổng thông tin Bài Chòi Khánh Hòa (MP4)",
                        portal_page_url=detail_url,
                        is_curated=True,
                    )
                )

    # Crawl /tu-lieu-van-ban/kich-ban catalog metadata into scripts/
    catalog_entries = crawl_khanhhoa_kichban_catalog(session)
    if catalog_entries and not dry_run:
        atomic_write_json(scripts_dir / "baichoikhanhhoa_kichban_catalog.json", catalog_entries)

    return candidates, catalog_entries


def crawl_khanhhoa_kichban_catalog(session: requests.Session) -> list[dict[str, Any]]:
    base = "https://baichoikhanhhoa.org.vn"
    roots = [f"{base}/tu-lieu-van-ban/kich-ban"]
    visited: set[str] = set()
    queue: list[str] = list(roots)
    doc_links: dict[str, str] = {}
    skip_slugs = {"cong-trinh-nghien-cuu", "tap-sach", "kich-ban", "tu-lieu-khac"}

    while queue:
        url = queue.pop(0)
        if url in visited:
            continue
        visited.add(url)
        try:
            page_html = fetch_html(session, url)
        except Exception as exc:
            logging.warning("Failed kich-ban listing %s: %s", url, exc)
            continue
        parser = AnchorEmbedParser()
        parser.feed(page_html)
        for href, text in parser.anchors:
            abs_url = urllib.parse.urljoin(url, html.unescape(href))
            parsed = urllib.parse.urlparse(abs_url)
            if parsed.netloc != "baichoikhanhhoa.org.vn":
                continue
            if parsed.path.startswith("/tu-lieu-van-ban/kich-ban") and "page=" in parsed.query:
                q_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}?{parsed.query}"
                if q_url not in visited and q_url not in queue:
                    queue.append(q_url)
            elif parsed.path.startswith("/tu-lieu-van-ban/") and not parsed.query:
                slug = parsed.path.rstrip("/").split("/")[-1]
                if slug and slug not in skip_slugs and abs_url not in doc_links:
                    doc_links[abs_url] = nfc(text)

    catalog: list[dict[str, Any]] = []
    for doc_url, anchor_title in sorted(doc_links.items()):
        try:
            doc_html = fetch_html(session, doc_url)
        except Exception as exc:
            logging.warning("Failed doc page %s: %s", doc_url, exc)
            continue
        parser = AnchorEmbedParser()
        parser.feed(doc_html)
        title = nfc(" ".join("".join(parser.h1_parts).split())) or anchor_title
        m = re.search(r'<div class="content">(.*?)<div class="document-viewer">', doc_html, re.S)
        meta_text = strip_html(m.group(1)) if m else ""
        login_walled = "Vui lòng đăng nhập" in doc_html or "document-viewer" in doc_html
        catalog.append(
            {
                "url": doc_url,
                "title": title,
                "metadata_summary": meta_text,
                "login_walled": login_walled,
            }
        )
    logging.info("baichoikhanhhoa.org.vn/tu-lieu-van-ban: harvested %d catalog records", len(catalog))
    return catalog


def crawl_nhacdanca(
    session: requests.Session,
    include_secondary: bool,
    excluded_log: list[dict[str, Any]],
) -> list[Candidate]:
    search_urls = [
        "https://nhacdanca.net/?s=b%C3%A0i+ch%C3%B2i",
        "https://nhacdanca.net/dan-ca-trung-bo/hat-bai-choi",
    ]
    post_urls: dict[str, str] = {}
    for surl in search_urls:
        try:
            page_html = fetch_html(session, surl)
        except Exception as exc:
            logging.warning("Failed nhacdanca listing %s: %s", surl, exc)
            continue
        parser = AnchorEmbedParser()
        parser.feed(page_html)
        for href, text in parser.anchors:
            abs_url = urllib.parse.urljoin(surl, html.unescape(href))
            parsed = urllib.parse.urlparse(abs_url)
            if parsed.netloc == "nhacdanca.net" and parsed.path.endswith(".html"):
                if abs_url not in post_urls:
                    post_urls[abs_url] = nfc(text)

    candidates: list[Candidate] = []
    seen_media: set[str] = set()
    for post_url, post_title in sorted(post_urls.items()):
        try:
            post_html = fetch_html(session, post_url)
        except Exception as exc:
            logging.warning("Failed nhacdanca post %s: %s", post_url, exc)
            continue
        parser = AnchorEmbedParser()
        parser.feed(post_html)
        h1_title = nfc(" ".join("".join(parser.h1_parts).split())) or post_title

        is_excl, reason = check_exclusion(url=post_url, title=h1_title, is_curated=True)
        if is_excl:
            excluded_log.append(
                {
                    "candidate_url": post_url,
                    "title": h1_title,
                    "platform": "nhacdanca_post",
                    "reason": reason,
                    "matched_rule": reason.split(":")[0],
                    "logged_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
            )
            continue

        _, a_tit = normalize_for_match(f"{post_url} {h1_title}")
        region = "multi_region"
        if "hoi an" in a_tit:
            region = "hoi_an"
        elif "quang ngai" in a_tit:
            region = "quang_ngai"
        elif "binh dinh" in a_tit:
            region = "binh_dinh"

        for yt_id in re.findall(r"youtube\.com/(?:embed/|watch\?v=)([A-Za-z0-9_-]{11})", post_html):
            key = f"yt:{yt_id}"
            if key in seen_media:
                continue
            seen_media.add(key)
            candidates.append(
                Candidate(
                    url=f"https://www.youtube.com/watch?v={yt_id}",
                    canonical_key=key,
                    platform="youtube",
                    region=region,
                    source_type="live_festival",
                    priority="tier_b",
                    title_hint=h1_title,
                    channel_hint="nhacdanca.net (YouTube embed)",
                    portal_page_url=post_url,
                    is_curated=True,
                )
            )

        if include_secondary:
            for mp3_url in re.findall(r"https?://nhacdanca\.net/wp-content/uploads/[^\s\"'<>]+\.mp3", post_html):
                key = f"url:{urllib.parse.urlparse(mp3_url).netloc}{urllib.parse.urlparse(mp3_url).path}"
                if key in seen_media:
                    continue
                seen_media.add(key)
                candidates.append(
                    Candidate(
                        url=mp3_url,
                        canonical_key=key,
                        platform="web_archive",
                        region=region,
                        source_type="radio_folk",
                        priority="secondary",
                        title_hint=h1_title,
                        channel_hint="nhacdanca.net",
                        portal_page_url=post_url,
                        is_curated=True,
                        is_secondary=True,
                    )
                )

    logging.info("nhacdanca.net: discovered %d media candidates (include_secondary=%s)", len(candidates), include_secondary)
    return candidates


# ---------------------------------------------------------------------------
# Dynamic YouTube Search Discovery
# ---------------------------------------------------------------------------


def discover_ytsearch_candidates(
    excluded_log: list[dict[str, Any]],
    ytsearch_limit: int = 8,
) -> list[Candidate]:
    discovered: list[Candidate] = []
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": "in_playlist",
        "ignoreerrors": True,
        "js_runtimes": {"node": {}},
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        for query_tmpl, region in YTSEARCH_QUERIES:
            query = re.sub(r"^ytsearch\d+:", f"ytsearch{ytsearch_limit}:", query_tmpl)
            try:
                res = ydl.extract_info(query, download=False)
            except Exception as exc:
                logging.warning("ytsearch failed for %s: %s", query, exc)
                continue
            entries = (res or {}).get("entries") or []
            for ent in entries:
                if not ent:
                    continue
                vid = ent.get("id") or ""
                title = nfc(ent.get("title") or "")
                ch_id = ent.get("channel_id") or ""
                ch_name = nfc(ent.get("channel") or ent.get("uploader") or "")
                dur = ent.get("duration")
                url = f"https://www.youtube.com/watch?v={vid}"
                if not vid or len(vid) != 11:
                    continue
                if f"yt:{vid}" in CURATED_YOUTUBE_KEYS:
                    continue
                if dur is not None and (float(dur) < 15.0 or float(dur) > 10800.0):
                    excluded_log.append(
                        {
                            "candidate_url": url,
                            "title": title,
                            "platform": "youtube_ytsearch",
                            "reason": f"duration_out_of_bounds:{dur}",
                            "matched_rule": "duration_bounds",
                            "logged_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        }
                    )
                    continue
                is_excl, reason = check_exclusion(
                    url=url,
                    video_id=vid,
                    channel_id=ch_id,
                    playlist_id=ent.get("playlist_id") or "",
                    title=title,
                    channel=ch_name,
                    is_curated=False,
                )
                if is_excl:
                    excluded_log.append(
                        {
                            "candidate_url": url,
                            "title": title,
                            "platform": "youtube_ytsearch",
                            "reason": reason,
                            "matched_rule": reason.split(":")[0],
                            "logged_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        }
                    )
                    continue
                discovered.append(
                    Candidate(
                        url=url,
                        canonical_key=f"yt:{vid}",
                        platform="youtube",
                        region=region,
                        source_type="live_festival",
                        priority="tier_c",
                        title_hint=title,
                        channel_hint=ch_name,
                        is_curated=False,
                    )
                )
    logging.info("ytsearch discovery yielded %d passing candidates", len(discovered))
    return discovered


# ---------------------------------------------------------------------------
# Atomic JSON, ffprobe Validation & Downloaders
# ---------------------------------------------------------------------------


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def load_json_list(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def run_ffprobe(file_path: Path) -> tuple[bool, dict[str, Any], str]:
    """Validate audio file with ffprobe; require returncode==0, size>0, audio stream, sr>0, dur>=15s."""
    if not file_path.exists():
        return False, {}, "file_missing"
    size = file_path.stat().st_size
    if size <= 0:
        return False, {}, "empty_file"

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(file_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        return False, {}, f"ffprobe_returncode_{proc.returncode}"

    try:
        probe = json.loads(proc.stdout)
    except Exception as exc:
        return False, {}, f"ffprobe_json_parse_error:{exc}"

    streams = probe.get("streams") or []
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if not audio_streams:
        return False, {}, "no_audio_stream"

    sr = int(audio_streams[0].get("sample_rate") or 0)
    if sr <= 0:
        return False, {}, f"invalid_sample_rate:{sr}"

    fmt = probe.get("format") or {}
    dur_raw = fmt.get("duration") or audio_streams[0].get("duration") or 0
    try:
        dur = float(dur_raw)
    except (TypeError, ValueError):
        dur = 0.0
    if dur < 15.0:
        return False, {}, f"duration_below_15s:{dur:.2f}"

    return True, {"duration_sec": round(dur, 3), "sample_rate": sr, "file_size_bytes": size}, ""


def encode_http_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    encoded_path = urllib.parse.quote(urllib.parse.unquote(parsed.path), safe="/:@")
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, encoded_path, parsed.query, parsed.fragment))


def download_direct_http(
    session: requests.Session,
    url: str,
    dest_path: Path,
    timeout: tuple[int, int] = (25, 300),
    retries: int = 3,
) -> None:
    safe_url = encode_http_url(url)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            with session.get(
                safe_url,
                stream=True,
                verify=("baichoikhanhhoa.org.vn" not in safe_url),
                timeout=timeout,
                headers={"User-Agent": USER_AGENT},
            ) as resp:
                resp.raise_for_status()
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "text/html" in ctype:
                    raise ValueError(f"Unexpected HTML content-type for direct media URL: {ctype}")
                with tmp_path.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
            os.replace(tmp_path, dest_path)
            return
        except Exception as exc:
            last_exc = exc
            tmp_path.unlink(missing_ok=True)
            if attempt + 1 < retries:
                time.sleep(3.0 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def extract_vtt_text(vtt_path: Path) -> str:
    if not vtt_path.exists():
        return ""
    lines: list[str] = []
    seen: set[str] = set()
    for raw in vtt_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if (
            not line
            or line.startswith("WEBVTT")
            or line.startswith("Kind:")
            or line.startswith("Language:")
            or "-->" in line
            or line.isdigit()
        ):
            continue
        clean = re.sub(r"<[^>]+>", "", line).strip()
        clean = html.unescape(clean)
        if clean and clean not in seen:
            seen.add(clean)
            lines.append(clean)
    return nfc("\n".join(lines[:120]))


def build_lyrics_hint(description: str, chapters: list[dict[str, Any]], vtt_text: str) -> str:
    if vtt_text:
        return nfc(vtt_text[:2000])
    if description:
        return nfc(description[:2000])
    if chapters:
        return nfc("; ".join(c.get("title", "") for c in chapters if c.get("title")))
    return ""


def parse_chapters(info: dict[str, Any]) -> list[dict[str, Any]]:
    raw_ch = info.get("chapters") or []
    out: list[dict[str, Any]] = []
    for ch in raw_ch:
        if not isinstance(ch, dict):
            continue
        out.append(
            {
                "title": nfc(ch.get("title") or ""),
                "start_time": float(ch.get("start_time") or 0.0),
                "end_time": float(ch.get("end_time") or 0.0),
            }
        )
    return out


def extract_card_hints(title: str, description: str, chapters: list[dict[str, Any]], base_hints: list[str]) -> list[str]:
    hints = list(base_hints)
    combined = " ".join([title, description, " ".join(c.get("title", "") for c in chapters)])
    _, a = normalize_for_match(combined)
    for pho_cards in CANONICAL_CARDS_LEXICON["pho"].values():
        for card in pho_cards:
            cid = card["id"]
            names = [card["canonical"]] + card.get("aliases", [])
            if any(re.search(rf"(?<!\w){re.escape(strip_accents(nm))}(?!\w)", a) for nm in names):
                if cid not in hints:
                    hints.append(cid)
    return hints


def ytdlp_probe_or_download(
    url: str,
    source_id: str,
    audio_dir: Path,
    scripts_dir: Path,
    subtitles_dir: Path,
    download: bool,
    gdrive_delay: float,
    is_gdrive: bool,
) -> tuple[dict[str, Any] | None, Path | None, Path | None, str]:
    """Probe metadata or download bestaudio + vi subs + info.json with 429 backoff."""
    backoff_schedule = [10.0, 20.0] if is_gdrive else [5.0]
    attempts = len(backoff_schedule) + 1
    last_err = ""
    fetch_subs = True

    for attempt in range(attempts):
        if is_gdrive and gdrive_delay > 0:
            time.sleep(gdrive_delay)

        ydl_opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "js_runtimes": {"node": {}},
            "ignoreerrors": False,
            "retries": 5,
            "fragment_retries": 5,
            "socket_timeout": 30,
            "continuedl": True,
        }

        if download:
            ydl_opts.update(
                {
                    "format": "bestaudio[ext=m4a]/bestaudio/best" if attempt == 0 else "bestaudio[ext=m4a]/bestaudio/18/best",
                    "outtmpl": str(audio_dir / f"{source_id}.%(ext)s"),
                    "writesubtitles": fetch_subs,
                    "writeautomaticsub": fetch_subs,
                    "subtitleslangs": ["vi", "vi-orig"],
                    "subtitlesformat": "vtt/srt/best",
                    "writeinfojson": True,
                    "sleep_interval": 1.0,
                    "max_sleep_interval": 3.0,
                }
            )
        else:
            ydl_opts["skip_download"] = True

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=download)
            if not info:
                return None, None, None, "yt_dlp_returned_none"

            downloaded_audio: Path | None = None
            subtitle_path: Path | None = None

            if download:
                # Locate downloaded audio & move subtitles/info.json out of audio_dir
                for candidate_file in sorted(audio_dir.glob(f"{source_id}.*")):
                    suf = candidate_file.suffix.lower()
                    if candidate_file.name.endswith(".info.json"):
                        target_info = scripts_dir / f"{source_id}.info.json"
                        os.replace(candidate_file, target_info)
                    elif suf in {".vtt", ".srt", ".ass", ".ttml"}:
                        target_sub = subtitles_dir / candidate_file.name
                        os.replace(candidate_file, target_sub)
                        if subtitle_path is None or ".vi." in target_sub.name:
                            subtitle_path = target_sub
                    elif suf not in {".part", ".ytdl", ".description"}:
                        downloaded_audio = candidate_file

                # Also save clean description text if present
                desc = nfc(info.get("description") or "")
                if desc:
                    (scripts_dir / f"{source_id}_description.txt").write_text(desc, encoding="utf-8")

            return info, downloaded_audio, subtitle_path, ""

        except Exception as exc:
            last_err = str(exc)
            if "Sign in to confirm" in last_err:
                break
            if not is_gdrive and ("subtitles" in last_err.lower() or "429" in last_err):
                fetch_subs = False
            if ("429" in last_err or "Quota exceeded" in last_err) and attempt < len(backoff_schedule):
                wait_s = backoff_schedule[attempt]
                logging.warning("HTTP 429 on %s — backing off %.1fs (attempt %d)", url, wait_s, attempt + 1)
                time.sleep(wait_s)
                continue
            if not is_gdrive and attempt == 0:
                time.sleep(2.0)
                continue
            break

    return None, None, None, last_err


# ---------------------------------------------------------------------------
# Main Acquisition Pipeline
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Public Bài Chòi Audio Acquisition & Provenance Registry (M2)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Root _raw_sources output directory")
    parser.add_argument(
        "--sources",
        choices=["all", "youtube", "khanhhoa", "nhacdanca"],
        default="all",
        help="Acquisition sources to run",
    )
    parser.add_argument("--dry-run", action="store_true", help="Enumerate and filter candidates without writing audio/manifest")
    parser.add_argument("--skip-download", action="store_true", help="Resolve metadata and scripts without downloading audio")
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from existing source_manifest.json (use --no-resume to reprocess)",
    )
    parser.add_argument("--max-sources", type=int, default=None, help="Optional cap on newly acquired sources")
    parser.add_argument("--gdrive-delay", type=float, default=5.0, help="Seconds delay between Google Drive requests")
    parser.add_argument(
        "--include-secondary",
        action="store_true",
        help="Include secondary nhacdanca.net radio MP3 broadcasts",
    )
    parser.add_argument("--no-ytsearch", action="store_true", help="Disable dynamic ytsearch discovery")
    parser.add_argument("--ytsearch-limit", type=int, default=8, help="Max results per ytsearch query")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    out_dir: Path = args.out_dir
    audio_dir = out_dir / "audio"
    subtitles_dir = out_dir / "subtitles"
    scripts_dir = out_dir / "scripts"
    manifest_path = out_dir / "source_manifest.json"
    excluded_path = out_dir / "excluded_log.json"
    errors_path = out_dir / "scrape_errors.json"

    if not args.dry_run:
        audio_dir.mkdir(parents=True, exist_ok=True)
        subtitles_dir.mkdir(parents=True, exist_ok=True)
        scripts_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(scripts_dir / "canonical_cards_lexicon.json", CANONICAL_CARDS_LEXICON)

    session = requests.Session()

    # Load resumable state
    manifest: list[dict[str, Any]] = load_json_list(manifest_path) if args.resume else []
    excluded_log: list[dict[str, Any]] = load_json_list(excluded_path) if args.resume else []
    scrape_errors: list[dict[str, Any]] = load_json_list(errors_path) if args.resume else []

    # Helper to clean up files for a rejected/pruned source_id
    def cleanup_source_artifacts(sid: str, audio_p: Path | None = None, sub_p: Path | None = None) -> None:
        if audio_p and audio_p.exists():
            audio_p.unlink(missing_ok=True)
        for p in audio_dir.glob(f"{sid}.*"):
            p.unlink(missing_ok=True)
        if sub_p and sub_p.exists():
            sub_p.unlink(missing_ok=True)
        for p in subtitles_dir.glob(f"{sid}.*"):
            p.unlink(missing_ok=True)
        (scripts_dir / f"{sid}.info.json").unlink(missing_ok=True)
        (scripts_dir / f"{sid}_description.txt").unlink(missing_ok=True)

    curated_by_key: dict[str, Candidate] = {c.canonical_key: c for c in CURATED_YOUTUBE_CANDIDATES}
    curated_by_url: dict[str, Candidate] = {c.url: c for c in CURATED_YOUTUBE_CANDIDATES}
    curated_keys: set[str] = set(curated_by_key)

    def url_filename_slug(u: str) -> str:
        stem = Path(urllib.parse.unquote(urllib.parse.urlparse(u).path)).stem
        stem = re.sub(r"^\d+-y2meta\.com\s*-\s*", "", stem, flags=re.IGNORECASE)
        return slugify_title(stem)

    # Verify existing manifest entries on resume (ffprobe + updated guardrails + dedup)
    verified_keys: set[str] = set()
    verified_sigs: list[tuple[str, str, float, str, str]] = []  # (title_slug, url_slug, dur, platform, channel)
    cleaned_manifest: list[dict[str, Any]] = []
    max_src_num = 0
    for entry in manifest:
        sid = entry.get("source_id", "")
        m_num = re.search(r"SRC_(\d+)", sid)
        if m_num:
            max_src_num = max(max_src_num, int(m_num.group(1)))
        lpath = Path(entry.get("local_audio_path", ""))
        sub_str = entry.get("subtitles_path", "")
        spath = Path(sub_str) if sub_str else None
        ok, _, _ = run_ffprobe(lpath)
        if not ok:
            logging.warning("Existing manifest entry %s failed ffprobe on resume; will re-acquire.", sid)
            cleanup_source_artifacts(sid, lpath, spath)
            continue

        surl = entry.get("source_url", "")
        ckey = entry.get("canonical_key") or ""
        if not ckey:
            yt_id = extract_youtube_id(surl)
            gd_id = extract_gdrive_id(surl)
            ckey = f"yt:{yt_id}" if yt_id else (f"gdrive:{gd_id}" if gd_id else surl)

        is_cur = (ckey in curated_keys) or (entry.get("priority") in ("tier_a", "tier_b"))
        vid_id = ckey.split(":", 1)[1] if ckey.startswith("yt:") else (extract_youtube_id(surl) or "")
        ch_id = entry.get("channel_id") or ""
        pl_id = entry.get("playlist_id") or ""
        info_p = scripts_dir / f"{sid}.info.json"
        if (not ch_id or not pl_id) and info_p.exists():
            try:
                raw_info = json.loads(info_p.read_text(encoding="utf-8"))
                ch_id = ch_id or (raw_info.get("channel_id") or "")
                pl_id = pl_id or (raw_info.get("playlist_id") or "")
            except Exception:
                pass
        vtt_txt = extract_vtt_text(spath) if (spath and spath.exists()) else ""
        is_excl, excl_reason = check_exclusion(
            url=surl,
            video_id=vid_id,
            channel_id=ch_id,
            playlist_id=pl_id,
            title=entry.get("source_title", ""),
            channel=entry.get("channel_or_portal", ""),
            description=entry.get("description", ""),
            subtitles_text=vtt_txt,
            is_curated=is_cur,
        )
        if is_excl:
            logging.info("Pruning existing %s (%s) via updated guardrail: %s", sid, surl, excl_reason)
            cleanup_source_artifacts(sid, lpath, spath)
            excluded_log.append(
                {
                    "candidate_url": surl,
                    "title": entry.get("source_title", ""),
                    "platform": entry.get("platform", ""),
                    "reason": excl_reason,
                    "matched_rule": excl_reason.split(":")[0],
                    "logged_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
            )
            continue

        cur_slug = slugify_title(entry.get("source_title", ""))
        cur_uslug = url_filename_slug(surl)
        cur_dur = float(entry.get("duration_sec", 0.0))
        cur_plat = entry.get("platform", "")
        cur_ch = nfc(entry.get("channel_or_portal", "")).lower()
        dup_hit = any(
            (
                (plat != cur_plat and ((len(cur_slug) >= 12 and s == cur_slug) or (len(cur_uslug) >= 12 and (cur_uslug == s or cur_uslug == us))) and abs(d - cur_dur) <= 3.0)
                or (len(cur_ch) >= 4 and ch == cur_ch and abs(d - cur_dur) <= 0.25)
            )
            for s, us, d, plat, ch in verified_sigs
        )
        if dup_hit:
            logging.info("Pruning duplicate existing %s (%s, %.2fs)", sid, surl, cur_dur)
            cleanup_source_artifacts(sid, lpath, spath)
            excluded_log.append(
                {
                    "candidate_url": surl,
                    "title": entry.get("source_title", ""),
                    "platform": cur_plat,
                    "reason": f"duplicate_existing:{cur_slug or cur_uslug}:{cur_dur:.1f}s",
                    "matched_rule": "cross_platform_dedup",
                    "logged_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
            )
            continue

        if ckey in curated_by_key:
            entry["region"] = curated_by_key[ckey].region

        cleaned_manifest.append(entry)
        verified_keys.add(ckey)
        verified_sigs.append((cur_slug, cur_uslug, cur_dur, cur_plat, cur_ch))
    manifest = cleaned_manifest
    next_src_num = max_src_num + 1

    # Maintain scrape_errors keyed by url, pruning resolved/excluded URLs
    verified_urls: set[str] = {e.get("source_url", "") for e in manifest}

    # Prune stale excluded_log entries overlapping verified_urls or unblocked by updated guardrails
    pruned_excluded_log: list[dict[str, Any]] = []
    for it in excluded_log:
        u = it.get("candidate_url", "")
        if not u or u in verified_urls:
            continue
        if u in curated_by_url:
            cand = curated_by_url[u]
            vid = cand.canonical_key.split(":", 1)[1] if cand.canonical_key.startswith("yt:") else ""
            still_excl, _ = check_exclusion(
                url=u,
                video_id=vid,
                title=it.get("title") or cand.title_hint,
                channel=cand.channel_hint,
                is_curated=True,
            )
            if not still_excl:
                continue
        elif it.get("reason") == r"ai_or_pop_excluded:\bbeat\b":
            vid = extract_youtube_id(u) or ""
            still_excl, _ = check_exclusion(
                url=u,
                video_id=vid,
                title=it.get("title", ""),
                is_curated=False,
            )
            if not still_excl:
                continue
        pruned_excluded_log.append(it)
    excluded_log = pruned_excluded_log

    errors_by_url: dict[str, dict[str, Any]] = {
        e["url"]: e
        for e in scrape_errors
        if isinstance(e, dict) and e.get("url") and e["url"] not in verified_urls
    }

    # Gather candidates by source adapter
    raw_candidates: list[Candidate] = []
    if args.sources in ("all", "youtube"):
        raw_candidates.extend(CURATED_YOUTUBE_CANDIDATES)
        if not args.no_ytsearch:
            raw_candidates.extend(discover_ytsearch_candidates(excluded_log, ytsearch_limit=args.ytsearch_limit))
    if args.sources in ("all", "khanhhoa"):
        kh_cands, _ = crawl_baichoikhanhhoa(session, scripts_dir, excluded_log, dry_run=args.dry_run)
        raw_candidates.extend(kh_cands)
    if args.sources in ("all", "nhacdanca"):
        raw_candidates.extend(crawl_nhacdanca(session, args.include_secondary, excluded_log))

    # Deduplicate candidates by canonical_key while preserving priority order
    dedup_candidates: list[Candidate] = []
    seen_keys: set[str] = set(verified_keys)
    for cand in raw_candidates:
        if cand.canonical_key in seen_keys:
            continue
        is_excl, reason = check_exclusion(
            url=cand.url,
            video_id=cand.canonical_key.split(":", 1)[1] if cand.canonical_key.startswith("yt:") else "",
            title=cand.title_hint,
            channel=cand.channel_hint,
            is_curated=cand.is_curated,
        )
        if is_excl:
            excluded_log.append(
                {
                    "candidate_url": cand.url,
                    "title": cand.title_hint,
                    "platform": cand.platform,
                    "reason": reason,
                    "matched_rule": reason.split(":")[0],
                    "logged_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
            )
            continue
        seen_keys.add(cand.canonical_key)
        dedup_candidates.append(cand)

    def dedup_excluded_log(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen_ex: set[tuple[str, str]] = set()
        out_ex: list[dict[str, Any]] = []
        for it in items:
            key = (it.get("candidate_url", ""), it.get("matched_rule", ""))
            if key not in seen_ex:
                seen_ex.add(key)
                out_ex.append(it)
        return out_ex

    excluded_log = dedup_excluded_log(excluded_log)
    excluded_urls = {it.get("candidate_url", "") for it in excluded_log}
    for u in list(errors_by_url):
        if u in excluded_urls or u in verified_urls:
            errors_by_url.pop(u, None)

    logging.info(
        "Candidates summary: already_verified=%d, queued_new=%d, excluded_logged=%d",
        len(manifest),
        len(dedup_candidates),
        len(excluded_log),
    )

    if args.dry_run:
        print(f"[DRY-RUN] Verified existing: {len(manifest)} | Queued new: {len(dedup_candidates)} | Excluded: {len(excluded_log)}")
        for i, c in enumerate(dedup_candidates[:30], 1):
            print(f"  {i:02d}. [{c.platform}/{c.region}/{c.priority}] {c.url} :: {c.title_hint}")
        if len(dedup_candidates) > 30:
            print(f"  ... and {len(dedup_candidates) - 30} more candidates.")
        return 0

    atomic_write_json(excluded_path, excluded_log)
    atomic_write_json(manifest_path, manifest)
    atomic_write_json(errors_path, list(errors_by_url.values()))

    newly_acquired = 0
    preview_meta: list[dict[str, Any]] = []
    consecutive_gdrive_429 = 0
    consecutive_yt_bot = 0

    for cand in dedup_candidates:
        if args.max_sources is not None and newly_acquired >= args.max_sources:
            logging.info("Reached --max-sources=%d; stopping.", args.max_sources)
            break

        source_id = f"SRC_{next_src_num:04d}"
        is_gdrive = cand.platform == "gdrive" or cand.canonical_key.startswith("gdrive:")
        is_direct_http = cand.canonical_key.startswith("url:")

        if is_gdrive and consecutive_gdrive_429 >= 2 and not args.skip_download:
            errors_by_url[cand.url] = {
                "url": cand.url,
                "platform": cand.platform,
                "title": cand.title_hint,
                "error": "gdrive_429_circuit_breaker_quota_exceeded",
                "logged_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            atomic_write_json(errors_path, list(errors_by_url.values()))
            continue

        if cand.platform == "youtube" and consecutive_yt_bot >= 2 and not args.skip_download:
            errors_by_url[cand.url] = {
                "url": cand.url,
                "platform": cand.platform,
                "title": cand.title_hint,
                "error": "youtube_bot_check_circuit_breaker",
                "logged_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            atomic_write_json(errors_path, list(errors_by_url.values()))
            continue

        if args.skip_download:
            if is_direct_http:
                preview_meta.append({"url": cand.url, "platform": cand.platform, "title": cand.title_hint})
            else:
                info, _, _, err = ytdlp_probe_or_download(
                    cand.url, source_id, audio_dir, scripts_dir, subtitles_dir, False, args.gdrive_delay, is_gdrive
                )
                if info:
                    preview_meta.append(
                        {
                            "url": cand.url,
                            "platform": cand.platform,
                            "title": nfc(info.get("title") or cand.title_hint),
                            "duration": info.get("duration"),
                            "channel": nfc(info.get("channel") or info.get("uploader") or cand.channel_hint),
                        }
                    )
                else:
                    errors_by_url[cand.url] = {"url": cand.url, "platform": cand.platform, "error": err}
                    atomic_write_json(errors_path, list(errors_by_url.values()))
            continue

        # --- Actual Acquisition ---
        downloaded_path: Path | None = None
        subtitle_path: Path | None = None
        info: dict[str, Any] | None = None

        if is_direct_http:
            ext = ".mp4" if cand.url.lower().split("?")[0].endswith(".mp4") else ".mp3"
            target_path = audio_dir / f"{source_id}{ext}"
            try:
                download_direct_http(session, cand.url, target_path)
                downloaded_path = target_path
            except Exception as exc:
                errors_by_url[cand.url] = {
                    "url": cand.url,
                    "platform": cand.platform,
                    "title": cand.title_hint,
                    "error": str(exc),
                    "logged_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                atomic_write_json(errors_path, list(errors_by_url.values()))
                continue
        else:
            info, downloaded_path, subtitle_path, err = ytdlp_probe_or_download(
                cand.url,
                source_id,
                audio_dir,
                scripts_dir,
                subtitles_dir,
                True,
                args.gdrive_delay,
                is_gdrive,
            )
            if not info or not downloaded_path:
                if is_gdrive and ("429" in err or "Quota exceeded" in err):
                    consecutive_gdrive_429 += 1
                elif cand.platform == "youtube" and "Sign in to confirm" in err:
                    consecutive_yt_bot += 1
                errors_by_url[cand.url] = {
                    "url": cand.url,
                    "platform": cand.platform,
                    "title": cand.title_hint,
                    "error": err or "download_failed",
                    "logged_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                atomic_write_json(errors_path, list(errors_by_url.values()))
                continue
            if is_gdrive:
                consecutive_gdrive_429 = 0
            elif cand.platform == "youtube":
                consecutive_yt_bot = 0

        # Post-download metadata guardrail check (description + subtitles + full title/channel)
        final_title = nfc((info or {}).get("title") or cand.title_hint)
        final_channel = nfc((info or {}).get("channel") or (info or {}).get("uploader") or cand.channel_hint)
        final_desc = nfc((info or {}).get("description") or "")
        vid_id = (info or {}).get("id") or ""
        ch_id = (info or {}).get("channel_id") or ""
        pl_id = (info or {}).get("playlist_id") or ""
        vtt_text = extract_vtt_text(subtitle_path) if subtitle_path else ""

        post_excl, post_reason = check_exclusion(
            url=cand.url,
            video_id=vid_id if cand.platform == "youtube" else "",
            channel_id=ch_id,
            playlist_id=pl_id,
            title=final_title,
            channel=final_channel,
            description=final_desc,
            subtitles_text=vtt_text,
            is_curated=cand.is_curated,
        )
        if post_excl:
            cleanup_source_artifacts(source_id, downloaded_path, subtitle_path)
            errors_by_url.pop(cand.url, None)
            excluded_log = dedup_excluded_log(
                excluded_log
                + [
                    {
                        "candidate_url": cand.url,
                        "title": final_title,
                        "platform": cand.platform,
                        "reason": post_reason,
                        "matched_rule": post_reason.split(":")[0],
                        "logged_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    }
                ]
            )
            atomic_write_json(excluded_path, excluded_log)
            atomic_write_json(errors_path, list(errors_by_url.values()))
            continue

        # ffprobe validation gate
        ok, probe_meta, probe_err = run_ffprobe(downloaded_path)
        if not ok:
            cleanup_source_artifacts(source_id, downloaded_path, subtitle_path)
            errors_by_url[cand.url] = {
                "url": cand.url,
                "platform": cand.platform,
                "title": final_title,
                "error": f"ffprobe_failed:{probe_err}",
                "logged_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            atomic_write_json(errors_path, list(errors_by_url.values()))
            continue

        # Cross-platform title + URL slug + duration duplicate check
        cur_slug = slugify_title(final_title)
        cur_uslug = url_filename_slug(cand.url)
        cur_dur = float(probe_meta["duration_sec"])
        cur_ch = final_channel.lower()
        dup_hit = any(
            (
                (plat != cand.platform and ((len(cur_slug) >= 12 and s == cur_slug) or (len(cur_uslug) >= 12 and (cur_uslug == s or cur_uslug == us))) and abs(d - cur_dur) <= 3.0)
                or (len(cur_ch) >= 4 and ch == cur_ch and abs(d - cur_dur) <= 0.25)
            )
            for s, us, d, plat, ch in verified_sigs
        )
        if dup_hit:
            cleanup_source_artifacts(source_id, downloaded_path, subtitle_path)
            errors_by_url.pop(cand.url, None)
            excluded_log = dedup_excluded_log(
                excluded_log
                + [
                    {
                        "candidate_url": cand.url,
                        "title": final_title,
                        "platform": cand.platform,
                        "reason": f"duplicate_title_and_duration:{cur_slug or cur_uslug}:{cur_dur:.1f}s",
                        "matched_rule": "cross_platform_dedup",
                        "logged_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    }
                ]
            )
            atomic_write_json(excluded_path, excluded_log)
            atomic_write_json(errors_path, list(errors_by_url.values()))
            continue

        chapters = parse_chapters(info or {})
        lyrics_hint = build_lyrics_hint(final_desc, chapters, vtt_text)
        card_hints = extract_card_hints(final_title, final_desc, chapters, cand.card_hints)

        entry: dict[str, Any] = {
            "source_id": source_id,
            "canonical_key": cand.canonical_key,
            "source_url": cand.url,
            "source_title": final_title,
            "channel_or_portal": final_channel,
            "platform": cand.platform,
            "duration_sec": probe_meta["duration_sec"],
            "local_audio_path": str(downloaded_path),
            "authenticity_verified": True,
            "is_excluded_ai_or_pop": False,
            "chapters": chapters,
            "lyrics_hint": lyrics_hint,
            "description": final_desc,
            "subtitles_path": str(subtitle_path) if subtitle_path else "",
            "portal_page_url": cand.portal_page_url,
            "region": cand.region,
            "source_type": cand.source_type,
            "priority": cand.priority,
            "card_hints": card_hints,
            "ffprobe_verified": True,
            "sample_rate": probe_meta["sample_rate"],
            "file_size_bytes": probe_meta["file_size_bytes"],
            "acquired_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }

        manifest.append(entry)
        verified_keys.add(cand.canonical_key)
        verified_sigs.append((cur_slug, cur_uslug, cur_dur, cand.platform, cur_ch))
        errors_by_url.pop(cand.url, None)
        next_src_num += 1
        newly_acquired += 1

        atomic_write_json(manifest_path, manifest)
        atomic_write_json(errors_path, list(errors_by_url.values()))
        logging.info(
            "Acquired %s (%s, %.1fs, %s) -> %s",
            source_id,
            cand.platform,
            probe_meta["duration_sec"],
            cand.region,
            downloaded_path.name,
        )

    if args.skip_download:
        atomic_write_json(scripts_dir / "skip_download_preview.json", preview_meta)
        logging.info("Skip-download preview wrote %d metadata records.", len(preview_meta))

    total_sec = sum(float(e.get("duration_sec", 0.0)) for e in manifest)
    logging.info(
        "Done. Total verified sources: %d (%.2f hours), excluded: %d, errors: %d",
        len(manifest),
        total_sec / 3600.0,
        len(excluded_log),
        len(errors_by_url),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
