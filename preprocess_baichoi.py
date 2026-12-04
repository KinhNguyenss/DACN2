"""
Tiền xử lý chuẩn hóa bộ dữ liệu Bài Chòi (DB14 - DB17) theo quy chuẩn Chương 2 báo cáo DACN2
để sẵn sàng đưa lên Google Colab huấn luyện LoRA cho ACE-Step.

Đầu ra tại: d:/Workspace/DACN2/dataset_baichoi/
- data/BC_xxxx.wav         : WAV 44.1 kHz, 16-bit, 2 kênh (stereo), chuẩn hóa -16 LUFS, 20-60s
- data/BC_xxxx_prompt.txt  : Chuỗi tags tiếng Anh mô tả phong cách
- data/BC_xxxx_lyrics.txt  : Lời bài hát đã chuẩn hóa NFC + thẻ cấu trúc [intro]/[verse]/[outro]
- metadata.csv             : Bảng metadata đầy đủ các trường theo Bảng 2.3 báo cáo
- metadata.json            : Metadata dạng JSON
- dataset_baichoi_colab.zip: Gói nén sẵn để tải lên Google Colab / Google Drive
"""

import csv
import json
import os
import re
import shutil
import subprocess
import unicodedata
import wave
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


BASE_DIR = Path(r"d:\Workspace\DACN2")
SOURCE_DIRS = ["DB14", "DB15", "DB16", "DB17"]
OUT_DIR = BASE_DIR / "dataset_baichoi"
DATA_DIR = OUT_DIR / "data"
TMP_DIR = OUT_DIR / "_tmp"

TARGET_SR = 44100
TARGET_CH = 2
MIN_SEG_SEC = 20.0
MAX_SEG_SEC = 55.0
HARD_MAX_SEC = 60.0

SOURCE_META: Dict[str, Dict[str, str]] = {
    "DB14": {
        "title": "Dân ca Bài Chòi: Đà Nẵng quê em",
        "source_file": "Dan-ca-bai-da-nang-que-em.mp3",
        "license": "research_only_public_source",
    },
    "DB15": {
        "title": "Dân ca Bài Chòi: Hội An mùa nước lũ",
        "source_file": "Dan-ca-bai-hoi-an-mua-nuoc-lu.mp3",
        "license": "research_only_public_source",
    },
    "DB16": {
        "title": "Dân ca Bài Chòi: Khúc tình Đà Nẵng",
        "source_file": "Dan-ca-bai-khuc-tinh-da-nang.mp3",
        "license": "research_only_public_source",
    },
    "DB17": {
        "title": "Dân ca Bài Chòi: Nhạc Chòi",
        "source_file": "dan-ca-nhac-choi.mp3",
        "license": "research_only_public_source",
    },
}

SECTION_ORDER = ["OPEN", "BODY", "END", "HOCON"]

UNITS_VI = [
    "không", "một", "hai", "ba", "bốn", "năm",
    "sáu", "bảy", "tám", "chín",
]


def number_to_vi_words(n: int) -> str:
    """Chuyển số nguyên dương nhỏ (0-999) sang chữ tiếng Việt theo quy chuẩn mục 2.4.5."""
    if n < 0 or n >= 1000:
        return str(n)
    if n < 10:
        return UNITS_VI[n]
    if n < 20:
        if n == 10:
            return "mười"
        if n == 15:
            return "mười lăm"
        return f"mười {UNITS_VI[n % 10]}"
    if n < 100:
        tens, ones = divmod(n, 10)
        head = f"{UNITS_VI[tens]} mươi"
        if ones == 0:
            return head
        if ones == 1:
            return f"{head} mốt"
        if ones == 4:
            return f"{head} tư"
        if ones == 5:
            return f"{head} lăm"
        return f"{head} {UNITS_VI[ones]}"
    hundreds, rem = divmod(n, 100)
    head = f"{UNITS_VI[hundreds]} trăm"
    if rem == 0:
        return head
    if rem < 10:
        return f"{head} lẻ {UNITS_VI[rem]}"
    return f"{head} {number_to_vi_words(rem)}"


def normalize_lyrics_text(raw_text: str) -> str:
    """Chuẩn hóa Unicode NFC, loại bỏ ký tự nhiễu và đổi chữ số thành chữ."""
    text = unicodedata.normalize("NFC", raw_text).strip()
    if not text:
        return ""
    text = re.sub(r"\.{2,}", " ", text)
    text = re.sub(r"\b\d{1,3}\b", lambda m: number_to_vi_words(int(m.group(0))), text)
    lines = []
    for line in text.splitlines():
        clean = re.sub(r"\s+", " ", line).strip(" \t,;:-")
        if clean:
            lines.append(clean)
    joined = "\n".join(lines)
    if len(lines) <= 2 and len(joined) > 120:
        # Nếu văn bản gốc viết dồn trên 1 dòng, tách nhẹ theo chữ hoa đầu cụm hoặc dấu câu
        clauses = re.split(r"(?<=[.!?])\s+|\s+(?=[A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯẠ-Ỹ][a-zàáâãèéêìíòóôõùúăđĩũơưạ-ỹ]+)", joined)
        formatted = []
        buf = []
        for c in clauses:
            c = c.strip()
            if not c:
                continue
            buf.append(c)
            if sum(len(x.split()) for x in buf) >= 6:
                formatted.append(" ".join(buf))
                buf = []
        if buf:
            formatted.append(" ".join(buf))
        return "\n".join(formatted)
    return joined


def split_lyrics_proportionally(lyrics: str, n_parts: int) -> List[str]:
    """Chia tạm lời theo số đoạn âm thanh dựa trên số lượng câu/từ để đánh dấu bản nháp."""
    if n_parts <= 1:
        return [lyrics]
    lines = [ln.strip() for ln in lyrics.splitlines() if ln.strip()]
    if len(lines) < n_parts:
        words = lyrics.split()
        if not words:
            return [""] * n_parts
        chunk_sz = max(1, len(words) // n_parts)
        parts = []
        for i in range(n_parts):
            start = i * chunk_sz
            end = len(words) if i == n_parts - 1 else (i + 1) * chunk_sz
            parts.append(" ".join(words[start:end]))
        return parts

    total_words = sum(len(ln.split()) for ln in lines)
    target_per_part = total_words / n_parts
    parts = []
    cur_lines: List[str] = []
    cur_words = 0
    for idx, ln in enumerate(lines):
        cur_lines.append(ln)
        cur_words += len(ln.split())
        remaining_lines = len(lines) - (idx + 1)
        remaining_parts = n_parts - len(parts) - 1
        if remaining_parts > 0 and cur_words >= target_per_part and remaining_lines >= remaining_parts:
            parts.append("\n".join(cur_lines))
            cur_lines = []
            cur_words = 0
    if cur_lines:
        if len(parts) < n_parts:
            parts.append("\n".join(cur_lines))
        else:
            parts[-1] = parts[-1] + "\n" + "\n".join(cur_lines)
    while len(parts) < n_parts:
        parts.append("")
    return parts[:n_parts]


def format_tagged_lyrics(section: str, body_text: str) -> str:
    """Gắn nhãn cấu trúc ACE-Step theo đúng trình tự OPEN -> BODY -> END -> HOCON."""
    if section == "OPEN" and not body_text.strip():
        return "[instrumental]"
    tag_map = {
        "OPEN": "[intro]",
        "BODY": "[verse]",
        "END": "[bridge]",
        "HOCON": "[outro]",
    }
    tag = tag_map.get(section, "[verse]")
    if not body_text.strip():
        return tag
    return f"{tag}\n{body_text.strip()}"


def run_ffmpeg(args: List[str]) -> None:
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"] + args
    subprocess.run(cmd, check=True)


def normalize_wav_with_ffmpeg(src_wav: Path, dst_wav: Path) -> None:
    """
    Chuẩn hóa âm thanh theo mục 2.2.1:
    - Cắt khoảng lặng chết ở đầu/cuối (-50 dB)
    - Chuẩn hóa độ lớn theo EBU R128 (-16 LUFS, TP -1.5 dBTP)
    - Xuất WAV 44.1 kHz, 16-bit PCM, 2 kênh stereo
    """
    af = (
        "silenceremove=start_periods=1:start_silence=0.15:start_threshold=-50dB,"
        "areverse,silenceremove=start_periods=1:start_silence=0.15:start_threshold=-50dB,areverse,"
        "loudnorm=I=-16:TP=-1.5:LRA=11"
    )
    run_ffmpeg([
        "-i", str(src_wav),
        "-af", af,
        "-ar", str(TARGET_SR),
        "-ac", str(TARGET_CH),
        "-c:a", "pcm_s16le",
        str(dst_wav),
    ])


def read_wav_mono_float(wav_path: Path) -> Tuple[int, np.ndarray]:
    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        n = w.getnframes()
        samples = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        samples = samples.reshape(-1, ch).mean(axis=1)
    return sr, samples


def estimate_bpm(samples: np.ndarray, sr: int) -> int:
    """Ước lượng tempo (BPM) từ đường bao năng lượng ngắn hạn."""
    hop = int(0.02 * sr)  # 50 Hz envelope
    n_frames = len(samples) // hop
    if n_frames < 100:
        return 85
    trimmed = samples[: n_frames * hop].reshape(n_frames, hop)
    env = np.sqrt(np.mean(trimmed ** 2, axis=1))
    onset = np.maximum(0.0, np.diff(env, prepend=env[0]))
    onset = onset - np.mean(onset)
    if np.std(onset) < 1e-6:
        return 85
    corr = np.correlate(onset, onset, mode="full")[len(onset) - 1 :]
    fps = sr / hop
    min_lag = int(fps * 60.0 / 135.0)
    max_lag = min(len(corr) - 1, int(fps * 60.0 / 60.0))
    if max_lag <= min_lag:
        return 85
    best_lag = min_lag + int(np.argmax(corr[min_lag : max_lag + 1]))
    bpm = int(round(60.0 * fps / best_lag))
    return max(65, min(130, bpm))


def find_segment_boundaries(samples: np.ndarray, sr: int) -> List[Tuple[float, float]]:
    """
    Phân đoạn audio > 60s thành các đoạn 20-55s tại điểm năng lượng thấp nhất
    (khoảng lặng/ngắt câu tự nhiên) theo mục 2.2.2.
    """
    dur = len(samples) / sr
    if dur <= HARD_MAX_SEC:
        return [(0.0, round(dur, 3))]

    step_sec = 0.1
    hop = int(step_sec * sr)
    win = int(0.25 * sr)
    n_pts = max(1, (len(samples) - win) // hop)
    rms = np.array([
        np.sqrt(np.mean(samples[i * hop : i * hop + win] ** 2))
        for i in range(n_pts)
    ])

    cuts = [0.0]
    cur = 0.0
    while dur - cur > HARD_MAX_SEC:
        lo_t = cur + MIN_SEG_SEC
        hi_t = min(cur + MAX_SEG_SEC, dur - 15.0)
        if hi_t <= lo_t:
            hi_t = min(cur + MAX_SEG_SEC, dur - 5.0)
        lo_idx = max(0, min(len(rms) - 1, int(lo_t / step_sec)))
        hi_idx = max(lo_idx, min(len(rms) - 1, int(hi_t / step_sec)))
        best_idx = lo_idx + int(np.argmin(rms[lo_idx : hi_idx + 1]))
        best_t = round(best_idx * step_sec, 3)
        cuts.append(best_t)
        cur = best_t
    cuts.append(round(dur, 3))
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]


def cut_wav_segment(src_wav: Path, dst_wav: Path, start_s: float, end_s: float) -> None:
    """Cắt đoạn audio chính xác kèm fade in/out nhẹ 15ms để tránh tiếng lách tách."""
    seg_dur = max(0.5, end_s - start_s)
    fade_out_st = max(0.0, seg_dur - 0.015)
    af = f"afade=t=in:st=0:d=0.015,afade=t=out:st={fade_out_st:.3f}:d=0.015"
    run_ffmpeg([
        "-ss", f"{start_s:.3f}",
        "-to", f"{end_s:.3f}",
        "-i", str(src_wav),
        "-af", af,
        "-ar", str(TARGET_SR),
        "-ac", str(TARGET_CH),
        "-c:a", "pcm_s16le",
        str(dst_wav),
    ])


def build_tags(section: str, bpm: int) -> str:
    """Tạo chuỗi tags tiếng Anh tương thích ACE-Step theo mục 2.3.3 và 2.4.4."""
    base = [
        "vietnamese folk",
        "bai choi",
        "central vietnam folk song",
        "traditional instruments",
        "dan nhi",
        "moon lute",
        "bamboo flute",
        "wooden clapper",
        "folk drum",
        "pentatonic",
        "acoustic",
    ]
    if section == "OPEN":
        extra = ["instrumental", "traditional intro"]
    elif section == "BODY":
        extra = ["folk vocal", "storytelling", "melismatic"]
    elif section == "END":
        extra = ["folk vocal", "transitional", "melodic"]
    else:
        extra = ["folk vocal", "lively ending chant", "outro"]
    return ", ".join(base + extra + [f"{bpm} bpm"])


def main() -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, object]] = []
    sample_idx = 1

    for db in SOURCE_DIRS:
        db_dir = BASE_DIR / db
        meta_src = SOURCE_META[db]

        for sec in SECTION_ORDER:
            raw_wav = db_dir / f"{db}_{sec}.wav"
            if not raw_wav.exists():
                continue

            txt_path = db_dir / f"{db} {sec}.txt"
            raw_lyrics = ""
            if txt_path.exists():
                raw_lyrics = txt_path.read_text(encoding="utf-8", errors="replace")
            cleaned_lyrics = normalize_lyrics_text(raw_lyrics)

            norm_wav = TMP_DIR / f"{db}_{sec}_norm.wav"
            print(f"[1/2] Chuẩn hóa loudness & stereo: {raw_wav.name}")
            normalize_wav_with_ffmpeg(raw_wav, norm_wav)

            sr, mono = read_wav_mono_float(norm_wav)
            segments = find_segment_boundaries(mono, sr)
            n_segs = len(segments)
            lyric_slices = split_lyrics_proportionally(cleaned_lyrics, n_segs)

            for i, (st, en) in enumerate(segments):
                bc_id = f"BC_{sample_idx:04d}"
                sample_idx += 1

                out_wav = DATA_DIR / f"{bc_id}.wav"
                if n_segs == 1:
                    shutil.copy2(norm_wav, out_wav)
                else:
                    cut_wav_segment(norm_wav, out_wav, st, en)

                seg_start_idx = int(st * sr)
                seg_end_idx = int(en * sr)
                seg_mono = mono[seg_start_idx:seg_end_idx]
                dur = round(len(seg_mono) / sr, 2)
                bpm = estimate_bpm(seg_mono, sr)

                tags = build_tags(sec, bpm)
                tagged_lyrics = format_tagged_lyrics(sec, lyric_slices[i])

                (DATA_DIR / f"{bc_id}_prompt.txt").write_text(tags + "\n", encoding="utf-8")
                (DATA_DIR / f"{bc_id}_lyrics.txt").write_text(tagged_lyrics + "\n", encoding="utf-8")

                if sec == "OPEN" and not cleaned_lyrics:
                    status = "can_nghe_kiem_tra_khong_loi"
                    quality = 4 if dur >= 10.0 else 3
                elif n_segs > 1:
                    status = "nhap_can_ra_soat_loi_va_moc_cat"
                    quality = 3
                else:
                    status = "nhap_can_sua_chinh_ta_asr"
                    quality = 4

                form = "hoa_tau" if (sec == "OPEN" and not cleaned_lyrics) else "hat"

                records.append({
                    "id": bc_id,
                    "file_path": f"data/{bc_id}.wav",
                    "duration": dur,
                    "source": f"{db}/{meta_src['source_file']} ({sec}, {st:.1f}s-{en:.1f}s)",
                    "license": meta_src["license"],
                    "melody": "bai_choi_can_gan_nhan",
                    "form": form,
                    "vocal": "khong_loi" if form == "hoa_tau" else "can_gan_nhan",
                    "instruments": "dan nhi, moon lute, bamboo flute, wooden clapper, folk drum",
                    "bpm": bpm,
                    "mood": "storytelling" if sec == "BODY" else ("lively" if sec == "HOCON" else ("transitional" if sec == "END" else "melodic")),
                    "tags": tags,
                    "lyrics": tagged_lyrics,
                    "quality": quality,
                    "status": status,
                })

    shutil.rmtree(TMP_DIR, ignore_errors=True)

    # Ghi metadata.csv (UTF-8 BOM để mở trực tiếp bằng Excel không lỗi tiếng Việt)
    csv_path = OUT_DIR / "metadata.csv"
    fieldnames = list(records[0].keys())
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    # Ghi metadata.json
    json_path = OUT_DIR / "metadata.json"
    json_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    # Đóng gói ZIP sẵn sàng upload Google Colab / Google Drive
    zip_path = OUT_DIR / "dataset_baichoi_colab.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(OUT_DIR.rglob("*")):
            if file_path.is_file() and file_path != zip_path:
                zf.write(file_path, arcname=file_path.relative_to(OUT_DIR))

    total_dur = sum(float(r["duration"]) for r in records)
    print(f"\nHoàn tất tiền xử lý!")
    print(f"- Tổng số mẫu: {len(records)}")
    print(f"- Tổng thời lượng: {total_dur:.2f}s ({total_dur/60:.2f} phút)")
    print(f"- Thư mục dataset: {OUT_DIR}")
    print(f"- File upload Colab: {zip_path} ({zip_path.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()

