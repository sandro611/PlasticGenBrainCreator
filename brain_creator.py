#!/usr/bin/env python3
"""
PlasticGen Brain Creator - Standalone Desktop App (GUI + CLI)

Creates PlasticGen .pgbrain v1 genre model files from loaded MIDI stems
(.mid/.midi) and audio stems/mixes (.wav: 16/24/32-bit PCM & 32-bit float).

Pure Python standard library (tkinter + json + struct + math).
Uses numpy automatically if installed for faster FFT spectral analysis.

Run GUI:
    python3 brain_creator.py

Run CLI (headless):
    python3 brain_creator.py --input ./stems --name "Deep Techno" --genre "Techno" --output deep_techno.pgbrain
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

try:
    import numpy as np  # type: ignore
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

SECTIONS = ["Intro", "Verse", "Build", "DropChorus", "Breakdown", "Outro"]
ROLES = ["KickDrums", "BassSub", "ChordsKeys", "LeadSynth", "Vocals", "FXAmbience"]
ROLE_CHOICES = ["Auto"] + ROLES
GENRES = [
    "Rock", "Pop", "Electronic", "Techno", "House", "Trance",
    "R&B", "Dubstep", "Drum & Bass", "Electro", "Hip-Hop", "Hardcore",
]

DEFAULT_PROFILES: Dict[str, dict] = {
    "Rock":        {"subRatio": 0.21, "lowMidRatio": 0.24, "highMidRatio": 0.35, "airRatio": 0.20, "idealCrestDb": 10.0, "maxLowMidMudDb": -19.0, "requiresTightMonoSub": False},
    "Pop":         {"subRatio": 0.27, "lowMidRatio": 0.20, "highMidRatio": 0.28, "airRatio": 0.25, "idealCrestDb":  9.0, "maxLowMidMudDb": -20.5, "requiresTightMonoSub": True},
    "Electronic":  {"subRatio": 0.32, "lowMidRatio": 0.18, "highMidRatio": 0.25, "airRatio": 0.25, "idealCrestDb":  7.5, "maxLowMidMudDb": -21.0, "requiresTightMonoSub": True},
    "Techno":      {"subRatio": 0.37, "lowMidRatio": 0.19, "highMidRatio": 0.22, "airRatio": 0.22, "idealCrestDb":  7.0, "maxLowMidMudDb": -21.5, "requiresTightMonoSub": True},
    "House":       {"subRatio": 0.34, "lowMidRatio": 0.18, "highMidRatio": 0.24, "airRatio": 0.24, "idealCrestDb":  7.5, "maxLowMidMudDb": -21.0, "requiresTightMonoSub": True},
    "Trance":      {"subRatio": 0.31, "lowMidRatio": 0.17, "highMidRatio": 0.26, "airRatio": 0.26, "idealCrestDb":  7.0, "maxLowMidMudDb": -21.5, "requiresTightMonoSub": True},
    "R&B":         {"subRatio": 0.33, "lowMidRatio": 0.21, "highMidRatio": 0.24, "airRatio": 0.22, "idealCrestDb":  9.0, "maxLowMidMudDb": -20.0, "requiresTightMonoSub": True},
    "Dubstep":     {"subRatio": 0.38, "lowMidRatio": 0.17, "highMidRatio": 0.24, "airRatio": 0.21, "idealCrestDb":  5.5, "maxLowMidMudDb": -22.0, "requiresTightMonoSub": True},
    "Drum & Bass": {"subRatio": 0.36, "lowMidRatio": 0.17, "highMidRatio": 0.24, "airRatio": 0.23, "idealCrestDb":  6.0, "maxLowMidMudDb": -21.5, "requiresTightMonoSub": True},
    "Electro":     {"subRatio": 0.33, "lowMidRatio": 0.18, "highMidRatio": 0.25, "airRatio": 0.24, "idealCrestDb":  6.5, "maxLowMidMudDb": -21.0, "requiresTightMonoSub": True},
    "Hip-Hop":     {"subRatio": 0.37, "lowMidRatio": 0.20, "highMidRatio": 0.22, "airRatio": 0.21, "idealCrestDb":  8.0, "maxLowMidMudDb": -20.5, "requiresTightMonoSub": True},
    "Hardcore":    {"subRatio": 0.34, "lowMidRatio": 0.21, "highMidRatio": 0.26, "airRatio": 0.19, "idealCrestDb":  5.0, "maxLowMidMudDb": -21.0, "requiresTightMonoSub": True},
}


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def lin_to_db(lin: float) -> float:
    return -90.0 if lin <= 1.0e-5 else max(-90.0, 20.0 * math.log10(lin))


def guess_role_from_name(name: str) -> Optional[str]:
    low = name.lower()
    if any(k in low for k in ("kick", "drum", "perc", "hat", "snare", "clap", "beat", "tom", "top", "kit")):
        return "KickDrums"
    if any(k in low for k in ("bass", "sub", "808", "reese")):
        return "BassSub"
    if any(k in low for k in ("chord", "pad", "key", "piano", "organ", "rhodes", "string", "guitar")):
        return "ChordsKeys"
    if any(k in low for k in ("vox", "vocal", "voice", "choir", "acapella", "rap", "sing")):
        return "Vocals"
    if any(k in low for k in ("fx", "riser", "sweep", "amb", "noise", "atmos", "impact", "sfx", "downlifter")):
        return "FXAmbience"
    if any(k in low for k in ("lead", "synth", "arp", "pluck", "melody", "stab", "acid", "hook")):
        return "LeadSynth"
    return None


def classify_midi_track(name: str, notes: List[Tuple[float, int, int, int]]) -> str:
    by_name = guess_role_from_name(name)
    if by_name is not None:
        return by_name
    if not notes:
        return "FXAmbience"
    drum_hits = sum(1 for _, _, _, ch in notes if ch == 9)
    if drum_hits > len(notes) * 0.5:
        return "KickDrums"
    avg_pitch = sum(p for _, p, _, _ in notes) / len(notes)
    if avg_pitch < 46.0:
        return "BassSub"
    if avg_pitch >= 68.0:
        return "LeadSynth"
    return "ChordsKeys"


# ---------------------------------------------------------------------------
# Pure-Python Standard MIDI File (SMF Type 0/1) parser
# ---------------------------------------------------------------------------
def read_vlq(data: bytes, pos: int) -> Tuple[int, int]:
    val = 0
    while pos < len(data):
        b = data[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            break
    return val, pos


def parse_midi_file(path: Path, role_override: str = "Auto") -> Optional[dict]:
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if len(data) < 14 or data[:4] != b"MThd":
        return None
    hdr_len = struct.unpack(">I", data[4:8])[0]
    if 8 + hdr_len > len(data):
        return None
    _fmt, num_tracks, division = struct.unpack(">HHH", data[8:14])
    if division & 0x8000 or division <= 0:
        return None
    tpq = division

    pos = 8 + hdr_len
    tempos: List[float] = []
    tracks_out: List[dict] = []
    max_beat = 0.0

    for _ in range(num_tracks):
        if pos + 8 > len(data) or data[pos:pos + 4] != b"MTrk":
            break
        trk_len = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        pos += 8
        end = min(len(data), pos + trk_len)
        tick = 0
        running = 0
        trk_name = ""
        notes: List[Tuple[float, int, int, int]] = []

        while pos < end:
            delta, pos = read_vlq(data, pos)
            tick += delta
            if pos >= end:
                break
            status = data[pos]
            if status < 0x80:
                status = running
            else:
                pos += 1
                running = status if status < 0xF0 else running

            if status == 0xFF:
                if pos >= end:
                    break
                meta_type = data[pos]
                pos += 1
                length, pos = read_vlq(data, pos)
                payload = data[pos:pos + length]
                pos += length
                if meta_type == 0x03:
                    trk_name = payload.decode("latin-1", errors="ignore").strip()
                elif meta_type == 0x51 and len(payload) == 3:
                    usec = (payload[0] << 16) | (payload[1] << 8) | payload[2]
                    if usec > 0:
                        tempos.append(60_000_000.0 / usec)
            elif status in (0xF0, 0xF7):
                length, pos = read_vlq(data, pos)
                pos += length
            else:
                msg = status & 0xF0
                ch = status & 0x0F
                if msg in (0xC0, 0xD0):
                    pos += 1
                else:
                    if pos + 2 > end:
                        break
                    d1, d2 = data[pos], data[pos + 1]
                    pos += 2
                    beat = tick / float(tpq)
                    if msg == 0x90 and d2 > 0:
                        notes.append((beat, d1, d2, ch))
                        if beat > max_beat:
                            max_beat = beat
                    elif beat > max_beat:
                        max_beat = beat

        if notes:
            if role_override != "Auto" and role_override in ROLES:
                role = role_override
            else:
                role = classify_midi_track(trk_name or path.stem, notes)
            tracks_out.append({"name": trk_name or path.stem, "role": role, "notes": notes})

    if max_beat < 4.0:
        return None
    bpm = sum(tempos) / len(tempos) if tempos else 120.0
    total_bars = max(8, int(round(max_beat / 4.0)))
    return {"bpm": clamp(bpm, 40.0, 240.0), "total_bars": total_bars, "tracks": tracks_out}


# ---------------------------------------------------------------------------
# Universal RIFF/WAV Reader (16/24/32-bit PCM & 32-bit IEEE float)
# ---------------------------------------------------------------------------
def read_wav_samples(path: Path) -> Optional[Tuple[int, List[float], List[float]]]:
    try:
        raw_file = path.read_bytes()
    except OSError:
        return None

    if len(raw_file) < 44 or raw_file[:4] != b"RIFF" or raw_file[8:12] != b"WAVE":
        return None

    pos = 12
    audio_fmt = 0
    channels = 0
    sample_rate = 0
    bits_per_sample = 0
    data_chunk = b""

    while pos + 8 <= len(raw_file):
        chunk_id = raw_file[pos:pos + 4]
        chunk_size = struct.unpack_from("<I", raw_file, pos + 4)[0]
        pos += 8
        chunk_end = min(len(raw_file), pos + chunk_size)

        if chunk_id == b"fmt " and chunk_size >= 16:
            audio_fmt, channels, sample_rate, _byte_rate, _block_align, bits_per_sample = struct.unpack_from(
                "<HHIIHH", raw_file, pos
            )
            # WAVE_FORMAT_EXTENSIBLE (0xFFFE)
            if audio_fmt == 0xFFFE and chunk_size >= 40:
                sub_fmt_code = struct.unpack_from("<H", raw_file, pos + 24)[0]
                audio_fmt = sub_fmt_code
        elif chunk_id == b"data":
            data_chunk = raw_file[pos:chunk_end]

        pos = chunk_end + (chunk_size & 1)

    if channels < 1 or sample_rate < 8000 or not data_chunk:
        return None
    if audio_fmt == 1 and bits_per_sample not in (16, 24, 32):
        return None
    if audio_fmt == 3 and bits_per_sample != 32:
        return None
    if audio_fmt not in (1, 3):
        return None

    sw = bits_per_sample // 8
    frame_bytes = channels * sw
    total_frames = len(data_chunk) // frame_bytes
    if total_frames < 1024:
        return None

    # Cap analysis window at 180 seconds
    max_frames = min(total_frames, sample_rate * 180)
    data_slice = data_chunk[:max_frames * frame_bytes]

    # Fast numpy path
    if HAS_NUMPY:
        if audio_fmt == 1 and bits_per_sample == 16:
            arr = np.frombuffer(data_slice, dtype="<i2").astype(np.float32) / 32768.0
        elif audio_fmt == 1 and bits_per_sample == 32:
            arr = np.frombuffer(data_slice, dtype="<i4").astype(np.float32) / 2147483648.0
        elif audio_fmt == 3 and bits_per_sample == 32:
            arr = np.frombuffer(data_slice, dtype="<f4").astype(np.float32)
        else:
            arr = None
        if arr is not None:
            arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
            arr = arr.reshape(max_frames, channels)
            l_arr = arr[:, 0]
            r_arr = arr[:, 1] if channels >= 2 else l_arr
            return sample_rate, l_arr.tolist(), r_arr.tolist()

    # Pure-Python fallback
    step = 1 if max_frames <= sample_rate * 45 else 2
    left: List[float] = []
    right: List[float] = []
    for i in range(0, max_frames, step):
        off = i * frame_bytes
        if audio_fmt == 1 and bits_per_sample == 16:
            lv = struct.unpack_from("<h", data_slice, off)[0] / 32768.0
            rv = struct.unpack_from("<h", data_slice, off + 2)[0] / 32768.0 if channels >= 2 else lv
        elif audio_fmt == 1 and bits_per_sample == 24:
            lv = int.from_bytes(data_slice[off:off + 3], "little", signed=True) / 8388608.0
            rv = (
                int.from_bytes(data_slice[off + 3:off + 6], "little", signed=True) / 8388608.0
                if channels >= 2 else lv
            )
        elif audio_fmt == 1 and bits_per_sample == 32:
            lv = struct.unpack_from("<i", data_slice, off)[0] / 2147483648.0
            rv = struct.unpack_from("<i", data_slice, off + 4)[0] / 2147483648.0 if channels >= 2 else lv
        else:  # IEEE 32-bit float
            lv = struct.unpack_from("<f", data_slice, off)[0]
            rv = struct.unpack_from("<f", data_slice, off + 4)[0] if channels >= 2 else lv
            if not math.isfinite(lv):
                lv = 0.0
            if not math.isfinite(rv):
                rv = 0.0
        left.append(clamp(lv, -1.0, 1.0))
        right.append(clamp(rv, -1.0, 1.0))

    effective_sr = max(8000, sample_rate // step)
    return effective_sr, left, right


def analyze_wav_file(path: Path, role_override: str = "Auto", arrangement: Optional[List[dict]] = None) -> Optional[dict]:
    parsed = read_wav_samples(path)
    if parsed is None:
        return None
    sr, left, right = parsed
    n = len(left)
    if n < 2048:
        return None

    # RMS, Peak, Crest
    sum_sq = 0.0
    peak = 0.0
    for i in range(n):
        m = 0.5 * (left[i] + right[i])
        am = abs(m)
        if am > peak:
            peak = am
        sum_sq += m * m
    rms = math.sqrt(sum_sq / n)
    rms_db = lin_to_db(rms)
    peak_db = lin_to_db(peak)
    crest_db = clamp(peak_db - rms_db, 2.0, 24.0)

    # Stereo correlation
    num = dl = dr = 0.0
    stride = max(1, n // 40000)
    for i in range(0, n, stride):
        l, r = left[i], right[i]
        num += l * r
        dl += l * l
        dr += r * r
    corr = num / math.sqrt(dl * dr) if (dl > 1e-9 and dr > 1e-9) else 1.0

    # 4-band spectral ratio (PlasticGen bands: <100, 100-400, 400-3k, >3k)
    sub_e = lm_e = hm_e = hi_e = 0.0
    if HAS_NUMPY:
        mono = 0.5 * (np.asarray(left, dtype=np.float32) + np.asarray(right, dtype=np.float32))
        win_size = 4096
        hop = max(win_size, n // 24)
        hann = np.hanning(win_size).astype(np.float32)
        freqs = np.fft.rfftfreq(win_size, d=1.0 / sr)
        m_sub = (freqs >= 20.0) & (freqs < 100.0)
        m_lm = (freqs >= 100.0) & (freqs < 400.0)
        m_hm = (freqs >= 400.0) & (freqs < 3000.0)
        m_hi = (freqs >= 3000.0) & (freqs <= min(20000.0, sr * 0.49))
        for start in range(0, n - win_size + 1, hop):
            spec = np.abs(np.fft.rfft(mono[start:start + win_size] * hann))
            sub_e += float(np.mean(spec[m_sub])) if np.any(m_sub) else 0.0
            lm_e += float(np.mean(spec[m_lm])) if np.any(m_lm) else 0.0
            hm_e += float(np.mean(spec[m_hm])) if np.any(m_hm) else 0.0
            hi_e += float(np.mean(spec[m_hi])) if np.any(m_hi) else 0.0
    else:
        def alpha(fc: float) -> float:
            return 1.0 - math.exp(-2.0 * math.pi * fc / sr)
        a100, a400, a3k = alpha(100.0), alpha(400.0), alpha(3000.0)
        lp1 = lp2 = lp3 = 0.0
        for i in range(0, n, 2):
            x = 0.5 * (left[i] + right[i])
            lp1 += a100 * (x - lp1)
            lp2 += a400 * (x - lp2)
            lp3 += a3k * (x - lp3)
            sub_e += lp1 * lp1
            lm_e += (lp2 - lp1) ** 2
            hm_e += (lp3 - lp2) ** 2
            hi_e += (x - lp3) ** 2
        sub_e = math.sqrt(sub_e)
        lm_e = math.sqrt(lm_e)
        hm_e = math.sqrt(hm_e)
        hi_e = math.sqrt(hi_e)

    total_e = sub_e + lm_e + hm_e + hi_e
    if total_e <= 1e-8:
        return None
    sub_r = sub_e / total_e
    lm_r = lm_e / total_e
    hm_r = hm_e / total_e
    hi_r = hi_e / total_e
    low_mid_mud_db = clamp(lin_to_db(lm_r * rms), -36.0, -8.0)

    # Stem role & per-section RMS activity
    stem_role: Optional[str] = None
    if role_override != "Auto" and role_override in ROLES:
        stem_role = role_override
    else:
        stem_role = guess_role_from_name(path.stem)

    section_activity: List[Tuple[str, float]] = []
    if stem_role is not None and arrangement:
        total_bars = sum(s["bars"] for s in arrangement)
        if total_bars > 0:
            sec_rms_list: List[Tuple[str, float]] = []
            cur_bar = 0.0
            for s in arrangement:
                i0 = int((cur_bar / total_bars) * n)
                i1 = int(((cur_bar + s["bars"]) / total_bars) * n)
                cur_bar += s["bars"]
                if i1 <= i0:
                    sec_rms_list.append((s["section"], 0.0))
                    continue
                seg_sq = 0.0
                cnt = 0
                for j in range(i0, i1, 2):
                    m = 0.5 * (left[j] + right[j])
                    seg_sq += m * m
                    cnt += 1
                seg_rms = math.sqrt(seg_sq / max(1, cnt))
                sec_rms_list.append((s["section"], seg_rms))
            peak_sec_rms = max((v for _, v in sec_rms_list), default=0.0)
            thresh = max(0.008, peak_sec_rms * 0.18)  # ~ -42 dBFS or 18% of peak section
            for sec_name, seg_rms in sec_rms_list:
                norm_e = (seg_rms / peak_sec_rms) if (peak_sec_rms > 1e-6 and seg_rms >= thresh) else 0.0
                section_activity.append((sec_name, norm_e))

    return {
        "path": str(path),
        "duration_sec": n / float(sr),
        "subRatio": sub_r,
        "lowMidRatio": lm_r,
        "highMidRatio": hm_r,
        "airRatio": hi_r,
        "idealCrestDb": crest_db,
        "maxLowMidMudDb": low_mid_mud_db,
        "requiresTightMonoSub": corr > 0.72,
        "stemRole": stem_role,
        "sectionActivity": section_activity,
    }


def build_default_arrangement(avg_bars: int) -> List[dict]:
    if avg_bars >= 80:
        return [
            {"section": "Intro", "bars": 16},
            {"section": "Verse", "bars": 16},
            {"section": "Build", "bars": 8},
            {"section": "DropChorus", "bars": 16},
            {"section": "Breakdown", "bars": 8},
            {"section": "Build", "bars": 8},
            {"section": "DropChorus", "bars": 16},
            {"section": "Outro", "bars": 8},
        ]
    if avg_bars <= 40:
        return [
            {"section": "Intro", "bars": 4},
            {"section": "Verse", "bars": 8},
            {"section": "Build", "bars": 4},
            {"section": "DropChorus", "bars": 8},
            {"section": "Breakdown", "bars": 4},
            {"section": "Outro", "bars": 4},
        ]
    return [
        {"section": "Intro", "bars": 8},
        {"section": "Verse", "bars": 8},
        {"section": "Build", "bars": 4},
        {"section": "DropChorus", "bars": 12},
        {"section": "Breakdown", "bars": 8},
        {"section": "Build", "bars": 4},
        {"section": "DropChorus", "bars": 12},
        {"section": "Outro", "bars": 8},
    ]


def build_brain_from_items(
    items: List[Tuple[Path, str]],
    name: str,
    genre: str,
    author: str,
    on_progress: Optional[Callable[[str], None]] = None,
) -> Tuple[dict, dict]:
    base_profile = DEFAULT_PROFILES.get(genre, DEFAULT_PROFILES["Electronic"]).copy()
    bpms: List[float] = []
    bar_counts: List[int] = []
    role_sec_hits: Dict[str, Dict[str, List[float]]] = {
        r: {s: [] for s in SECTIONS} for r in ROLES
    }
    wav_stats: List[dict] = []
    midi_ok = 0
    wav_ok = 0
    skipped = 0

    midi_items = [(p, r) for p, r in items if p.suffix.lower() in (".mid", ".midi")]
    wav_items = [(p, r) for p, r in items if p.suffix.lower() == ".wav"]

    # Pass 1: MIDI files
    for idx, (mf, role_ov) in enumerate(midi_items):
        if on_progress:
            on_progress(f"Analyzing MIDI {idx + 1}/{len(midi_items)}: {mf.name}")
        parsed = parse_midi_file(mf, role_ov)
        if not parsed:
            skipped += 1
            continue
        midi_ok += 1
        bpms.append(parsed["bpm"])
        total_bars = parsed["total_bars"]
        bar_counts.append(total_bars)
        arr = build_default_arrangement(total_bars)
        arr_total = sum(s["bars"] for s in arr)
        scale = total_bars / float(arr_total) if arr_total > 0 else 1.0

        sec_ranges: List[Tuple[str, float, float]] = []
        cur_bar = 0.0
        for s in arr:
            length = s["bars"] * scale
            sec_ranges.append((s["section"], cur_bar * 4.0, (cur_bar + length) * 4.0))
            cur_bar += length

        for trk in parsed["tracks"]:
            role = trk["role"]
            notes = trk["notes"]
            for sec_name, b0, b1 in sec_ranges:
                in_sec = [vel for (bt, _p, vel, _ch) in notes if b0 <= bt < b1]
                if in_sec:
                    role_sec_hits[role][sec_name].append(sum(in_sec) / (len(in_sec) * 127.0))
                else:
                    role_sec_hits[role][sec_name].append(0.0)

    avg_bars = int(round(sum(bar_counts) / len(bar_counts))) if bar_counts else 64
    arrangement = build_default_arrangement(avg_bars)

    # Pass 2: Audio WAV stems / mixes
    for idx, (wf, role_ov) in enumerate(wav_items):
        if on_progress:
            on_progress(f"Analyzing WAV {idx + 1}/{len(wav_items)}: {wf.name}")
        st = analyze_wav_file(wf, role_ov, arrangement)
        if not st:
            skipped += 1
            continue
        wav_ok += 1
        wav_stats.append(st)
        if st["stemRole"] and st["sectionActivity"]:
            for sec_name, norm_e in st["sectionActivity"]:
                role_sec_hits[st["stemRole"]][sec_name].append(norm_e)

    if wav_stats:
        k = float(len(wav_stats))
        target = {
            "subRatio": round(clamp(sum(x["subRatio"] for x in wav_stats) / k, 0.05, 0.80), 3),
            "lowMidRatio": round(clamp(sum(x["lowMidRatio"] for x in wav_stats) / k, 0.05, 0.80), 3),
            "highMidRatio": round(clamp(sum(x["highMidRatio"] for x in wav_stats) / k, 0.05, 0.80), 3),
            "airRatio": round(clamp(sum(x["airRatio"] for x in wav_stats) / k, 0.05, 0.80), 3),
            "idealCrestDb": round(clamp(sum(x["idealCrestDb"] for x in wav_stats) / k, 2.0, 24.0), 2),
            "maxLowMidMudDb": round(clamp(sum(x["maxLowMidMudDb"] for x in wav_stats) / k, -40.0, -6.0), 2),
            "requiresTightMonoSub": sum(1 for x in wav_stats if x["requiresTightMonoSub"]) * 2 >= len(wav_stats),
        }
    else:
        target = base_profile

    if bpms:
        bpm_min = int(clamp(round(min(bpms) - 2.0), 40, 240))
        bpm_max = int(clamp(round(max(bpms) + 2.0), bpm_min, 240))
    else:
        bpm_min, bpm_max = 118, 128

    role_rules: Dict[str, dict] = {}
    for role in ROLES:
        sec_map: Dict[str, dict] = {}
        for sec in SECTIONS:
            samples = role_sec_hits[role][sec]
            if not samples:
                continue
            active_hits = [v for v in samples if v > 0.0]
            prob = len(active_hits) / float(len(samples))
            is_active = prob >= 0.45
            avg_energy = (sum(active_hits) / len(active_hits)) if active_hits else 0.75
            gain_scale = round(clamp(0.65 + avg_energy * 0.50, 0.50, 1.25), 2) if is_active else 0.0
            sec_map[sec] = {
                "active": is_active,
                "buildHpf": is_active and sec in ("Build", "Intro", "Outro"),
                "octaveLift": is_active and sec == "DropChorus" and role == "LeadSynth",
                "preDropMute": is_active and sec == "Build" and role == "KickDrums",
                "gainScale": gain_scale,
                "sourceSlot": 1 if (is_active and sec == "DropChorus") else (2 if (is_active and sec == "Breakdown") else 0),
            }
        if sec_map:
            role_rules[role] = sec_map

    brain = {
        "format": "pgbrain",
        "version": 1,
        "name": name.strip() or "Custom Genre Brain",
        "genre": genre,
        "author": author.strip() or "PlasticGen Brain Creator",
        "bpmRange": [bpm_min, bpm_max],
        "target": target,
        "arrangement": arrangement,
        "roleRules": role_rules,
    }
    stats = {"midi_ok": midi_ok, "wav_ok": wav_ok, "skipped": skipped, "numpy": HAS_NUMPY}
    return brain, stats


# ---------------------------------------------------------------------------
# Desktop GUI (Tkinter, FKSstudio Dark Theme)
# ---------------------------------------------------------------------------
def launch_gui() -> int:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    BG = "#0d0e0d"
    PANEL = "#151715"
    RAISED = "#1d201d"
    LINE = "#2a2d27"
    TEXT = "#e8ecf2"
    DIM = "#8b93a1"
    ACCENT = "#ff5900"

    class BrainCreatorApp:
        def __init__(self, root: tk.Tk):
            self.root = root
            self.root.title("PlasticGen Brain Creator")
            self.root.geometry("980x680")
            self.root.minsize(820, 560)
            self.root.configure(bg=BG)

            self.files: List[Tuple[Path, str]] = []  # (path, role_override)
            self.generated_brain: Optional[dict] = None

            self._configure_styles()
            self._build_ui()

        def _configure_styles(self) -> None:
            style = ttk.Style(self.root)
            try:
                style.theme_use("clam")
            except tk.TclError:
                pass
            style.configure(".", background=PANEL, foreground=TEXT, fieldbackground=RAISED, borderwidth=0)
            style.configure("TFrame", background=PANEL)
            style.configure("BG.TFrame", background=BG)
            style.configure("TLabel", background=PANEL, foreground=TEXT, font=("TkDefaultFont", 10))
            style.configure("Dim.TLabel", background=PANEL, foreground=DIM, font=("TkDefaultFont", 9))
            style.configure("Title.TLabel", background=BG, foreground=TEXT, font=("TkDefaultFont", 14, "bold"))
            style.configure("Accent.TLabel", background=BG, foreground=ACCENT, font=("TkDefaultFont", 9, "bold"))
            style.configure("TButton", background=RAISED, foreground=TEXT, padding=(10, 6))
            style.map("TButton", background=[("active", LINE), ("disabled", PANEL)], foreground=[("disabled", DIM)])
            style.configure("Accent.TButton", background=ACCENT, foreground="#ffffff", padding=(12, 7), font=("TkDefaultFont", 10, "bold"))
            style.map("Accent.TButton", background=[("active", "#ff7730"), ("disabled", LINE)])
            style.configure("Treeview", background=RAISED, fieldbackground=RAISED, foreground=TEXT, rowheight=24)
            style.configure("Treeview.Heading", background=PANEL, foreground=DIM, font=("TkDefaultFont", 9, "bold"))
            style.map("Treeview", background=[("selected", "#4d230d")], foreground=[("selected", TEXT)])

        def _build_ui(self) -> None:
            # Header
            hdr = ttk.Frame(self.root, style="BG.TFrame", padding=(16, 12, 16, 8))
            hdr.pack(fill=tk.X)
            ttk.Label(hdr, text="PLASTICGEN BRAIN CREATOR", style="Title.TLabel").pack(side=tk.LEFT)
            ttk.Label(hdr, text="STANDALONE  |  .pgbrain v1  |  NON-COMMERCIAL", style="Accent.TLabel").pack(side=tk.RIGHT)

            # Metadata bar
            meta = ttk.Frame(self.root, padding=(14, 10))
            meta.pack(fill=tk.X, padx=14, pady=(0, 8))

            ttk.Label(meta, text="Brain Name").grid(row=0, column=0, sticky=tk.W, padx=(0, 6))
            self.name_var = tk.StringVar(value="Custom Genre Brain")
            tk.Entry(meta, textvariable=self.name_var, bg=RAISED, fg=TEXT, insertbackground=TEXT, relief=tk.FLAT, width=24).grid(row=0, column=1, padx=(0, 14), ipady=4)

            ttk.Label(meta, text="Base Genre").grid(row=0, column=2, sticky=tk.W, padx=(0, 6))
            self.genre_var = tk.StringVar(value="Techno")
            genre_cb = ttk.Combobox(meta, textvariable=self.genre_var, values=GENRES, state="readonly", width=14)
            genre_cb.grid(row=0, column=3, padx=(0, 14))

            ttk.Label(meta, text="Author").grid(row=0, column=4, sticky=tk.W, padx=(0, 6))
            self.author_var = tk.StringVar(value="PlasticGen User")
            tk.Entry(meta, textvariable=self.author_var, bg=RAISED, fg=TEXT, insertbackground=TEXT, relief=tk.FLAT, width=18).grid(row=0, column=5, ipady=4)

            # Main split pane
            main = ttk.Frame(self.root, style="BG.TFrame")
            main.pack(fill=tk.BOTH, expand=True, padx=14, pady=(0, 10))

            # Left: loaded stems list
            left = ttk.Frame(main, padding=10)
            left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))

            ttk.Label(left, text="LOADED MIDI & AUDIO STEMS (.mid, .midi, .wav PCM/32f)").pack(anchor=tk.W, pady=(0, 6))

            btn_row = ttk.Frame(left)
            btn_row.pack(fill=tk.X, pady=(0, 8))
            ttk.Button(btn_row, text="Add Files...", command=self.add_files).pack(side=tk.LEFT, padx=(0, 6))
            ttk.Button(btn_row, text="Add Folder...", command=self.add_folder).pack(side=tk.LEFT, padx=(0, 6))
            ttk.Button(btn_row, text="Remove", command=self.remove_selected).pack(side=tk.LEFT, padx=(0, 6))
            ttk.Button(btn_row, text="Clear", command=self.clear_files).pack(side=tk.LEFT)

            self.tree = ttk.Treeview(left, columns=("type", "role", "file"), show="headings", selectmode="extended")
            self.tree.heading("type", text="Type")
            self.tree.heading("role", text="Role Override")
            self.tree.heading("file", text="Filename")
            self.tree.column("type", width=55, anchor=tk.CENTER)
            self.tree.column("role", width=110, anchor=tk.CENTER)
            self.tree.column("file", width=290, anchor=tk.W)
            self.tree.pack(fill=tk.BOTH, expand=True)

            role_bar = ttk.Frame(left)
            role_bar.pack(fill=tk.X, pady=(8, 0))
            ttk.Label(role_bar, text="Set selected role:", style="Dim.TLabel").pack(side=tk.LEFT, padx=(0, 6))
            self.role_var = tk.StringVar(value="Auto")
            ttk.Combobox(role_bar, textvariable=self.role_var, values=ROLE_CHOICES, state="readonly", width=14).pack(side=tk.LEFT, padx=(0, 6))
            ttk.Button(role_bar, text="Apply Role", command=self.apply_role_override).pack(side=tk.LEFT)

            # Right: preview
            right = ttk.Frame(main, padding=10)
            right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
            ttk.Label(right, text="GENERATED .PGBRAIN PREVIEW").pack(anchor=tk.W, pady=(0, 6))
            self.preview = tk.Text(right, bg=RAISED, fg=TEXT, insertbackground=TEXT, relief=tk.FLAT, font=("Courier", 9), wrap=tk.NONE)
            self.preview.pack(fill=tk.BOTH, expand=True)
            self.preview.insert("1.0", "Add MIDI (.mid/.midi) or WAV stems on the left,\nthen click GENERATE BRAIN.\n\nSupports:\n- 16 / 24 / 32-bit integer PCM WAV\n- 32-bit IEEE float WAV\n- SMF Type 0 / Type 1 MIDI\n- Filename-based stem role detection\n")
            self.preview.config(state=tk.DISABLED)

            # Footer actions
            foot = ttk.Frame(self.root, padding=(14, 10))
            foot.pack(fill=tk.X, padx=14, pady=(0, 14))

            self.status_var = tk.StringVar(value=f"Ready (numpy={'ON' if HAS_NUMPY else 'OFF - pure Python mode'})")
            ttk.Label(foot, textvariable=self.status_var, style="Dim.TLabel").pack(side=tk.LEFT)

            self.export_btn = ttk.Button(foot, text="EXPORT .PGBRAIN...", command=self.export_brain, state=tk.DISABLED)
            self.export_btn.pack(side=tk.RIGHT, padx=(8, 0))
            self.gen_btn = ttk.Button(foot, text="GENERATE BRAIN", style="Accent.TButton", command=self.generate_async)
            self.gen_btn.pack(side=tk.RIGHT)

        def _refresh_tree(self) -> None:
            for item in self.tree.get_children():
                self.tree.delete(item)
            for idx, (p, role_ov) in enumerate(self.files):
                ext = "MIDI" if p.suffix.lower() in (".mid", ".midi") else "WAV"
                disp_role = role_ov
                if role_ov == "Auto":
                    g = guess_role_from_name(p.stem)
                    disp_role = f"Auto ({g})" if g else "Auto"
                self.tree.insert("", tk.END, iid=str(idx), values=(ext, disp_role, p.name))

        def add_files(self) -> None:
            paths = filedialog.askopenfilenames(
                title="Select MIDI or WAV stems",
                filetypes=[("MIDI & WAV", "*.mid *.midi *.wav"), ("MIDI files", "*.mid *.midi"), ("WAV audio", "*.wav"), ("All files", "*.*")],
            )
            if not paths:
                return
            seen = {p for p, _ in self.files}
            for raw in paths:
                p = Path(raw)
                if p.is_file() and p not in seen and p.suffix.lower() in (".mid", ".midi", ".wav"):
                    self.files.append((p, "Auto"))
                    seen.add(p)
            self._refresh_tree()
            self.status_var.set(f"{len(self.files)} file(s) loaded")

        def add_folder(self) -> None:
            folder = filedialog.askdirectory(title="Select folder containing MIDI/WAV stems")
            if not folder:
                return
            root_dir = Path(folder)
            seen = {p for p, _ in self.files}
            added = 0
            for ext in ("*.mid", "*.midi", "*.wav"):
                for p in sorted(root_dir.rglob(ext)):
                    if p.is_file() and p not in seen:
                        self.files.append((p, "Auto"))
                        seen.add(p)
                        added += 1
            self._refresh_tree()
            self.status_var.set(f"Added {added} file(s) ({len(self.files)} total)")

        def remove_selected(self) -> None:
            sel = sorted((int(i) for i in self.tree.selection()), reverse=True)
            for idx in sel:
                if 0 <= idx < len(self.files):
                    self.files.pop(idx)
            self._refresh_tree()
            self.status_var.set(f"{len(self.files)} file(s) loaded")

        def clear_files(self) -> None:
            self.files.clear()
            self.generated_brain = None
            self.export_btn.config(state=tk.DISABLED)
            self._refresh_tree()
            self.status_var.set("Cleared")

        def apply_role_override(self) -> None:
            role = self.role_var.get()
            sel = [int(i) for i in self.tree.selection()]
            for idx in sel:
                if 0 <= idx < len(self.files):
                    self.files[idx] = (self.files[idx][0], role)
            self._refresh_tree()

        def generate_async(self) -> None:
            if not self.files:
                messagebox.showinfo("No files", "Add at least one MIDI (.mid/.midi) or WAV (.wav) file first.")
                return
            self.gen_btn.config(state=tk.DISABLED)
            self.export_btn.config(state=tk.DISABLED)
            items = list(self.files)
            name = self.name_var.get()
            genre = self.genre_var.get()
            author = self.author_var.get()

            def worker() -> None:
                def progress(msg: str) -> None:
                    self.root.after(0, lambda m=msg: self.status_var.set(m))

                brain, stats = build_brain_from_items(items, name, genre, author, on_progress=progress)
                self.root.after(0, lambda: self._on_done(brain, stats))

            threading.Thread(target=worker, daemon=True).start()

        def _on_done(self, brain: dict, stats: dict) -> None:
            self.generated_brain = brain
            self.gen_btn.config(state=tk.NORMAL)
            self.export_btn.config(state=tk.NORMAL)
            self.preview.config(state=tk.NORMAL)
            self.preview.delete("1.0", tk.END)
            self.preview.insert("1.0", json.dumps(brain, indent=2))
            self.preview.config(state=tk.DISABLED)
            self.status_var.set(
                f"Done: {stats['midi_ok']} MIDI, {stats['wav_ok']} WAV analyzed, {stats['skipped']} skipped | "
                f"BPM {brain['bpmRange'][0]}-{brain['bpmRange'][1]} | {len(brain['roleRules'])} roles"
            )

        def export_brain(self) -> None:
            if not self.generated_brain:
                return
            slug = self.name_var.get().strip().lower().replace(" ", "_") or "custom_brain"
            out = filedialog.asksaveasfilename(
                title="Save PlasticGen Brain",
                initialfile=f"{slug}.pgbrain",
                defaultextension=".pgbrain",
                filetypes=[("PlasticGen Brain", "*.pgbrain"), ("JSON", "*.json")],
            )
            if not out:
                return
            out_path = Path(out)
            if out_path.suffix.lower() != ".pgbrain":
                out_path = out_path.with_suffix(".pgbrain")
            out_path.write_text(json.dumps(self.generated_brain, indent=2), encoding="utf-8")
            self.status_var.set(f"Saved: {out_path.name}")

    root = tk.Tk()
    BrainCreatorApp(root)
    root.mainloop()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="PlasticGen Brain Creator (GUI by default, CLI with --input).")
    parser.add_argument("--input", "-i", help="Folder of MIDI/WAV stems (runs headless CLI mode)")
    parser.add_argument("--name", "-n", default="Custom Genre Brain", help="Display name for the brain")
    parser.add_argument("--genre", "-g", default="Electronic", help="Base genre profile")
    parser.add_argument("--author", "-a", default="PlasticGen User", help="Author tag")
    parser.add_argument("--output", "-o", help="Output .pgbrain path (required with --input)")
    args = parser.parse_args()

    if not args.input:
        return launch_gui()

    input_dir = Path(args.input).expanduser().resolve()
    if not input_dir.is_dir():
        print(f"Error: input folder not found: {input_dir}", file=sys.stderr)
        return 1
    if not args.output:
        print("Error: --output is required in CLI mode.", file=sys.stderr)
        return 1

    items: List[Tuple[Path, str]] = []
    for ext in ("*.mid", "*.midi", "*.wav"):
        for p in sorted(input_dir.rglob(ext)):
            if p.is_file():
                items.append((p, "Auto"))

    brain, stats = build_brain_from_items(items, args.name, args.genre, args.author)
    out_path = Path(args.output).expanduser().resolve()
    if out_path.suffix.lower() != ".pgbrain":
        out_path = out_path.with_suffix(".pgbrain")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(brain, indent=2), encoding="utf-8")
    print(
        f"Wrote {out_path} ({stats['midi_ok']} MIDI, {stats['wav_ok']} WAV, "
        f"{stats['skipped']} skipped, numpy={stats['numpy']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
