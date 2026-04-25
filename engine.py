"""
Audio processing engine for Audio Automator.
Handles: input conditioning, plugin chain, LUFS/RMS normalisation, room tone, export.
"""
import os, json, base64, logging, uuid, warnings
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import pyloudnorm as pyln
from pydub import AudioSegment

logger = logging.getLogger(__name__)

# ============================================================================
# Input conditioning
# ============================================================================
def apply_input_conditioning(audio: np.ndarray, sample_rate: int,
                             gain_db: float = 0.0, mono: bool = True,
                             dc_filter: bool = True) -> np.ndarray:
    """
    Built-in input processing (replaces Ableton Utility).
    - DC offset removal (1-pole HPF at 20Hz)
    - Gain trim
    - Mono sum
    """
    x = audio.copy()

    # DC filter (simple 1-pole)
    if dc_filter:
        a = 0.9995
        for ch in range(x.shape[1] if x.ndim > 1 else 1):
            z = 0.0
            for i in range(x.shape[0]):
                z = a * z + (1.0 - a) * x[i, ch] if x.ndim > 1 else x[i]
                if x.ndim > 1:
                    x[i, ch] = x[i, ch] - z
                else:
                    x[i] = x[i] - z

    # Gain
    if gain_db != 0.0:
        gain_lin = 10.0 ** (gain_db / 20.0)
        x *= gain_lin

    # Mono sum
    if mono and x.ndim > 1:
        x = np.mean(x, axis=1, keepdims=True)

    return x


# ============================================================================
# Plugin chain
# ============================================================================
def load_chain(plugin_specs: list[dict]) -> Optional['pedalboard.Pedalboard']:
    """
    Load a Pedalboard chain from plugin spec dicts.
    Each spec: { "path": "/path/to/plugin.vst3", "state": "<base64>" }
    Returns None if pedalboard not available (graceful fallback).
    """
    try:
        import pedalboard
    except ImportError:
        logger.warning("pedalboard not installed — plugin chain skipped")
        return None

    board = pedalboard.Pedalboard()
    for spec in plugin_specs:
        plugin_path = spec.get("path", "")
        if not os.path.isfile(plugin_path):
            logger.warning(f"Plugin not found: {plugin_path}")
            continue
        try:
            # Load plugin
            plugin = pedalboard.load_plugin(plugin_path)
            # Restore state if available
            state_b64 = spec.get("state")
            if state_b64:
                state_bytes = base64.b64decode(state_b64)
                plugin.state = state_bytes
            board.append(plugin)
            logger.info(f"Loaded: {os.path.basename(plugin_path)}")
        except Exception as e:
            logger.warning(f"Failed to load {plugin_path}: {e}")
    return board if board else None


def apply_chain(audio: np.ndarray, sample_rate: int,
                board: Optional['pedalboard.Pedalboard']) -> np.ndarray:
    """Apply plugin chain if available."""
    if board is None:
        return audio

    # Pedalboard expects float32, shape (samples, channels)
    if audio.ndim == 1:
        audio = audio.reshape(-1, 1)
    return board(audio, sample_rate)


def save_plugin_states(board) -> list[dict]:
    """
    Serialize plugin states to base64 for saving back to preset.
    Returns list of { "path": "...", "state": "<base64>" }
    """
    if board is None:
        return []
    specs = []
    for plugin in board:
        specs.append({
            "path": getattr(plugin, "path", ""),
            "state": base64.b64encode(plugin.state).decode("ascii")
        })
    return specs


# ============================================================================
# LUFS measurement + normalisation
# ============================================================================
def measure_lufs(audio: np.ndarray, sample_rate: int) -> float:
    """Measure integrated LUFS using pyloudnorm."""
    # pyloudnorm expects shape (samples, channels)
    if audio.ndim == 1:
        x = audio.reshape(-1, 1)
    else:
        x = audio
    meter = pyln.Meter(sample_rate)
    return meter.integrated_loudness(x)


def normalise_to_lufs(audio: np.ndarray, sample_rate: int,
                      target_lufs: float,
                      peak_ceiling_dbtp: float = -1.0) -> np.ndarray:
    """Normalise to target LUFS with True Peak limiting."""
    x = audio.copy()

    current = measure_lufs(x, sample_rate)
    if current == -float('inf'):
        logger.warning("Silent file — skipping LUFS normalisation")
        return x

    gain_db = target_lufs - current
    gain_lin = 10.0 ** (gain_db / 20.0)
    x *= gain_lin

    # True Peak check
    peak = np.max(np.abs(x))
    ceiling_lin = 10.0 ** (peak_ceiling_dbtp / 20.0)
    if peak > ceiling_lin:
        # Apply soft limiting
        excess = peak / ceiling_lin
        x /= excess
        # Final tanh soft clip for overs
        x = np.tanh(x * 0.85) / 0.85

    return x


# ============================================================================
# RMS measurement + normalisation
# ============================================================================
def measure_rms(audio: np.ndarray) -> float:
    """Measure RMS in dB."""
    rms = np.sqrt(np.mean(audio ** 2))
    if rms < 1e-10:
        return -90.0
    return 20.0 * np.log10(rms)


def normalise_to_rms(audio: np.ndarray, target_rms_db: float,
                     peak_ceiling_dbtp: float = -1.0) -> np.ndarray:
    """Normalise to target RMS."""
    x = audio.copy()
    current = measure_rms(x)
    gain_db = target_rms_db - current
    gain_lin = 10.0 ** (gain_db / 20.0)
    x *= gain_lin

    peak = np.max(np.abs(x))
    ceiling_lin = 10.0 ** (peak_ceiling_dbtp / 20.0)
    if peak > ceiling_lin:
        excess = peak / ceiling_lin
        x /= excess

    return x


# ============================================================================
# Room tone
# ============================================================================
def create_room_tone_snippet(room_tone_path: str, duration_secs: float,
                              sample_rate: int, crossfade_ms: int = 10) -> np.ndarray:
    """Create a snippet of room tone of exact duration, looping if needed."""
    rt, rt_sr = sf.read(room_tone_path)
    # Resample if needed
    if rt_sr != sample_rate:
        rt = _resample(rt, rt_sr, sample_rate)

    # Mono
    if rt.ndim > 1:
        rt = np.mean(rt, axis=1)

    target_samples = int(duration_secs * sample_rate)
    if len(rt) >= target_samples:
        return rt[:target_samples].copy()

    # Loop
    repeats = int(np.ceil(target_samples / len(rt)))
    rt = np.tile(rt, repeats)[:target_samples]

    # Crossfade at loop points (simple fade)
    fade_len = int(sample_rate * crossfade_ms / 1000)
    if fade_len > 0:
        fade_in = np.linspace(0, 1, fade_len)
        fade_out = np.linspace(1, 0, fade_len)
        rt[:fade_len] *= fade_in
        rt[-fade_len:] *= fade_out

    return rt


def insert_room_tone(audio: np.ndarray, sample_rate: int,
                     room_tone_path: str,
                     start_secs: float, end_secs: float,
                     crossfade_ms: int = 10) -> np.ndarray:
    """Prepend and append room tone."""
    channels = audio.shape[1] if audio.ndim > 1 else 1

    if start_secs > 0:
        tone_start = create_room_tone_snippet(room_tone_path, start_secs,
                                              sample_rate, crossfade_ms)
        # Ensure mono tone matches audio channels
        if channels > 1:
            tone_start = np.column_stack([tone_start] * channels)
        audio = np.vstack([tone_start, audio])

    if end_secs > 0:
        tone_end = create_room_tone_snippet(room_tone_path, end_secs,
                                            sample_rate, crossfade_ms)
        if channels > 1:
            tone_end = np.column_stack([tone_end] * channels)
        audio = np.vstack([audio, tone_end])

    return audio


# ============================================================================
# Export
# ============================================================================
def export_wav(audio: np.ndarray, sample_rate: int, output_path: str,
               bit_depth: int = 16, subtype: str = 'PCM_16') -> str:
    """Export to WAV."""
    # Audio is float32 [-1, 1], soundfile handles conversion
    sf.write(output_path, audio, sample_rate, subtype=subtype)
    return output_path


def export_mp3(audio: np.ndarray, sample_rate: int, output_path: str,
               bitrate: int = 192) -> str:
    """Export to MP3 via pydub (uses ffmpeg)."""
    # Convert float32 to int16 for pydub
    int_audio = (audio * 32767).astype(np.int16)
    if int_audio.ndim == 1:
        int_audio = int_audio.reshape(-1, 1)

    channels = int_audio.shape[1] if int_audio.ndim > 1 else 1
    seg = AudioSegment(
        int_audio.tobytes(),
        frame_rate=sample_rate,
        sample_width=2,  # 16-bit
        channels=channels
    )
    seg.export(output_path, format="mp3", bitrate=f"{bitrate}k")
    return output_path


# ============================================================================
# Full file processing pipeline
# ============================================================================
def process_file(input_path: str, output_dir: str, preset: dict,
                 chain: Optional['pedalboard.Pedalboard'] = None,
                 room_tone_path: Optional[str] = None,
                 is_first_file: bool = False,
                 file_index: int = 0,
                 book_title: str = "Audio") -> dict:
    """Process a single audio file through the full pipeline."""
    os.makedirs(output_dir, exist_ok=True)
    result = {
        "index": file_index + 1,
        "source": str(Path(input_path).resolve()),
        "status": "ok",
        "warnings": []
    }

    # 1. Load audio
    audio, sr = sf.read(input_path)
    result["duration_mins"] = len(audio) / sr / 60.0

    # Measure before
    lufs_before = measure_lufs(audio, sr)
    result["lufs_before"] = round(lufs_before, 1)
    result["peak_dbtp"] = round(20 * np.log10(np.max(np.abs(audio))), 1)

    # 2. Input conditioning
    audio = apply_input_conditioning(audio, sr,
                                     gain_db=0.0, mono=True, dc_filter=True)

    # 3. Plugin chain
    audio = apply_chain(audio, sr, chain)

    # 4. Normalise
    lufs_target = preset.get("lufs_target")
    rms_target = preset.get("rms_target_db")
    peak_ceiling = preset.get("peak_ceiling_dbtp", -1.0)

    if lufs_target is not None:
        audio = normalise_to_lufs(audio, sr, lufs_target, peak_ceiling)
    elif rms_target is not None:
        audio = normalise_to_rms(audio, rms_target, peak_ceiling)

    lufs_after = measure_lufs(audio, sr)
    result["lufs_after"] = round(lufs_after, 1)
    result["peak_dbtp"] = round(20 * np.log10(np.max(np.abs(audio))), 1)
    result["rms_db"] = round(measure_rms(audio), 1)

    # 5. Room tone
    if room_tone_path and os.path.isfile(room_tone_path):
        spacing = preset.get("spacing", {})
        start_secs = spacing.get("first_file_start_secs" if is_first_file else "other_start_secs", 2.0)
        end_secs = spacing.get("end_secs", 1.5)
        audio = insert_room_tone(audio, sr, room_tone_path, start_secs, end_secs)

    # 6. Naming
    naming = preset.get("naming_pattern", "001_Audio")
    basename = naming.replace("001", f"{file_index + 1:03d}")
    basename = basename.replace("BookTitle", book_title.replace(" ", "_"))

    # 7. Export
    wav_spec = preset.get("wav", {})
    wav_sr = wav_spec.get("sample_rate", sr)
    wav_depth = wav_spec.get("bit_depth", 16)
    wav_channels = wav_spec.get("channels", "mono")
    wav_subtype = {16: 'PCM_16', 24: 'PCM_24', 32: 'PCM_32'}.get(wav_depth, 'PCM_16')

    # Resample if needed
    if wav_sr != sr:
        audio = _resample(audio, sr, wav_sr)
        sr = wav_sr

    output_paths = {}
    formats = preset.get("formats", ["wav"])

    for fmt in formats:
        out_path = os.path.join(output_dir, f"{basename}.{fmt}")
        if fmt == "wav":
            export_wav(audio, sr, out_path, wav_depth, wav_subtype)
        elif fmt == "mp3":
            mp3_bitrate = preset.get("mp3", {}).get("bitrate", 192)
            export_mp3(audio, sr, out_path, mp3_bitrate)
        elif fmt == "flac":
            sf.write(out_path, audio, sr)
        output_paths[fmt] = out_path

    result["outputs"] = output_paths

    # 8. Length check
    max_len = preset.get("max_file_length_mins")
    if max_len and result["duration_mins"] > max_len:
        result["file_length_warning"] = True
        result["warnings"].append(f"File length {result['duration_mins']:.1f}m exceeds max {max_len}m")
    else:
        result["file_length_warning"] = False

    result["status"] = "ok"
    return result


# ============================================================================
# Batch processing
# ============================================================================
def process_batch(job_id: str, file_paths: list, preset: dict,
                  chain_specs: list[dict], room_tone_path: str = None,
                  book_title: str = "Audio",
                  status_callback=None) -> dict:
    """Process all files in a batch. Returns manifest."""
    import time

    output_dir = os.path.join(os.path.dirname(__file__), "jobs", job_id, "output")
    os.makedirs(output_dir, exist_ok=True)

    chain = load_chain(chain_specs)

    files_result = []
    total_ok = 0
    total_warn = 0
    total_err = 0
    t_start = time.time()

    for idx, fpath in enumerate(file_paths):
        if status_callback:
            status_callback(job_id, "processing", idx, len(file_paths))

        try:
            result = process_file(
                fpath, output_dir, preset, chain,
                room_tone_path=room_tone_path,
                is_first_file=(idx == 0),
                file_index=idx,
                book_title=book_title
            )
            files_result.append(result)
            if result["status"] == "ok":
                total_ok += 1
            if result.get("file_length_warning"):
                total_warn += 1
        except Exception as e:
            logger.exception(f"Failed to process {fpath}")
            files_result.append({
                "index": idx + 1,
                "source": str(Path(fpath).resolve()),
                "status": "error",
                "error": str(e)
            })
            total_err += 1

    t_elapsed = time.time() - t_start

    manifest = {
        "job_id": job_id,
        "publisher": preset.get("name", "Unknown"),
        "preset_snapshot": preset,
        "chain_snapshot": save_plugin_states(chain) if chain else [],
        "room_tone": {
            "file": os.path.basename(room_tone_path) if room_tone_path else None,
            "start_secs": preset.get("spacing", {}).get("first_file_start_secs", 2.0),
            "end_secs": preset.get("spacing", {}).get("end_secs", 1.5)
        },
        "files": files_result,
        "total_files": len(file_paths),
        "total_ok": total_ok,
        "total_warn": total_warn,
        "total_err": total_err,
        "total_duration_hours": sum(f.get("duration_mins", 0) / 60 for f in files_result if f["status"] == "ok"),
        "elapsed_secs": round(t_elapsed, 1),
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "job_status": "error" if total_err > 0 else "complete"
    }

    # Write manifest
    manifest_path = os.path.join(os.path.dirname(__file__), "jobs", job_id, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)

    return manifest


# ============================================================================
# Internal helpers
# ============================================================================
def _resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Simple linear resampling. For production use scipy.signal.resample."""
    if orig_sr == target_sr:
        return audio
    # Use pydub for resampling (uses ffmpeg underneath)
    import io
    import tempfile
    with tempfile.NamedTemporaryFile(suffix='.wav') as tmp:
        sf.write(tmp.name, audio, orig_sr)
        seg = AudioSegment.from_wav(tmp.name)
        seg = seg.set_frame_rate(target_sr)
        # Write back
        out_buf = io.BytesIO()
        seg.export(out_buf, format='wav')
        out_buf.seek(0)
        result, _ = sf.read(out_buf)
    return result


def preview_file(input_path: str, preset: dict, chain_specs: list[dict],
                 room_tone_path: str = None,
                 start_secs: float = 0, duration_secs: float = 30) -> str:
    """Process a short segment for preview. Returns path to preview WAV."""
    import tempfile

    audio, sr = sf.read(input_path)
    # Extract segment
    start_sample = int(start_secs * sr)
    end_sample = int((start_secs + duration_secs) * sr)
    end_sample = min(end_sample, len(audio))
    segment = audio[start_sample:end_sample]

    # Process through full chain
    segment = apply_input_conditioning(segment, sr)
    chain = load_chain(chain_specs)
    segment = apply_chain(segment, sr, chain)

    lufs_target = preset.get("lufs_target")
    rms_target = preset.get("rms_target_db")
    peak_ceiling = preset.get("peak_ceiling_dbtp", -1.0)
    if lufs_target is not None:
        segment = normalise_to_lufs(segment, sr, lufs_target, peak_ceiling)
    elif rms_target is not None:
        segment = normalise_to_rms(segment, rms_target, peak_ceiling)

    # Room tone (shortened)
    if room_tone_path and os.path.isfile(room_tone_path):
        segment = insert_room_tone(segment, sr, room_tone_path, 1.0, 1.0)

    preview_path = os.path.join(tempfile.gettempdir(), f"preview_{uuid.uuid4().hex}.wav")
    sf.write(preview_path, segment, sr)
    return preview_path
