"""Timestamp alignment and CLAP window extraction from the original experiments."""

from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
import re
import subprocess
import wave

import numpy as np

HERE = Path(__file__).resolve().parent
RATE = 48000
DIMENSION = 512
MODEL = "laion/clap-htsat-unfused"
STRIDE = 8
FIRST_FRAME = 4
WINDOW_SECONDS = 2.0
HOP_SECONDS = 1.0
SILENCE_DBFS = -50.0
SILENCE_WINDOW_SECONDS = 0.25
FIRST_AUDIO_PTS = re.compile(r"ashowinfo[^\r\n]*?\bn:\s*0\s+pts:\s*\S+\s+pts_time:\s*([-+0-9.eE]+)")


def invoke(command, timeout=300):
    result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8",
                            errors="replace", timeout=timeout)
    if result.returncode:
        raise ValueError(result.stderr.strip()[-1800:] or f"Exit status {result.returncode}")
    return result


def stream_info(path):
    command = ["ffprobe", "-v", "error", "-show_streams", "-show_entries",
               "stream=index,codec_type,avg_frame_rate,duration,start_time", "-of", "json", str(path)]
    streams = json.loads(invoke(command).stdout)["streams"]
    video = next((row for row in streams if row["codec_type"] == "video"), None)
    if video is None:
        raise ValueError("Missing video stream")
    return video, sum(row["codec_type"] == "audio" for row in streams)


def frame_timestamps(path):
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
               "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(path)]
    key = "best_effort_timestamp_time"
    try:
        frames = json.loads(invoke(command).stdout)["frames"]
        return [frame.get(key) for frame in frames]
    except json.JSONDecodeError as error:
        print(f"{path.name}: FFprobe frame JSON invalid at line {error.lineno}; trying compact timestamps", flush=True)
    command[-2] = "compact=p=1:nk=0"
    prefix = key + "="
    timestamps = []
    for line in invoke(command).stdout.splitlines():
        section, *fields = line.split("|")
        if section == "frame":
            timestamps.append(next((field[len(prefix):] for field in fields if field.startswith(prefix)), None))
    if not timestamps:
        raise ValueError("FFprobe compact output contained no video frame records")
    return timestamps


def visual_grid(path, features, stream):
    rgb = np.load(features, mmap_mode="r", allow_pickle=False)
    if rgb.ndim != 2 or rgb.shape[1] != 512 or len(rgb) == 0:
        raise ValueError(f"Expected LaGoVAD CLIP ViT-B/16 features [T,512], got {rgb.shape}")
    frames = frame_timestamps(path)
    # This is the author VideoLoader rule. FFprobe supplies display-order frames.
    estimated = int(float(stream["duration"]) * float(Fraction(stream["avg_frame_rate"])))
    indices = np.arange(FIRST_FRAME, min(estimated, len(frames)), STRIDE, dtype=np.int64)
    if len(indices) != len(rgb):
        raise ValueError(f"grid_mismatch: raw CLIP rows={len(rgb)}, [4::8] rows={len(indices)}, "
                         f"decoded_frames={len(frames)}, duration_times_fps={estimated}")
    try:
        pts = np.array([float(frames[i]) for i in indices], dtype=np.float64)
        origin = float(frames[0])
    except (TypeError, ValueError) as error:
        raise ValueError("Missing visual timestamp on the 8-frame grid") from error
    if not np.isfinite(np.r_[origin, pts]).all() or np.any(np.diff(pts) <= 0) or pts[0] < origin:
        raise ValueError("Missing or nonmonotonic visual timestamps")
    return indices, pts, origin, len(frames)


def extract_audio(video, target):
    command = [
        "ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "info", "-xerror", "-copyts",
        "-i", str(video), "-map", "0:a:0", "-af", f"aresample={RATE}:async=1,ashowinfo",
        "-ac", "1", "-c:a", "pcm_s16le", "-y", str(target),
    ]
    diagnostics = invoke(command).stderr
    match = FIRST_AUDIO_PTS.search(diagnostics)
    if not match or not np.isfinite(float(match.group(1))):
        raise ValueError("FFmpeg did not report the first output audio frame PTS")
    with wave.open(str(target), "rb") as handle:
        if (handle.getframerate(), handle.getnchannels(), handle.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("FFmpeg returned an unexpected WAV format")
        pcm = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")
    if not len(pcm):
        raise ValueError("The audio track decoded to an empty WAV")
    return pcm.astype(np.float32) / 32768, float(match.group(1))


class Clap:
    def __init__(self, model, device, batch):
        try:
            import torch
            from transformers import AutoFeatureExtractor, ClapAudioModelWithProjection
        except ImportError as error:
            raise ValueError("Install requirements-tested.txt and the matching PyTorch runtime") from error
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.torch = torch
        self.encoder = ClapAudioModelWithProjection.from_pretrained(model).to(self.device).eval()
        self.extractor = AutoFeatureExtractor.from_pretrained(model)
        if self.extractor.sampling_rate != RATE or self.encoder.config.projection_dim != DIMENSION:
            raise ValueError("Expected a 48 kHz CLAP with 512-dimensional audio projection")
        self.batch = batch
        self.name = model
        self.revision = getattr(self.encoder.config, "_commit_hash", None)

    def encode(self, windows):
        output = []
        for start in range(0, len(windows), self.batch):
            features = self.extractor(windows[start:start+self.batch], sampling_rate=RATE,
                                      padding="pad", return_tensors="pt")
            inputs = {key: features[key].to(self.device) for key in ("input_features", "is_longer") if key in features}
            with self.torch.inference_mode():
                pooled = self.encoder(**inputs).audio_embeds
                vectors = self.torch.nn.functional.normalize(pooled.float(), dim=-1)
            output.append(vectors.cpu().numpy())
        return np.concatenate(output).astype(np.float32, copy=False)


def energy_dbfs(samples, centers, width_seconds):
    half = int(RATE * width_seconds / 2)
    left = np.clip(centers - half, 0, len(samples))
    right = np.clip(centers + half, 0, len(samples))
    cumulative = np.r_[0.0, np.cumsum(samples.astype(np.float64)**2)]
    means = (cumulative[right] - cumulative[left]) / np.maximum(right - left, 1)
    return (10 * np.log10(np.maximum(means, 1e-12))).astype(np.float32)


def contextual_window(samples, center, width_seconds):
    width = int(RATE * width_seconds)
    first = int(center) - width // 2
    left, right = max(first, 0), min(first + width, len(samples))
    window = np.zeros(width, dtype=np.float32)
    window[left-first:right-first] = samples[left:right]
    return window


def align(samples, origin, grid, encoder):
    missing = np.zeros(len(grid), dtype=bool)
    features = np.zeros((len(grid), DIMENSION), dtype=np.float32)
    result = {
        "audio_features": features, "audio_available": missing.copy(), "audio_silent": missing.copy(),
        "audio_valid": missing.copy(), "local_rms_dbfs": np.full(len(grid), np.nan, dtype=np.float32),
        "anchor_pts_s": np.empty(0, dtype=np.float64), "anchor_valid": np.empty(0, dtype=bool),
    }
    if samples is None:
        return result
    audio_position = (grid - origin) * RATE
    available = (audio_position >= 0) & (audio_position < len(samples))
    rms = energy_dbfs(samples, np.rint(audio_position).astype(np.int64), SILENCE_WINDOW_SECONDS)
    rms[~available] = np.nan
    silent = available & (rms < SILENCE_DBFS)

    anchor = np.unique(np.r_[np.arange(0, len(samples), int(HOP_SECONDS*RATE)), len(samples)-1])
    anchor_pts = origin + anchor / RATE
    anchor_valid = energy_dbfs(samples, anchor, WINDOW_SECONDS) >= SILENCE_DBFS
    embeddings = np.zeros((len(anchor), DIMENSION), dtype=np.float32)
    active = np.flatnonzero(anchor_valid)
    # Process slices in bounded batches to keep audio-window memory predictable.
    for start in range(0, len(active), encoder.batch):
        selection = active[start:start + encoder.batch]
        vectors = encoder.encode([contextual_window(samples, anchor[i], WINDOW_SECONDS) for i in selection])
        if vectors.shape != (len(selection), DIMENSION) or not np.isfinite(vectors).all():
            raise ValueError("Invalid CLAP output shape or values")
        embeddings[selection] = vectors

    # No extrapolation beyond the present audio and no interpolation over silent anchors.
    query = np.clip(audio_position, 0, len(samples)-1)
    right = np.clip(np.searchsorted(anchor, query, side="left"), 0, len(anchor)-1)
    left = np.maximum(right-1, 0)
    exact = np.isclose(query, anchor[right], rtol=0, atol=1e-6)
    left[exact] = right[exact]
    valid = available & ~silent & anchor_valid[left] & anchor_valid[right]
    alpha = (query - anchor[left]) / np.maximum(anchor[right] - anchor[left], 1)
    features[valid] = ((1-alpha[valid, None]) * embeddings[left[valid]]
                       + alpha[valid, None] * embeddings[right[valid]])
    result.update(audio_available=available, audio_silent=silent, audio_valid=valid, local_rms_dbfs=rms,
                  anchor_pts_s=anchor_pts, anchor_valid=anchor_valid)
    return result


@dataclass(frozen=True)
class Trial:
    dataset: str
    video_id: str
    class_name: str
    video: Path
    feature: Path



def packet_pts(path):
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_packets",
               "-show_entries", "packet=pts_time", "-of", "compact=p=1:nk=0", str(path)]
    result = []
    for line in invoke(command).stdout.splitlines():
        section, *fields = line.split("|")
        if section == "packet":
            value = next((field[9:] for field in fields if field.startswith("pts_time=")), "nan")
            result.append(np.nan if value == "N/A" else float(value))
    return np.sort(np.asarray(result, dtype=np.float64))


def monotonic(pts):
    return bool(len(pts) and np.isfinite(pts).all() and np.all(np.diff(pts) > 0))


def dev_grid(clip, feature, stream, n):
    try:
        frame, pts, _, _ = visual_grid(clip, feature, stream)
        return frame, pts, "exact", ""
    except ValueError as error:
        if not str(error).startswith(("grid_mismatch:", "Missing visual timestamp", "Missing or nonmonotonic visual timestamps")):
            raise
        detail = str(error)
    frame = FIRST_FRAME + STRIDE * np.arange(n, dtype=np.int64)
    try:
        # Packet timestamps corroborate positions only. Never use a packet's
        # timestamp to score a visual row that FFprobe cannot actually decode.
        decoded = np.asarray(frame_timestamps(clip), dtype=np.float64)
        packets = packet_pts(clip)
        estimated = int(float(stream["duration"]) * float(Fraction(stream["avg_frame_rate"])))
        limit = min(estimated, len(packets))
        planned = np.arange(FIRST_FRAME, limit, STRIDE, dtype=np.int64)
        if (np.array_equal(frame, planned) and len(decoded) < limit and monotonic(decoded)
                and monotonic(packets) and np.allclose(decoded, packets[:len(decoded)], rtol=0, atol=1e-6)):
            verified = frame[frame < len(decoded)]
            if len(verified):
                return verified, decoded[verified], "verified_prefix", detail
    except (ValueError, KeyError, ZeroDivisionError) as error:
        detail = f"{detail}; fallback probe: {error}"
    return frame[:0], np.empty(0, dtype=np.float64), "visual_only_unverified_grid", detail



def extract(trial, output, encoder):
    """Use strict XD/MSAD grid, and the archived UCF verified-prefix fallback."""
    from tempfile import TemporaryDirectory
    n, dim = np.load(trial.feature, mmap_mode="r", allow_pickle=False).shape
    if n <= 0 or dim != DIMENSION:
        raise ValueError("Expected nonempty [T,512] visual features")
    stream, tracks = stream_info(trial.video)
    frames = FIRST_FRAME + STRIDE * np.arange(n, dtype=np.int64)
    timestamps = np.full(n, np.nan)
    padded = align(None, np.nan, timestamps, encoder)
    state, detail = "no_audio", ""
    if trial.dataset != "ucf":
        verified, pts, _, _ = visual_grid(trial.video, trial.feature, stream)
        if not np.array_equal(verified, frames):
            raise ValueError("Grid mismatch")
        timestamps[:] = pts
        if tracks:
            state = "ok"
    elif tracks:
        verified, pts, grid_status, detail = dev_grid(trial.video, trial.feature, stream, n)
        state = "ok" if len(verified) else "visual_only"
    else:
        verified, pts = frames[:0], timestamps[:0]
    if tracks and len(verified):
        with TemporaryDirectory(prefix="avdr-audio-") as tmp:
            samples, origin = extract_audio(trial.video, Path(tmp) / "audio.wav")
        active = align(samples, origin, pts, encoder)
        slots = (verified-FIRST_FRAME)//STRIDE
        timestamps[slots] = pts
        for field in ("audio_features","audio_available","audio_silent","audio_valid","local_rms_dbfs"):
            padded[field][slots] = active[field]
        for field in ("anchor_pts_s","anchor_valid"):
            padded[field] = active[field]
    dest = output / trial.dataset / (trial.video.stem + ".npz")
    dest.parent.mkdir(parents=True, exist_ok=True)
    pending = dest.with_suffix(".tmp.npz")
    np.savez_compressed(pending, **padded, frame_indices=frames, video_grid_pts_s=timestamps,
                        audio_stream_count=tracks, video_id=trial.video_id,
                        audio_no_track=np.full(n, tracks == 0, dtype=bool))
    pending.replace(dest)
    return dict(status=state, detail=detail, visual_rows=n, audio_streams=tracks,
                valid_audio_points=int(padded["audio_valid"].sum()),
                output_npz=dest.relative_to(output).as_posix())
