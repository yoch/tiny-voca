"""Cloud-only ACOUSTIC feature preparation from local JSONL or HF-style Parquet shards.

Stores the waveform, log-mel, pitch/voicing and energy of each recording. It
does not tokenize text: phoneme tokens and durations are a separate, versioned
annotation layer (``tiny_voca.annotate``), so a front-end or aligner change
never forces this expensive step to run again.

No network access: use the HF CLI separately to obtain a pinned dataset snapshot.
"""

import argparse
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from .config import Config
from .journal import append, atomic_json, file_hash, json_safe, recover

MIN_FRAMES = 32


def records(source):
    if source.suffix == ".jsonl":
        with source.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as error:
                        yield {"_input_error":str(error)}
    elif source.suffix == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(source).iter_batches(batch_size=16):
            yield from batch.to_pylist()
    else:
        raise ValueError("input must be .jsonl or .parquet")


def resample_fcpe_to_acoustic_grid(raw_f0, n_valid_fcpe, frames, rms, config, rms_gate=0.005):
    """Map TorchFCPE's uncentered STFT grid onto centered acoustic frames ``i * hop / sr``.

    TorchFCPE pads ``(win_size - hop_size) // 2 = (1024 - 160) // 2 = 432`` samples on
    the left with ``center=False``, so FCPE frame ``i`` is centered at sample ``80 + 160*i``
    (``(i + 0.5) * 0.010 s`` at 16 kHz). Trailing duplicated frames beyond ``n_valid_fcpe``
    are discarded, and log-F0 is interpolated strictly between adjacent voiced FCPE frames
    so pitch never leaks across an unvoiced gap.
    """
    raw = np.asarray(raw_f0, dtype=np.float64).reshape(-1)[:max(1, int(n_valid_fcpe))]
    n = len(raw)
    t_fcpe = (np.arange(n, dtype=np.float64) + 0.5) * 0.010
    t_out = np.arange(frames, dtype=np.float64) * (config.hop / float(config.sample_rate))
    v_fcpe = (raw >= config.f0_min) & (raw <= config.f0_max)

    # Exact local bracket [i0, i1] on FCPE's 10 ms half-offset grid
    pos = t_out / 0.010 - 0.5
    i0 = np.clip(np.floor(pos).astype(np.int64), 0, n - 1)
    i1 = np.clip(i0 + 1, 0, n - 1)
    alpha = np.clip(pos - i0, 0.0, 1.0)
    v0 = v_fcpe[i0]
    v1 = v_fcpe[i1]
    # Output frame is voiced if its interpolated voicing weight >= 0.5 AND centered RMS >= rms_gate
    in_bounds = (t_out >= 0.0) & (t_out <= (n * 0.010))
    voic_w = (1.0 - alpha) * v0.astype(np.float64) + alpha * v1.astype(np.float64)
    voiced = in_bounds & (voic_w >= 0.5) & (np.asarray(rms[:frames], dtype=np.float64) >= rms_gate)

    f0 = np.zeros(frames, dtype=np.float64)
    both = voiced & v0 & v1
    only0 = voiced & v0 & (~v1)
    only1 = voiced & (~v0) & v1
    if both.any():
        f0[both] = np.exp((1.0 - alpha[both]) * np.log(raw[i0[both]]) + alpha[both] * np.log(raw[i1[both]]))
    if only0.any():
        f0[only0] = raw[i0[only0]]
    if only1.any():
        f0[only1] = raw[i1[only1]]
    voiced = voiced & (f0 >= config.f0_min) & (f0 <= config.f0_max)
    f0 = np.where(voiced, np.clip(f0, config.f0_min, config.f0_max), 0.0)
    return f0.astype(np.float32), voiced


def extract_f0_fcpe(wave, config, frames, rms, f0_model=None, device="cpu", threshold=0.05, rms_gate=0.005):
    """MIT neural F0 & voicing via TorchFCPE aligned to centered acoustic frames ``i * hop / sr``."""
    from scipy.signal import resample_poly
    import torchfcpe

    if f0_model is None:
        f0_model = torchfcpe.spawn_bundled_infer_model(device=device)
    factor = math.gcd(int(config.sample_rate), 16000)
    wav16 = resample_poly(np.asarray(wave, dtype=np.float64), 16000 // factor, int(config.sample_rate) // factor).astype(np.float32)
    # True non-duplicated STFT frame count with pad_left=432, pad_right>=432, win=1024, hop=160
    n_valid = max(1, len(wav16) // 160)
    audio_t = torch.from_numpy(wav16).unsqueeze(0).unsqueeze(-1).to(device)
    with torch.inference_mode():
        raw_f0 = f0_model(audio_t, sr=16000, decoder_mode="local_argmax", threshold=threshold).squeeze().float().cpu().numpy()
    return resample_fcpe_to_acoustic_grid(raw_f0, n_valid, frames, rms, config, rms_gate=rms_gate)


def extract(wave, config, f0_backend="pyin", f0_model=None, device="cpu"):
    import librosa
    c = config
    if wave.ndim != 1 or not np.isfinite(wave).all() or not wave.size:
        raise ValueError("expected finite mono audio")
    frames = math.ceil(len(wave)/c.hop)
    if frames < 1:
        raise ValueError("empty audio")
    if np.max(np.abs(wave)) > 1.01 or np.sqrt(np.mean(wave**2)) < 1e-5:
        raise ValueError("audio is clipped/out of range or effectively silent")
    wave = np.pad(wave, (0, frames*c.hop-len(wave))).astype(np.float32)
    spectrum = librosa.stft(wave, n_fft=c.n_fft, hop_length=c.hop, center=True, pad_mode="constant")[:, :frames]
    filters = librosa.filters.mel(sr=c.sample_rate, n_fft=c.n_fft, n_mels=c.n_mels)
    mel = np.log(np.maximum(filters @ np.abs(spectrum)**2, 1e-5)).T
    rms = librosa.feature.rms(y=wave, frame_length=c.n_fft, hop_length=c.hop, center=True, pad_mode="constant")[0, :frames]
    if f0_backend == "fcpe":
        f0, voiced = extract_f0_fcpe(wave, c, frames, rms, f0_model=f0_model, device=device)
    elif f0_backend == "pyin":
        f0, voiced, _ = librosa.pyin(wave, fmin=c.f0_min, fmax=c.f0_max, sr=c.sample_rate,
                                     frame_length=c.n_fft, hop_length=c.hop, center=True, pad_mode="constant")
        f0, voiced = f0[:frames], voiced[:frames]
    else:
        raise ValueError(f"unknown f0_backend {f0_backend!r}; expected 'pyin' or 'fcpe'")
    ref_hz = float(getattr(c, "pitch_reference_hz", 200.0))
    pitch = np.where(voiced, np.log(np.maximum(np.nan_to_num(f0, nan=ref_hz), 1.0) / ref_hz), 0.0)
    prosody = np.stack((pitch, voiced.astype(np.float32), np.log(np.maximum(rms, 1e-5))), axis=-1)
    return {"wave": torch.from_numpy(wave), "mel": torch.from_numpy(mel.astype(np.float32)),
            "prosody": torch.from_numpy(prosody.astype(np.float32))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--speaker-column", default="voice_id")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--f0-backend", choices=("pyin", "fcpe"), default="fcpe")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true", help="Skip durably accepted/rejected records from these same inputs")
    args = parser.parse_args()
    c = Config.from_dict(json.loads(args.config.read_text())) if args.config else Config()
    args.output.mkdir(parents=True, exist_ok=True)
    # Lock is held through completion or an exception. Different splits may run separately.
    with (args.output/(args.split+".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare_split(args, c)


def prepare_split(args, c):
    manifest = args.output / (args.split+".jsonl")
    rejects = args.output / (args.split+".rejected.jsonl")
    metadata_path = args.output/(args.split+".preparation.json")
    f0_backend = getattr(args, "f0_backend", "pyin")
    identity = {"acoustic":c.acoustic_fingerprint, "f0_backend":f0_backend, "pitch_reference_hz":float(c.pitch_reference_hz),
                "sources":[{"path":str(p.resolve()), "sha256":file_hash(p)} for p in args.inputs],
                "text_column":args.text_column, "speaker_column":args.speaker_column, "speakers":list(c.speakers),
                # Admission limits affect which rows finish as rejects, not tensor contents.
                "admission":{"max_frames":c.max_frames, "min_frames":MIN_FRAMES}}
    if metadata_path.exists():
        if not args.resume:
            raise FileExistsError("preparation exists; use --resume or a new directory")
        if json.loads(metadata_path.read_text())["identity"] != identity:
            raise ValueError("resume inputs, feature schema, f0 backend or admission limits changed")
    elif manifest.exists() or rejects.exists():
        raise ValueError("manifest has no compatible preparation metadata; use a new directory")
    feature_schema = args.output/"features.json"
    if feature_schema.exists():
        existing_schema = json.loads(feature_schema.read_text())
        if (existing_schema["fingerprint"] != c.acoustic_fingerprint
                or existing_schema.get("f0_backend", "pyin") != f0_backend
                or float(existing_schema.get("pitch_reference_hz", 200.0)) != float(c.pitch_reference_hz)):
            raise ValueError("feature schema, f0_backend or pitch_reference_hz differs from other splits in this directory")
    atomic_json(feature_schema, {"fingerprint":c.acoustic_fingerprint, "fields":c.acoustic_config,
                                 "f0_backend":f0_backend, "pitch_reference_hz":float(c.pitch_reference_hz)})
    atomic_json(metadata_path, {"identity":identity, "complete":False})
    feature_dir = args.output / args.split
    feature_dir.mkdir(exist_ok=True)
    entries, rejected = recover(manifest), recover(rejects)
    done = {r["record_key"] for r in entries+rejected}
    seen = {r["id"] for r in entries}
    for entry in entries:
        if not (args.output/entry["path"]).is_file():
            raise ValueError(f"committed feature file is missing: {entry['path']}")
    device = getattr(args, "device", "cpu")
    f0_model = None
    if f0_backend == "fcpe":
        import torchfcpe
        f0_model = torchfcpe.spawn_bundled_infer_model(device=device)
    accepted_count, rejected_count = len(entries), len(rejected)
    with manifest.open("a", encoding="utf-8") as accepted_stream, rejects.open("a", encoding="utf-8") as rejected_stream:
        for source_index, source in enumerate(args.inputs):
            for index, row in enumerate(records(source)):
                record_key = f"{source_index}:{index}"
                if record_key in done:
                    continue
                identifier = None
                try:
                    if not isinstance(row, dict):
                        raise ValueError("row must be an object")
                    if "_input_error" in row:
                        raise ValueError(row["_input_error"])
                    identifier = row.get("id")
                    if not isinstance(identifier, str) or not identifier:
                        raise ValueError("row must have a stable nonempty string id")
                    if identifier in seen:
                        raise ValueError("duplicate id")
                    if row.get("split", args.split) != args.split:
                        raise ValueError("row split differs from --split")
                    text, speaker = row[args.text_column], row[args.speaker_column]
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError("text must be a nonempty string")
                    if speaker not in c.speakers:
                        raise ValueError(f"unknown speaker {speaker!r}; expected {c.speakers}")
                    provenance = json_safe({k:row[k] for k in ("text_id", "origin", "source_id", "source_license", "source_url", "teacher_model", "reference_audio") if k in row})
                    audio = row["audio"]
                    if isinstance(audio, dict):
                        audio = io.BytesIO(audio["bytes"]) if audio.get("bytes") is not None else source.parent / audio["path"]
                    else:
                        audio = source.parent / audio
                    wave, sr = sf.read(audio, dtype="float32")
                    if sr != c.sample_rate:
                        raise ValueError(f"expected {c.sample_rate} Hz; got {sr}. Resample explicitly before preparation")
                    frames = math.ceil(len(wave)/c.hop)
                    if not MIN_FRAMES <= frames <= c.max_frames:
                        raise ValueError("audio duration outside admission limits")
                    name = hashlib.sha256(identifier.encode()).hexdigest()+".pt"
                    entry = {"record_key":record_key, "id":identifier, "path":f"{args.split}/{name}", "acoustic":c.acoustic_fingerprint,
                             "text_hash":hashlib.sha256(text.strip().encode()).hexdigest(), "text":text,
                             "speaker":speaker, "source_file":str(source), "frames":frames, "provenance":provenance}
                    json.dumps(entry, ensure_ascii=False, allow_nan=False)  # Validate before expensive DSP.
                    sample = extract(wave, c, f0_backend=f0_backend, f0_model=f0_model, device=device)
                    sample.update(speaker=c.speakers.index(speaker))
                    temporary = feature_dir/(name+".tmp")
                    with temporary.open("wb") as stream:
                        torch.save(sample, stream)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temporary, feature_dir/name)
                except Exception as error:
                    append(rejected_stream, {"record_key":record_key, "id":str(identifier), "source":str(source), "reason":f"{type(error).__name__}: {error}"})
                    rejected_count += 1
                else:
                    # Journal write failures must abort, not masquerade as bad source rows.
                    append(accepted_stream, entry)
                    seen.add(identifier)
                    accepted_count += 1
    atomic_json(metadata_path, {"identity":identity, "complete":True, "accepted":accepted_count, "rejected":rejected_count})
    print(json.dumps({"accepted":accepted_count, "rejected":rejected_count, "manifest":str(manifest)}))
    if not accepted_count:
        raise SystemExit("no usable records; inspect rejected.jsonl")


if __name__ == "__main__":
    main()
