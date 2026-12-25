from math import gcd
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch

SR, N_FFT, HOP, MAX_LEN = 16000, 512, 128, 32000


def read_audio(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        g = gcd(sr, SR)
        y = resample_poly(y, SR // g, sr // g)
    return np.asarray(y, dtype=np.float32)


def spectrum(x):
    window = torch.hann_window(N_FFT, device=x.device, dtype=x.dtype)
    return torch.stft(x, n_fft=N_FFT, hop_length=HOP, window=window,
                      return_complex=True)


def inverse_spectrum(spec, length):
    window = torch.hann_window(N_FFT, device=spec.device, dtype=spec.real.dtype)
    return torch.istft(spec, n_fft=N_FFT, hop_length=HOP, window=window,
                       length=length)


def find_pairs(root):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Veri klasörü bulunamadı: {root}")
    clean, noisy = {}, {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in {".wav", ".flac", ".ogg"}:
            continue
        parts = [part.lower() for part in p.relative_to(root).parts[:-1]]
        stem = p.stem.lower()
        if stem.startswith("clean_"):
            target, key = clean, stem[6:]
        elif stem.startswith("noisy_"):
            target, key = noisy, stem[6:]
        elif "clean" in parts:
            target, key = clean, stem
        elif "noisy" in parts:
            target, key = noisy, stem
        else:
            continue
        if key in target:
            raise ValueError(f"Tekrarlanan kimlik: {key}. Her bölümü ayrı işle.")
        target[key] = p
    return [(key, noisy[key], clean[key]) for key in sorted(clean.keys() & noisy.keys())]
