"""Ses temizleme sonuçlarını sayısal olarak ölçen ortak metrik modülü.

Sağladığı ölçümler:
- SNR (dB): Temiz konuşmanın kalan gürültüye oranı (yüksek = daha temiz)
- SNR İyileşmesi (ΔSNR, dB): Temizlenmiş ses ile gürültülü ses arasındaki fark
- STOI (0..1): Konuşmanın anlaşılırlık skoru (1'e yakın = daha anlaşılır)
- PESQ (-0.5..4.5, bonus): İnsan kulağına göre algısal kalite skoru
"""

from __future__ import annotations

import numpy as np
from pystoi import stoi

DEFAULT_SR = 16000

try:
    from pesq import pesq as _pesq_fn

    PESQ_AVAILABLE = True
except ImportError:
    _pesq_fn = None
    PESQ_AVAILABLE = False


def to_mono_float32(audio) -> np.ndarray:
    """Ses verisini tek kanallı (mono), temiz float32 numpy dizisine çevirir."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("Boş ses verisi verildi.")

    if arr.ndim == 2:
        # (örnek_sayısı, kanal) veya (kanal, örnek_sayısı) biçimlerini tek kanala indirge
        if arr.shape[0] <= arr.shape[1] and arr.shape[0] <= 8:
            arr = np.mean(arr, axis=0)
        else:
            arr = np.mean(arr, axis=1)
    elif arr.ndim > 2:
        arr = np.reshape(arr, -1)

    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)


def align_signals(*signals) -> tuple[np.ndarray, ...]:
    """Birden fazla ses sinyalini tek kanala çevirip en kısa uzunluğa kırpar."""
    cleaned = [to_mono_float32(sig) for sig in signals]
    min_len = min(len(sig) for sig in cleaned)
    if min_len == 0:
        raise ValueError("Hizalama sonrası boş ses sinyali oluştu.")
    return tuple(sig[:min_len] for sig in cleaned)


def calculate_snr(clean, estimated) -> float:
    """Temiz referans sese göre Sinyal-Gürültü Oranını (SNR, dB) hesaplar."""
    c, est = align_signals(clean, estimated)
    signal_power = float(np.sum(c.astype(np.float64) ** 2))
    if signal_power < 1e-12:
        return 0.0
    noise_power = float(np.sum((c.astype(np.float64) - est.astype(np.float64)) ** 2))
    return float(10.0 * np.log10(signal_power / (noise_power + 1e-12)))


def calculate_snr_improvement(clean, noisy, enhanced) -> float:
    """Temizleme sonrası elde edilen SNR artışını (ΔSNR, dB) hesaplar."""
    c, n, e = align_signals(clean, noisy, enhanced)
    return float(calculate_snr(c, e) - calculate_snr(c, n))


def calculate_stoi(clean, estimated, sr: int = DEFAULT_SR, extended: bool = False) -> float | None:
    """Konuşma anlaşılırlığı puanını (STOI, 0..1) hesaplar.

    Çok kısa kayıt veya hesaplama hatası durumunda programın çökmemesi için None döner.
    """
    c, est = align_signals(clean, estimated)
    # pystoi güvenilir ölçüm için en az ~0.3 saniyelik sinyal ister
    if len(c) < int(0.3 * sr):
        return None
    try:
        value = float(stoi(c, est, sr, extended=extended))
        if np.isnan(value) or np.isinf(value):
            return None
        return value
    except Exception:
        return None


def calculate_pesq(clean, estimated, sr: int = DEFAULT_SR) -> float | None:
    """Bonus algısal ses kalitesi puanını (PESQ wideband, 16 kHz) hesaplar.

    `pesq` paketi kurulu değilse veya kayıt çok kısa/sessiz ise None döner.
    """
    if not PESQ_AVAILABLE or _pesq_fn is None:
        return None

    c, est = align_signals(clean, estimated)
    target_sr = 16000
    if sr != target_sr:
        import librosa

        c = librosa.resample(c, orig_sr=sr, target_sr=target_sr)
        est = librosa.resample(est, orig_sr=sr, target_sr=target_sr)
        c, est = align_signals(c, est)

    if len(c) < int(0.3 * target_sr):
        return None
    try:
        value = float(_pesq_fn(target_sr, c, est, "wb"))
        if np.isnan(value) or np.isinf(value):
            return None
        return value
    except Exception:
        return None


def evaluate_pair(clean, estimated, sr: int = DEFAULT_SR, noisy=None) -> dict[str, float | None]:
    """Tek bir ses çifti için tüm ölçümleri sözlük olarak döndürür."""
    snr_val = calculate_snr(clean, estimated)
    delta_snr = calculate_snr_improvement(clean, noisy, estimated) if noisy is not None else None
    stoi_val = calculate_stoi(clean, estimated, sr=sr)
    pesq_val = calculate_pesq(clean, estimated, sr=sr)
    return {
        "snr_db": snr_val,
        "snr_improvement_db": delta_snr,
        "stoi": stoi_val,
        "pesq": pesq_val,
    }
