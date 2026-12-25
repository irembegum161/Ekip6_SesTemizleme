"""Veri hazırlama ve ortak ses işleme altyapısı (Rol 1).

Ortak ekip ayarları:
- SR = 16000 Hz
- N_FFT = 512
- HOP_LENGTH = 128

Sağlanan ortak yardımcılar:
- standardize_audio(audio, orig_sr, target_sr): Mono float32 ve 16 kHz'e çevirir.
- compute_stft(audio): Ortak STFT dönüşümünü hesaplar.
- compute_istft(stft_matrix, length): Ortak ters STFT (iSTFT) dönüşümünü hesaplar.
- download_subset(): VoiceBank-DEMAND (800 train / 100 val / 100 test) alt kümesini indirir.
"""

from __future__ import annotations

import io
import os

import librosa
import numpy as np
import soundfile as sf

# Ekibin ortak ses ayarları
SR = 16000
N_FFT = 512
HOP_LENGTH = 128

# Görev tanımına uygun sabit alt küme boyutları
TRAIN_COUNT = 800
VAL_COUNT = 100
TEST_COUNT = 100

BASE_DIR = "data"


def standardize_audio(audio, orig_sr: int = SR, target_sr: int = SR) -> np.ndarray:
    """Ses sinyalini mono float32 biçimine ve hedef örnekleme hızına (16 kHz) çevirir."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("Boş ses verisi verildi.")
    if arr.ndim == 2:
        if arr.shape[0] <= arr.shape[1] and arr.shape[0] <= 8:
            arr = np.mean(arr, axis=0)
        else:
            arr = np.mean(arr, axis=1)
    elif arr.ndim > 2:
        arr = np.reshape(arr, -1)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    if int(orig_sr) != int(target_sr):
        arr = librosa.resample(arr, orig_sr=int(orig_sr), target_sr=int(target_sr)).astype(np.float32)
    return arr


def compute_stft(audio, n_fft: int = N_FFT, hop_length: int = HOP_LENGTH) -> np.ndarray:
    """Ortak ekip ayarlarıyla STFT (zaman-frekans spektrogramı) hesaplar."""
    wav = standardize_audio(audio, orig_sr=SR, target_sr=SR)
    return librosa.stft(wav, n_fft=n_fft, hop_length=hop_length)


def compute_istft(
    stft_matrix: np.ndarray,
    hop_length: int = HOP_LENGTH,
    length: int | None = None,
) -> np.ndarray:
    """Ortak ekip ayarlarıyla ters STFT (iSTFT) dönüşümü yapıp ses sinyali üretir."""
    wav = librosa.istft(stft_matrix, hop_length=hop_length, length=length)
    return np.asarray(wav, dtype=np.float32)


def save_audio(audio_dict, filepath: str) -> None:
    """Ses verisini standartlaştırılmış 16 kHz mono .wav olarak kaydeder."""
    if audio_dict.get("bytes") is not None:
        data, sr = sf.read(io.BytesIO(audio_dict["bytes"]), dtype="float32")
    elif audio_dict.get("array") is not None:
        data, sr = audio_dict["array"], int(audio_dict["sampling_rate"])
    else:
        data, sr = sf.read(audio_dict["path"], dtype="float32")
    wav = standardize_audio(data, orig_sr=sr, target_sr=SR)
    sf.write(filepath, wav, SR)


def prepare_dirs(base_dir: str = BASE_DIR) -> None:
    for split in ["train", "val", "test"]:
        for sub in ["clean", "noisy"]:
            os.makedirs(os.path.join(base_dir, split, sub), exist_ok=True)


def download_subset(
    train_count: int = TRAIN_COUNT,
    val_count: int = VAL_COUNT,
    test_count: int = TEST_COUNT,
    base_dir: str = BASE_DIR,
) -> None:
    """VoiceBank-DEMAND (16 kHz) alt kümesini streaming modunda indirir."""
    from datasets import Audio, load_dataset

    prepare_dirs(base_dir)
    print("Hugging Face'ten VoiceBank-DEMAND (16 kHz) bağlantısı kuruluyor...")

    train_stream = (
        load_dataset("JacobLinCool/VoiceBank-DEMAND-16k", split="train", streaming=True)
        .cast_column("clean", Audio(decode=False))
        .cast_column("noisy", Audio(decode=False))
    )

    print(f"Eğitim ({train_count}) ve Doğrulama ({val_count}) sesleri indiriliyor...")
    for idx, sample in enumerate(train_stream):
        if idx < train_count:
            split = "train"
        elif idx < train_count + val_count:
            split = "val"
        else:
            break

        file_id = sample["id"]
        save_audio(sample["clean"], os.path.join(base_dir, split, "clean", f"{file_id}.wav"))
        save_audio(sample["noisy"], os.path.join(base_dir, split, "noisy", f"{file_id}.wav"))

        if (idx + 1) % 100 == 0:
            print(f"  -> {idx + 1} / {train_count + val_count} tamamlandı.")

    test_stream = (
        load_dataset("JacobLinCool/VoiceBank-DEMAND-16k", split="test", streaming=True)
        .cast_column("clean", Audio(decode=False))
        .cast_column("noisy", Audio(decode=False))
    )

    print(f"Test ({test_count}) sesleri indiriliyor...")
    for idx, sample in enumerate(test_stream):
        if idx >= test_count:
            break

        file_id = sample["id"]
        save_audio(sample["clean"], os.path.join(base_dir, "test", "clean", f"{file_id}.wav"))
        save_audio(sample["noisy"], os.path.join(base_dir, "test", "noisy", f"{file_id}.wav"))

    print(f"İşlem bitti! Tüm ses dosyaları {base_dir}/ klasörüne kaydedildi.")


if __name__ == "__main__":
    download_subset()
