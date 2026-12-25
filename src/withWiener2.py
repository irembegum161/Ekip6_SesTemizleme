import os
import glob
import numpy as np
import librosa
import soundfile as sf

# Ekibin ortak ses ayarları
SR = 16000
N_FFT = 512
HOP_LENGTH = 128

def _estimate_noise_frames(mag, ratio=0.10):
    """
    Ses kaydındaki enerjisi en düşük çerçeveleri (konuşmanın olmadığı
    veya çok az olduğu anları) bularak gürültü profili tahmin eder.
    """
    frame_energy = np.mean(mag ** 2, axis=0)
    num_noise_frames = max(1, int(mag.shape[1] * ratio))
    lowest_idx = np.argsort(frame_energy)[:num_noise_frames]
    return mag[:, lowest_idx]

def spectral_subtraction(audio, sr=SR, alpha=1.5, beta=0.05):
    """
    Zorunlu klasik yöntem: Spectral Subtraction.
    alpha: Gürültü çıkarma katsayısı (1.0 - 2.0 arası)
    beta:  Taban değeri (sesin tamamen robotikleşmesini önler)
    """
    stft = librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mag = np.abs(stft)
    phase = np.angle(stft)

    noise_frames = _estimate_noise_frames(mag)
    noise_profile = np.mean(noise_frames, axis=1, keepdims=True)

    clean_mag = np.maximum(mag - alpha * noise_profile, beta * mag)

    clean_stft = clean_mag * np.exp(1j * phase)
    clean_audio = librosa.istft(clean_stft, hop_length=HOP_LENGTH, length=len(audio))
    return clean_audio

def wiener_filter(audio, sr=SR, over_sub=1.0, floor=0.0):
    """
    Bonus klasik yöntem: Frekans uzayında Wiener Filtresi.
    over_sub: Gürültü çıkarma katsayısı (1.0 standart, 2.0 daha agresif)
    floor:    Minimum kazanç tabanı (ör. 0.05 sert kesilmeyi yumuşatır)
    """
    stft = librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH)
    mag = np.abs(stft)
    phase = np.angle(stft)

    noise_frames = _estimate_noise_frames(mag)
    noise_power = np.mean(noise_frames ** 2, axis=1, keepdims=True)
    signal_power = mag ** 2

    # Wiener kazanç (gain) maskesi: dinamik bastırma + taban değer
    gain = np.maximum(signal_power - over_sub * noise_power, 0.0) / (signal_power + 1e-8)
    gain = np.maximum(gain, floor)
    clean_mag = mag * gain

    clean_stft = clean_mag * np.exp(1j * phase)
    clean_audio = librosa.istft(clean_stft, hop_length=HOP_LENGTH, length=len(audio))
    return clean_audio

def classic_denoise(audio, sr=SR, method="spectral_subtraction"):
    """Gürültülü sesi klasik yöntemle ('spectral_subtraction' veya 'wiener') temizler."""
    if method == "wiener":
        return wiener_filter(audio, sr=sr)
    return spectral_subtraction(audio, sr=sr)

def process_test_set():
    """data/test/noisy içindeki tüm test seslerini üç ayrı ayar ile kaydeder."""
    noisy_files = sorted(glob.glob(os.path.join("data", "test", "noisy", "*.wav")))
    if not noisy_files:
        print("Hata: data/test/noisy içinde .wav dosyası bulunamadı!")
        return

    out_ss = os.path.join("classic_outputs", "spectral_subtraction")
    out_wiener = os.path.join("classic_outputs", "wiener")
    out_wiener_2x = os.path.join("classic_outputs", "wiener_2x")
    os.makedirs(out_ss, exist_ok=True)
    os.makedirs(out_wiener, exist_ok=True)
    os.makedirs(out_wiener_2x, exist_ok=True)

    print(f"{len(noisy_files)} test dosyası klasik yöntemlerle temizleniyor...")
    for idx, filepath in enumerate(noisy_files, 1):
        filename = os.path.basename(filepath)
        audio, _ = librosa.load(filepath, sr=SR)

        # 1. Spectral Subtraction çıktısı
        ss_audio = spectral_subtraction(audio, sr=SR)
        sf.write(os.path.join(out_ss, filename), ss_audio, SR)

        # 2. Wiener Filtresi (Standart: over_sub=1.0, floor=0.0)
        w_audio = wiener_filter(audio, sr=SR)
        sf.write(os.path.join(out_wiener, filename), w_audio, SR)

        # 3. Wiener Filtresi (Deneysel: over_sub=2.0, floor=0.05)
        w2_audio = wiener_filter(audio, sr=SR, over_sub=2.0, floor=0.05)
        sf.write(os.path.join(out_wiener_2x, filename), w2_audio, SR)

        if idx % 25 == 0 or idx == len(noisy_files):
            print(f"  -> {idx} / {len(noisy_files)} tamamlandı.")

    print("Bitti! Çıktılar classic_outputs/ altındaki 3 klasöre kaydedildi.")

if __name__ == "__main__":
    process_test_set()
