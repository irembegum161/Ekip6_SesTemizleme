import argparse
import numpy as np
import soundfile as sf
from scipy.signal import stft, istft
from audio_utils import read_audio, SR, N_FFT, HOP


def transform(audio):
    return stft(audio, fs=SR, nperseg=N_FFT, noverlap=N_FFT-HOP)


def noise_power(spec):
    # Heuristic: estimate noise from the lowest-energy 20% of frames.
    power = np.abs(spec) ** 2
    count = max(1, int(power.shape[1] * .2))
    indices = np.argsort(power.mean(axis=0))[:count]
    return power[:, indices].mean(axis=1, keepdims=True)


def spectral_subtraction(audio, alpha=1.5):
    _, _, spec = transform(audio)
    power = np.abs(spec) ** 2
    cleaned = np.maximum(power - alpha * noise_power(spec), .02 * power)
    gain = np.sqrt(cleaned / (power + 1e-12))
    _, result = istft(spec * gain, fs=SR, nperseg=N_FFT, noverlap=N_FFT-HOP)
    return result[:len(audio)].astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args()
    sf.write(args.output, spectral_subtraction(read_audio(args.input)), SR)
    print("Kaydedildi:", args.output)


if __name__ == "__main__":
    main()
