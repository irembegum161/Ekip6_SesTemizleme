import argparse
import numpy as np
import soundfile as sf
from scipy.signal import istft
from audio_utils import read_audio, SR, N_FFT, HOP
from classic import transform, noise_power


def wiener_filter(audio, alpha=1.0):
    _, _, spec = transform(audio)
    power = np.abs(spec) ** 2
    noise = alpha * noise_power(spec)
    gain = np.maximum(1 - noise / (power + 1e-12), .02)
    _, result = istft(spec * gain, fs=SR, nperseg=N_FFT, noverlap=N_FFT-HOP)
    return result[:len(audio)].astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--alpha", type=float, default=1.0)
    args = parser.parse_args()
    sf.write(args.output, wiener_filter(read_audio(args.input), args.alpha), SR)
    print("Kaydedildi:", args.output)


if __name__ == "__main__":
    main()
