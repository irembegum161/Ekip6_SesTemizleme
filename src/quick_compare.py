import os
import glob
import numpy as np
import librosa
from pystoi import stoi

SR = 16000

def calc_snr(clean, est):
    noise = clean - est
    return 10 * np.log10(np.sum(clean ** 2) / (np.sum(noise ** 2) + 1e-12))

def evaluate_folder(folder_path, clean_dir):
    snr_list, stoi_list = [], []
    clean_files = sorted(glob.glob(os.path.join(clean_dir, "*.wav")))
    for c_path in clean_files:
        name = os.path.basename(c_path)
        e_path = os.path.join(folder_path, name)
        if not os.path.exists(e_path):
            continue
        clean, _ = librosa.load(c_path, sr=SR)
        est, _ = librosa.load(e_path, sr=SR)
        n = min(len(clean), len(est))
        clean, est = clean[:n], est[:n]
        snr_list.append(calc_snr(clean, est))
        stoi_list.append(stoi(clean, est, SR, extended=False))
    return np.mean(snr_list), np.mean(stoi_list)

if __name__ == "__main__":
    clean_dir = os.path.join("data", "test", "clean")
    targets = {
        "Gürültülü (Orijinal)": os.path.join("data", "test", "noisy"),
        "Spectral Subtraction": os.path.join("classic_outputs", "spectral_subtraction"),
        "Wiener (1.0, floor=0.0)": os.path.join("classic_outputs", "wiener"),
        "Wiener 2x (2.0, floor=0.05)": os.path.join("classic_outputs", "wiener_2x"),
    }
    print(f"{'Yöntem':<30} | {'Ort. SNR (dB)':>13} | {'Ort. STOI':>9}")
    print("-" * 60)
    for label, path in targets.items():
        if os.path.isdir(path):
            snr_val, stoi_val = evaluate_folder(path, clean_dir)
            print(f"{label:<30} | {snr_val:>13.2f} | {stoi_val:>9.4f}")

