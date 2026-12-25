import argparse
import csv
import json
import numpy as np
import torch
from audio_utils import find_pairs, read_audio
from classic import spectral_subtraction
from withWiener2 import wiener_filter
from infer import load_model, denoise


def si_sdr(reference, estimate):
    r = reference.astype(np.float64)
    e = estimate.astype(np.float64)
    r, e = r - r.mean(), e - e.mean()
    target = np.dot(e, r) / (np.dot(r, r) + 1e-12) * r
    return float(10 * np.log10((np.dot(target, target) + 1e-12) /
                              (np.dot(e - target, e - target) + 1e-12)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", required=True, help="Eğitimde kullanılmamış clean/noisy klasörü")
    parser.add_argument("--model", default="models/better_unet.pth")
    parser.add_argument("--labels", help="İsteğe bağlı CSV, sütunlar id,noise_type")
    parser.add_argument("--out", default="results.csv")
    args = parser.parse_args()
    labels = {}
    if args.labels:
        with open(args.labels, encoding="utf-8-sig", newline="") as f:
            labels = {r["id"]: r["noise_type"] for r in csv.DictReader(f)}
    pairs = find_pairs(args.test)
    if not pairs:
        raise ValueError("Test çifti bulunamadı.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.model, device)
    rows = []
    for key, noisy_path, clean_path in pairs:
        noisy, clean = read_audio(noisy_path), read_audio(clean_path)
        n = min(len(noisy), len(clean))
        if n < 512:
            raise ValueError(f"Çok kısa ses: {key}")
        noisy, clean = noisy[:n], clean[:n]
        outputs = {
            "noisy": noisy,
            "spectral": spectral_subtraction(noisy),
            "wiener": wiener_filter(noisy),
            "unet": denoise(noisy, model, device)
        }
        for method, audio in outputs.items():
            rows.append({"id": key, "noise_type": labels.get(key, ""),
                         "method": method, "si_sdr_db": si_sdr(clean, audio)})
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "noise_type", "method", "si_sdr_db"])
        writer.writeheader()
        writer.writerows(rows)
    for method in ["noisy", "spectral", "wiener", "unet"]:
        values = [r["si_sdr_db"] for r in rows if r["method"] == method]
        print(method, "ortalama SI-SDR:", round(float(np.mean(values)), 2), "dB")
    print("Sonuçlar:", args.out)


if __name__ == "__main__":
    main()
