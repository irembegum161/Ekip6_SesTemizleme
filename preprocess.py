import argparse
import csv
from pathlib import Path
import zipfile
from audio_utils import find_pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="ZIP dosyası veya açılmış veri klasörü")
    parser.add_argument("--out", default="data")
    args = parser.parse_args()
    source = Path(args.source)
    root = Path(args.out)
    if source.is_file() and source.suffix.lower() == ".zip":
        root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(source) as z:
            for entry in z.infolist():
                if not (root.resolve() / entry.filename).resolve().is_relative_to(root.resolve()):
                    raise ValueError("Geçersiz ZIP yolu")
            z.extractall(root)
    else:
        root = source
    pairs = find_pairs(root)
    if len(pairs) < 2:
        raise ValueError("En az iki eşleşen clean/noisy ses çifti gerekli.")
    manifest = root / "pairs.csv"
    with manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "noisy", "clean"])
        for key, noisy, clean in pairs:
            writer.writerow([key, str(noisy.relative_to(root)), str(clean.relative_to(root))])
    print(f"{len(pairs)} çift bulundu. Liste: {manifest}")


if __name__ == "__main__":
    main()
