"""Klasik yöntemler ve U-Net modelini sayısal ve görsel olarak karşılaştıran analiz modülü.

Kullanım örnekleri:
    python src/evaluate.py                     # data/test/ (veya Hugging Face) üzerinde tam analiz
    python src/evaluate.py --self-test         # Yapay test sesleriyle hızlı doğrulama ve grafik testi
"""

from __future__ import annotations

import argparse
import csv
import glob
import io
import os
import sys
import urllib.request
import zipfile
from collections import defaultdict
from typing import Callable

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Hem `python src/evaluate.py` hem de `import src.evaluate` şeklinde çalışabilmesi için yol ayarı
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_SRC_DIR)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

try:
    from .metrics import (
        DEFAULT_SR,
        PESQ_AVAILABLE,
        calculate_snr,
        evaluate_pair,
        to_mono_float32,
    )
    from .withWiener2 import HOP_LENGTH, N_FFT, SR, spectral_subtraction, wiener_filter
except ImportError:
    from metrics import (
        DEFAULT_SR,
        PESQ_AVAILABLE,
        calculate_snr,
        evaluate_pair,
        to_mono_float32,
    )
    from withWiener2 import HOP_LENGTH, N_FFT, SR, spectral_subtraction, wiener_filter

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    nn = None
    TORCH_AVAILABLE = False

VOICEBANK_LOGFILES_URL = (
    "https://datashare.ed.ac.uk/bitstream/handle/10283/2791/logfiles.zip"
)

_DEFAULT_MODEL_CANDIDATES = (
    "better_unet.pth",
    os.path.join("models", "better_unet.pth"),
    "unet_model.pth",
    os.path.join("models", "unet_model.pth"),
)

_DEFAULT_LOG_CANDIDATES = (
    os.path.join("data", "log_testset.txt"),
    os.path.join("data", "test", "log_testset.txt"),
    os.path.join("logfiles", "log_testset.txt"),
    "log_testset.txt",
)

# Grafiklerde tüm yöntemler için tutarlı ve ayırt edici renk paleti
_METHOD_COLORS = {
    "Gürültülü (Orijinal)": "#7f8c8d",
    "Spectral Subtraction": "#2b6cb0",
    "Wiener Filtresi": "#2f855a",
    "U-Net (Yapay Zeka)": "#dd6b20",
    "U-Net [Test Simülasyonu]": "#d69e2e",
}
_FALLBACK_COLORS = ["#805ad5", "#c53030", "#319795", "#4a5568"]


# ---------------------------------------------------------------------------
# 1. Güvenli Yapay Zeka (BetterUNet) Yükleyici (codes.py eğitimini tetiklemez)
# ---------------------------------------------------------------------------
if TORCH_AVAILABLE:

    class BetterUNet(nn.Module):
        """codes.py içindeki BetterUNet mimarisinin eğitimden ayrılmış birebir kopyası."""

        def __init__(self):
            super().__init__()
            self.enc1 = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.Conv2d(32, 32, 3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
            )
            self.pool1 = nn.MaxPool2d(2)
            self.enc2 = nn.Sequential(
                nn.Conv2d(32, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.Conv2d(64, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
            )
            self.pool2 = nn.MaxPool2d(2)
            self.bottleneck = nn.Sequential(
                nn.Conv2d(64, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
            )
            self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
            self.dec2 = nn.Sequential(
                nn.Conv2d(128, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
            )
            self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
            self.dec1 = nn.Sequential(
                nn.Conv2d(64, 32, 3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
            )
            self.out = nn.Sequential(nn.Conv2d(32, 1, 1), nn.Sigmoid())

        def forward(self, x):
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool1(e1))
            b = self.bottleneck(self.pool2(e2))
            d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
            return self.out(d1)


def load_ai_denoiser(model_path: str | None = None) -> tuple[Callable | None, str]:
    """Eğitilmiş U-Net modelini tek sefer belleğe yükler ve temizleme fonksiyonu döndürür.

    Returns:
        (denoise_fn, bilgi_mesajı): Başarılıysa (fonksiyon, model_dosya_yolu),
        değilse (None, anlaşılır_sebep).
    """
    if not TORCH_AVAILABLE:
        return None, "PyTorch kurulu değil"

    candidates = (model_path,) if model_path else _DEFAULT_MODEL_CANDIDATES
    found_path = None
    for cand in candidates:
        if not cand:
            continue
        if os.path.isfile(cand):
            found_path = cand
            break
        rel_to_root = os.path.join(_ROOT_DIR, cand)
        if os.path.isfile(rel_to_root):
            found_path = rel_to_root
            break

    if found_path is None:
        return None, "Ağırlık dosyası (better_unet.pth) bulunamadı"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    window = torch.hann_window(N_FFT)
    model = BetterUNet().to(device)
    try:
        state_dict = torch.load(found_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(found_path, map_location=device)
    except Exception as exc:
        return None, f"Model dosyası okunamadı: {exc}"

    try:
        model.load_state_dict(state_dict)
    except Exception as exc:
        return None, f"Model ağırlıkları BetterUNet ile uyuşmadı: {exc}"
    model.eval()

    def ai_denoise(audio, sr: int = SR) -> np.ndarray:
        wav_np = to_mono_float32(audio)
        orig_len = len(wav_np)
        wav = torch.tensor(wav_np, dtype=torch.float32)
        stft = torch.stft(wav, N_FFT, HOP_LENGTH, window=window, return_complex=True)
        mag, phase = stft.abs(), stft.angle()
        mag_log = torch.log1p(mag[:-1, :])
        time_steps = mag_log.shape[1]
        pad_t = (4 - time_steps % 4) % 4
        if pad_t > 0:
            mag_log = torch.nn.functional.pad(mag_log, (0, pad_t))
        with torch.no_grad():
            mask = (
                model(mag_log.unsqueeze(0).unsqueeze(0).to(device))
                .squeeze(0)
                .squeeze(0)
                .cpu()
            )
        if pad_t > 0:
            mask = mask[:, :time_steps]
        clean_mag = mag.clone()
        clean_mag[:-1, :] = torch.expm1(torch.log1p(mag[:-1, :]) * mask)
        restored = torch.istft(
            torch.polar(clean_mag, phase),
            N_FFT,
            HOP_LENGTH,
            window=window,
            length=orig_len,
        )
        return restored.numpy().astype(np.float32, copy=False)

    return ai_denoise, found_path


# ---------------------------------------------------------------------------
# 2. Gürültü Türü Etiketleri (log_testset.txt) Okuma ve Türkçe Kategori Eşleme
# ---------------------------------------------------------------------------
def map_noise_category(raw_noise: str) -> str:
    """DEMAND gürültü kodunu sunuma uygun Türkçe kategori adına çevirir."""
    key = (raw_noise or "").strip().lower()
    if key in {"cafe", "scafe", "pcafeter", "presto", "resto"} or "cafe" in key or "resto" in key:
        return "Kafe / Restoran"
    if (
        key in {"bus", "tbus", "car", "tcar", "traffic", "straffic", "metro", "tmetro", "station", "pstation"}
        or any(tok in key for tok in ("bus", "car", "traffic", "metro", "station"))
    ):
        return "Trafik / Otobüs"
    if (
        key in {"psquare", "spsquare", "field", "nfield", "park", "npark", "river", "nriver"}
        or any(tok in key for tok in ("square", "field", "park", "river", "wind"))
    ):
        return "Açık Alan / Rüzgâr"
    if key in {"office", "ooffice", "omeeting", "ohallway"} or any(
        tok in key for tok in ("office", "meeting", "hallway")
    ):
        return "Ofis Ortamı"
    if key in {"living", "dliving", "kitchen", "dkitchen", "washing", "dwashing"} or any(
        tok in key for tok in ("living", "kitchen", "washing")
    ):
        return "Ev / Makine"
    return raw_noise.strip() or "Bilinmeyen"


def _parse_log_testset_text(text: str) -> dict[str, dict]:
    metadata: dict[str, dict] = {}
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        file_id = os.path.splitext(os.path.basename(parts[0]))[0]
        raw_noise = parts[1]
        target_snr = None
        if len(parts) >= 3:
            try:
                target_snr = float(parts[2])
            except ValueError:
                target_snr = None
        metadata[file_id] = {
            "raw_noise": raw_noise,
            "category": map_noise_category(raw_noise),
            "target_snr": target_snr,
        }
    return metadata


def load_noise_metadata(
    log_path: str | None = None,
    cache_dir: str = "data",
    auto_download: bool = True,
) -> dict[str, dict]:
    """log_testset.txt dosyasını yerelden okur; yoksa resmi arşivden indirmeyi dener."""
    candidates = [log_path] if log_path else []
    candidates.extend(_DEFAULT_LOG_CANDIDATES)
    candidates.append(os.path.join(cache_dir, "log_testset.txt"))

    for cand in candidates:
        if not cand:
            continue
        for path in (cand, os.path.join(_ROOT_DIR, cand)):
            if os.path.isfile(path):
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    parsed = _parse_log_testset_text(f.read())
                if parsed:
                    return parsed

    if not auto_download:
        return {}

    try:
        req = urllib.request.Request(
            VOICEBANK_LOGFILES_URL, headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            zip_bytes = resp.read()
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            target_name = next(
                (n for n in zf.namelist() if os.path.basename(n).lower() == "log_testset.txt"),
                None,
            )
            if not target_name:
                return {}
            text = zf.read(target_name).decode("utf-8", errors="ignore")
        parsed = _parse_log_testset_text(text)
        if parsed:
            os.makedirs(cache_dir, exist_ok=True)
            cache_path = os.path.join(cache_dir, "log_testset.txt")
            with open(cache_path, "w", encoding="utf-8") as f:
                f.write(text)
            print(f"[Bilgi] log_testset.txt indirildi ve önbelleğe alındı: {cache_path}")
        return parsed
    except Exception as exc:
        print(f"[Uyarı] log_testset.txt otomatik indirilemedi ({exc}). SNR seviye grupları kullanılacak.")
        return {}


def _snr_level_bucket(noisy_snr_db: float) -> str:
    if noisy_snr_db < 5.0:
        return "Yoğun Gürültü (<5 dB)"
    if noisy_snr_db <= 12.0:
        return "Orta Gürültü (5-12 dB)"
    return "Hafif Gürültü (>12 dB)"


# ---------------------------------------------------------------------------
# 3. Test Verisi Yükleyici (Önce Yerel Klasör, Yoksa Hugging Face)
# ---------------------------------------------------------------------------
def iter_test_samples(data_dir: str = "data", limit: int = 100) -> list[dict]:
    """Test ses çiftlerini (id, clean, noisy, sr) listesi olarak yükler."""
    clean_dir = os.path.join(data_dir, "test", "clean")
    noisy_dir = os.path.join(data_dir, "test", "noisy")
    samples: list[dict] = []

    if os.path.isdir(clean_dir) and os.path.isdir(noisy_dir):
        clean_files = sorted(glob.glob(os.path.join(clean_dir, "*.wav")))
        for c_path in clean_files:
            filename = os.path.basename(c_path)
            n_path = os.path.join(noisy_dir, filename)
            if not os.path.isfile(n_path):
                continue
            file_id = os.path.splitext(filename)[0]
            clean_wav, _ = librosa.load(c_path, sr=SR, mono=True)
            noisy_wav, _ = librosa.load(n_path, sr=SR, mono=True)
            samples.append(
                {
                    "id": file_id,
                    "clean": clean_wav.astype(np.float32),
                    "noisy": noisy_wav.astype(np.float32),
                    "sr": SR,
                }
            )
            if limit and len(samples) >= limit:
                break
        if samples:
            return samples

    # Yerelde data/test/ yoksa Hugging Face üzerinden doğrudan oku (Colab senaryosu)
    try:
        from datasets import Audio, load_dataset
        import soundfile as sf
    except ImportError:
        return []

    print(f"[Bilgi] Yerel test klasörü bulunamadı; Hugging Face'ten test[:{limit}] yükleniyor...")
    ds = (
        load_dataset("JacobLinCool/VoiceBank-DEMAND-16k", split=f"test[:{limit}]")
        .cast_column("clean", Audio(decode=False))
        .cast_column("noisy", Audio(decode=False))
    )

    def _decode_audio_item(audio_dict: dict) -> tuple[np.ndarray, int]:
        if audio_dict.get("bytes") is not None:
            data, item_sr = sf.read(io.BytesIO(audio_dict["bytes"]), dtype="float32")
            return to_mono_float32(data), int(item_sr)
        if audio_dict.get("array") is not None:
            return to_mono_float32(audio_dict["array"]), int(audio_dict.get("sampling_rate", SR))
        if audio_dict.get("path") and os.path.isfile(audio_dict["path"]):
            data, item_sr = sf.read(audio_dict["path"], dtype="float32")
            return to_mono_float32(data), int(item_sr)
        raise ValueError("Ses verisi okunamadı (bytes/array/path eksik).")

    for idx, item in enumerate(ds):
        file_id = str(item.get("id", f"sample_{idx:03d}"))
        clean_wav, c_sr = _decode_audio_item(item["clean"])
        noisy_wav, n_sr = _decode_audio_item(item["noisy"])
        if c_sr != SR:
            clean_wav = librosa.resample(clean_wav, orig_sr=c_sr, target_sr=SR)
        if n_sr != SR:
            noisy_wav = librosa.resample(noisy_wav, orig_sr=n_sr, target_sr=SR)
        samples.append(
            {
                "id": file_id,
                "clean": clean_wav.astype(np.float32),
                "noisy": noisy_wav.astype(np.float32),
                "sr": SR,
            }
        )
    return samples


# ---------------------------------------------------------------------------
# 4. CSV Raporlama ve Sunumluk Grafik Çizimi
# ---------------------------------------------------------------------------
def _safe_mean(values: list[float | None]) -> float | None:
    valid = [v for v in values if v is not None and not np.isnan(v) and not np.isinf(v)]
    if not valid:
        return None
    return float(np.mean(valid))


def _color_for(label: str, idx: int) -> str:
    return _METHOD_COLORS.get(label, _FALLBACK_COLORS[idx % len(_FALLBACK_COLORS)])


def _annotate_bars(ax, bars, fmt: str) -> None:
    for bar in bars:
        height = bar.get_height()
        if np.isnan(height):
            continue
        va = "bottom" if height >= 0 else "top"
        offset = 3 if height >= 0 else -3
        ax.annotate(
            format(height, fmt),
            xy=(bar.get_x() + bar.get_width() / 2.0, height),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=8.5,
            fontweight="bold",
            color="#2d3748",
        )


def _apply_bar_headroom(ax, values: list[float], pad_ratio: float = 0.24) -> None:
    if not values:
        return
    vmin = min(values)
    vmax = max(values)
    span = max(abs(vmax - vmin), abs(vmax), abs(vmin), 0.1)
    low = vmin - span * pad_ratio if vmin < 0 else 0.0
    high = vmax + span * pad_ratio if vmax > 0 else span * 0.15
    if high <= low:
        high = low + 1.0
    ax.set_ylim(low, high)


def plot_overall_comparison(summary_rows: list[dict], out_path: str) -> str:
    """Tüm yöntemlerin ortalama SNR, ΔSNR, STOI (ve varsa PESQ) karşılaştırma grafiği."""
    methods = [r["method"] for r in summary_rows]
    colors = [_color_for(m, i) for i, m in enumerate(methods)]
    has_pesq = any(r["pesq"] is not None for r in summary_rows)

    panels = [
        ("snr_db", "Ortalama SNR (dB)\n(Yüksek = Daha Az Gürültü)", ".2f"),
        ("snr_improvement_db", "SNR İyileşmesi — ΔSNR (dB)\n(Orijinale Göre Artış)", "+.2f"),
        ("stoi", "STOI Anlaşılırlık (0 - 1)\n(1'e Yakın = Daha Anlaşılır)", ".3f"),
    ]
    if has_pesq:
        panels.append(("pesq", "PESQ Kalite (-0.5 - 4.5)\n(İnsan Kulağı Algısı)", ".2f"))

    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 5.0))
    if len(panels) == 1:
        axes = [axes]

    x = np.arange(len(methods))
    for ax, (key, title, fmt) in zip(axes, panels):
        vals = [r[key] if r[key] is not None else 0.0 for r in summary_rows]
        bars = ax.bar(x, vals, color=colors, width=0.62, edgecolor="#2d3748", linewidth=0.6)
        _apply_bar_headroom(ax, vals, pad_ratio=0.26)
        _annotate_bars(ax, bars, fmt)
        ax.axhline(0, color="#4a5568", linewidth=0.8, alpha=0.6)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=12)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=18, ha="right", fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Ses Temizleme Yöntemlerinin Genel Performans Karşılaştırması",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def plot_noise_type_comparison(
    breakdown_rows: list[dict],
    methods: list[str],
    out_path: str,
    group_label: str = "Gürültü Türü",
) -> str:
    """Gürültü türlerine göre yöntemlerin ΔSNR ve STOI kırılım grafiği."""
    categories = list(dict.fromkeys(r["noise_group"] for r in breakdown_rows))
    lookup = {(r["noise_group"], r["method"]): r for r in breakdown_rows}
    # ΔSNR grafiğinde orijinal (0 dB artış) sütunu anlamsız olacağı için iyileştirme yöntemlerini göster
    delta_methods = [m for m in methods if m != "Gürültülü (Orijinal)"] or methods

    fig, axes = plt.subplots(2, 1, figsize=(max(9.5, 2.0 * len(categories)), 8.8))

    # Üst panel: ΔSNR (dB)
    ax_snr = axes[0]
    x = np.arange(len(categories))
    width_d = min(0.75 / max(len(delta_methods), 1), 0.25)
    all_delta_vals: list[float] = []
    for i, method in enumerate(delta_methods):
        offset = (i - (len(delta_methods) - 1) / 2.0) * width_d
        vals = [
            lookup.get((cat, method), {}).get("snr_improvement_db") or 0.0
            for cat in categories
        ]
        all_delta_vals.extend(vals)
        bars = ax_snr.bar(
            x + offset,
            vals,
            width=width_d * 0.94,
            label=method,
            color=_color_for(method, i),
            edgecolor="#2d3748",
            linewidth=0.5,
        )
        _annotate_bars(ax_snr, bars, "+.1f")

    _apply_bar_headroom(ax_snr, all_delta_vals, pad_ratio=0.28)
    ax_snr.axhline(0, color="#4a5568", linewidth=0.8)
    ax_snr.set_title(
        f"{group_label} Bazında SNR İyileşmesi (ΔSNR, dB)",
        fontsize=12,
        fontweight="bold",
        pad=28,
    )
    ax_snr.set_xticks(x)
    ax_snr.set_xticklabels(categories, fontsize=9.5)
    ax_snr.set_ylabel("ΔSNR (dB)", fontsize=10)
    ax_snr.grid(axis="y", linestyle="--", alpha=0.35)
    ax_snr.spines["top"].set_visible(False)
    ax_snr.spines["right"].set_visible(False)
    ax_snr.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=min(len(delta_methods), 4), frameon=False, fontsize=9)

    # Alt panel: STOI (0 - 1)
    ax_stoi = axes[1]
    width_s = min(0.80 / max(len(methods), 1), 0.21)
    all_stoi_vals: list[float] = []
    for i, method in enumerate(methods):
        offset = (i - (len(methods) - 1) / 2.0) * width_s
        vals = [
            lookup.get((cat, method), {}).get("stoi") or 0.0
            for cat in categories
        ]
        all_stoi_vals.extend(vals)
        bars = ax_stoi.bar(
            x + offset,
            vals,
            width=width_s * 0.94,
            label=method,
            color=_color_for(method, i),
            edgecolor="#2d3748",
            linewidth=0.5,
        )
        _annotate_bars(ax_stoi, bars, ".2f")

    max_s = max(all_stoi_vals) if all_stoi_vals else 1.0
    ax_stoi.set_ylim(0.0, min(1.18, max(0.3, max_s * 1.24)))
    ax_stoi.set_title(
        f"{group_label} Bazında Konuşma Anlaşılırlığı (STOI, 0 - 1)",
        fontsize=12,
        fontweight="bold",
        pad=28,
    )
    ax_stoi.set_xticks(x)
    ax_stoi.set_xticklabels(categories, fontsize=9.5)
    ax_stoi.set_ylabel("STOI", fontsize=10)
    ax_stoi.grid(axis="y", linestyle="--", alpha=0.35)
    ax_stoi.spines["top"].set_visible(False)
    ax_stoi.spines["right"].set_visible(False)
    ax_stoi.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=min(len(methods), 4), frameon=False, fontsize=9)

    fig.suptitle(
        f"{group_label} Kırılımına Göre Yöntemlerin Başarısı",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout(h_pad=3.2)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def _write_csv(path: str, fieldnames: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            clean_row = {}
            for key in fieldnames:
                val = row.get(key)
                if isinstance(val, float):
                    clean_row[key] = round(val, 4)
                else:
                    clean_row[key] = "" if val is None else val
            writer.writerow(clean_row)


# ---------------------------------------------------------------------------
# 5. Ana Değerlendirme Akışı
# ---------------------------------------------------------------------------
def _make_mock_ai_denoiser():
    """Sadece --self-test / ağırlıksız doğrulama için açıkça etiketlenmiş simülasyon."""

    def mock_denoise(audio, sr: int = SR) -> np.ndarray:
        return wiener_filter(audio, sr=sr, over_sub=1.35, floor=0.06).astype(np.float32)

    return mock_denoise


def _print_summary_table(summary_rows: list[dict]) -> None:
    print("\n" + "=" * 78)
    print(f"{'Yöntem':<28} | {'SNR (dB)':>9} | {'ΔSNR (dB)':>10} | {'STOI':>7} | {'PESQ':>7}")
    print("-" * 78)
    for row in summary_rows:
        pesq_str = f"{row['pesq']:>7.3f}" if row["pesq"] is not None else f"{'N/A':>7}"
        stoi_str = f"{row['stoi']:>7.4f}" if row["stoi"] is not None else f"{'N/A':>7}"
        print(
            f"{row['method']:<28} | {row['snr_db']:>9.2f} | "
            f"{row['snr_improvement_db']:>+10.2f} | {stoi_str} | {pesq_str}"
        )
    print("=" * 78)


def evaluate_samples(
    samples: list[dict],
    noise_metadata: dict[str, dict],
    output_dir: str = "results",
    classic_dir: str = "classic_outputs",
    model_path: str | None = None,
    allow_mock_ai: bool = False,
) -> dict:
    """Verilen test örnekleri üzerinde tüm yöntemleri skorlar, CSV ve PNG raporları üretir."""
    if not samples:
        raise ValueError("Değerlendirilecek test sesi bulunamadı.")

    os.makedirs(output_dir, exist_ok=True)
    ai_fn, ai_info = load_ai_denoiser(model_path=model_path)
    if ai_fn is not None:
        print(f"[Bilgi] Gerçek U-Net modeli yüklendi: {ai_info}")
        ai_label = "U-Net (Yapay Zeka)"
    elif allow_mock_ai:
        print(f"[Uyarı] {ai_info}. Simülasyon modu açık: '{'U-Net [Test Simülasyonu]'}' kullanılacak.")
        ai_fn = _make_mock_ai_denoiser()
        ai_label = "U-Net [Test Simülasyonu]"
    else:
        print(f"[Uyarı] {ai_info}. Bu çalıştırmada yalnızca klasik yöntemler kıyaslanacak.")
        ai_label = None

    if not PESQ_AVAILABLE:
        print("[Bilgi] `pesq` paketi kurulu değil; PESQ sütunu N/A olarak geçilecek (Colab'da otomatik hesaplanır).")

    methods = ["Gürültülü (Orijinal)", "Spectral Subtraction", "Wiener Filtresi"]
    if ai_fn is not None and ai_label is not None:
        methods.append(ai_label)

    has_real_noise_labels = any(s["id"] in noise_metadata for s in samples)
    group_label = "Gürültü Türü" if has_real_noise_labels else "Giriş Gürültü Seviyesi"

    per_file_rows: list[dict] = []
    by_method: dict[str, list[dict]] = defaultdict(list)
    by_group_method: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for idx, sample in enumerate(samples, 1):
        file_id = sample["id"]
        clean = to_mono_float32(sample["clean"])
        noisy = to_mono_float32(sample["noisy"])
        sr = int(sample.get("sr", SR))

        if file_id in noise_metadata:
            noise_group = noise_metadata[file_id]["category"]
        else:
            noise_group = _snr_level_bucket(calculate_snr(clean, noisy))

        # Klasik çıktılar klasörde hazırsa doğrudan oku; yoksa anında hesapla
        ss_path = os.path.join(classic_dir, "spectral_subtraction", f"{file_id}.wav")
        if os.path.isfile(ss_path):
            ss_wav, _ = librosa.load(ss_path, sr=sr, mono=True)
        else:
            ss_wav = spectral_subtraction(noisy, sr=sr)

        w_path = os.path.join(classic_dir, "wiener", f"{file_id}.wav")
        if os.path.isfile(w_path):
            w_wav, _ = librosa.load(w_path, sr=sr, mono=True)
        else:
            w_wav = wiener_filter(noisy, sr=sr)

        outputs = {
            "Gürültülü (Orijinal)": noisy,
            "Spectral Subtraction": ss_wav,
            "Wiener Filtresi": w_wav,
        }
        if ai_fn is not None and ai_label is not None:
            outputs[ai_label] = ai_fn(noisy, sr=sr)

        for method in methods:
            scores = evaluate_pair(clean, outputs[method], sr=sr, noisy=noisy)
            row = {
                "file_id": file_id,
                "noise_group": noise_group,
                "method": method,
                "snr_db": scores["snr_db"],
                "snr_improvement_db": scores["snr_improvement_db"],
                "stoi": scores["stoi"],
                "pesq": scores["pesq"],
            }
            per_file_rows.append(row)
            by_method[method].append(row)
            by_group_method[(noise_group, method)].append(row)

        if idx % 20 == 0 or idx == len(samples):
            print(f"  -> {idx} / {len(samples)} ses dosyası değerlendirildi.")

    summary_rows: list[dict] = []
    for method in methods:
        items = by_method[method]
        summary_rows.append(
            {
                "method": method,
                "count": len(items),
                "snr_db": _safe_mean([r["snr_db"] for r in items]),
                "snr_improvement_db": _safe_mean([r["snr_improvement_db"] for r in items]),
                "stoi": _safe_mean([r["stoi"] for r in items]),
                "pesq": _safe_mean([r["pesq"] for r in items]),
            }
        )

    noise_groups = list(dict.fromkeys(r["noise_group"] for r in per_file_rows))
    breakdown_rows: list[dict] = []
    for ng in noise_groups:
        for method in methods:
            items = by_group_method.get((ng, method), [])
            if not items:
                continue
            breakdown_rows.append(
                {
                    "noise_group": ng,
                    "method": method,
                    "count": len(items),
                    "snr_db": _safe_mean([r["snr_db"] for r in items]),
                    "snr_improvement_db": _safe_mean([r["snr_improvement_db"] for r in items]),
                    "stoi": _safe_mean([r["stoi"] for r in items]),
                    "pesq": _safe_mean([r["pesq"] for r in items]),
                }
            )

    summary_csv = os.path.join(output_dir, "summary_table.csv")
    breakdown_csv = os.path.join(output_dir, "noise_breakdown.csv")
    per_file_csv = os.path.join(output_dir, "per_file_scores.csv")

    _write_csv(
        summary_csv,
        ["method", "count", "snr_db", "snr_improvement_db", "stoi", "pesq"],
        summary_rows,
    )
    _write_csv(
        breakdown_csv,
        ["noise_group", "method", "count", "snr_db", "snr_improvement_db", "stoi", "pesq"],
        breakdown_rows,
    )
    _write_csv(
        per_file_csv,
        ["file_id", "noise_group", "method", "snr_db", "snr_improvement_db", "stoi", "pesq"],
        per_file_rows,
    )

    overall_png = plot_overall_comparison(
        summary_rows, os.path.join(output_dir, "overall_comparison.png")
    )
    noise_png = plot_noise_type_comparison(
        breakdown_rows,
        methods,
        os.path.join(output_dir, "noise_type_comparison.png"),
        group_label=group_label,
    )

    _print_summary_table(summary_rows)
    print(f"[Tamam] Tablolar ve grafikler kaydedildi: {output_dir}/")
    return {
        "summary_rows": summary_rows,
        "breakdown_rows": breakdown_rows,
        "per_file_rows": per_file_rows,
        "group_label": group_label,
        "files": {
            "summary_csv": summary_csv,
            "breakdown_csv": breakdown_csv,
            "per_file_csv": per_file_csv,
            "overall_png": overall_png,
            "noise_png": noise_png,
        },
    }


def run_evaluation(
    data_dir: str = "data",
    classic_dir: str = "classic_outputs",
    output_dir: str = "results",
    model_path: str | None = None,
    log_path: str | None = None,
    limit: int = 100,
    allow_mock_ai: bool = False,
) -> dict:
    """Gerçek veri seti üzerinde tam karşılaştırma analizini başlatır."""
    samples = iter_test_samples(data_dir=data_dir, limit=limit)
    if not samples:
        raise RuntimeError(
            "Test sesleri bulunamadı. Önce `python src/preprocess.py` çalıştırın veya Colab'da `datasets` paketini kullanın."
        )
    metadata = load_noise_metadata(log_path=log_path, cache_dir=data_dir)
    return evaluate_samples(
        samples=samples,
        noise_metadata=metadata,
        output_dir=output_dir,
        classic_dir=classic_dir,
        model_path=model_path,
        allow_mock_ai=allow_mock_ai,
    )


# ---------------------------------------------------------------------------
# 6. Dahili Öz-Test Modu (--self-test): Yapay Seslerle Uçtan Uca Doğrulama
# ---------------------------------------------------------------------------
def _synthesize_clean_speech(rng: np.random.Generator, duration: float = 2.0, sr: int = SR) -> np.ndarray:
    """İnsan konuşmasını taklit eden hece zarflı, harmonik test sinyali üretir."""
    t = np.linspace(0.0, duration, int(duration * sr), endpoint=False)
    f0 = rng.uniform(115.0, 215.0)
    signal = np.zeros_like(t)
    for k in range(1, 9):
        signal += (1.0 / k) * np.sin(2.0 * np.pi * k * f0 * (1.0 + 0.015 * np.sin(2.0 * np.pi * 2.5 * t)) * t)
    # Konuşma hece duraklamaları (sessiz başlangıç + 4 hece darbesi)
    env = np.zeros_like(t)
    for center, width in [(0.45, 0.11), (0.85, 0.14), (1.30, 0.12), (1.68, 0.10)]:
        env += np.exp(-0.5 * ((t - center) / width) ** 2)
    env = np.clip(env, 0.0, 1.0)
    out = signal * env
    out = out / (np.max(np.abs(out)) + 1e-8) * 0.65
    return out.astype(np.float32)


def _synthesize_noise(rng: np.random.Generator, raw_code: str, length: int, sr: int = SR) -> np.ndarray:
    t = np.arange(length) / sr
    white = rng.standard_normal(length).astype(np.float32)
    if raw_code == "SCAFE":
        # Durağan olmayan konuşma uğultusu + dalgalı arka plan
        mod = 0.55 + 0.45 * np.abs(np.sin(2.0 * np.pi * 3.1 * t))
        noise = np.convolve(white, np.ones(11) / 11.0, mode="same") * mod
    elif raw_code == "TBUS":
        # Düşük frekanslı motor titreşimi + yol sesi
        engine = 0.65 * np.sin(2.0 * np.pi * 88.0 * t) + 0.35 * np.sin(2.0 * np.pi * 176.0 * t)
        noise = engine + 0.4 * np.convolve(white, np.ones(17) / 17.0, mode="same")
    elif raw_code == "SPSQUARE":
        # Rüzgâr/açık alan uğultusu
        gust = 0.4 + 0.6 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 1.1 * t))
        noise = np.convolve(white, np.ones(25) / 25.0, mode="same") * gust
    elif raw_code == "OOFFICE":
        # Hafif sabit ofis/klima sesi
        noise = np.convolve(white, np.ones(7) / 7.0, mode="same")
    else:  # DLIVING
        # Ev içi düşük-orta frekanslı cihaz uğultusu
        hum = 0.45 * np.sin(2.0 * np.pi * 120.0 * t)
        noise = hum + 0.55 * np.convolve(white, np.ones(9) / 9.0, mode="same")
    return noise.astype(np.float32)


def _mix_at_snr(clean: np.ndarray, noise: np.ndarray, target_snr_db: float) -> np.ndarray:
    clean_pow = float(np.mean(clean ** 2)) + 1e-12
    noise_pow = float(np.mean(noise ** 2)) + 1e-12
    scale = np.sqrt(clean_pow / (noise_pow * (10.0 ** (target_snr_db / 10.0))))
    mixed = clean + noise * scale
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.99:
        mixed = mixed / peak * 0.95
    return mixed.astype(np.float32)


def run_self_test(output_dir: str = "_self_test_out") -> dict:
    """Gerçek veri setine gerek duymadan tüm analiz hattını test eder."""
    rng = np.random.default_rng(42)
    noise_plan = [
        ("SCAFE", 4.0),
        ("TBUS", 5.0),
        ("SPSQUARE", 4.5),
        ("OOFFICE", 9.0),
        ("DLIVING", 7.0),
    ]
    samples: list[dict] = []
    metadata: dict[str, dict] = {}
    for code, base_snr in noise_plan:
        for rep in range(2):
            file_id = f"selftest_{code.lower()}_{rep + 1}"
            clean = _synthesize_clean_speech(rng, duration=2.0, sr=SR)
            noise = _synthesize_noise(rng, code, len(clean), sr=SR)
            noisy = _mix_at_snr(clean, noise, base_snr + rng.uniform(-1.0, 1.0))
            samples.append({"id": file_id, "clean": clean, "noisy": noisy, "sr": SR})
            metadata[file_id] = {
                "raw_noise": code,
                "category": map_noise_category(code),
                "target_snr": base_snr,
            }

    print("[Öz-Test] 10 yapay test kaydı (5 farklı gürültü ortamı) üretildi. Analiz başlıyor...")
    return evaluate_samples(
        samples=samples,
        noise_metadata=metadata,
        output_dir=output_dir,
        classic_dir="_nonexistent_classic_dir",
        allow_mock_ai=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ses temizleme yöntemlerini sayısal skorlar ve grafiklerle karşılaştır."
    )
    parser.add_argument("--data-dir", default="data", help="Veri klasörü (varsayılan: data)")
    parser.add_argument("--classic-dir", default="classic_outputs", help="Hazır klasik çıktılar klasörü")
    parser.add_argument("--output-dir", default="results", help="Tablo ve grafiklerin kaydedileceği klasör")
    parser.add_argument("--model-path", default=None, help="Eğitilmiş U-Net ağırlık dosyası (.pth)")
    parser.add_argument("--log-path", default=None, help="log_testset.txt dosya yolu (opsiyonel)")
    parser.add_argument("--limit", type=int, default=100, help="Değerlendirilecek maksimum test sayısı")
    parser.add_argument("--allow-mock-ai", action="store_true", help="Model yoksa test simülasyonu kullan")
    parser.add_argument("--self-test", action="store_true", help="Yapay test sesleriyle öz-test çalıştır")
    args = parser.parse_args()

    if args.self_test:
        run_self_test(output_dir=args.output_dir)
    else:
        run_evaluation(
            data_dir=args.data_dir,
            classic_dir=args.classic_dir,
            output_dir=args.output_dir,
            model_path=args.model_path,
            log_path=args.log_path,
            limit=args.limit,
            allow_mock_ai=args.allow_mock_ai,
        )


if __name__ == "__main__":
    main()
