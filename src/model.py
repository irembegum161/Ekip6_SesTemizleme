"""Hafif 2D U-Net Ses Temizleme Modeli, Veri Yükleyici ve Eğitim Hattı (Rol 2).

Görev tanımındaki tüm çıktıları tek modülde sunar:
- VoiceBankSpectrogramDataset / create_dataloaders: Eğitim ve doğrulama verilerini
  spektrogram çiftleri olarak modele besleyen PyTorch DataLoader yapısı.
- LightUNet: Spektrogram üzerinde [0, 1] yumuşak gürültü bastırma maskesi tahmin eden
  hafif 3 seviyeli 2D U-Net mimarisi (eski 2 seviyeli BetterUNet ağırlıklarıyla da uyumlu).
- train_unet(): Eğitim ve doğrulama hatalarını izleyip en iyi ağırlığı
  `models/unet_model.pth` olarak kaydeden ve `results/training_loss.png` grafiğini çizen döngü.
- ai_denoise(audio): İçine gürültülü ses verildiğinde eğitilmiş modelle temizlenmiş
  ses döndüren hazır fonksiyon.

Kullanım:
    python src/model.py --epochs 20 --train-count 800 --val-count 100
    python src/model.py --self-test
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
from typing import Callable

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

# Ekibin ortak ses ayarları
SR = 16000
N_FFT = 512
HOP_LENGTH = 128
MAX_LEN = 32000       # 2.0 saniye (16 kHz)
TRAIN_FRAMES = 248    # 8'in tam katı (3 seviyeli pooling/upsampling uyumlu)

DEFAULT_MODEL_PATH = os.path.join("models", "unet_model.pth")
DEFAULT_LOSS_PLOT = os.path.join("results", "training_loss.png")
_MODEL_CANDIDATES = (
    os.path.join("models", "unet_model.pth"),
    "unet_model.pth",
    os.path.join("models", "better_unet.pth"),
    "better_unet.pth",
)

_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DENOISER_CACHE: dict[str, tuple[Callable, str]] = {}

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset

    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    nn = None
    F = None
    DataLoader = object
    Dataset = object
    TORCH_AVAILABLE = False


# ---------------------------------------------------------------------------
# 1. Eğitim / Doğrulama Hata (Loss) Grafiği (PyTorch olmadan da çalışır)
# ---------------------------------------------------------------------------
def save_loss_curve(
    train_losses: list[float],
    val_losses: list[float],
    out_path: str = DEFAULT_LOSS_PLOT,
) -> str:
    """Eğitim ve doğrulama hata (loss) eğrilerini sunuma hazır PNG olarak kaydeder."""
    if not train_losses:
        raise ValueError("Grafik çizmek için en az 1 epoch hatası gerekli.")

    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    epochs = list(range(1, len(train_losses) + 1))
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    ax.plot(epochs, train_losses, marker="o", linewidth=2.0, color="#2b6cb0", label="Eğitim Hatası (Train Loss)")
    if val_losses:
        ax.plot(epochs, val_losses, marker="s", linewidth=2.0, color="#dd6b20", label="Doğrulama Hatası (Val Loss)")
        best_idx = int(np.argmin(val_losses))
        best_epoch = best_idx + 1
        best_val = val_losses[best_idx]
        ax.scatter([best_epoch], [best_val], s=95, zorder=5, color="#c53030", edgecolor="white", linewidth=1.2)
        ax.annotate(
            f"En İyi Model\nEpoch {best_epoch}: {best_val:.4f}",
            xy=(best_epoch, best_val),
            xytext=(0, 18),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#9b2c2c",
            bbox=dict(boxstyle="round,pad=0.25", fc="#fff5f5", ec="#feb2b2", lw=0.8),
        )

    ax.set_title("2D U-Net Eğitim ve Doğrulama Hata (Loss) Grafiği", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("Epoch (Eğitim Turu)", fontsize=10)
    ax.set_ylabel("Hibrit Spektrogram Kaybı (Düşük = Daha İyi)", fontsize=10)
    ax.set_xticks(epochs if len(epochs) <= 20 else epochs[:: max(1, len(epochs) // 10)])
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=9.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# 2. Yardımcı Ses Hazırlama Fonksiyonları
# ---------------------------------------------------------------------------
def _to_mono_float32(audio) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("Boş ses verisi verildi.")
    if arr.ndim == 2:
        arr = np.mean(arr, axis=0 if (arr.shape[0] <= arr.shape[1] and arr.shape[0] <= 8) else 1)
    elif arr.ndim > 2:
        arr = np.reshape(arr, -1)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)


def _decode_hf_audio(audio_dict: dict) -> np.ndarray:
    """Hugging Face datasets Audio(decode=False) sözlüğünü 16 kHz mono diziye çevirir."""
    if audio_dict.get("bytes") is not None:
        wav, sr = sf.read(io.BytesIO(audio_dict["bytes"]), dtype="float32")
    elif audio_dict.get("array") is not None:
        wav, sr = audio_dict["array"], int(audio_dict.get("sampling_rate", SR))
    else:
        wav, sr = sf.read(audio_dict["path"], dtype="float32")
    mono = _to_mono_float32(wav)
    if int(sr) != SR:
        mono = librosa.resample(mono, orig_sr=int(sr), target_sr=SR).astype(np.float32)
    return mono


def find_model_path(model_path: str | None = None) -> str | None:
    """Eğitilmiş U-Net ağırlık dosyasının (.pth) yolunu bulur."""
    candidates = (model_path,) if model_path else _MODEL_CANDIDATES
    for cand in candidates:
        if not cand:
            continue
        if os.path.isfile(cand):
            return cand
        rel_root = os.path.join(_ROOT_DIR, cand)
        if os.path.isfile(rel_root):
            return rel_root
    return None


# ---------------------------------------------------------------------------
# 3. PyTorch Model Mimarileri ve Veri Yükleyici
# ---------------------------------------------------------------------------
if TORCH_AVAILABLE:

    def _conv_block(in_ch: int, out_ch: int, dropout: float = 0.0) -> nn.Sequential:
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(dropout))
        return nn.Sequential(*layers)

    class LightUNet(nn.Module):
        """Spektrogram üzerinde [0, 1] gürültü bastırma maskesi tahmin eden hafif 2D U-Net."""

        def __init__(self, base_ch: int = 24):
            super().__init__()
            c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8
            self.enc1 = _conv_block(1, c1)
            self.pool1 = nn.MaxPool2d(2)
            self.enc2 = _conv_block(c1, c2)
            self.pool2 = nn.MaxPool2d(2)
            self.enc3 = _conv_block(c2, c3)
            self.pool3 = nn.MaxPool2d(2)
            self.bottleneck = _conv_block(c3, c4, dropout=0.10)

            self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
            self.dec3 = _conv_block(c3 * 2, c3)
            self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
            self.dec2 = _conv_block(c2 * 2, c2)
            self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
            self.dec1 = _conv_block(c1 * 2, c1)
            self.out = nn.Sequential(nn.Conv2d(c1, 1, kernel_size=1), nn.Sigmoid())

        def forward(self, x):
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool1(e1))
            e3 = self.enc3(self.pool2(e2))
            b = self.bottleneck(self.pool3(e3))
            d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
            d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
            return self.out(d1)

    class LegacyBetterUNet(nn.Module):
        """Eski 2 seviyeli BetterUNet ağırlıklarıyla geriye dönük uyumluluk sınıfı."""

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
            self.dec2 = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU())
            self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
            self.dec1 = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU())
            self.out = nn.Sequential(nn.Conv2d(32, 1, 1), nn.Sigmoid())

        def forward(self, x):
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool1(e1))
            b = self.bottleneck(self.pool2(e2))
            d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
            return self.out(d1)

    class VoiceBankSpectrogramDataset(Dataset):
        """Eşleştirilmiş gürültülü/temiz ses çiftlerini STFT genlik spektrogramına çevirir."""

        def __init__(
            self,
            items: list[tuple[np.ndarray, np.ndarray]] | list[tuple[str, str]],
            random_crop: bool = True,
            max_len: int = MAX_LEN,
            frames: int = TRAIN_FRAMES,
        ):
            self.items = items
            self.random_crop = random_crop
            self.max_len = max_len
            self.frames = frames
            self.window = torch.hann_window(N_FFT)

        def __len__(self) -> int:
            return len(self.items)

        def _load_wave(self, obj) -> np.ndarray:
            if isinstance(obj, str):
                wav, sr = sf.read(obj, dtype="float32")
                mono = _to_mono_float32(wav)
                if int(sr) != SR:
                    mono = librosa.resample(mono, orig_sr=int(sr), target_sr=SR).astype(np.float32)
                return mono
            return _to_mono_float32(obj)

        def __getitem__(self, idx: int):
            noisy_src, clean_src = self.items[idx]
            nw = self._load_wave(noisy_src)
            cw = self._load_wave(clean_src)
            length = min(len(nw), len(cw))
            nw, cw = nw[:length], cw[:length]

            if length > self.max_len:
                start = int(np.random.randint(0, length - self.max_len + 1)) if self.random_crop else 0
                nw = nw[start : start + self.max_len]
                cw = cw[start : start + self.max_len]
            elif length < self.max_len:
                pad_amount = self.max_len - length
                nw = np.pad(nw, (0, pad_amount))
                cw = np.pad(cw, (0, pad_amount))

            n_t = torch.from_numpy(nw)
            c_t = torch.from_numpy(cw)
            n_mag = torch.stft(n_t, N_FFT, HOP_LENGTH, window=self.window, return_complex=True).abs()
            c_mag = torch.stft(c_t, N_FFT, HOP_LENGTH, window=self.window, return_complex=True).abs()
            # 257 -> 256 frekans kutusu ve 248 zaman adımı (8'in tam katı)
            return n_mag[:-1, : self.frames].unsqueeze(0), c_mag[:-1, : self.frames].unsqueeze(0)

    def _collect_local_pairs(data_dir: str, split: str) -> list[tuple[str, str]]:
        clean_dir = os.path.join(data_dir, split, "clean")
        noisy_dir = os.path.join(data_dir, split, "noisy")
        if not (os.path.isdir(clean_dir) and os.path.isdir(noisy_dir)):
            return []
        pairs: list[tuple[str, str]] = []
        for c_path in sorted(glob.glob(os.path.join(clean_dir, "*.wav"))):
            n_path = os.path.join(noisy_dir, os.path.basename(c_path))
            if os.path.isfile(n_path):
                pairs.append((n_path, c_path))
        return pairs

    def create_dataloaders(
        data_dir: str = "data",
        train_count: int = 800,
        val_count: int = 100,
        batch_size: int = 16,
    ) -> tuple[DataLoader, DataLoader, dict]:
        """Önce yerel data/ klasöründen, yoksa Hugging Face'ten eğitim/doğrulama DataLoader'larını kurar."""
        train_pairs = _collect_local_pairs(data_dir, "train")
        val_pairs = _collect_local_pairs(data_dir, "val")

        if train_pairs and val_pairs:
            source = "local"
            train_items = train_pairs[:train_count] if train_count else train_pairs
            val_items = val_pairs[:val_count] if val_count else val_pairs
            print(f"[Veri] Yerel klasörden yüklendi: {len(train_items)} eğitim, {len(val_items)} doğrulama.")
        else:
            from datasets import Audio, load_dataset

            source = "huggingface"
            print(
                f"[Veri] Yerel data/train ve data/val bulunamadı; "
                f"Hugging Face'ten {train_count} eğitim + {val_count} doğrulama indiriliyor..."
            )
            stream = (
                load_dataset("JacobLinCool/VoiceBank-DEMAND-16k", split="train", streaming=True)
                .cast_column("clean", Audio(decode=False))
                .cast_column("noisy", Audio(decode=False))
            )
            train_items = []
            val_items = []
            for idx, item in enumerate(stream):
                if idx >= train_count + val_count:
                    break
                pair = (_decode_hf_audio(item["noisy"]), _decode_hf_audio(item["clean"]))
                if idx < train_count:
                    train_items.append(pair)
                else:
                    val_items.append(pair)
                if (idx + 1) % 200 == 0:
                    print(f"  -> {idx + 1} / {train_count + val_count} ses çifti hazır.")

        train_ds = VoiceBankSpectrogramDataset(train_items, random_crop=True)
        val_ds = VoiceBankSpectrogramDataset(val_items, random_crop=False)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)
        info = {"source": source, "train_count": len(train_items), "val_count": len(val_items)}
        return train_loader, val_loader, info

    def _build_model_from_state(state_dict: dict):
        if "enc3.0.weight" in state_dict:
            return LightUNet(), "light_unet", 8
        return LegacyBetterUNet(), "legacy_better_unet", 4


def clear_model_cache() -> None:
    """Yeni model eğitildiğinde bellekteki eski ağırlık önbelleğini temizler."""
    _DENOISER_CACHE.clear()


# ---------------------------------------------------------------------------
# 4. Eğitim Döngüsü (En İyi Modeli ve Loss Grafiğini Kaydeder)
# ---------------------------------------------------------------------------
def train_unet(
    data_dir: str = "data",
    save_path: str = DEFAULT_MODEL_PATH,
    loss_plot_path: str = DEFAULT_LOSS_PLOT,
    epochs: int = 20,
    batch_size: int = 16,
    lr: float = 1e-3,
    train_count: int = 800,
    val_count: int = 100,
    seed: int = 42,
) -> dict:
    """Hafif 2D U-Net modelini eğitir, en iyi ağırlığı ve hata grafiğini kaydeder."""
    if not TORCH_AVAILABLE:
        raise RuntimeError("U-Net eğitimi için PyTorch gereklidir. Google Colab'da çalıştırın.")

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Eğitim] Cihaz: {device} | Epoch: {epochs} | Batch: {batch_size} | LR: {lr}")

    train_loader, val_loader, data_info = create_dataloaders(
        data_dir=data_dir,
        train_count=train_count,
        val_count=val_count,
        batch_size=batch_size,
    )

    model = LightUNet().to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] LightUNet eğitilebilir parametre sayısı: {param_count:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    def _hybrid_loss(pred_mag, target_mag):
        log_l1 = F.l1_loss(torch.log1p(pred_mag), torch.log1p(target_mag))
        lin_l1 = F.l1_loss(pred_mag, target_mag)
        return 0.65 * log_l1 + 0.35 * lin_l1

    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val = float("inf")
    best_epoch = 1

    for epoch in range(1, epochs + 1):
        model.train()
        tr_sum = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            mask = model(torch.log1p(bx))
            pred_mag = bx * mask
            loss = _hybrid_loss(pred_mag, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            tr_sum += loss.item() * len(bx)
        tr_loss = tr_sum / len(train_loader.dataset)

        model.eval()
        va_sum = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                mask = model(torch.log1p(bx))
                pred_mag = bx * mask
                va_sum += _hybrid_loss(pred_mag, by).item() * len(bx)
        va_loss = va_sum / len(val_loader.dataset)

        scheduler.step(va_loss)
        train_losses.append(float(tr_loss))
        val_losses.append(float(va_loss))

        marker = ""
        if va_loss < best_val:
            best_val = float(va_loss)
            best_epoch = epoch
            torch.save(model.state_dict(), save_path)
            marker = "  <-- en iyi"
        print(f"Epoch [{epoch:02d}/{epochs}] | Eğitim Hatası: {tr_loss:.4f} | Doğrulama Hatası: {va_loss:.4f}{marker}")

    plot_path = save_loss_curve(train_losses, val_losses, out_path=loss_plot_path)
    history_path = os.path.splitext(save_path)[0] + "_history.json"
    summary = {
        "model_path": save_path,
        "loss_plot_path": plot_path,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "param_count": param_count,
        "data": data_info,
    }
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    clear_model_cache()
    print(f"[Tamam] En iyi model (Epoch {best_epoch}) kaydedildi: {save_path}")
    print(f"[Tamam] Hata (loss) grafiği kaydedildi: {plot_path}")
    return summary


# ---------------------------------------------------------------------------
# 5. Model Yükleme ve Hazır `ai_denoise(audio)` Fonksiyonu
# ---------------------------------------------------------------------------
def load_ai_denoiser(model_path: str | None = None) -> tuple[Callable | None, str]:
    """Eğitilmiş U-Net ağırlığını (.pth) otomatik mimari tanıma ile yükler."""
    if not TORCH_AVAILABLE:
        return None, "PyTorch kurulu değil"

    found_path = find_model_path(model_path)
    if found_path is None:
        return None, "Ağırlık dosyası (models/unet_model.pth) bulunamadı"

    abs_path = os.path.abspath(found_path)
    if abs_path in _DENOISER_CACHE:
        return _DENOISER_CACHE[abs_path]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    window = torch.hann_window(N_FFT)
    try:
        state_dict = torch.load(abs_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(abs_path, map_location=device)
    except Exception as exc:
        return None, f"Model dosyası okunamadı: {exc}"

    model, arch_name, pad_multiple = _build_model_from_state(state_dict)
    model = model.to(device)
    try:
        model.load_state_dict(state_dict)
    except Exception as exc:
        return None, f"Model ağırlıkları ({arch_name}) ile uyuşmadı: {exc}"
    model.eval()

    def _denoise(audio, sr: int = SR) -> np.ndarray:
        wav_np = _to_mono_float32(audio)
        if int(sr) != SR:
            wav_np = librosa.resample(wav_np, orig_sr=int(sr), target_sr=SR).astype(np.float32)
        orig_len = len(wav_np)
        wav = torch.tensor(wav_np, dtype=torch.float32)
        stft = torch.stft(wav, N_FFT, HOP_LENGTH, window=window, return_complex=True)
        mag, phase = stft.abs(), stft.angle()
        mag_log = torch.log1p(mag[:-1, :])
        time_steps = mag_log.shape[1]
        pad_t = (pad_multiple - time_steps % pad_multiple) % pad_multiple
        if pad_t > 0:
            mag_log = F.pad(mag_log, (0, pad_t))
        with torch.no_grad():
            mask = model(mag_log.unsqueeze(0).unsqueeze(0).to(device)).squeeze(0).squeeze(0).cpu()
        if pad_t > 0:
            mask = mask[:, :time_steps]
        clean_mag = mag.clone()
        if arch_name == "light_unet":
            clean_mag[:-1, :] = mag[:-1, :] * mask
            clean_mag[-1, :] = mag[-1, :] * mask[-1, :]
        else:
            clean_mag[:-1, :] = torch.expm1(torch.log1p(mag[:-1, :]) * mask)
        restored = torch.istft(
            torch.polar(clean_mag, phase),
            N_FFT,
            HOP_LENGTH,
            window=window,
            length=orig_len,
        )
        out = restored.numpy().astype(np.float32, copy=False)
        if int(sr) != SR:
            out = librosa.resample(out, orig_sr=SR, target_sr=int(sr)).astype(np.float32)
        return out

    result = (_denoise, found_path)
    _DENOISER_CACHE[abs_path] = result
    return result


def ai_denoise(audio, sr: int = SR, model_path: str | None = None) -> np.ndarray:
    """Görev tanımındaki hazır yapay zeka temizleme fonksiyonu.

    Gürültülü 1D ses verildiğinde eğitilmiş 2D U-Net modeliyle temizlenmiş sesi döndürür.
    """
    denoise_fn, info = load_ai_denoiser(model_path=model_path)
    if denoise_fn is None:
        raise FileNotFoundError(
            f"Yapay zeka modeli yüklenemedi: {info}. "
            "Önce `python src/model.py` (veya Colab_Demo.ipynb Hücre 2) ile modeli eğitin."
        )
    return denoise_fn(audio, sr=sr)


# ---------------------------------------------------------------------------
# 6. Öz-Test ve Komut Satırı Arayüzü
# ---------------------------------------------------------------------------
def run_self_test(loss_plot_path: str = DEFAULT_LOSS_PLOT) -> None:
    """PyTorch olsun veya olmasın hata grafiği çizimi ve arayüz bütünlüğünü test eder."""
    demo_train = [0.42, 0.31, 0.25, 0.21, 0.18, 0.16, 0.145, 0.138]
    demo_val = [0.44, 0.34, 0.28, 0.25, 0.23, 0.22, 0.215, 0.222]
    saved = save_loss_curve(demo_train, demo_val, out_path=loss_plot_path)
    assert os.path.isfile(saved), "Hata grafiği dosyası oluşmadı!"

    if TORCH_AVAILABLE:
        m = LightUNet()
        x = torch.rand(1, 1, 256, 248)
        y = m(x)
        assert y.shape == x.shape and float(y.min()) >= 0.0 and float(y.max()) <= 1.0
        print(f"[Öz-Test OK] LightUNet ileri besleme geçti | Çıktı boyutu: {tuple(y.shape)}")
    else:
        fn, info = load_ai_denoiser()
        assert fn is None and "PyTorch" in info
        print(f"[Öz-Test OK] PyTorch yokken güvenli davranış doğrulandı: {info}")
    print(f"[Öz-Test OK] Loss grafiği çizildi: {saved}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Hafif 2D U-Net Ses Temizleme Modeli Eğitimi")
    parser.add_argument("--data-dir", default="data", help="Yerel veri klasörü")
    parser.add_argument("--save-path", default=DEFAULT_MODEL_PATH, help="Model kayıt yolu (.pth)")
    parser.add_argument("--loss-plot", default=DEFAULT_LOSS_PLOT, help="Loss grafiği kayıt yolu (.png)")
    parser.add_argument("--epochs", type=int, default=20, help="Eğitim turu sayısı (varsayılan: 20)")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch boyutu")
    parser.add_argument("--lr", type=float, default=1e-3, help="Öğrenme oranı")
    parser.add_argument("--train-count", type=int, default=800, help="Eğitim sesi sayısı")
    parser.add_argument("--val-count", type=int, default=100, help="Doğrulama sesi sayısı")
    parser.add_argument("--self-test", action="store_true", help="Hızlı öz-test çalıştır")
    args = parser.parse_args()

    if args.self_test:
        run_self_test(loss_plot_path=args.loss_plot)
    else:
        train_unet(
            data_dir=args.data_dir,
            save_path=args.save_path,
            loss_plot_path=args.loss_plot,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            train_count=args.train_count,
            val_count=args.val_count,
        )


if __name__ == "__main__":
    main()
