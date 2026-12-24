#bu kod eğitmek için
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader
from datasets import load_dataset

SR, N_FFT, HOP, MAX_LEN = 16000, 512, 128, 32000
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
window = torch.hann_window(N_FFT)

# 1. Daha fazla veri (1000 örnek) + log1p sıkıştırma
hf_data_big = load_dataset("JacobLinCool/VoiceBank-DEMAND-16k", split="train[:1000]")

noisy_mags, clean_mags = [], []
for item in hf_data_big:
    nw = torch.tensor(item["noisy"]["array"], dtype=torch.float32)[:MAX_LEN]
    cw = torch.tensor(item["clean"]["array"], dtype=torch.float32)[:MAX_LEN]
    if len(nw) < MAX_LEN:
        nw = torch.nn.functional.pad(nw, (0, MAX_LEN - len(nw)))
        cw = torch.nn.functional.pad(cw, (0, MAX_LEN - len(cw)))
    ns = torch.log1p(torch.stft(nw, N_FFT, HOP, window=window, return_complex=True).abs()[:-1, :248]).unsqueeze(0)
    cs = torch.log1p(torch.stft(cw, N_FFT, HOP, window=window, return_complex=True).abs()[:-1, :248]).unsqueeze(0)
    noisy_mags.append(ns)
    clean_mags.append(cs)

loader = DataLoader(TensorDataset(torch.stack(noisy_mags), torch.stack(clean_mags)), batch_size=32, shuffle=True)

# 2. BatchNorm eklenmiş güçlendirilmiş LightUNet
class BetterUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU()
        )
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU()
        )
        self.pool2 = nn.MaxPool2d(2)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU()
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

model = BetterUNet().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.L1Loss()

losses = []
for epoch in range(40):
    model.train()
    total_loss = 0.0
    for bx, by in loader:
        bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad()
        loss = criterion(bx * model(bx), by)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    avg_loss = total_loss / len(loader)
    losses.append(avg_loss)
    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"Epoch [{epoch+1}/40] - Loss: {avg_loss:.4f}")

torch.save(model.state_dict(), "better_unet.pth")

# Güncel ai_denoise fonksiyonu (log1p / expm1 uyumlu)
def ai_denoise(audio, model_path="better_unet.pth"):
    m = BetterUNet().to(device)
    m.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    m.eval()
    wav = torch.tensor(audio, dtype=torch.float32) if isinstance(audio, np.ndarray) else audio.float()
    orig_len = wav.shape[-1]
    stft = torch.stft(wav, N_FFT, HOP, window=window, return_complex=True)
    mag, phase = stft.abs(), stft.angle()
    mag_log = torch.log1p(mag[:-1, :])
    T = mag_log.shape[1]
    pad_t = (4 - T % 4) % 4
    if pad_t > 0:
        mag_log = torch.nn.functional.pad(mag_log, (0, pad_t))
    with torch.no_grad():
        mask = m(mag_log.unsqueeze(0).unsqueeze(0).to(device)).squeeze(0).squeeze(0).cpu()
    if pad_t > 0:
        mask = mask[:, :T]
    clean_mag = mag.clone()
    clean_mag[:-1, :] = torch.expm1(torch.log1p(mag[:-1, :]) * mask)
    return torch.istft(torch.polar(clean_mag, phase), N_FFT, HOP, window=window, length=orig_len).numpy()

print("Bitti! Şimdi üstteki test hücresini tekrar çalıştırıp farkı dinleyebilirsin.")







  # Bu kod eğittiğimiz siistemi kullanmak için


  import random
from datasets import load_dataset
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
from IPython.display import Audio, display

def snr_db(clean, test):
    noise = clean - test
    return 10 * np.log10((np.sum(clean ** 2) + 1e-10) / (np.sum(noise ** 2) + 1e-10))

# test_ds tanımlı değilse veya garantiye almak için burada yükleyelim
test_ds = load_dataset("JacobLinCool/VoiceBank-DEMAND-16k", split="test[:50]")

# Düşük SNR'lı (en kirli 15) örnek arasından rastgele birini seç
snr_list = []
for i, item in enumerate(test_ds):
    c = np.array(item["clean"]["array"], dtype=np.float32)
    n = np.array(item["noisy"]["array"], dtype=np.float32)
    snr_list.append((snr_db(c, n), i, c, n))

snr_list.sort(key=lambda x: x[0])
secilen_snr, idx, clean_ref, noisy_audio = random.choice(snr_list[:15])

denoised_audio = ai_denoise(noisy_audio)
snr_after = snr_db(clean_ref, denoised_audio)

print(f"Seçilen Örnek Index: {idx}")
print(f"Gürültülü Ses SNR  : {secilen_snr:.2f} dB")
print(f"Temizlenmiş SNR    : {snr_after:.2f} dB")
print(f"İyileşme           : {snr_after - secilen_snr:+.2f} dB")

fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, sig, title in zip(
    axes,
    [noisy_audio, denoised_audio, clean_ref],
    [f"Gürültülü ({secilen_snr:.1f} dB)", f"U-Net Çıktısı ({snr_after:.1f} dB)", "Gerçek Temiz Referans"]
):
    D = librosa.amplitude_to_db(np.abs(librosa.stft(sig, n_fft=N_FFT, hop_length=HOP)), ref=np.max)
    librosa.display.specshow(D, sr=SR, hop_length=HOP, x_axis="time", y_axis="hz", ax=ax, cmap="magma")
    ax.set_title(title)
plt.tight_layout()
plt.show()

print("1. Gürültülü Orijinal Ses:")
display(Audio(noisy_audio, rate=SR))
print("2. U-Net ile Temizlenmiş Ses:")
display(Audio(denoised_audio, rate=SR))
print("3. Gerçek Temiz Referans:")
display(Audio(clean_ref, rate=SR))
  
