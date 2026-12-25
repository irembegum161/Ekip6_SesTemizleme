# Ekip6_SesTemizleme

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/irembegum161/Ekip6_SesTemizleme/blob/main/Colab_Demo.ipynb)

Trafik, kafe uğultusu, rüzgâr veya makine gürültüsü içeren konuşma kayıtlarından insan sesini bozmadan temizleyen; **klasik sinyal işleme yöntemleri** ile **hafif 2D U-Net yapay zeka modelini** sayısal metrikler, gürültü türü analizi ve canlı demo arayüzüyle karşılaştıran uçtan uca proje deposudur.

## Proje Kapsamı ve Ortak Ayarlar
* **Veri Seti:** VoiceBank-DEMAND (`16 kHz` eşleştirilmiş gürültülü–temiz ses çiftleri; `800` eğitim / `100` doğrulama / `100` test)
* **Ortak Ses Ayarları:** `SR = 16000`, `N_FFT = 512`, `HOP_LENGTH = 128`
* **Klasik Yöntemler:** `Spectral Subtraction` *(zorunlu)* ve `Wiener Filtresi` *(bonus)* — hazır arayüz: `classic_denoise(audio, method=...)`
* **Yapay Zeka Modeli:** Spektrogram maske tahmini yapan hafif 2D U-Net (`LightUNet`) — hazır arayüz: `ai_denoise(audio)`
* **Ölçüm Metrikleri:**
  * **SNR ve ΔSNR (dB):** Gürültünün azalma miktarı *(zorunlu)*
  * **STOI (0–1):** Konuşma anlaşılırlığı *(zorunlu)*
  * **PESQ (-0.5–4.5):** İnsan kulağı algısal kalite puanı *(bonus)*
  * **Gürültü Türü Analizi:** Kafe/restoran, trafik/otobüs, açık alan/rüzgâr, ofis ve ev/makine ortamlarına göre kırılım *(bonus)*

## Proje Yapısı
| Dosya | Rol | Görevi |
| :--- | :---: | :--- |
| `src/preprocess.py` | 1 | VoiceBank-DEMAND alt kümesini indirir ve ortak `16 kHz` / `STFT` / `iSTFT` altyapısını sunar. |
| `src/classic.py` | 1 | `Spectral Subtraction`, `Wiener Filtresi` ve hazır `classic_denoise(audio)` fonksiyonu. |
| `src/withWiener2.py` | 1 | Ayarlanabilir `Wiener Filtresi` (standart + 2x agresif) ve `classic_denoise(audio)`. |
| `src/model.py` | 2 | `DataLoader`, hafif 2D U-Net (`LightUNet`), eğitim döngüsü (`models/unet_model.pth`), loss grafiği (`results/training_loss.png`) ve `ai_denoise(audio)`. |
| `src/metrics.py` | 3 | Güvenli boyut eşitlemeli `SNR`, `ΔSNR`, `STOI` ve `PESQ` hesaplama modülü. |
| `src/evaluate.py` | 3 | Tüm yöntemleri skorlayıp `results/` altına CSV tablolar ve sunum grafikleri üretir. |
| `src/quick_compare.py` | 1/3 | Klasik yöntemlerin klasör çıktılarını hızlıca karşılaştıran kısa araç. |
| `app.py` | 3 | Yan yana 4 ses oynatıcı, ortak ölçekli spektrogram ve canlı puan tablosu sunan Gradio arayüzü. |
| `Colab_Demo.ipynb` | Tümü | Kurulum, otomatik U-Net eğitimi, 100 test analizi ve `gradio.live` demo linki üreten tek tık Colab defteri. |

## Nasıl Çalıştırılır?

### 1. Google Colab (Önerilen — T4 GPU ve PESQ dahil)
1. Yukarıdaki **Open in Colab** butonuna tıklayın.
2. `Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU` seçin.
3. Hücreleri yukarıdan aşağıya sırayla çalıştırın:
   * **Hücre 1:** Repoyu bağlar ve tüm paketleri (`pesq`, `pystoi`, `gradio` dahil) kurar.
   * **Hücre 2:** `models/unet_model.pth` yoksa **800 eğitim + 100 doğrulama** sesiyle modeli eğitir ve hata (loss) grafiğini çizer.
   * **Hücre 3:** **100 gerçek test sesi** üzerinde `SNR`, `ΔSNR`, `STOI`, `PESQ` tablolarını ve gürültü türü grafiklerini üretir.
   * **Hücre 4:** Sunumda paylaşabileceğiniz canlı `https://....gradio.live` demo linkini açar.
   * **Hücre 5 (Opsiyonel):** Eğitilmiş modeli ve tüm grafikleri tek ZIP halinde indirir.

### 2. Yerel Bilgisayarda Çalıştırma
```bash
pip install -r requirements.txt

# 1. (Opsiyonel) Veri seti alt kümesini indir (800 / 100 / 100)
python src/preprocess.py

# 2. (Opsiyonel) Hafif 2D U-Net modelini eğit ve loss grafiğini üret
python src/model.py --epochs 20

# 3. Gerçek test seti üzerinde karşılaştırma tabloları ve grafikleri üret
python src/evaluate.py

# 4. Canlı Gradio demo arayüzünü aç (http://127.0.0.1:7860)
python app.py
```

> **Not:** Veri indirmeden hızlı kontrol için `python src/model.py --self-test`, `python src/evaluate.py --self-test` ve `python app.py --self-test` komutlarını çalıştırabilirsiniz. Windows'ta `pesq` kurulu değilse tüm kodlar çökmeden çalışır; tam `PESQ` skorları Google Colab'da otomatik hesaplanır.
