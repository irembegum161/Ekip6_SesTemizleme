# Ekip6_SesTemizleme

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/irembegum161/Ekip6_SesTemizleme/blob/main/Colab_Demo.ipynb)

Trafik, kafe uğultusu, rüzgâr veya makine gürültüsü içeren konuşma kayıtlarından insan sesini temizleyen **klasik sinyal işleme** ve **yapay zeka (2D U-Net)** yaklaşımlarını sayısal ölçümler ve canlı demo ile karşılaştıran proje deposudur.

## Yöntemler ve Ortak Ayarlar
* **Veri Seti:** VoiceBank-DEMAND (`16 kHz` eşleştirilmiş gürültülü–temiz ses çiftleri)
* **Ortak Ses Ayarları:** `SR = 16000`, `N_FFT = 512`, `HOP_LENGTH = 128`
* **Klasik Yöntemler:** `Spectral Subtraction` (zorunlu) ve `Wiener Filtresi` (bonus)
* **Yapay Zeka Modeli:** Spektrogram maske tahmini yapan hafif 2D U-Net (`BetterUNet`)
* **Ölçüm Metrikleri:**
  * **SNR ve ΔSNR (dB):** Gürültünün azalma miktarı *(zorunlu)*
  * **STOI (0–1):** Konuşma anlaşılırlığı *(zorunlu)*
  * **PESQ (-0.5–4.5):** İnsan kulağı algısal kalite skoru *(bonus)*
  * **Gürültü Türü Kırılımı:** Kafe, trafik/otobüs, açık alan/rüzgâr, ofis ve ev/makine ortamlarına göre analiz *(bonus)*

## Proje Dosyaları
| Dosya | Görevi |
| :--- | :--- |
| `src/preprocess.py` | VoiceBank-DEMAND alt kümesini indirip `data/` klasörüne ayırır. |
| `src/classic.py` / `src/withWiener2.py` | Klasik temizleme yöntemlerini (`Spectral Subtraction` ve `Wiener Filtresi`) içerir. |
| `codes.py` | `BetterUNet` eğitim kodu ve tahmin fonksiyonu. |
| `src/metrics.py` | Güvenli boyut eşitlemeli `SNR`, `ΔSNR`, `STOI` ve `PESQ` hesaplama modülü. |
| `src/evaluate.py` | Tüm yöntemleri skorlayıp `results/` altına CSV tablolar ve sunum grafikleri üretir. |
| `app.py` | Yan yana ses oynatıcı, ortak ölçekli spektrogram ve canlı puan tablosu sunan Gradio arayüzü. |
| `Colab_Demo.ipynb` | Kurulum, model bağlantısı, 100 dosyalık analiz ve canlı demo linki üreten tek tık Colab defteri. |

## Nasıl Çalıştırılır?

### 1. Google Colab (Önerilen — PESQ ve GPU dahil)
1. Yukarıdaki **Open in Colab** butonuna tıklayın (veya `Colab_Demo.ipynb` dosyasını Colab'a yükleyin).
2. Hücreleri yukarıdan aşağıya sırayla **▶ (Çalıştır)** ile çalıştırın.
3. Eğitilmiş `better_unet.pth` dosyası elinizdeyse Hücre 2A ile bağlayın; yoksa Hücre 2B'de `TRAIN_IF_MISSING = True` yaparak Colab GPU'da hızlıca eğitebilirsiniz.
4. Son hücre, sunumda paylaşabileceğiniz geçici bir `https://....gradio.live` demo linki üretir.

### 2. Yerel Bilgisayarda Çalıştırma
```bash
pip install -r requirements.txt

# Hızlı yapay doğrulama (veri seti indirmeden)
python src/evaluate.py --self-test

# Gerçek test seti üzerinde tam karşılaştırma ve grafikler
python src/evaluate.py

# Canlı Gradio demo arayüzünü aç (http://127.0.0.1:7860)
python app.py
```

> **Not:** Windows'ta `pesq` paketi C++ derleyicisi isteyebilir. Kurulu olmasa bile tüm kodlar çökmeden çalışır ve `PESQ` sütununu `N/A` bırakır; tam `PESQ` skorları için Google Colab kullanılması önerilir.
