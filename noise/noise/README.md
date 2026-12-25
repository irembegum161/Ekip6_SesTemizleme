# Noise — 2D U-Net ile gürültü azaltma

## Kurulum

Python 3.10+ ile proje klasöründe:

```powershell
python -m pip install -r requirements.txt
```

PyTorch GPU kurulumu gerekiyorsa sisteminize uygun PyTorch paketini kurun.
Model, Colab hücresindeki BetterUNet mimarisini kullanır.
Colab'dan indirdiğiniz better_unet.pth dosyasını models klasörüne koyun.
Ağırlık dosyası bu pakete dahil değildir.

## Veri hazırlama ve eğitim

ZIP veya açılmış veri klasörü için:

```powershell
python preprocess.py audio_files.zip --out data
python train.py --data data --epochs 5
```

Eşleştirme clean ve noisy klasörlerini ve aynı dosya kök adlarını,
ya da clean_001.wav / noisy_001.wav biçimini bekler. Kayıtların zaman
hizalı olması gerekir. Tekrarlanan kimlikler hata verir. Veri başka
biçimdeyse audio_utils.find_pairs işlevini uyarlayın.

Eğitim 16 kHz mono ses, STFT ve log1p genlik kullanır. En iyi doğrulama
kaybına sahip ağırlık models/better_unet.pth dosyasına yazılır.
Eğitim ve doğrulama kimlikleri ile kayıp geçmişi yan dosyalara kaydedilir.
Rastgele ayrım konuşmacı bağımsızlığı garantilemez. Rapor için ayrı
konuşmacılardan oluşan bir test kümesi kullanın.

## Ses temizleme

```powershell
python infer.py noisy.wav denoised.wav --model models/better_unet.pth
python classic.py noisy.wav spectral.wav
python withWiener2.py noisy.wav wiener.wav
python withWiener2.py noisy.wav wiener_aggressive.wav --alpha 2
```

Klasik yöntemler düşük enerjili karelerden gürültü gücü tahmin eder.
U-Net uzun kayıtları 2 saniyelik parçalar halinde işler. Parça sınırlarında
ses süreksizlikleri oluşabilir.

## Karşılaştırma

```powershell
python evaluate.py --test test_data --model models/better_unet.pth
```

Test verisi eğitim ve doğrulamada kullanılmamış olmalıdır. Eşleşmiş,
zaman hizalı clean/noisy kayıtları gerekir. SI-SDR sonuçları results.csv
dosyasına yazılır. İsteğe bağlı --labels labels.csv ile id,noise_type
sütunlarından gerçek gürültü etiketleri eklenebilir. Etiketler otomatik
tahmin edilmez. VoiceBank-DEMAND log_testset.txt bu pakette bulunmaz.

Dosyaları Python modülü olarak içe aktarmak eğitim başlatmaz.
