import io
import os
import soundfile as sf
from datasets import load_dataset, Audio

# İndirilecek dosya sayıları (ekip için yeterli ve hızlı alt küme)
TRAIN_COUNT = 500
VAL_COUNT = 100
TEST_COUNT = 100

BASE_DIR = "data"

def save_audio(audio_dict, filepath):
    """Ses verisini 16 kHz .wav olarak kaydeder."""
    if audio_dict.get("bytes") is not None:
        data, sr = sf.read(io.BytesIO(audio_dict["bytes"]))
    else:
        data, sr = audio_dict["array"], audio_dict["sampling_rate"]
    sf.write(filepath, data, sr)

def prepare_dirs():
    for split in ["train", "val", "test"]:
        for sub in ["clean", "noisy"]:
            os.makedirs(os.path.join(BASE_DIR, split, sub), exist_ok=True)

def download_subset():
    prepare_dirs()
    print("Hugging Face'ten VoiceBank-DEMAND (16 kHz) bağlantısı kuruluyor...")

    # Train setini akış (streaming) modunda açıyoruz ki tamamı inmesin
    train_stream = load_dataset(
        "JacobLinCool/VoiceBank-DEMAND-16k",
        split="train",
        streaming=True
    ).cast_column("clean", Audio(decode=False)).cast_column("noisy", Audio(decode=False))

    print(f"Eğitim ({TRAIN_COUNT}) ve Doğrulama ({VAL_COUNT}) sesleri indiriliyor...")
    for idx, sample in enumerate(train_stream):
        if idx < TRAIN_COUNT:
            split = "train"
        elif idx < TRAIN_COUNT + VAL_COUNT:
            split = "val"
        else:
            break

        file_id = sample["id"]
        save_audio(sample["clean"], os.path.join(BASE_DIR, split, "clean", f"{file_id}.wav"))
        save_audio(sample["noisy"], os.path.join(BASE_DIR, split, "noisy", f"{file_id}.wav"))

        if (idx + 1) % 100 == 0:
            print(f"  -> {idx + 1} / {TRAIN_COUNT + VAL_COUNT} tamamlandı.")

    # Test setini akış modunda açıyoruz
    test_stream = load_dataset(
        "JacobLinCool/VoiceBank-DEMAND-16k",
        split="test",
        streaming=True
    ).cast_column("clean", Audio(decode=False)).cast_column("noisy", Audio(decode=False))

    print(f"Test ({TEST_COUNT}) sesleri indiriliyor...")
    for idx, sample in enumerate(test_stream):
        if idx >= TEST_COUNT:
            break

        file_id = sample["id"]
        save_audio(sample["clean"], os.path.join(BASE_DIR, "test", "clean", f"{file_id}.wav"))
        save_audio(sample["noisy"], os.path.join(BASE_DIR, "test", "noisy", f"{file_id}.wav"))

    print("İşlem bitti! Tüm ses dosyaları data/ klasörüne kaydedildi.")

if __name__ == "__main__":
    download_subset()

    