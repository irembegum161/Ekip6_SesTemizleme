import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
import soundfile as sf
from audio_utils import read_audio, spectrum, inverse_spectrum, SR, MAX_LEN
from model import BetterUNet


def load_model(path, device):
    model = BetterUNet().to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()


@torch.no_grad()
def denoise(audio, model, device):
    wav = torch.as_tensor(audio, dtype=torch.float32)
    if wav.ndim != 1 or not len(wav):
        raise ValueError("Boş olmayan mono ses gerekli.")
    output = []
    for start in range(0, len(wav), MAX_LEN):
        chunk = wav[start:start + MAX_LEN]
        n = len(chunk)
        chunk = F.pad(chunk, (0, MAX_LEN - n))
        spec = spectrum(chunk)
        logmag = spec.abs().log1p()
        mask = model(logmag[None, None].to(device))[0, 0].cpu()
        clean_mag = torch.expm1(logmag * mask)
        restored = inverse_spectrum(torch.polar(clean_mag, spec.angle()), MAX_LEN)
        output.append(restored[:n])
    return torch.cat(output).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--model", default="models/better_unet.pth")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.model, device)
    sf.write(args.output, denoise(read_audio(args.input), model, device), SR)
    print("Kaydedildi:", args.output)


if __name__ == "__main__":
    main()
