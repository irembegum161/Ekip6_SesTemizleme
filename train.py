import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from audio_utils import find_pairs, read_audio, spectrum, MAX_LEN
from model import BetterUNet


class AudioPairs(Dataset):
    def __init__(self, pairs, random_crop):
        self.pairs = pairs
        self.random_crop = random_crop

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        _, noisy, clean = self.pairs[idx]
        x, y = read_audio(noisy), read_audio(clean)
        n = min(len(x), len(y))
        if not n:
            raise ValueError(f"Boş ses: {noisy}")
        start = np.random.randint(0, max(0, n - MAX_LEN) + 1) if self.random_crop else 0
        x = torch.from_numpy(x[start:min(n, start + MAX_LEN)])
        y = torch.from_numpy(y[start:min(n, start + MAX_LEN)])
        x = F.pad(x, (0, MAX_LEN - len(x)))
        y = F.pad(y, (0, MAX_LEN - len(y)))
        return spectrum(x).abs().log1p()[None], spectrum(y).abs().log1p()[None]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out", default="models/better_unet.pth")
    args = parser.parse_args()
    torch.manual_seed(42)
    np.random.seed(42)
    pairs = find_pairs(args.data)
    if len(pairs) < 2:
        raise ValueError("En az iki eşleşen çift gerekli.")
    indices = np.random.permutation(len(pairs))
    n_val = max(1, int(len(pairs) * .1))
    val_pairs = [pairs[i] for i in indices[:n_val]]
    train_pairs = [pairs[i] for i in indices[n_val:]]
    train = DataLoader(AudioPairs(train_pairs, True), batch_size=args.batch_size, shuffle=True)
    val = DataLoader(AudioPairs(val_pairs, False), batch_size=args.batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BetterUNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.L1Loss()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Record the split for later inspection.
    import json
    out.with_suffix(".split.json").write_text(json.dumps({
        "train": [p[0] for p in train_pairs], "validation": [p[0] for p in val_pairs]
    }, indent=2), encoding="utf-8")
    best = float("inf")
    history = []
    for epoch in range(args.epochs):
        model.train()
        total = 0
        for x, y in train:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(x * model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
        model.eval()
        valid = 0
        with torch.no_grad():
            for x, y in val:
                x, y = x.to(device), y.to(device)
                valid += loss_fn(x * model(x), y).item() * len(x)
        tr, va = total / len(train.dataset), valid / len(val.dataset)
        history.append({"epoch": epoch + 1, "train": tr, "validation": va})
        print(f"Epoch {epoch+1}/{args.epochs} train={tr:.4f} val={va:.4f}")
        if va < best:
            best = va
            torch.save(model.state_dict(), out)
        out.with_suffix(".history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
