"""Ekip 6 - Konuşma Sesini Gürültüden Temizleme Canlı Demo Arayüzü (Gradio).

Çalıştırmak için:
    python app.py
    python app.py --share                       # Colab / dışarıdan açılan canlı link için
    python app.py --self-test --save-preview p.png   # Arayüzü açmadan hızlı doğrulama
"""

from __future__ import annotations

import argparse
import csv
import glob
import inspect
import os
import sys
import tempfile

import gradio as gr
import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.join(_ROOT_DIR, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from evaluate import (
    _mix_at_snr,
    _synthesize_clean_speech,
    _synthesize_noise,
    load_ai_denoiser,
    load_noise_metadata,
)
from metrics import PESQ_AVAILABLE, evaluate_pair, to_mono_float32
from withWiener2 import HOP_LENGTH, N_FFT, SR, spectral_subtraction, wiener_filter

_PRESET_DIR = os.path.join(tempfile.gettempdir(), "ekip6_ses_demo_presets")
_AI_CACHE: dict[str, tuple[object | None, str]] = {}

_SYNTHETIC_PRESETS = {
    "Hazır Örnek 1: Kafe Uğultusu (Sentetik Test - 4 dB)": ("SCAFE", 4.0, 101),
    "Hazır Örnek 2: Trafik / Otobüs Gürültüsü (Sentetik Test - 5 dB)": ("TBUS", 5.0, 202),
    "Hazır Örnek 3: Açık Alan / Rüzgâr (Sentetik Test - 4.5 dB)": ("SPSQUARE", 4.5, 303),
}


# ---------------------------------------------------------------------------
# 1. Model Önbelleği ve Sistem Durumu
# ---------------------------------------------------------------------------
def get_cached_ai_denoiser(model_path: str | None = None):
    """U-Net modelini yüklü olduğu sürece bellekte tutar; yoksa tekrar kontrol eder."""
    cache_key = model_path or "__default__"
    if cache_key in _AI_CACHE and _AI_CACHE[cache_key][0] is not None:
        return _AI_CACHE[cache_key]
    result = load_ai_denoiser(model_path=model_path)
    if result[0] is not None:
        _AI_CACHE[cache_key] = result
    return result


def build_status_markdown(model_path: str | None = None) -> str:
    ai_fn, ai_info = get_cached_ai_denoiser(model_path)
    unet_status = (
        f"Hazır (`{os.path.basename(ai_info)}`)"
        if ai_fn is not None
        else f"Bekleniyor ({ai_info})"
    )
    pesq_status = "Hazır (`pesq` kurulu)" if PESQ_AVAILABLE else "Colab'da aktif olacak (yerelde kurulu değil)"
    return (
        f"**Sistem Durumu:** &nbsp; "
        f"Klasik Yöntemler: **Hazır** (`Spectral Subtraction` + `Wiener`) &nbsp;|&nbsp; "
        f"Yapay Zeka (U-Net): **{unet_status}** &nbsp;|&nbsp; "
        f"PESQ (Bonus): **{pesq_status}**"
    )


def _to_int16_audio(wav: np.ndarray, sr: int = SR) -> tuple[int, np.ndarray]:
    """Gradio ses oynatıcısı için kırpılmasız int16 ses verisi döndürür."""
    mono = to_mono_float32(wav)
    clipped = np.clip(mono, -1.0, 1.0)
    return (sr, (clipped * 32767.0).astype(np.int16))


# ---------------------------------------------------------------------------
# 2. Hazır Örnek Seçici (Gerçek Test Sesleri + Yerleşik Sentetik Örnekler)
# ---------------------------------------------------------------------------
def get_demo_presets() -> tuple[list[str], dict[str, dict]]:
    """Gerçek test klasörü varsa ilk 15 kaydı, yoksa/ek olarak 3 sentetik örneği listeler."""
    choices: list[str] = []
    registry: dict[str, dict] = {}

    clean_dir = os.path.join(_ROOT_DIR, "data", "test", "clean")
    noisy_dir = os.path.join(_ROOT_DIR, "data", "test", "noisy")
    if os.path.isdir(clean_dir) and os.path.isdir(noisy_dir):
        metadata = load_noise_metadata(cache_dir=os.path.join(_ROOT_DIR, "data"), auto_download=False)
        for n_path in sorted(glob.glob(os.path.join(noisy_dir, "*.wav")))[:15]:
            filename = os.path.basename(n_path)
            c_path = os.path.join(clean_dir, filename)
            if not os.path.isfile(c_path):
                continue
            file_id = os.path.splitext(filename)[0]
            cat = metadata.get(file_id, {}).get("category")
            label = f"Gerçek Test: {file_id} ({cat})" if cat else f"Gerçek Test: {file_id}"
            choices.append(label)
            registry[label] = {"kind": "real", "noisy": n_path, "clean": c_path}

    for label, (code, snr_db, seed) in _SYNTHETIC_PRESETS.items():
        choices.append(label)
        registry[label] = {"kind": "synthetic", "code": code, "snr_db": snr_db, "seed": seed}

    return choices, registry


def load_preset_files(preset_label: str, registry: dict[str, dict]) -> tuple[str | None, str | None]:
    """Seçilen hazır örneğin (gürültülü_yol, temiz_yol) dosya çiftini döndürür."""
    info = registry.get(preset_label)
    if not info:
        return None, None
    if info["kind"] == "real":
        return info["noisy"], info["clean"]

    os.makedirs(_PRESET_DIR, exist_ok=True)
    code = info["code"]
    noisy_path = os.path.join(_PRESET_DIR, f"{code.lower()}_noisy.wav")
    clean_path = os.path.join(_PRESET_DIR, f"{code.lower()}_clean.wav")
    if not (os.path.isfile(noisy_path) and os.path.isfile(clean_path)):
        rng = np.random.default_rng(info["seed"])
        clean_wav = _synthesize_clean_speech(rng, duration=2.5, sr=SR)
        noise_wav = _synthesize_noise(rng, code, len(clean_wav), sr=SR)
        noisy_wav = _mix_at_snr(clean_wav, noise_wav, info["snr_db"])
        sf.write(clean_path, clean_wav, SR)
        sf.write(noisy_path, noisy_wav, SR)
    return noisy_path, clean_path


# ---------------------------------------------------------------------------
# 3. Ortak Renk Ölçekli Spektrogram (Ses Fotoğrafı) Çizimi
# ---------------------------------------------------------------------------
def create_spectrogram_image(
    panels: list[tuple[str, np.ndarray, str]],
    sr: int = SR,
) -> np.ndarray:
    """Tüm çıktıların aynı dB renk ölçeğinde spektrogramlarını tek görselde birleştirir."""
    specs = []
    global_max = 1e-6
    for title, wav, subtitle in panels:
        mono = to_mono_float32(wav)
        mag = np.abs(librosa.stft(mono, n_fft=N_FFT, hop_length=HOP_LENGTH))
        global_max = max(global_max, float(np.max(mag)))
        specs.append((title, mag, subtitle))

    n_panels = len(specs)
    if n_panels <= 3:
        nrows, ncols = 1, n_panels
        figsize = (5.2 * ncols, 4.1)
    else:
        nrows, ncols = 2, 2
        figsize = (11.6, 6.8)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize,
        squeeze=False,
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    flat_axes = axes.ravel()
    last_img = None

    for idx, (title, mag, subtitle) in enumerate(specs):
        ax = flat_axes[idx]
        db_spec = librosa.amplitude_to_db(mag, ref=global_max)
        last_img = librosa.display.specshow(
            db_spec,
            sr=sr,
            hop_length=HOP_LENGTH,
            x_axis="time",
            y_axis="hz",
            cmap="magma",
            vmin=-75,
            vmax=0,
            ax=ax,
        )
        full_title = f"{title}\n{subtitle}" if subtitle else title
        ax.set_title(full_title, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlabel("Süre (sn)" if idx >= (nrows - 1) * ncols else "", fontsize=9.5)
        ax.set_ylabel("Frekans (Hz)" if idx % ncols == 0 else "", fontsize=9.5)

    for extra_idx in range(n_panels, len(flat_axes)):
        flat_axes[extra_idx].set_visible(False)

    if last_img is not None:
        cbar = fig.colorbar(last_img, ax=flat_axes[:n_panels].tolist(), format="%+2.0f dB", shrink=0.92, pad=0.02)
        cbar.set_label("Ses Şiddeti (dB)", fontsize=9.5)

    fig.suptitle(
        "Spektrogram (Ses Fotoğrafı) Karşılaştırması — Ortak Renk Ölçeği",
        fontsize=13,
        fontweight="bold",
    )
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    rgb_img = rgba[:, :, :3].copy()
    plt.close(fig)
    return rgb_img


# ---------------------------------------------------------------------------
# 4. Canlı Skor Tablosu ve Ana Ses Temizleme Fonksiyonu
# ---------------------------------------------------------------------------
def _fmt_num(val: float | None, fmt: str) -> str:
    return format(val, fmt) if val is not None else "N/A"


def format_metrics_markdown(score_rows: list[dict], has_clean_ref: bool) -> str:
    """Ölçüm sonuçlarını sunuma uygun Markdown tablosuna çevirir."""
    if not has_clean_ref:
        return (
            "### Sayısal Karşılaştırma\n"
            "Bu kayıt için **Temiz Referans Ses** verilmediği için **SNR / STOI / PESQ** puanları "
            "hesaplanmadı (gerçek hayatta elimizde orijinal temiz kayıt olmaz). "
            "Yukarıdaki ses oynatıcılardan çıktıları dinleyebilir ve spektrogramda arka plan "
            "gürültüsünün azaldığını görebilirsiniz.\n\n"
            "*Sayısal puan görmek için üstteki **Hazır Örnek** listesinden bir ses seçebilir veya "
            "**Temiz Referans Ses** kutusuna temiz kaydı yükleyebilirsiniz.*"
        )

    best_snr = max((r["snr_db"] for r in score_rows if r["snr_db"] is not None), default=None)
    best_delta = max(
        (r["snr_improvement_db"] for r in score_rows if r["snr_improvement_db"] is not None),
        default=None,
    )
    best_stoi = max((r["stoi"] for r in score_rows if r["stoi"] is not None), default=None)
    best_pesq = max((r["pesq"] for r in score_rows if r["pesq"] is not None), default=None)

    def bold_if_best(val: float | None, best: float | None, fmt: str) -> str:
        text = _fmt_num(val, fmt)
        if val is not None and best is not None and abs(val - best) < 1e-6 and text != "N/A":
            return f"**{text}**"
        return text

    lines = [
        "### Sayısal Karşılaştırma (Bu Kayıt İçin)",
        "| Yöntem | SNR (dB) ↑ | İyileşme ΔSNR (dB) ↑ | STOI (0–1) ↑ | PESQ (Bonus) ↑ |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in score_rows:
        lines.append(
            f"| {r['method']} "
            f"| {bold_if_best(r['snr_db'], best_snr, '.2f')} "
            f"| {bold_if_best(r['snr_improvement_db'], best_delta, '+.2f')} "
            f"| {bold_if_best(r['stoi'], best_stoi, '.4f')} "
            f"| {bold_if_best(r['pesq'], best_pesq, '.2f')} |"
        )
    lines.append("")
    lines.append(
        "*Kalın yazılan değerler bu kayıttaki en yüksek skordur. "
        "SNR: gürültü azalma miktarı, STOI: kelime anlaşılırlığı, PESQ: insan kulağı kalite tahmini.*"
    )
    if not PESQ_AVAILABLE:
        lines.append(
            "\n*Not: Bu bilgisayarda `pesq` paketi kurulu olmadığı için PESQ sütunu `N/A` gösterildi; "
            "Google Colab'da otomatik olarak hesaplanır.*"
        )
    return "\n".join(lines)


def process_audio(
    noisy_path: str | None,
    clean_ref_path: str | None = None,
    use_mock_ai: bool = True,
    model_path_override: str | None = None,
):
    """Yüklenen gürültülü sesi tüm yöntemlerle temizler, spektrogram ve skor tablosu üretir."""
    if not noisy_path or not os.path.isfile(noisy_path):
        return (
            None,
            None,
            None,
            None,
            None,
            "### Önce bir ses dosyası yükleyin veya yukarıdan hazır bir örnek seçin.",
            "Durum: Gürültülü ses bekleniyor.",
        )

    noisy_wav, _ = librosa.load(noisy_path, sr=SR, mono=True)
    noisy_wav = to_mono_float32(noisy_wav)

    ss_wav = to_mono_float32(spectral_subtraction(noisy_wav, sr=SR))
    wiener_wav = to_mono_float32(wiener_filter(noisy_wav, sr=SR))

    ai_fn, ai_info = get_cached_ai_denoiser(model_path_override)
    ai_wav = None
    ai_label = None
    if ai_fn is not None:
        ai_wav = to_mono_float32(ai_fn(noisy_wav, sr=SR))
        ai_label = "U-Net (Yapay Zeka)"
        status_note = f"Tamamlandı — Gerçek U-Net modeli aktif (`{os.path.basename(ai_info)}`)."
    elif use_mock_ai:
        ai_wav = to_mono_float32(wiener_filter(noisy_wav, sr=SR, over_sub=1.35, floor=0.06))
        ai_label = "U-Net [Simülasyon]"
        status_note = (
            f"Tamamlandı — Gerçek U-Net modeli henüz bulunamadı ({ai_info}). "
            "Arayüz testi için simülasyon çıktısı gösteriliyor."
        )
    else:
        status_note = (
            f"Tamamlandı — Klasik yöntemler çalıştırıldı. U-Net ağırlık dosyası bulunamadı ({ai_info}); "
            "`models/unet_model.pth` dosyasını oluşturmak için `python src/model.py` (veya Colab Hücre 2) çalıştırın."
        )

    clean_wav = None
    if clean_ref_path and os.path.isfile(clean_ref_path):
        clean_wav, _ = librosa.load(clean_ref_path, sr=SR, mono=True)
        clean_wav = to_mono_float32(clean_wav)

    methods_data: list[tuple[str, np.ndarray]] = [
        ("Gürültülü (Orijinal)", noisy_wav),
        ("Spectral Subtraction", ss_wav),
        ("Wiener Filtresi", wiener_wav),
    ]
    if ai_wav is not None and ai_label is not None:
        methods_data.append((ai_label, ai_wav))

    score_rows: list[dict] = []
    panels: list[tuple[str, np.ndarray, str]] = []
    for label, wav in methods_data:
        if clean_wav is not None:
            sc = evaluate_pair(clean_wav, wav, sr=SR, noisy=noisy_wav)
            score_rows.append({"method": label, **sc})
            sub_parts = [f"SNR: {sc['snr_db']:.1f} dB"]
            if sc["stoi"] is not None:
                sub_parts.append(f"STOI: {sc['stoi']:.3f}")
            subtitle = " | ".join(sub_parts)
        else:
            subtitle = ""
        panels.append((label, wav, subtitle))

    spec_img = create_spectrogram_image(panels, sr=SR)
    metrics_md = format_metrics_markdown(score_rows, has_clean_ref=(clean_wav is not None))

    return (
        _to_int16_audio(noisy_wav, SR),
        _to_int16_audio(ss_wav, SR),
        _to_int16_audio(wiener_wav, SR),
        _to_int16_audio(ai_wav, SR) if ai_wav is not None else None,
        spec_img,
        metrics_md,
        status_note,
    )


# ---------------------------------------------------------------------------
# 5. Toplu Test Raporları Sekmesi
# ---------------------------------------------------------------------------
def load_batch_reports():
    """`results/` klasöründeki tablo ve grafikleri okur."""
    results_dir = os.path.join(_ROOT_DIR, "results")
    csv_path = os.path.join(results_dir, "summary_table.csv")
    overall_png = os.path.join(results_dir, "overall_comparison.png")
    noise_png = os.path.join(results_dir, "noise_type_comparison.png")
    loss_png = os.path.join(results_dir, "training_loss.png")

    if os.path.isfile(csv_path):
        lines = [
            "### Kayıtlı Toplu Değerlendirme Özeti (`results/summary_table.csv`)",
            "| Yöntem | Dosya Sayısı | Ort. SNR (dB) | Ort. ΔSNR (dB) | Ort. STOI | Ort. PESQ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        with open(csv_path, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                lines.append(
                    f"| {row.get('method', '')} | {row.get('count', '')} | "
                    f"{row.get('snr_db', 'N/A')} | {row.get('snr_improvement_db', 'N/A')} | "
                    f"{row.get('stoi', 'N/A')} | {row.get('pesq', '') or 'N/A'} |"
                )
        table_md = "\n".join(lines)
    else:
        table_md = (
            "### Henüz kayıtlı toplu rapor yok\n"
            "Gerçek test seti üzerinde tablo ve grafik üretmek için terminalde veya Colab'da "
            "`python src/evaluate.py` komutunu çalıştırdıktan sonra aşağıdaki **Raporları Yenile** "
            "butonuna basın."
        )

    return (
        table_md,
        overall_png if os.path.isfile(overall_png) else None,
        noise_png if os.path.isfile(noise_png) else None,
        loss_png if os.path.isfile(loss_png) else None,
    )


# ---------------------------------------------------------------------------
# 6. Gradio Arayüz Kurulumu (Gradio 5 ve 6 Uyumlu)
# ---------------------------------------------------------------------------
def build_demo(model_path: str | None = None) -> tuple[gr.Blocks, dict]:
    preset_choices, preset_registry = get_demo_presets()
    default_preset = preset_choices[0] if preset_choices else None

    theme = gr.themes.Soft(primary_hue="blue", secondary_hue="slate")
    blocks_kwargs: dict = {"title": "Ekip 6 — Ses Temizleme Demosu"}
    launch_theme_kwargs: dict = {}
    if "theme" in inspect.signature(gr.Blocks.__init__).parameters:
        blocks_kwargs["theme"] = theme
    elif "theme" in inspect.signature(gr.Blocks.launch).parameters:
        launch_theme_kwargs["theme"] = theme

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.Markdown(
            "# Ekip 6 — Konuşma Sesini Gürültüden Temizleme Demosu\n"
            "Trafik, kafe uğultusu, rüzgâr veya makine gürültüsü içeren bir kayıttan "
            "**klasik yöntemleri** (`Spectral Subtraction` & `Wiener`) ve "
            "**yapay zeka modelini** (`U-Net`) yan yana dinleyin, ses fotoğraflarını "
            "(spektrogram) ve sayısal puanlarını karşılaştırın."
        )
        gr.Markdown(build_status_markdown(model_path))

        with gr.Tabs():
            with gr.Tab("Canlı Ses Temizleme Demosu"):
                with gr.Row():
                    preset_dd = gr.Dropdown(
                        choices=preset_choices,
                        value=default_preset,
                        label="Hazır Örnek Seç (Tek Tıkla Test)",
                        scale=3,
                    )
                    load_preset_btn = gr.Button(
                        "Örneği Yükle ve Temizle",
                        variant="secondary",
                        scale=1,
                    )

                with gr.Row():
                    noisy_in = gr.Audio(
                        sources=["upload", "microphone"],
                        type="filepath",
                        label="Gürültülü Ses (Dosya Yükle veya Mikrofonla Kaydet)",
                    )
                    clean_in = gr.Audio(
                        sources=["upload"],
                        type="filepath",
                        label="Temiz Referans Ses (Opsiyonel — Puan Hesabı İçin)",
                    )

                with gr.Row():
                    mock_chk = gr.Checkbox(
                        value=True,
                        label="Gerçek U-Net ağırlığı (models/unet_model.pth) yoksa arayüz testi için simülasyon çıktısı göster",
                    )
                    run_btn = gr.Button("Sesi Temizle ve Karşılaştır", variant="primary")

                status_box = gr.Markdown("Durum: Hazır. Yukarıdan hazır örnek seçebilir veya kendi sesinizi yükleyebilirsiniz.")

                gr.Markdown("### Ses Çıktıları (Yan Yana Dinle)")
                with gr.Row():
                    out_noisy = gr.Audio(type="numpy", interactive=False, label="1. Orijinal Gürültülü")
                    out_ss = gr.Audio(type="numpy", interactive=False, label="2. Spectral Subtraction")
                    out_wiener = gr.Audio(type="numpy", interactive=False, label="3. Wiener Filtresi")
                    out_ai = gr.Audio(type="numpy", interactive=False, label="4. Yapay Zeka (U-Net)")

                spec_out = gr.Image(
                    type="numpy",
                    interactive=False,
                    label="Spektrogram (Ses Fotoğrafı) Karşılaştırması",
                )
                metrics_out = gr.Markdown("")

                def _run_wrapper(noisy_file, clean_file, mock_flag):
                    return process_audio(
                        noisy_file,
                        clean_file,
                        use_mock_ai=mock_flag,
                        model_path_override=model_path,
                    )

                def _preset_and_run(label, mock_flag):
                    n_path, c_path = load_preset_files(label, preset_registry)
                    results = process_audio(
                        n_path,
                        c_path,
                        use_mock_ai=mock_flag,
                        model_path_override=model_path,
                    )
                    return (n_path, c_path) + results

                run_btn.click(
                    fn=_run_wrapper,
                    inputs=[noisy_in, clean_in, mock_chk],
                    outputs=[out_noisy, out_ss, out_wiener, out_ai, spec_out, metrics_out, status_box],
                )
                load_preset_btn.click(
                    fn=_preset_and_run,
                    inputs=[preset_dd, mock_chk],
                    outputs=[noisy_in, clean_in, out_noisy, out_ss, out_wiener, out_ai, spec_out, metrics_out, status_box],
                )

            with gr.Tab("Toplu Test Seti Raporu ve Grafikler"):
                init_md, init_overall, init_noise, init_loss = load_batch_reports()
                refresh_btn = gr.Button("Raporları Yenile / Kontrol Et", variant="secondary")
                batch_md = gr.Markdown(init_md)
                with gr.Row():
                    overall_img = gr.Image(
                        value=init_overall,
                        type="filepath",
                        interactive=False,
                        label="Genel Performans Karşılaştırması",
                    )
                    noise_img = gr.Image(
                        value=init_noise,
                        type="filepath",
                        interactive=False,
                        label="Gürültü Türü Kırılımı",
                    )
                loss_img = gr.Image(
                    value=init_loss,
                    type="filepath",
                    interactive=False,
                    label="2D U-Net Eğitim ve Doğrulama Hata (Loss) Grafiği",
                )
                refresh_btn.click(
                    fn=load_batch_reports,
                    inputs=[],
                    outputs=[batch_md, overall_img, noise_img, loss_img],
                )

    return demo, launch_theme_kwargs


# ---------------------------------------------------------------------------
# 7. Öz-Test ve Başlatma
# ---------------------------------------------------------------------------
def run_self_test(save_preview: str | None = None) -> None:
    """Gradio sunucusunu açmadan tüm işleme ve spektrogram hattını doğrular."""
    choices, registry = get_demo_presets()
    assert choices, "Hazır örnek listesi boş!"
    n_path, c_path = load_preset_files(choices[0], registry)
    assert n_path and os.path.isfile(n_path), "Gürültülü örnek dosyası oluşmadı!"
    assert c_path and os.path.isfile(c_path), "Temiz örnek dosyası oluşmadı!"

    # 1) Temiz referanslı tam test
    o_n, o_ss, o_w, o_ai, spec, md, status = process_audio(n_path, c_path, use_mock_ai=True)
    for name, audio_tuple in [("noisy", o_n), ("ss", o_ss), ("wiener", o_w), ("ai", o_ai)]:
        assert audio_tuple is not None, f"{name} çıktısı None!"
        sr_out, arr = audio_tuple
        assert sr_out == SR and arr.dtype == np.int16 and len(arr) > 0, f"{name} format hatası!"
    assert spec is not None and spec.ndim == 3 and spec.shape[2] == 3, "Spektrogram RGB değil!"
    assert "SNR (dB)" in md and "STOI" in md, "Skor tablosu eksik!"

    if save_preview:
        plt.imsave(save_preview, spec)

    # 2) Referanssız (gerçek kullanıcı yüklemesi) testi
    o_n2, o_ss2, o_w2, o_ai2, spec2, md2, _ = process_audio(n_path, None, use_mock_ai=False)
    assert o_n2 is not None and o_ss2 is not None and o_w2 is not None
    assert o_ai2 is None, "Model yokken use_mock_ai=False durumunda ai çıktısı None olmalı!"
    assert spec2 is not None and "Temiz Referans Ses" in md2

    print(f"[Öz-Test OK] Örnek: {choices[0]}")
    print(f"[Öz-Test OK] Spektrogram boyutu: {spec.shape}")
    print(f"[Öz-Test OK] Durum: {status}")


def _in_colab() -> bool:
    return "COLAB_RELEASE_TAG" in os.environ or "google.colab" in sys.modules


def main() -> None:
    parser = argparse.ArgumentParser(description="Ekip 6 Ses Temizleme Gradio Demo Arayüzü")
    parser.add_argument("--port", type=int, default=7860, help="Yerel port numarası (varsayılan: 7860)")
    parser.add_argument("--share", action="store_true", help="Dışarıdan erişilen canlı link oluştur (gradio.live)")
    parser.add_argument("--model-path", default=None, help="Özel better_unet.pth dosya yolu")
    parser.add_argument("--self-test", action="store_true", help="Sunucu açmadan işleme hattını test et")
    parser.add_argument("--save-preview", default=None, help="Öz-test spektrogram görselini dosyaya kaydet")
    args = parser.parse_args()

    if args.self_test:
        run_self_test(save_preview=args.save_preview)
        return

    demo, launch_theme_kwargs = build_demo(model_path=args.model_path)
    demo.launch(
        server_port=args.port,
        share=args.share or _in_colab(),
        **launch_theme_kwargs,
    )


if __name__ == "__main__":
    main()
