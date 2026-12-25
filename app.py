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
import html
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

APP_CSS = """
.gradio-container {max-width: 1180px !important; margin: 0 auto !important;}
#app-header {padding: 10px 2px 6px;}
#app-header h1 {font-size: 1.6rem; font-weight: 650; margin: 0 0 4px; letter-spacing: -0.01em; color: var(--body-text-color);}
#app-header p {margin: 0; color: var(--body-text-color-subdued); font-size: .95rem; line-height: 1.45;}
.chip-row {display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px;}
.chip {display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px; font-size: .8rem; border: 1px solid var(--border-color-primary); background: var(--block-background-fill); color: var(--body-text-color);}
.dot {width: 7px; height: 7px; border-radius: 50%; display: inline-block;}
.dot.ok {background: #16a34a;}
.dot.wait {background: #d97706;}
.section-title {font-size: .78rem; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; color: var(--body-text-color-subdued); margin: 2px 0 6px;}
.metrics-table {width: 100%; border-collapse: collapse; font-size: .9rem;}
.metrics-table th {text-align: left; font-weight: 600; font-size: .8rem; color: var(--body-text-color-subdued); border-bottom: 1px solid var(--border-color-primary); padding: 8px 10px;}
.metrics-table th.num {text-align: right;}
.metrics-table td {padding: 8px 10px; border-bottom: 1px solid var(--border-color-primary); font-variant-numeric: tabular-nums; color: var(--body-text-color);}
.metrics-table .num {text-align: right;}
.metrics-table .best {font-weight: 650; color: var(--color-accent);}
.note {font-size: .82rem; color: var(--body-text-color-subdued); margin-top: 8px; line-height: 1.45;}
.status-line {font-size: .85rem; color: var(--body-text-color-subdued); margin-top: 4px;}
footer {display: none !important;}
"""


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


def build_header_html(model_path: str | None = None) -> str:
    ai_fn, ai_info = get_cached_ai_denoiser(model_path)
    if ai_fn is not None:
        unet_chip = (
            f'<span class="chip"><span class="dot ok"></span>'
            f'U-Net &middot; Hazır ({html.escape(os.path.basename(ai_info))})</span>'
        )
    else:
        unet_chip = (
            '<span class="chip"><span class="dot wait"></span>'
            'U-Net &middot; Model bekleniyor</span>'
        )
    if PESQ_AVAILABLE:
        pesq_chip = '<span class="chip"><span class="dot ok"></span>PESQ &middot; Aktif</span>'
    else:
        pesq_chip = '<span class="chip"><span class="dot wait"></span>PESQ &middot; Colab\'da aktif</span>'

    return (
        '<div id="app-header">'
        '<h1>Konuşma Sesi Gürültü Temizleme</h1>'
        '<p>Klasik sinyal işleme (Spectral Subtraction, Wiener) ile hafif 2D U-Net modelini '
        'aynı kayıt üzerinde dinleyin, spektrogramlarını ve skorlarını karşılaştırın. '
        '&nbsp;&middot;&nbsp; Ekip 6 &middot; VoiceBank-DEMAND</p>'
        '<div class="chip-row">'
        '<span class="chip"><span class="dot ok"></span>Klasik yöntemler &middot; Hazır</span>'
        f'{unet_chip}'
        f'{pesq_chip}'
        '</div>'
        '</div>'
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
        dpi=130,
        squeeze=False,
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    fig.patch.set_facecolor("white")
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
        ax.set_title(full_title, fontsize=10, fontweight="bold", color="#1f2937", pad=7)
        ax.set_xlabel("Süre (sn)" if idx >= (nrows - 1) * ncols else "", fontsize=8.8, color="#374151")
        ax.set_ylabel("Frekans (Hz)" if idx % ncols == 0 else "", fontsize=8.8, color="#374151")
        ax.tick_params(labelsize=8.5, colors="#4b5563")

    for extra_idx in range(n_panels, len(flat_axes)):
        flat_axes[extra_idx].set_visible(False)

    if last_img is not None:
        cbar = fig.colorbar(last_img, ax=flat_axes[:n_panels].tolist(), format="%+2.0f", shrink=0.92, pad=0.02)
        cbar.set_label("dB", fontsize=9, color="#374151")
        cbar.ax.tick_params(labelsize=8.5, colors="#4b5563")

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


def format_metrics_html(score_rows: list[dict], has_clean_ref: bool) -> str:
    """Ölçüm sonuçlarını sade ve okunaklı HTML tablosuna çevirir."""
    if not has_clean_ref:
        return (
            '<div class="note">Temiz Referans Ses verilmediği için SNR / STOI / PESQ hesaplanmadı. '
            'Skor görmek için hazır bir örnek seçin veya temiz referans kaydı yükleyin.</div>'
        )

    best_snr = max((r["snr_db"] for r in score_rows if r["snr_db"] is not None), default=None)
    best_delta = max(
        (r["snr_improvement_db"] for r in score_rows if r["snr_improvement_db"] is not None),
        default=None,
    )
    best_stoi = max((r["stoi"] for r in score_rows if r["stoi"] is not None), default=None)
    best_pesq = max((r["pesq"] for r in score_rows if r["pesq"] is not None), default=None)

    def _cell(val: float | None, best: float | None, fmt: str) -> str:
        text = _fmt_num(val, fmt)
        is_best = val is not None and best is not None and abs(val - best) < 1e-6 and text != "N/A"
        cls = "num best" if is_best else "num"
        return f'<td class="{cls}">{text}</td>'

    rows_html = []
    for r in score_rows:
        method = html.escape(str(r["method"]))
        rows_html.append(
            f"<tr>"
            f"<td>{method}</td>"
            f"{_cell(r['snr_db'], best_snr, '.2f')}"
            f"{_cell(r['snr_improvement_db'], best_delta, '+.2f')}"
            f"{_cell(r['stoi'], best_stoi, '.4f')}"
            f"{_cell(r['pesq'], best_pesq, '.2f')}"
            f"</tr>"
        )

    note = (
        '<div class="note">SNR: gürültü azalma &middot; '
        'STOI: anlaşılırlık (0–1) &middot; '
        'PESQ: algısal kalite</div>'
    )
    if not PESQ_AVAILABLE:
        note += '<div class="note">PESQ bu ortamda kurulu değil; Colab\'da hesaplanır.</div>'

    return (
        '<table class="metrics-table">'
        '<thead><tr>'
        '<th>Yöntem</th>'
        '<th class="num">SNR (dB)</th>'
        '<th class="num">&Delta;SNR (dB)</th>'
        '<th class="num">STOI</th>'
        '<th class="num">PESQ</th>'
        '</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody>'
        '</table>'
        f'{note}'
    )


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
            '<div class="note">Önce bir ses dosyası yükleyin veya hazır bir örnek seçin.</div>',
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
    metrics_html = format_metrics_html(score_rows, has_clean_ref=(clean_wav is not None))

    return (
        _to_int16_audio(noisy_wav, SR),
        _to_int16_audio(ss_wav, SR),
        _to_int16_audio(wiener_wav, SR),
        _to_int16_audio(ai_wav, SR) if ai_wav is not None else None,
        spec_img,
        metrics_html,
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
        rows_html = []
        with open(csv_path, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                method = html.escape(str(row.get("method", "")))
                count = html.escape(str(row.get("count", "")))
                snr = html.escape(str(row.get("snr_db", "N/A")))
                dsnr = html.escape(str(row.get("snr_improvement_db", "N/A")))
                stoi_v = html.escape(str(row.get("stoi", "N/A")))
                pesq_v = html.escape(str(row.get("pesq", "") or "N/A"))
                rows_html.append(
                    f"<tr>"
                    f"<td>{method}</td>"
                    f'<td class="num">{count}</td>'
                    f'<td class="num">{snr}</td>'
                    f'<td class="num">{dsnr}</td>'
                    f'<td class="num">{stoi_v}</td>'
                    f'<td class="num">{pesq_v}</td>'
                    f"</tr>"
                )
        table_html = (
            '<table class="metrics-table">'
            '<thead><tr>'
            '<th>Yöntem</th>'
            '<th class="num">Dosya</th>'
            '<th class="num">SNR (dB)</th>'
            '<th class="num">&Delta;SNR (dB)</th>'
            '<th class="num">STOI</th>'
            '<th class="num">PESQ</th>'
            '</tr></thead>'
            f'<tbody>{"".join(rows_html)}</tbody>'
            '</table>'
            '<div class="note">Kaynak: <code>results/summary_table.csv</code></div>'
        )
    else:
        table_html = (
            '<div class="note">Henüz kayıtlı rapor yok. Colab Hücre 3\'ü veya '
            '<code>python src/evaluate.py</code> komutunu çalıştırıp '
            '"Raporları yenile"ye basın.</div>'
        )

    return (
        table_html,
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

    theme = gr.themes.Soft(
        primary_hue=gr.themes.colors.indigo,
        secondary_hue=gr.themes.colors.slate,
        neutral_hue=gr.themes.colors.slate,
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
        radius_size=gr.themes.sizes.radius_md,
    ).set(
        body_background_fill="#f7f8fa",
        block_border_width="1px",
        block_shadow="0 1px 2px rgba(16,24,40,0.04)",
        button_primary_background_fill="*primary_600",
        button_primary_background_fill_hover="*primary_700",
    )

    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    launch_params = inspect.signature(gr.Blocks.launch).parameters
    blocks_kwargs: dict = {"title": "Ses Temizleme Demosu"}
    launch_kwargs: dict = {}
    if "theme" in blocks_params:
        blocks_kwargs["theme"] = theme
    elif "theme" in launch_params:
        launch_kwargs["theme"] = theme
    if "css" in blocks_params:
        blocks_kwargs["css"] = APP_CSS
    elif "css" in launch_params:
        launch_kwargs["css"] = APP_CSS

    waveform_opts = gr.WaveformOptions(
        waveform_color="#c7cdd8",
        waveform_progress_color="#4f46e5",
    )

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(build_header_html(model_path))

        with gr.Tabs():
            with gr.Tab("Canlı Demo"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, variant="panel"):
                        gr.HTML('<div class="section-title">Girdi</div>')
                        preset_dd = gr.Dropdown(
                            choices=preset_choices,
                            value=default_preset,
                            label="Hazır örnek",
                        )
                        load_preset_btn = gr.Button(
                            "Örneği yükle",
                            variant="secondary",
                            size="sm",
                        )
                        noisy_in = gr.Audio(
                            sources=["upload", "microphone"],
                            type="filepath",
                            label="Gürültülü kayıt",
                            waveform_options=waveform_opts,
                        )
                        with gr.Accordion("Temiz referans (opsiyonel, skor için)", open=False):
                            clean_in = gr.Audio(
                                sources=["upload"],
                                type="filepath",
                                label="Temiz referans",
                                waveform_options=waveform_opts,
                            )
                        with gr.Accordion("Gelişmiş", open=False):
                            mock_chk = gr.Checkbox(
                                value=True,
                                label="U-Net modeli yoksa simülasyon çıktısı göster",
                            )
                        run_btn = gr.Button(
                            "Temizle ve karşılaştır",
                            variant="primary",
                            size="lg",
                        )

                    with gr.Column(scale=6, variant="panel"):
                        gr.HTML('<div class="section-title">Çıktılar</div>')
                        with gr.Row():
                            out_noisy = gr.Audio(
                                type="numpy",
                                interactive=False,
                                label="Gürültülü (orijinal)",
                                waveform_options=waveform_opts,
                            )
                            out_ss = gr.Audio(
                                type="numpy",
                                interactive=False,
                                label="Spectral Subtraction",
                                waveform_options=waveform_opts,
                            )
                        with gr.Row():
                            out_wiener = gr.Audio(
                                type="numpy",
                                interactive=False,
                                label="Wiener filtresi",
                                waveform_options=waveform_opts,
                            )
                            out_ai = gr.Audio(
                                type="numpy",
                                interactive=False,
                                label="U-Net (yapay zeka)",
                                waveform_options=waveform_opts,
                            )
                        status_box = gr.Markdown(
                            "Hazır. Bir örnek seçin veya kayıt yükleyin.",
                            elem_classes=["status-line"],
                        )

                with gr.Column(variant="panel"):
                    gr.HTML('<div class="section-title">Spektrogram karşılaştırması</div>')
                    spec_out = gr.Image(
                        type="numpy",
                        interactive=False,
                        show_label=False,
                    )

                with gr.Column(variant="panel"):
                    gr.HTML('<div class="section-title">Skorlar</div>')
                    metrics_out = gr.HTML('<div class="note">Sonuçlar burada görünecek.</div>')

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

            with gr.Tab("Toplu Değerlendirme"):
                init_html, init_overall, init_noise, init_loss = load_batch_reports()
                with gr.Column(variant="panel"):
                    gr.HTML('<div class="section-title">Özet tablo</div>')
                    refresh_btn = gr.Button("Raporları yenile", variant="secondary", size="sm")
                    batch_html = gr.HTML(init_html)
                with gr.Row():
                    overall_img = gr.Image(
                        value=init_overall,
                        type="filepath",
                        interactive=False,
                        label="Genel karşılaştırma",
                    )
                    noise_img = gr.Image(
                        value=init_noise,
                        type="filepath",
                        interactive=False,
                        label="Gürültü türüne göre",
                    )
                loss_img = gr.Image(
                    value=init_loss,
                    type="filepath",
                    interactive=False,
                    label="U-Net eğitim / doğrulama kaybı",
                )
                refresh_btn.click(
                    fn=load_batch_reports,
                    inputs=[],
                    outputs=[batch_html, overall_img, noise_img, loss_img],
                )

    return demo, launch_kwargs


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
    parser.add_argument("--model-path", default=None, help="Özel model (.pth) dosya yolu")
    parser.add_argument("--self-test", action="store_true", help="Sunucu açmadan işleme hattını test et")
    parser.add_argument("--save-preview", default=None, help="Öz-test spektrogram görselini dosyaya kaydet")
    args = parser.parse_args()

    if args.self_test:
        run_self_test(save_preview=args.save_preview)
        return

    demo, launch_kwargs = build_demo(model_path=args.model_path)
    demo.launch(
        server_port=args.port,
        share=args.share or _in_colab(),
        **launch_kwargs,
    )


if __name__ == "__main__":
    main()
