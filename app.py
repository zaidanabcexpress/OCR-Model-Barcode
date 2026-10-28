"""Web UI for testing the barcode reader.

Usage:
  python app.py           # http://127.0.0.1:7860
  python app.py --lan     # also reachable from a phone on the same Wi-Fi

Single image: upload or snap a photo, optionally degrade it with the sliders (dark, blur, noise, ...),
and see the detections, the read text and what the enhancement step did.
Bulk test: upload many images (or a .zip), optionally with expected codes, and get a results table,
accuracy, annotated images and CSV/JSON downloads.
"""
import argparse
import csv
import json
import re
import tempfile
import time
import zipfile
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from barcode_ocr import enhance
from barcode_ocr.pipeline import DEFAULT_WEIGHTS, RUN_WEIGHTS, BarcodeReader, draw, newest_weights

ROOT = Path(__file__).resolve().parent
LATEST = "latest training (newest weights file)"
WEIGHT_CHOICES = {
    LATEST: "latest",
    "trained model (models/barcode_obb.pt)": DEFAULT_WEIGHTS,
    "latest training checkpoint (runs/.../last.pt)": ROOT / "runs" / "barcode_obb" / "weights" / "last.pt",
    "no detector (zxing full-image only)": None,
}
PREFER = {"Serial number (top barcode)": "serial", "Model (last barcode)": "model", "Top to bottom": "top"}
KIND_LABEL = {"serial": "Serial number", "model": "Model", "other": "Other"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
EXAMPLES = sorted(str(p) for p in (ROOT / "datasets").glob("*.png")) + [
    str(ROOT / "data" / "raw" / "images" / f"{i}.png") for i in (8, 9, 10)
]
EXAMPLES = [e for e in EXAMPLES if Path(e).exists()]

_readers: dict[str, tuple[float, BarcodeReader]] = {}


def load_reader(path: Path) -> BarcodeReader:
    mtime = path.stat().st_mtime
    cached = _readers.get(str(path))
    # Reload when the weights file changed (training wrote a newer checkpoint).
    if cached is None or cached[0] != mtime:
        _readers[str(path)] = (mtime, BarcodeReader(path))
    return _readers[str(path)][1]


def get_reader(choice: str) -> tuple[BarcodeReader, str]:
    path = WEIGHT_CHOICES[choice]
    if path == "latest":
        path = newest_weights()
    if path is None:
        return load_none(), ""
    if not Path(path).exists():
        return load_none(), f"`{Path(path).relative_to(ROOT)}` not found yet, running without detector. "
    try:
        return load_reader(Path(path)), f"Detector: `{Path(path).relative_to(ROOT)}` · "
    except Exception:
        # The file can be half written while training saves a checkpoint.
        return load_none(), f"`{Path(path).name}` could not be loaded (training is writing it?), running without detector. "


def load_none() -> BarcodeReader:
    if "none" not in _readers:
        _readers["none"] = (0.0, BarcodeReader("none.pt"))
    return _readers["none"][1]


def apply_conditions(img, dark, blur, motion, noise, jpeg_q, glare):
    out = img
    if dark > 0:
        f = 1 - 0.9 * dark
        out = np.clip((out.astype(np.float32) / 255.0) ** (1 + dark) * f * 255, 0, 255).astype(np.uint8)
    if glare > 0:
        h, w = out.shape[:2]
        mask = np.zeros((h, w), np.float32)
        cv2.ellipse(mask, (w // 2, h // 2), (w // 4, h // 8), -20, 0, 360, 1, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), max(h, w) / 30) * glare
        out = np.clip(out.astype(np.float32) + mask[..., None] * 255, 0, 255).astype(np.uint8)
    if blur > 0:
        out = cv2.GaussianBlur(out, (0, 0), blur * max(out.shape[:2]) / 1000)
    if motion > 1:
        n = int(motion * max(out.shape[:2]) / 1000) | 1
        k = np.zeros((n, n), np.float32)
        k[n // 2, :] = 1.0 / n
        out = cv2.filter2D(out, -1, k)
    if noise > 0:
        out = np.clip(out.astype(np.float32) + np.random.default_rng(0).normal(0, noise, out.shape), 0, 255).astype(np.uint8)
    if jpeg_q < 100:
        _, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_q)])
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out


def run(image, weights, prefer, deep, dark, blur, motion, noise, jpeg_q, glare):
    if image is None:
        raise gr.Error("Upload or capture an image first.")
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    # Very large photos: cap the size so the sliders behave the same and the UI stays fast.
    bgr = enhance.resize_max(bgr, 2400)
    bgr = apply_conditions(bgr, dark, blur, motion, noise, jpeg_q, glare)

    reader, note = get_reader(weights)
    q = enhance.analyze(bgr)
    t0 = time.perf_counter()
    results = reader.read(bgr, deep=deep, prefer=PREFER[prefer])
    dt = time.perf_counter() - t0

    rows = [[i + 1, r.text or "—", r.kind or "", r.source, r.format or "", r.decoded or "", r.decoded_with or "",
             r.ocr_text or "", "" if r.ocr_conf is None else f"{r.ocr_conf:.2f}",
             {True: "yes", False: "NO", None: ""}[r.agree], {True: "valid", False: "INVALID", None: "n/a"}[r.checksum_ok],
             "" if r.det_conf is None else f"{r.det_conf:.2f}"]
            for i, r in enumerate(results)]

    flags = [n for n, v in (("dark", q.dark), ("overexposed", q.bright), ("low contrast", q.low_contrast),
                            ("blurry", q.blurry), ("noisy", q.noisy)) if v]
    summary = (
        f"{note}**{len(results)} barcode(s)** in {dt:.2f}s · "
        f"brightness {q.brightness:.0f} · contrast {q.contrast:.0f} · sharpness {q.sharpness:.0f} · noise {q.noise:.1f} · "
        f"conditions detected: {', '.join(flags) or 'good'}"
    )
    read = [r for r in results if r.text]
    if read:
        summary += f"\n\n## {KIND_LABEL.get(read[0].kind, '')}: `{read[0].text}`"
        if len(read) > 1:
            summary += "\n\nOther: " + "  ·  ".join(f"{KIND_LABEL.get(r.kind, '')} `{r.text}`" for r in read[1:])

    to_rgb = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
    return (to_rgb(bgr), to_rgb(enhance.auto_enhance(bgr, q)), to_rgb(draw(bgr, results)), summary, rows,
            [r.to_dict() for r in results])


def load_paths(files) -> list[Path]:
    """Uploaded files as image paths; .zip archives are extracted."""
    paths = []
    for f in files or []:
        f = Path(f)
        if f.suffix.lower() == ".zip":
            dest = Path(tempfile.mkdtemp(prefix="bulk_zip_"))
            with zipfile.ZipFile(f) as z:
                for m in z.infolist():
                    name = Path(m.filename)
                    # Skip folders, macOS metadata and anything that would escape the target folder.
                    if m.is_dir() or name.suffix.lower() not in IMAGE_EXTS or "__MACOSX" in name.parts or ".." in name.parts:
                        continue
                    out = dest / str(len(paths)) / name.name  # own folder keeps the original name and avoids clashes
                    out.parent.mkdir()
                    out.write_bytes(z.read(m))
                    paths.append(out)
        elif f.suffix.lower() in IMAGE_EXTS:
            paths.append(f)
    return paths


def parse_expected(text: str) -> dict[str, str]:
    """Lines of `filename,expected` (or tab / semicolon separated). The file extension is optional."""
    out = {}
    for line in (text or "").splitlines():
        parts = [p.strip() for p in re.split(r"[,;\t]", line, maxsplit=1)]
        if len(parts) == 2 and parts[0] and parts[1]:
            out[Path(parts[0]).stem.lower()] = parts[1].upper().replace(" ", "")
    return out


def run_bulk(files, expected_text, weights, prefer, deep, dark, blur, motion, noise, jpeg_q, glare,
             progress=gr.Progress()):
    paths = load_paths(files)
    if not paths:
        raise gr.Error("Upload images (or a .zip of images) first.")
    reader, note = get_reader(weights)
    expected = parse_expected(expected_text)
    out_dir = Path(tempfile.mkdtemp(prefix="bulk_results_"))
    rows, gallery, records = [], [], []
    for i, path in enumerate(progress.tqdm(paths, desc="Reading")):
        img = cv2.imread(str(path))
        if img is None:
            rows.append([path.name, "unreadable file", "", "", "", 0, "", "", "", ""])
            continue
        bgr = apply_conditions(enhance.resize_max(img, 2400), dark, blur, motion, noise, jpeg_q, glare)
        q = enhance.analyze(bgr)
        t0 = time.perf_counter()
        results = reader.read(bgr, deep=deep, prefer=PREFER[prefer])
        dt = time.perf_counter() - t0
        read = [r for r in results if r.text]
        primary = read[0] if read else None
        flags = [n for n, v in (("dark", q.dark), ("overexposed", q.bright), ("low contrast", q.low_contrast),
                                ("blurry", q.blurry), ("noisy", q.noisy)) if v]
        exp = expected.get(path.stem.lower(), "")
        if exp:
            match = "primary" if primary and primary.text == exp else ("other" if any(r.text == exp for r in read) else "MISS")
        else:
            match = ""
        annotated = out_dir / f"{i + 1:03d}_{path.stem}_pred.jpg"  # index keeps same-named files apart
        cv2.imwrite(str(annotated), draw(bgr, results))
        gallery.append((str(annotated), f"{path.name}: {primary.text if primary else 'not read'}"))
        rows.append([path.name, primary.text if primary else "—", primary.kind if primary else "",
                     primary.source if primary else "", " · ".join(r.text for r in read[1:]), len(results),
                     ", ".join(flags) or "good", f"{dt:.2f}", exp, match])
        records.append({"file": path.name, "seconds": round(dt, 3), "expected": exp or None, "match": match or None,
                        "barcodes": [r.to_dict() for r in results]})

    headers = ["file", "primary", "kind", "source", "other codes", "boxes", "conditions", "seconds", "expected", "match"]
    csv_path = out_dir / "bulk_results.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)
    (out_dir / "bulk_results.json").write_text(json.dumps(records, ensure_ascii=False, indent=1))
    zip_path = out_dir / "annotated.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        for p in out_dir.glob("*_pred.jpg"):
            z.write(p, p.name)

    n = len(rows)
    n_read = sum(r[1] not in ("—", "unreadable file") for r in rows)
    times = [float(r[7]) for r in rows if r[7]]
    summary = (f"{note}**{n} image(s)** · primary code read in **{n_read}/{n}** ({n_read / n:.0%}) · "
               f"avg {np.mean(times) if times else 0:.2f}s per image")
    graded = [r for r in rows if r[9]]
    if graded:
        hit_p = sum(r[9] == "primary" for r in graded)
        hit_any = sum(r[9] in ("primary", "other") for r in graded)
        summary += (f"\n\n**Accuracy vs expected ({len(graded)} labeled):** primary correct {hit_p}/{len(graded)} "
                    f"({hit_p / len(graded):.0%}) · found anywhere {hit_any}/{len(graded)} ({hit_any / len(graded):.0%})")
    return summary, rows, gallery, [str(csv_path), str(out_dir / "bulk_results.json"), str(zip_path)]


def build() -> gr.Blocks:
    with gr.Blocks(title="Barcode OCR") as demo:
        gr.Markdown("# Barcode OCR\nDetect barcodes, decode the bars and OCR the number. "
                    "Use the sliders to simulate bad conditions.")
        with gr.Row():
            with gr.Column(scale=1, min_width=280):
                prefer = gr.Radio(list(PREFER), value=next(iter(PREFER)), label="Primary barcode")
                weights = gr.Dropdown(list(WEIGHT_CHOICES), value=next(iter(WEIGHT_CHOICES)), label="Detector")
                deep = gr.Checkbox(True, label="Deep enhancement (deblur, binarize; slower, reads more)")
                with gr.Accordion("Simulate conditions", open=True):
                    dark = gr.Slider(0, 1, 0, step=0.05, label="Low light")
                    blur = gr.Slider(0, 6, 0, step=0.25, label="Defocus blur")
                    motion = gr.Slider(0, 40, 0, step=1, label="Motion blur")
                    noise = gr.Slider(0, 50, 0, step=1, label="Noise")
                    jpeg_q = gr.Slider(5, 100, 100, step=5, label="JPEG quality (100 = off)")
                    glare = gr.Slider(0, 1, 0, step=0.05, label="Glare")
                    reset = gr.Button("Reset conditions", size="sm")
            with gr.Column(scale=3):
                with gr.Tabs():
                    with gr.Tab("Single image"):
                        with gr.Row():
                            with gr.Column(scale=1):
                                image = gr.Image(label="Photo", sources=["upload", "webcam", "clipboard"], type="numpy")
                                go = gr.Button("Read barcodes", variant="primary")
                                if EXAMPLES:
                                    gr.Examples(EXAMPLES, inputs=image, label="Examples")
                            with gr.Column(scale=2):
                                summary = gr.Markdown()
                                result = gr.Image(label="Result (red = bars, green = number)", interactive=False)
                        table = gr.Dataframe(
                            headers=["#", "text", "kind", "source", "format", "decoded", "decoded with", "OCR",
                                     "OCR conf", "agree", "checksum", "det conf"],
                            label="Barcodes", interactive=False, wrap=True)
                        with gr.Row():
                            degraded = gr.Image(label="Input after simulated conditions", interactive=False)
                            enhanced = gr.Image(label="After auto-enhancement", interactive=False)
                        with gr.Accordion("Raw JSON", open=False):
                            raw = gr.JSON()
                    with gr.Tab("Bulk test"):
                        with gr.Row():
                            files = gr.File(label="Images or a .zip of images", file_count="multiple",
                                            file_types=["image", ".zip"], type="filepath")
                            expected = gr.Textbox(
                                label="Expected codes (optional, for accuracy)", lines=6,
                                placeholder="one per line: filename,expected\nhisense_label.png,3TB75B26235A01743SJ0277\nimage 42,3TB75B26234J01742SJ0222")
                        bulk_go = gr.Button("Run bulk test", variant="primary")
                        bulk_summary = gr.Markdown()
                        bulk_table = gr.Dataframe(
                            headers=["file", "primary", "kind", "source", "other codes", "boxes", "conditions",
                                     "seconds", "expected", "match"],
                            label="Results", interactive=False, wrap=True)
                        bulk_downloads = gr.File(label="Download: CSV, JSON, annotated images (.zip)",
                                                 file_count="multiple", interactive=False)
                        bulk_gallery = gr.Gallery(label="Annotated", columns=4, height="auto", object_fit="contain")

        inputs = [image, weights, prefer, deep, dark, blur, motion, noise, jpeg_q, glare]
        outputs = [degraded, enhanced, result, summary, table, raw]
        go.click(run, inputs, outputs)
        prefer.change(run, inputs, outputs)
        image.upload(run, inputs, outputs)
        for s in (dark, blur, motion, noise, jpeg_q, glare):
            s.release(run, inputs, outputs)
        conds = [dark, blur, motion, noise, jpeg_q, glare]
        bulk_go.click(run_bulk, [files, expected, weights, prefer, deep, *conds],
                      [bulk_summary, bulk_table, bulk_gallery, bulk_downloads])
        reset.click(lambda: (0, 0, 0, 0, 100, 0), None, [dark, blur, motion, noise, jpeg_q, glare])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lan", action="store_true", help="listen on 0.0.0.0 so phones on the same network can open it")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    build().queue().launch(server_name="0.0.0.0" if args.lan else "127.0.0.1", server_port=args.port)
