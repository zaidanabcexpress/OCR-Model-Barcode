# Barcode OCR

Finds barcodes in a photo and reads their number. It is built to keep working on hard captures:
low light, blur, motion, noise, JPEG artifacts, glare, shadows, low contrast and rotated labels.

## How it works

1. **Quality check and enhancement** (`barcode_ocr/enhance.py`). The image is measured for brightness,
   contrast, sharpness and noise. Depending on the result it is denoised, gamma-corrected, CLAHE-equalized,
   de-glared and sharpened before detection.
2. **Detection** (`models/barcode_obb.pt`). A YOLO11n-OBB model finds two oriented boxes per barcode:
   `barcode` (the bars) and `number` (the printed digits line). Oriented boxes give tight crops for
   rotated and vertical barcodes.
3. **Decoding**. Each bars box is rectified and passed to zxing-cpp. If decoding fails, the crop is
   retried over many enhancement variants: CLAHE, gamma, Retinex, unsharp mask, Wiener deblur for
   defocus, Wiener deblur for horizontal motion, NL-means denoise, Otsu and adaptive binarization,
   glare inpainting and inversion, at several scales.
4. **OCR** (RapidOCR). The number line is rectified, turned upright and read. This is a second opinion
   when the bars decode, and the answer when they do not (for example on bars that are too blurred).
5. **Reconcile**. The decoded value wins. OCR text is compared with it (`agree`) and EAN/UPC check
   digits are verified (`checksum_ok`).

If the detector finds nothing, zxing scans the whole original and enhanced image as a last resort.

## Data

`scripts/prepare_data.py` builds `data/yolo`:

- **Real**: the 11 images of [UniqueData/ocr-barcodes-detection](https://huggingface.co/datasets/UniqueData/ocr-barcodes-detection).
  Its polygons mark the number line only, so the bars box is derived by rotating the image to the
  number line and scanning the rows beside it for bar texture. Images 0-7 train (30 rotated, cropped and
  degraded copies each), images 8-10 are held out for validation. Label previews go to `data/preview`.
- **Synthetic**: 1600 rendered barcodes (EAN-13, UPC-A, EAN-8, Code 128 alphanumeric, Code 39) pasted
  with rotation and perspective on backgrounds cut from the real photos.

Every sample passes through `barcode_ocr/degrade.py`, which applies random low light, overexposure,
shadow, glare, colour cast, Gaussian, motion and defocus blur, downscaling, noise and JPEG compression.

The dataset licence is CC BY-NC-ND 4.0: non-commercial use only.

## Results

Benchmark on the 11 UniqueData images (`scripts/evaluate.py`), each degraded 11 ways, 132 reads in total.
Plain zxing on the raw image gets 61%; this pipeline gets 81%. Weak spots: very dark (2/11),
dark plus blur (6/11) and motion blur (8/11). Images 0-7 were seen in training, 8-10 were not, so
treat the number as an estimate, not a guarantee.

Serial number = the top barcode, model = the last (bottom) barcode. With one barcode, EAN/UPC counts as model.

## Use

```sh
uv venv -p 3.12 .venv && uv pip install --python .venv -r requirements.txt

# read images or folders; annotated copies go to outputs/
.venv/bin/python predict.py datasets/ photo.jpg   # uses the newest weights from training
.venv/bin/python predict.py photo.jpg --fast   # skip deblur/binarization variants

# rebuild data, retrain, benchmark
.venv/bin/python scripts/prepare_data.py
.venv/bin/python scripts/train.py
.venv/bin/python scripts/evaluate.py --images 8,9,10
```

Web UI (upload or webcam, sliders to simulate low light, blur, noise, JPEG and glare):

```sh
uv pip install --python .venv gradio
.venv/bin/python app.py          # http://127.0.0.1:7860
.venv/bin/python app.py --lan    # also reachable from a phone on the same Wi-Fi
```

From Python:

```python
import cv2
from barcode_ocr import BarcodeReader

reader = BarcodeReader()
for r in reader.read(cv2.imread("photo.jpg")):
    print(r.text, r.source, r.format, r.checksum_ok)
```

Each result has `text` (final answer), `source` (`decoder`, `ocr` or `decoder+ocr`), `format`,
`decoded`, `decoded_with` (enhancement that made decoding work), `ocr_text`, `ocr_conf`, `agree`,
`checksum_ok`, `det_conf`, `barcode_box` and `number_box`.
