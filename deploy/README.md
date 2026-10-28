# Barcode OCR service

Python service for the web app. Other services call it over HTTP.

Needs in the build context: `barcode_ocr/`, `deploy/`, `models/barcode_obb.onnx`.

## Run

```sh
# local
.venv/bin/python -m uvicorn deploy.api:app --port 8000

# docker (from project root)
docker build -f deploy/Dockerfile -t barcode-ocr .
docker run -p 8000:8000 barcode-ocr
```

## API

- `GET /health` -> `{"ok": true, "weights": "barcode_obb.onnx"}`
- `POST /read` multipart field `image`, optional `?fast=true` (skips slow deblur variants)
  -> `{"barcodes": [{"text", "source", "format", "checksum_ok", "barcode_box", ...}]}`

```sh
curl -F image=@photo.jpg http://localhost:8000/read
```

Errors: `400` unreadable image, `413` over 15 MB.

Keep the service on an internal network; it has no auth.
