# Build from the project root: docker build -f deploy/Dockerfile -t barcode-ocr .
FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY deploy/requirements.txt deploy/requirements.txt
RUN pip install --no-cache-dir -r deploy/requirements.txt
COPY barcode_ocr barcode_ocr
COPY deploy deploy
COPY models/barcode_obb.onnx models/barcode_obb.onnx
EXPOSE 8000
CMD ["uvicorn", "deploy.api:app", "--host", "0.0.0.0", "--port", "8000"]
