# Small image for free hosting (Render free tier: 512 MB RAM). No PyTorch: the models run on onnxruntime
# from models/*.onnx (made by scripts/export_onnx.py). Uses about 200 MB of memory.
# The full image with PyTorch is still docker/Dockerfile (used by docker compose).
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PUBLIC_DEMO=1 PORT=8000
COPY requirements-render.txt .
RUN pip install --no-cache-dir -r requirements-render.txt
COPY src ./src
COPY api ./api
COPY ui ./ui
COPY models/*.onnx models/*.onnx.json ./models/
COPY reports ./reports
COPY samples ./samples
EXPOSE 8000
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
