FROM python:3.11-slim

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements-web.txt .
RUN python -m pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN python -m pip install --no-cache-dir -r requirements-web.txt
COPY website/app.py website/index.html ./website/
COPY yolov8n.pt ./

EXPOSE 5000
CMD ["sh", "-c", "gunicorn website.app:app --bind 0.0.0.0:${PORT:-5000} --workers 1 --timeout 600"]
