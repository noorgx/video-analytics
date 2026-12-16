FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir opencv-python-headless==4.12.0.88 supervision==0.34.0 trackers==2.7.1 httpx==0.29.0 fastapi==0.168.1 "uvicorn[standard]==0.58.0" numpy
WORKDIR /app
COPY va/__init__.py va/analytics.py va/
COPY cameras.json .
USER 10001
CMD ["uvicorn", "va.analytics:app", "--host", "0.0.0.0", "--port", "8080"]
