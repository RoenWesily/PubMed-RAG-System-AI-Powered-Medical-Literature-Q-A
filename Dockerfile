FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# libgomp is used by scikit-learn/FAISS wheels at runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-deploy.txt ./requirements-deploy.txt
RUN pip install --upgrade "pip>=24.3,<27" "setuptools>=75,<82" wheel \
    && pip install --only-binary=:all: --upgrade-strategy=only-if-needed -r requirements-deploy.txt

COPY . .
RUN mkdir -p /app/models /app/uploads /app/artifacts /app/data

EXPOSE 8000
CMD ["uvicorn", "ehai.main:app", "--host", "0.0.0.0", "--port", "8000"]
