FROM python:3.11-slim

# Не создавать .pyc и сразу выводить stdout (логи видны в реальном времени)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore

# Рабочая директория; /app/out создаём заранее (на случай запуска без монтирования)
WORKDIR /app
RUN mkdir -p /app/out

# Сначала зависимости: этот слой кэшируется, пока requirements.txt не изменился
COPY requirements.txt .
RUN pip install -r requirements.txt

# Копируем ТОЛЬКО train.py. data/ и out/ в образ не попадают, они монтируются при запуске
COPY train.py .

CMD ["python", "train.py"]
