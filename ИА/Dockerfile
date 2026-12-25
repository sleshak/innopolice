# Streamlit-приложение «Детекция оружия на кадрах видеонаблюдения» (ИА).
#
# Сборка:  docker build -t innopolice-ia .
# Запуск:  docker run --rm -p 8501:8501 innopolice-ia
# Открыть: http://localhost:8501
#
# В образ попадают только приложение и готовые артефакты (artifacts/):
# модель не переобучается, torch (CNN-ветка) не устанавливается.

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py ui_common.py train_model.py check_app.py ./
COPY src ./src
COPY pages ./pages
COPY artifacts ./artifacts
COPY data ./data

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
