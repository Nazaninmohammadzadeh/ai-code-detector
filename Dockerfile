FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DJANGO_DEBUG=0 PORT=7860
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY ml ./ml
COPY models ./models
COPY webapp ./webapp

WORKDIR /app/webapp
# DJANGO_SECRET_KEY and DJANGO_ALLOWED_HOSTS must be provided at run time.
CMD gunicorn core.wsgi:application --bind 0.0.0.0:${PORT} --workers 2
