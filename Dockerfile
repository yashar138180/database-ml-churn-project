FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home appuser
COPY app.py model.py schema.sql ./
COPY templates templates
COPY static static
USER appuser
EXPOSE 8000
CMD ["python", "app.py"]
