FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DATA_DIR=/data
COPY requirements.txt .
RUN pip install --no-cache-dir --root-user-action=ignore -r requirements.txt
COPY notesrag notesrag
RUN useradd -u 1000 app && mkdir /data && chown app /data
USER 1000
VOLUME /data
EXPOSE 8000
CMD ["uvicorn", "notesrag.api:app", "--host", "0.0.0.0", "--port", "8000"]
