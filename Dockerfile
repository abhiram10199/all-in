FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir websockets

COPY openpoker/ ./openpoker/

CMD ["python", "-u", "openpoker/client.py"]
