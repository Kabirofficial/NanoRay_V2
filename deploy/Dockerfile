FROM python:3.11-slim

WORKDIR /app

COPY deploy/requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

COPY models/nanoray_v2_int8.onnx models/nanoray_v2_int8.onnx
COPY deploy/ deploy/

EXPOSE 8000

CMD ["uvicorn", "deploy.app:app", "--host", "0.0.0.0", "--port", "8000"]