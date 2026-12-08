FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Bake the weights in so the server needs no network. Trim the list for a smaller image.
ENV HF_HOME=/opt/hf
RUN python -c "from huggingface_hub import snapshot_download as d; [d(f'mistralai/Timestral-{m}') for m in ('5M', '28M', '123M', '209M')]"
ENV HF_HUB_OFFLINE=1
COPY . .
ENV PYTHONPATH=/app
EXPOSE 4446
ENTRYPOINT ["python3", "-u", "server.py"]
