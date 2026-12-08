FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Bake the pinned weights in so the server needs no network. Trim the list for a smaller image.
ENV HF_HOME=/opt/hf
COPY timestral_encoder/revisions.py /tmp/pin/revisions.py
RUN PYTHONPATH=/tmp/pin python -c "from huggingface_hub import snapshot_download as d; from revisions import WEIGHTS; [d(r, revision=v) for r, v in WEIGHTS.items()]"
ENV HF_HUB_OFFLINE=1
COPY . .
ENV PYTHONPATH=/app
EXPOSE 4446
ENTRYPOINT ["python3", "-u", "server.py"]
