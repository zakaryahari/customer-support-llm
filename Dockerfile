FROM python:3.11-slim AS streamlit
WORKDIR /app
COPY app/requirements.txt /app/app/requirements.txt
RUN pip install --no-cache-dir -r app/requirements.txt
COPY app /app/app
EXPOSE 8501
CMD ["streamlit", "run", "app/app.py", "--server.address=0.0.0.0", "--server.port=8501"]

FROM python:3.11-slim AS jupyter
WORKDIR /app
RUN apt-get update && apt-get install -y git build-essential \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
COPY app/requirements.txt app/requirements.txt
# Keep the notebook environment separate from vLLM's bundled PyTorch.
RUN pip install --no-cache-dir torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]
