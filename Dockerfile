FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglu1-mesa libx11-6 libxext6 libxrender1 libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt modal==1.6.4 && sumo --version && netconvert --version
COPY odlab/ odlab/
RUN useradd -m worker && mkdir /data && chown worker /data
USER worker
ENV TRAFFICHUB_RUNS=/data TRAFFICHUB_COMPUTE=cpu TRAFFICHUB_ALLOW_GPU=no PYTHONUNBUFFERED=1
VOLUME ["/data"]
CMD ["python","-m","odlab.worker"]
