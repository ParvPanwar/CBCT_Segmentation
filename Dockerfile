FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime
WORKDIR /workspace
COPY . /workspace
RUN pip install --no-cache-dir -r requirements.txt
CMD ["python", "inference/run_demo.py", "--help"]
