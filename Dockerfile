# docker build -t hqportfolio .
# docker run --rm -v "$PWD/results:/app/results" -v "$PWD/figures:/app/figures" hqportfolio
FROM python:3.14-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["bash", "run_all.sh"]
