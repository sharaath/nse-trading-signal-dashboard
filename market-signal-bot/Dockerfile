FROM python:3.11-slim

# Avoid buffering logs
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install system dependencies if needed
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all project files
COPY . .

# Ensure start script is executable and directory is writable
RUN chmod +x start.sh && chmod -R 777 /app

# Hugging Face Spaces port
EXPOSE 7860

CMD ["./start.sh"]
