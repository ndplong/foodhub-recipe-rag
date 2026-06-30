# Use a slim Python 3.12 image to keep the container lightweight
FROM python:3.12-slim

# Set the working directory inside the container
WORKDIR /app

# Install system dependencies (required for compiling libraries like fasttext)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy the requirements file first to leverage Docker caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --upgrade pip
RUN pip install --default-timeout=100 --no-cache-dir -r requirements.txt

RUN python -m spacy download en_core_web_sm

# Copy the rest of your application code
# (Your .dockerignore will automatically filter out the tests and output files here)
COPY . .

# Ensure Python treats the /app folder as the root for your 'rag.src' imports
ENV PYTHONPATH=/app

# The command that runs when the container starts
CMD ["tail", "-f", "/dev/null"]