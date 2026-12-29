FROM python:3.11-slim
WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir '.[cluster,optimization]' && useradd -u 1000 -m app
USER 1000:1000
CMD ["kopf", "run", "--standalone", "-m", "controller.operator"]
