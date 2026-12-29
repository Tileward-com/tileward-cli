# twcli context proxy, for running beside a model. Build from the repository root:
#   docker build -f deploy/context-proxy/Dockerfile -t tileward-context-proxy .
FROM python:3.13-slim

COPY pyproject.toml README.md LICENSE /src/
COPY src /src/src
RUN pip install --no-cache-dir /src && rm -rf /src

ENV HOME=/tmp
USER 65534
EXPOSE 8088
ENTRYPOINT ["twcli", "context", "proxy", "--listen", "0.0.0.0:8088"]
