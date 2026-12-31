FROM rust:1-bookworm AS rust-builder

WORKDIR /src
COPY lob-eval ./lob-eval

WORKDIR /src/lob-eval
RUN cargo build --release --locked

FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY requirements.txt ./
RUN python3 -m pip install --no-cache-dir --upgrade pip && \
    python3 -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    python3 -m pip install --no-cache-dir -r requirements.txt

COPY flowforge ./flowforge
COPY scripts ./scripts
COPY --from=rust-builder /src/lob-eval/target/release/lob-eval /usr/local/bin/lob-eval

ENTRYPOINT ["lob-eval"]
CMD ["--help"]
