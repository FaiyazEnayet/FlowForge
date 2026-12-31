FROM rust:1-bookworm AS builder

WORKDIR /src
COPY lob-eval ./lob-eval

WORKDIR /src/lob-eval
RUN cargo build --release --locked

FROM debian:bookworm-slim AS runtime

COPY --from=builder /src/lob-eval/target/release/lob-eval /usr/local/bin/lob-eval

ENTRYPOINT ["lob-eval"]
CMD ["--help"]
