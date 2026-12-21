FROM rust:1.100.1-bookworm AS build
WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates cmake clang pkg-config python3 \
    && rm -rf /var/lib/apt/lists/*
COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates crates
COPY migrations migrations
COPY prompts prompts
COPY docs docs
COPY tests tests
COPY scripts/fetch-text2date-model.py scripts/fetch-text2date-model.py
ARG LOCAL_MODELS=0
RUN if [ "$LOCAL_MODELS" = 1 ]; then \
      cargo build --locked --release -p hindsight --bins; \
    else \
      cargo build --locked --release -p hindsight --bins --no-default-features; \
    fi
RUN python3 scripts/fetch-text2date-model.py --output /build/text2date.safetensors

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl ffmpeg poppler-utils \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 hindsight
COPY --from=build /build/target/release/hindsight-api /usr/local/bin/
COPY --from=build /build/target/release/hindsight-worker /usr/local/bin/
COPY --from=build /build/target/release/hindsight-admin /usr/local/bin/
COPY --from=build /build/target/release/hindsight-mcp-local /usr/local/bin/
COPY --from=build --chmod=0444 /build/text2date.safetensors /opt/hindsight/text2date.safetensors
COPY LICENSE /usr/share/doc/hindsight-rs/LICENSE
USER hindsight
WORKDIR /home/hindsight
ENV HINDSIGHT_API_HOST=0.0.0.0 \
    HINDSIGHT_API_PORT=8888 \
    TEXT2DATE_WEIGHTS=/opt/hindsight/text2date.safetensors
EXPOSE 8888 8889
CMD ["hindsight-api"]
