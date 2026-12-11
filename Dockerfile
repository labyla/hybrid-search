ARG PYTHON_IMAGE=python:3.13.13-slim-bookworm@sha256:355bfa66770995d7e9a0da4b3473b44d0cb451f6b56f5615ad9c39e3c4eca03f
ARG DEBIAN_IMAGE=debian:bookworm-slim@sha256:e67eeead736ff7bbe258ef088bff683635c561b1fcfefad0806c1df4ab49ce0e

FROM --platform=$BUILDPLATFORM ${PYTHON_IMAGE} AS wheel
WORKDIR /build
RUN python -m pip --disable-pip-version-check install --no-cache-dir uv==0.11.6
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src/ src/
RUN uv export --locked --no-dev --no-emit-project -o /runtime.txt \
    && uv build --wheel --out-dir /wheel

FROM ${PYTHON_IMAGE} AS dependencies
ARG TARGETARCH
COPY --from=wheel /runtime.txt /runtime.txt
RUN --mount=type=cache,id=hybridsearch-runtime-pip-${TARGETARCH},target=/root/.cache/pip,sharing=locked \
    python -m pip --disable-pip-version-check install --require-hashes \
    --only-binary=:all: --target /packages -r /runtime.txt
COPY --from=wheel /wheel/ /wheel/
COPY packaging/docker/stage.py /stage.py
COPY LICENSE THIRD_PARTY_NOTICES.md /notices/
COPY packaging/notices/*.txt /notices/supplemental/
COPY packaging/docker/notices/*.txt /notices/linux/
RUN --network=none python -m pip --disable-pip-version-check install --no-index --no-deps \
    --target /packages /wheel/*.whl \
    && python -B /stage.py

FROM ${DEBIAN_IMAGE} AS runtime
LABEL org.opencontainers.image.title="HybridSearch" \
      org.opencontainers.image.source="https://github.com/labyla/hybrid-search" \
      org.opencontainers.image.licenses="MIT"
COPY --from=dependencies /runtime/ /
RUN ldconfig && install -d -o 10001 -g 10001 /state/index
ENV PYTHONPATH=/opt/hybridsearch \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    TMPDIR=/tmp \
    HYBRIDSEARCH_INDEX_PATH=/state/index \
    HYBRIDSEARCH_MODEL_DIR=/model
USER 10001:10001
RUN --network=none /usr/local/bin/python3.13 -m hybridsearch --version
STOPSIGNAL SIGINT
ENTRYPOINT ["/usr/local/bin/python3.13", "-m", "hybridsearch"]
