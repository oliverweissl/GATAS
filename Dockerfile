# Everything except the model weights and results, which stay in the mounted folders checkpoints/ and outputs/ (see README)
FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl git unzip build-essential espeak-ng libsndfile1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /gatas
ENV UV_PYTHON_INSTALL_DIR=/gatas/.venvs/python UV_NO_CACHE=1
COPY envs envs
COPY scripts/setup.sh scripts/setup.sh
RUN scripts/setup.sh --environments
COPY . .
# The container runs with the user id of the host, which needs a writable home
ENV HOME=/tmp
ENTRYPOINT ["./run.sh"]
CMD ["help"]
