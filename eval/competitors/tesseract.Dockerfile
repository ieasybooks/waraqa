# Rebuilds the `waraqa-tesseract:5` image that run_tesseract.py and bench_libtesseract.py use.
# The image that ran had exactly two layers: this Ubuntu 24.04 base (same digest) and one
# `apt-get install tesseract-ocr` step. The pinned versions are the ones that image contained.
# Build from the repository root:
#   docker build -t waraqa-tesseract:5 -f eval/competitors/tesseract.Dockerfile .
FROM ubuntu:24.04@sha256:b70dd3c4c01054b2d52f59986b17a9b070612a0a8eee1bc8a8dde885bd120e18
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        tesseract-ocr=5.3.4-1build5 libtesseract5=5.3.4-1build5 liblept5=1.82.0-3build4 \
    && rm -rf /var/lib/apt/lists/*
