FROM python:3.12-slim

RUN pip install --no-cache-dir numpy sympy

ENV OPENBLAS_NUM_THREADS=1
ENV PYTHONDONTWRITEBYTECODE=1

WORKDIR /workspace

USER 10001:10001

CMD ["python", "-"]