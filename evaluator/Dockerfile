# syntax=docker/dockerfile:1

FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    numpy \
    scipy \
    sympy \
    pandas \
    requests \
    openai \
    python-dotenv \
    fix-busted-json

COPY modules/ ./modules/
COPY utils/ ./utils/

RUN sed -i 's/symbolic_check=True/symbolic_check=False/g' modules/m*/core.py

ENV PYTHONDONTWRITEBYTECODE=1

USER 65534:65534

CMD ["python", "-"]