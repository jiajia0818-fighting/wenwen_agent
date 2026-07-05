FROM python:3.11-slim

WORKDIR /app

COPY agent_service.py drug_kb.json ./

ENV PYTHONUNBUFFERED=1
ENV PYTHON_AGENT_HOST=0.0.0.0
ENV PYTHON_AGENT_PORT=8787

EXPOSE 8787

CMD ["python", "agent_service.py", "serve"]

