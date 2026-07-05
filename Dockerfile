FROM python:3.11-slim

WORKDIR /app

COPY agent_service.py ./
COPY skills ./skills

ENV PYTHONUNBUFFERED=1
ENV PYTHON_AGENT_HOST=0.0.0.0
ENV PYTHON_AGENT_PORT=80

EXPOSE 80

CMD ["python", "agent_service.py", "serve"]
