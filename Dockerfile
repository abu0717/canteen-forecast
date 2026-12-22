# Canteen Demand Forecaster - API + web pages
FROM python:3.12-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY canteen ./canteen
COPY app ./app
COPY scripts ./scripts
COPY train.py promote.py error_analysis.py docker-entrypoint.sh ./
COPY models ./models-release
# The database and the live models live on a volume (/data), so they survive
# restarts and redeploys. Secrets (MANAGER_PASSWORD) come from the environment.
ENV DB_PATH=/data/canteen.db MODELS_DIR=/data/models REPORTS_DIR=/data/reports
EXPOSE 8000
ENTRYPOINT ["sh", "docker-entrypoint.sh"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
