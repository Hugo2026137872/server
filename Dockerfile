FROM python:3.12-slim

WORKDIR /app

RUN addgroup --system app && adduser --system --ingroup app app

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=app:app main.py ./main.py
COPY --chown=app:app pde_solver.py ./pde_solver.py

RUN mkdir -p /data && chown -R app:app /data

ENV EQUATIONS_DB_PATH=/data/equations.db \
    PYTHONUNBUFFERED=1

USER app

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
