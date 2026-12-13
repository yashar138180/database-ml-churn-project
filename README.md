# Customer churn prediction

A database and machine learning integration project for Database Management. Flask serves an HTML dashboard and a JSON API. PostgreSQL stores synthetic customer records, evaluation metrics, and held-out predictions.

## Run with Docker Compose

From the repository root, with Docker running:

```sh
docker compose up --build -d
docker compose ps
docker compose logs web
```

Open [the dashboard](http://127.0.0.1:8000/) and select **Run prediction**. The page displays scores, a confusion matrix, saved predictions, and earlier runs. The application seeds 1,000 synthetic customers on first startup. The named volume preserves data when you stop the services with `docker compose down`.

The web image uses Python 3.12, Flask 3.1.2, Psycopg 3.2.10, and Waitress 3.0.2. The database service uses PostgreSQL 16. Set `APP_PORT` in a local `.env` to change the host port or `POSTGRES_PASSWORD` before creating a fresh database volume.

## Verify the integration

Import [the Postman collection](churn.postman_collection.json) and run its requests in order. Alternatively:

```sh
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/api/runs
```

Open the URL returned by the POST. Verify database persistence inside the database container:

```sh
docker compose exec db psql -U churn -d churn -c "SELECT run_id, COUNT(*) FROM predictions GROUP BY run_id ORDER BY run_id;"
```

A run produces 199 held-out predictions and stores its metrics in one transaction. The seeded example yields 71.9% accuracy and 67.1% F1. See [the architecture diagram](docs/architecture.svg).

The HTML, API, and persistence were tested with local PostgreSQL 16.16. The Compose configuration passed validation. Running the containers requires access to the Docker Engine.
