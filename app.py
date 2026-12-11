import os
import time
from pathlib import Path

import psycopg
from flask import Flask, abort, jsonify, redirect, render_template, request, url_for
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from waitress import serve

from model import MODEL_NAME, demo_customers, evaluate

app = Flask(__name__)
PAGE_SIZE = 20
CUSTOMERS_SQL = """
    SELECT customer_id, tenure_months, monthly_charge, support_tickets,
           monthly_contract, churned
    FROM customers
    ORDER BY customer_id
"""


def connect():
    return psycopg.connect(connect_timeout=5, row_factory=dict_row)


def initialize():
    with connect() as db:
        db.execute("SELECT pg_advisory_xact_lock(3142026)")
        db.execute(Path(__file__).with_name("schema.sql").read_text(encoding="utf-8"))
        if not db.execute("SELECT EXISTS (SELECT 1 FROM customers) AS ready").fetchone()["ready"]:
            with db.cursor() as cursor:
                cursor.executemany(
                    """INSERT INTO customers
                       (tenure_months, monthly_charge, support_tickets, monthly_contract, churned)
                       VALUES (%s, %s, %s, %s, %s)""",
                    demo_customers(),
                )


def create_run():
    with connect() as db:
        started = time.perf_counter()
        rows = db.execute(CUSTOMERS_SQL).fetchall()
        query_ms = (time.perf_counter() - started) * 1000
        train_count, metrics, predictions = evaluate(rows)
        result = db.execute(
            """INSERT INTO prediction_runs (model_name, train_count, test_count, query_ms, metrics)
               VALUES (%s, %s, %s, %s, %s)
               RETURNING run_id""",
            (MODEL_NAME, train_count, len(predictions), query_ms, Jsonb(metrics)),
        ).fetchone()
        run_id = result["run_id"]
        with db.cursor() as cursor:
            cursor.executemany(
                """INSERT INTO predictions
                   (run_id, customer_id, actual_churn, probability, predicted_churn)
                   VALUES (%s, %s, %s, %s, %s)""",
                ((run_id, *prediction) for prediction in predictions),
            )
    return run_id


def read_run(db, run_id, page):
    run = db.execute("SELECT * FROM prediction_runs WHERE run_id = %s", (run_id,)).fetchone()
    if not run or (page - 1) * PAGE_SIZE >= run["test_count"]:
        abort(404)
    predictions = db.execute(
        """SELECT p.customer_id, c.tenure_months, p.actual_churn, p.probability, p.predicted_churn
           FROM predictions p JOIN customers c USING (customer_id)
           WHERE p.run_id = %s ORDER BY p.customer_id LIMIT %s OFFSET %s""",
        (run_id, PAGE_SIZE, (page - 1) * PAGE_SIZE),
    ).fetchall()
    return run, predictions


@app.get("/")
def dashboard():
    page = max(1, request.args.get("page", default=1, type=int))
    run_id = request.args.get("run", type=int)
    with connect() as db:
        count = db.execute("SELECT count(*) AS total FROM customers").fetchone()["total"]
        recent = db.execute(
            "SELECT run_id, created_at FROM prediction_runs ORDER BY run_id DESC LIMIT 10"
        ).fetchall()
        if run_id is None and recent:
            run_id = recent[0]["run_id"]
        run, predictions = read_run(db, run_id, page) if run_id is not None else (None, [])
    return render_template(
        "index.html", count=count, run=run, predictions=predictions, recent=recent,
        page=page, page_size=PAGE_SIZE,
    )


@app.post("/runs")
def submit_run():
    return redirect(url_for("dashboard", run=create_run()), code=303)


@app.post("/api/runs")
def api_create_run():
    run_id = create_run()
    return jsonify(run_id=run_id, url=url_for("api_get_run", run_id=run_id)), 201


@app.get("/api/runs/<int:run_id>")
def api_get_run(run_id):
    page = max(1, request.args.get("page", default=1, type=int))
    with connect() as db:
        run, predictions = read_run(db, run_id, page)
    return jsonify(run=run, predictions=predictions, page=page, page_size=PAGE_SIZE)


@app.get("/health")
def health():
    with connect() as db:
        db.execute("SELECT 1")
    return jsonify(status="ok")


if __name__ == "__main__":
    initialize()
    serve(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
