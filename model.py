"""Deterministic synthetic observations and a binary logistic regression."""
import math
import random

SEED = 42
FEATURES = ("tenure_months", "monthly_charge", "support_tickets", "monthly_contract")
MODEL_NAME = "Logistic regression"
THRESHOLD = 0.5


def sigmoid(value):
    if value < 0:
        exponential = math.exp(value)
        return exponential / (1 + exponential)
    return 1 / (1 + math.exp(-value))


def demo_customers(count=1000):
    rng = random.Random(SEED)
    for _ in range(count):
        tenure = rng.randint(1, 72)
        charge = round(rng.uniform(25, 130), 2)
        tickets = rng.choices(range(6), weights=[34, 26, 16, 12, 8, 4])[0]
        monthly = rng.random() < 0.57
        log_odds = -1.25 - 0.043 * tenure + 0.018 * charge + 0.43 * tickets + 0.91 * monthly
        churned = rng.random() < sigmoid(log_odds)
        yield tenure, charge, tickets, monthly, churned


def stratified_split(rows):
    rng = random.Random(SEED)
    training, testing = [], []
    for label in (False, True):
        group = [row for row in rows if row["churned"] == label]
        if len(group) < 2:
            raise ValueError("Both classes need at least two observations.")
        rng.shuffle(group)
        test_size = max(1, int(0.2 * len(group)))
        testing.extend(group[:test_size])
        training.extend(group[test_size:])
    return training, testing


def vector(row):
    return [float(row[feature]) for feature in FEATURES]


def evaluate(rows):
    training, testing = stratified_split(rows)
    vectors = [vector(row) for row in training]
    columns = list(zip(*vectors))
    means = [sum(column) / len(column) for column in columns]
    scales = [
        math.sqrt(sum((value - mean) ** 2 for value in column) / len(column)) or 1
        for column, mean in zip(columns, means)
    ]

    def standardize(values):
        return [1.0] + [(value - mean) / scale for value, mean, scale in zip(values, means, scales)]

    training_vectors = [standardize(values) for values in vectors]
    labels = [row["churned"] for row in training]
    weights = [0.0] * (len(FEATURES) + 1)
    for _ in range(350):
        gradient = [0.0] * len(weights)
        for values, label in zip(training_vectors, labels):
            error = sigmoid(sum(weight * value for weight, value in zip(weights, values))) - label
            for index, value in enumerate(values):
                gradient[index] += error * value
        weights = [weight - 0.15 * slope / len(training) for weight, slope in zip(weights, gradient)]

    predictions = []
    for row in testing:
        values = standardize(vector(row))
        probability = sigmoid(sum(weight * value for weight, value in zip(weights, values)))
        predictions.append((row["customer_id"], row["churned"], probability, probability >= THRESHOLD))

    tp = sum(actual and predicted for _, actual, _, predicted in predictions)
    tn = sum(not actual and not predicted for _, actual, _, predicted in predictions)
    fp = sum(not actual and predicted for _, actual, _, predicted in predictions)
    fn = sum(actual and not predicted for _, actual, _, predicted in predictions)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    metrics = {
        "accuracy": (tp + tn) / len(testing),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "baseline_accuracy": max(tp + fn, tn + fp) / len(testing),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }
    return len(training), metrics, predictions
