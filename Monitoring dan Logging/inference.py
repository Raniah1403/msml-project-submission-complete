from flask import Flask, request, jsonify
from prometheus_client import start_http_server
import time
import random

from prometheus_exporter import (
    ml_requests_total,
    ml_requests_failed,
    ml_request_latency,
    ml_last_prediction,
    ml_model_up,
    ml_input_income,
    ml_input_credit_score,
    ml_input_loan_amount,
    ml_input_years_employed,
    ml_input_points,
    ml_cpu_usage,
    ml_memory_usage,
    ml_prediction_positive_total
)

app = Flask(__name__)

@app.route("/health", methods=["GET"])
def health():
    return jsonify(status="ok")

@app.route("/invocations", methods=["POST"])
def predict():
    start_time = time.time()

    try:
        ml_requests_total.inc()
        
        data = request.get_json()["dataframe_records"][0]

        # CATAT INPUT
        ml_input_income.set(data["income"])
        ml_input_credit_score.set(data["credit_score"])
        ml_input_loan_amount.set(data["loan_amount"])
        ml_input_years_employed.set(data["years_employed"])
        ml_input_points.set(data["points"])

        # SIMULASI PREDIKSI 
        prediction = random.choice([0, 1])

        # SIMULASI RESOURCE USAGE
        ml_cpu_usage.set(random.uniform(10, 85))        # persen
        ml_memory_usage.set(random.uniform(200, 900))   # MB

        # BUSINESS METRIC
        if prediction == 1:
            ml_prediction_positive_total.inc()

        # METRIC
        ml_last_prediction.set(prediction)
        ml_model_up.set(1)

        latency = time.time() - start_time
        ml_request_latency.observe(latency)

        # ==== SIMULASI ALERT TEST ====
        ml_requests_failed.inc()       # High Inference Error
        ml_request_latency.observe(3)  # High Inference Latency
        # =============================

        return jsonify(predictions=[prediction])

    except Exception as e:
        ml_requests_failed.inc()
        ml_model_up.set(0)
        return jsonify(error=str(e)), 400


if __name__ == "__main__":
    start_http_server(8001)

    app.run(host="0.0.0.0", port=5000)
