from prometheus_client import Counter, Histogram, Gauge

# TOTAL REQUEST
ml_requests_total = Counter(
    "ml_requests_total",
    "Total inference requests"
)

# FAILED REQUEST
ml_requests_failed = Counter(
    "ml_requests_failed",
    "Total failed inference requests"
)

# LATENCY
ml_request_latency = Histogram(
    "ml_request_latency_seconds",
    "Inference latency in seconds"
)

# LAST PREDICTION
ml_last_prediction = Gauge(
    "ml_last_prediction",
    "Last prediction output"
)

# MODEL HEALTH
ml_model_up = Gauge(
    "ml_model_up",
    "Model health status"
)

# INPUT FEATURES 
ml_input_income = Gauge("ml_input_income", "Last input income")
ml_input_credit_score = Gauge("ml_input_credit_score", "Last credit score")
ml_input_loan_amount = Gauge("ml_input_loan_amount", "Last loan amount")
ml_input_years_employed = Gauge("ml_input_years_employed", "Last years employed")
ml_input_points = Gauge("ml_input_points", "Last input points")

# RESOURCE USAGE (SIMULASI)
ml_cpu_usage = Gauge(
    "ml_cpu_usage_percent",
    "CPU usage percentage of ML service"
)

ml_memory_usage = Gauge(
    "ml_memory_usage_mb",
    "Memory usage of ML service in MB"
)

# BUSINESS METRIC
ml_prediction_positive_total = Counter(
    "ml_prediction_positive_total",
    "Total positive predictions"
)

