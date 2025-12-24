import requests
import time
import random

URL = "http://localhost:5000/invocations"

# Simulasi 10 request
for i in range(10):
    data = {
        "dataframe_records": [
            {
                "income": random.randint(3000, 10000),
                "credit_score": random.randint(300, 850),
                "loan_amount": random.randint(5000, 20000),
                "years_employed": random.randint(0, 20),
                "points": random.randint(0, 100)
            }
        ]
    }
    try:
        r = requests.post(URL, json=data)
        print(f"Request {i+1} status: {r.status_code}, response: {r.json()}")
    except Exception as e:
        print(f"Request {i+1} failed: {e}")
    time.sleep(1)  # delay 1 detik antar request
