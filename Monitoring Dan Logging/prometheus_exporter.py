import time
import random
import requests
import json
from prometheus_client import start_http_server, Counter, Histogram, Gauge

# ── Metrics Definition ──────────────────────────────────────
REQUEST_COUNT = Counter(
    'churn_prediction_requests_total',
    'Total jumlah request ke model churn',
    ['status', 'prediction']
)

REQUEST_LATENCY = Histogram(
    'churn_prediction_latency_seconds',
    'Latency request ke model churn dalam detik',
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5]
)

CHURN_RATE = Gauge(
    'churn_prediction_churn_rate',
    'Rasio prediksi churn dari total request'
)

ERROR_COUNT = Counter(
    'churn_prediction_errors_total',
    'Total jumlah error saat request ke model'
)

MODEL_UP = Gauge(
    'churn_model_up',
    'Status model: 1 = up, 0 = down'
)

ACTIVE_REQUESTS = Gauge(
    'churn_prediction_active_requests',
    'Jumlah request yang sedang diproses'
)

PREDICTION_SCORE = Gauge(
    'churn_prediction_score',
    'Nilai prediksi terakhir (0=aman, 1=churn)'
)

TOTAL_CHURN = Counter(
    'churn_prediction_churn_total',
    'Total prediksi churn'
)

TOTAL_NOT_CHURN = Counter(
    'churn_prediction_not_churn_total',
    'Total prediksi tidak churn'
)

REQUEST_SIZE = Histogram(
    'churn_request_payload_bytes',
    'Ukuran payload request dalam bytes',
    buckets=[100, 200, 300, 500, 1000]
)

# ── Config ───────────────────────────────────────────────────
MODEL_URL  = "http://localhost:5001/invocations"
EXPORTER_PORT = 8000

SAMPLE_DATA = [
    {"CreditScore": 619, "Geography": 0, "Gender": 0, "Age": 42, "Tenure": 2,
     "Balance": 0.0, "NumOfProducts": 1, "HasCrCard": 1, "IsActiveMember": 1,
     "EstimatedSalary": 101348.88, "Age_Group": 1, "Balance_Group": 0},
    {"CreditScore": 750, "Geography": 1, "Gender": 1, "Age": 35, "Tenure": 5,
     "Balance": 50000.0, "NumOfProducts": 2, "HasCrCard": 1, "IsActiveMember": 1,
     "EstimatedSalary": 85000.00, "Age_Group": 1, "Balance_Group": 1},
    {"CreditScore": 450, "Geography": 2, "Gender": 0, "Age": 60, "Tenure": 1,
     "Balance": 120000.0, "NumOfProducts": 1, "HasCrCard": 0, "IsActiveMember": 0,
     "EstimatedSalary": 45000.00, "Age_Group": 2, "Balance_Group": 2},
    {"CreditScore": 820, "Geography": 0, "Gender": 1, "Age": 28, "Tenure": 8,
     "Balance": 0.0, "NumOfProducts": 2, "HasCrCard": 1, "IsActiveMember": 1,
     "EstimatedSalary": 150000.00, "Age_Group": 0, "Balance_Group": 0},
    {"CreditScore": 580, "Geography": 1, "Gender": 0, "Age": 55, "Tenure": 3,
     "Balance": 75000.0, "NumOfProducts": 1, "HasCrCard": 0, "IsActiveMember": 0,
     "EstimatedSalary": 62000.00, "Age_Group": 2, "Balance_Group": 1},
]

# ── Inference ────────────────────────────────────────────────
total_requests = 0
total_churn    = 0

def run_inference():
    global total_requests, total_churn

    data    = random.choice(SAMPLE_DATA)
    payload = json.dumps({"dataframe_records": [data]})

    ACTIVE_REQUESTS.inc()
    start = time.time()
    try:
        resp    = requests.post(MODEL_URL,
                                headers={"Content-Type": "application/json"},
                                data=payload, timeout=10)
        latency = time.time() - start
        REQUEST_LATENCY.observe(latency)
        REQUEST_SIZE.observe(len(payload))

        if resp.status_code == 200:
            pred = resp.json().get("predictions", [0])[0]
            label = "churn" if pred == 1 else "not_churn"

            REQUEST_COUNT.labels(status="success", prediction=label).inc()
            PREDICTION_SCORE.set(pred)
            MODEL_UP.set(1)

            total_requests += 1
            if pred == 1:
                total_churn += 1
                TOTAL_CHURN.inc()
            else:
                TOTAL_NOT_CHURN.inc()

            churn_rate = total_churn / total_requests if total_requests > 0 else 0
            CHURN_RATE.set(churn_rate)

            print(f"[OK] pred={'CHURN' if pred==1 else 'AMAN'} | "
                  f"latency={latency:.4f}s | churn_rate={churn_rate:.2%}")
        else:
            REQUEST_COUNT.labels(status="error", prediction="unknown").inc()
            ERROR_COUNT.inc()
            MODEL_UP.set(0)
            print(f"[ERR] HTTP {resp.status_code}")

    except Exception as e:
        latency = time.time() - start
        REQUEST_LATENCY.observe(latency)
        ERROR_COUNT.inc()
        MODEL_UP.set(0)
        REQUEST_COUNT.labels(status="error", prediction="unknown").inc()
        print(f"[ERR] {e}")
    finally:
        ACTIVE_REQUESTS.dec()

# ── Main ─────────────────────────────────────────────────────
if __name__ == "__main__":
    start_http_server(EXPORTER_PORT)
    print("=" * 50)
    print(f"  Prometheus Exporter berjalan di port {EXPORTER_PORT}")
    print(f"  Metrics: http://localhost:{EXPORTER_PORT}/metrics")
    print("=" * 50)

    while True:
        run_inference()
        time.sleep(3)
