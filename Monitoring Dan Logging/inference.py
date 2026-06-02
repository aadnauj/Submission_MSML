import requests
import json
import time
import random
import pandas as pd
from datetime import datetime

MODEL_URL = "http://localhost:5001/invocations"

# Sample data pool untuk simulasi request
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

def predict(data: dict):
    """Kirim request ke model dan return hasil prediksi"""
    payload = {
        "dataframe_records": [data]
    }
    
    start_time = time.time()
    try:
        response = requests.post(
            MODEL_URL,
            headers={"Content-Type": "application/json"},
            data=json.dumps(payload),
            timeout=10
        )
        latency = time.time() - start_time
        
        if response.status_code == 200:
            result = response.json()
            # Format response: {"predictions": [0]} atau {"predictions": [1]}
            prediction = result.get("predictions", [None])[0]
            label = "CHURN" if prediction == 1 else "NOT CHURN"
            return {
                "status": "success",
                "prediction": prediction,
                "label": label,
                "latency": round(latency, 4),
                "status_code": response.status_code
            }
        else:
            return {
                "status": "error",
                "prediction": None,
                "label": None,
                "latency": round(latency, 4),
                "status_code": response.status_code,
                "error": response.text
            }
    except Exception as e:
        latency = time.time() - start_time
        return {
            "status": "error",
            "prediction": None,
            "label": None,
            "latency": round(latency, 4),
            "status_code": None,
            "error": str(e)
        }

def run_inference_loop(n_requests=20, delay=1.0):
    """Jalankan simulasi inference sebanyak n_requests"""
    print("=" * 55)
    print("  INFERENCE — Churn Prediction Model")
    print(f"  Model URL: {MODEL_URL}")
    print("=" * 55)

    results = []
    success_count = 0
    churn_count = 0

    for i in range(n_requests):
        data = random.choice(SAMPLE_DATA)
        result = predict(data)
        timestamp = datetime.now().strftime("%H:%M:%S")

        if result["status"] == "success":
            success_count += 1
            if result["prediction"] == 1:
                churn_count += 1
            print(f"[{timestamp}] Request {i+1:02d} | {result['label']:<12} | "
                  f"Latency: {result['latency']:.4f}s | HTTP {result['status_code']}")
        else:
            print(f"[{timestamp}] Request {i+1:02d} | ERROR         | "
                  f"Latency: {result['latency']:.4f}s | {result.get('error','')[:50]}")

        results.append(result)
        time.sleep(delay)

    # Ringkasan
    print("\n" + "=" * 55)
    print("  RINGKASAN HASIL INFERENCE")
    print("=" * 55)
    print(f"  Total Request  : {n_requests}")
    print(f"  Sukses         : {success_count}")
    print(f"  Gagal          : {n_requests - success_count}")
    print(f"  Prediksi CHURN : {churn_count}")
    print(f"  Prediksi AMAN  : {success_count - churn_count}")

    latencies = [r["latency"] for r in results if r["status"] == "success"]
    if latencies:
        print(f"  Avg Latency    : {sum(latencies)/len(latencies):.4f}s")
        print(f"  Min Latency    : {min(latencies):.4f}s")
        print(f"  Max Latency    : {max(latencies):.4f}s")
    print("=" * 55)

    return results

if __name__ == "__main__":
    run_inference_loop(n_requests=20, delay=0.5)
