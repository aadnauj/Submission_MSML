# Customer Churn Prediction MLOps Pipeline

## Overview

Project ini merupakan submission Machine Learning Operations (MLOps) yang membangun pipeline machine learning end-to-end untuk memprediksi customer churn.

Pipeline mencakup:

* Data preprocessing
* Model training
* Hyperparameter tuning
* Experiment tracking menggunakan MLflow
* Workflow automation
* CI/CD menggunakan GitHub Actions
* Model serving
* Monitoring menggunakan Prometheus
* Dashboard monitoring menggunakan Grafana

---

## Project Structure

```text
Submission_MSML/
│
├── Eksperimen_SML_Juanda-Harefa/
│   ├── workflow/
│   ├── churndataset_raw/
│   └── preprocessing/
│
├── Membangun model/
│   ├── mlruns/
│   ├── modelling.py
│   ├── modelling_tuning.py
│   ├── requirements.txt
│   ├── data_preprocessed.csv
│   └── screenshot_dashboard.png
│
├── Monitoring Dan Logging/
│   ├── inference.py
│   ├── prometheus.yml
│   ├── prometheus_exporter.py
│   ├── bukti monitoring Grafana/
│   ├── bukti monitoring prometheus/
│   └── bukti alerting Grafana/
│
├── Workflow-CI/
│   ├── .github/workflows/
│   └── MLProject
│
└── mlflow.db
```

---

## Dataset

Dataset yang digunakan adalah Customer Churn Dataset yang berisi informasi pelanggan seperti:

* Credit Score
* Geography
* Gender
* Age
* Tenure
* Balance
* Number of Products
* Active Member Status
* Estimated Salary

Target:

* Exited (0 = Bertahan, 1 = Churn)

---

## Data Preprocessing

Tahapan preprocessing meliputi:

* Data cleaning
* Encoding categorical features
* Feature selection
* Feature scaling
* Train-test split

Hasil preprocessing disimpan dalam:

```text
data_preprocessed.csv
```

---

## Model Development

Model dikembangkan menggunakan Scikit-Learn.

File utama:

```text
modelling.py
```

Hyperparameter tuning dilakukan pada:

```text
modelling_tuning.py
```

Evaluasi model dilakukan menggunakan beberapa metrik klasifikasi.

---

## Experiment Tracking

Project menggunakan MLflow untuk:

* Logging parameter
* Logging metrics
* Logging artifacts
* Model versioning

Direktori MLflow:

```text
mlruns/
```

Database tracking:

```text
mlflow.db
```

Menjalankan MLflow UI:

```bash
mlflow ui
```

Akses:

```text
http://localhost:5000
```

---

## Workflow Automation

Workflow machine learning diotomatisasi menggunakan MLflow Project.

File konfigurasi:

```text
Workflow-CI/MLProject
```

Workflow preprocessing tersimpan pada:

```text
Eksperimen_SML_Juanda-Harefa/workflow/
```

---

## Continuous Integration

Project menggunakan GitHub Actions untuk menjalankan workflow secara otomatis.

Lokasi workflow:

```text
Workflow-CI/.github/workflows/
```

Fitur CI:

* Dependency checking
* Workflow validation
* Pipeline automation

---

## Model Serving

Model serving dilakukan menggunakan script inference.

File:

```text
Monitoring Dan Logging/inference.py
```

Script ini digunakan untuk menerima input dan menghasilkan prediksi dari model yang telah dilatih.

---

## Monitoring

Monitoring model dilakukan menggunakan:

### Prometheus

Konfigurasi:

```text
prometheus.yml
prometheus_exporter.py
```

Metrik yang dimonitor:

* Request count
* Prediction count
* Service availability

### Grafana

Grafana digunakan untuk visualisasi metrik monitoring yang dikumpulkan oleh Prometheus.

Bukti implementasi tersedia pada:

```text
bukti monitoring Grafana/
```

---

## Alerting

Sistem alerting dikonfigurasi melalui Grafana untuk memberikan notifikasi ketika kondisi tertentu terpenuhi.

Bukti implementasi:

```text
bukti alerting Grafana/
```

---

## Installation

Clone repository:

```bash
git clone <repository-url>
cd Submission_MSML
```

Install dependency:

```bash
pip install -r requirements.txt
```

---

## Running the Project

Training model:

```bash
python modelling.py
```

Training dengan tuning:

```bash
python modelling_tuning.py
```

Menjalankan monitoring exporter:

```bash
python prometheus_exporter.py
```

Menjalankan inference:

```bash
python inference.py
```

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* MLflow
* GitHub Actions
* Prometheus
* Grafana


