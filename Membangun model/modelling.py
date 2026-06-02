import os
import sys
import mlflow
import mlflow.sklearn

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

# Tambahkan path automate preprocessing (path absolut)
PREPROCESSING_PATH = "Documents/Submission Akhir/Eksperimen_SML_Juanda Harefa/preprocessing"

sys.path.insert(0, PREPROCESSING_PATH)

# Import dengan nama file yang benar
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "automate_preprocessing",
    os.path.join(PREPROCESSING_PATH, "automate_Juanda-Harefa.py")
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
run_preprocessing = _mod.run_preprocessing

# ============================================================
# SETUP MLflow - LOKAL (Basic: tidak menggunakan DagsHub)
# ============================================================
mlflow.set_tracking_uri("file:///Users/jus/Documents/Submission Akhir/Membangun model/mlruns")
mlflow.set_experiment("Churn_Modelling_Basic")

print("=" * 55)
print("  MODELLING.PY - Basic Level")
print("  MLflow → Lokal (mlruns/)")
print("=" * 55)

# ============================================================
# LOAD & PREPROCESSING DATA
# ============================================================
FILE_ID = "19IfOP0QmCHccMu8A6B2fCUpFqZwCxuzO"
X_train, X_test, y_train, y_test = run_preprocessing(
    file_id=FILE_ID,
    target_col='Exited',
    test_size=0.2,
    random_state=42
)

# ============================================================
# DEFINISI MODEL
# ============================================================
models = {
    "KNN_Basic":           KNeighborsClassifier(),
    "DecisionTree_Basic":  DecisionTreeClassifier(random_state=42),
    "RandomForest_Basic":  RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM_Basic":           SVC(probability=True, random_state=42),
    "NaiveBayes_Basic":    GaussianNB()
}

# ============================================================
# TRAINING + AUTOLOG MLflow
# ============================================================
# Basic level: hanya menggunakan autolog, TANPA manual log metrics
mlflow.sklearn.autolog(log_input_examples=True, log_model_signatures=True)

for run_name, model in models.items():
    with mlflow.start_run(run_name=run_name):

        # Training - autolog akan otomatis mencatat params, metrics, dan model
        model.fit(X_train, y_train)

        # Log tag tambahan
        mlflow.set_tag("model_type", type(model).__name__)
        mlflow.set_tag("level",      "basic")

        print(f"[{run_name}] ✅ Run selesai - metrics dicatat otomatis oleh autolog")

print()
print("✅ modelling.py selesai! Cek MLflow UI dengan perintah:")
print("   mlflow ui")
print("   Buka: http://localhost:5000")
