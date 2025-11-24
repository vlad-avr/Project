import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)
import time

from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from wine_experiment import WineClassificationExperiment
from sklearn.neural_network import MLPClassifier
# ---- Load Wine Quality dataset ----
df = pd.read_csv("data/winequality-red.csv", sep=";")  # put file there
X = df.drop("quality", axis=1).values
y = df["quality"].values

# ---- Train / test split ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---- Standardization (for Logistic & kNN) ----
scaler = StandardScaler()
X_train_std = scaler.fit_transform(X_train)
X_test_std = scaler.transform(X_test)

def evaluate_model(name, model, X_train, y_train, X_test, y_test):
    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = (time.perf_counter() - start) * 1000  # ms

    start = time.perf_counter()
    y_pred = model.predict(X_test)
    infer_time = (time.perf_counter() - start) * 1000  # ms

    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n=== {name} ===")
    print(f"Train time:   {train_time:.3f} ms")
    print(f"Predict time: {infer_time:.3f} ms")
    print(f"Accuracy:     {acc:.4f}")
    print(f"Precision:    {prec:.4f}")
    print(f"Recall:       {rec:.4f}")
    print(f"F1-score:     {f1:.4f}")
    print("Confusion matrix:\n", cm)


# ---- Run all experiments ----

if __name__ == "__main__":
    # 1) Gaussian Naive Bayes (scratch vs sklearn)
    gnb_scratch = WineClassificationExperiment.GaussianNaiveBayesScratch()
    gnb_sklearn = GaussianNB()

    evaluate_model(
        "Gaussian NB (scratch)",
        gnb_scratch,
        X_train,
        y_train,
        X_test,
        y_test,
    )
    evaluate_model(
        "Gaussian NB (sklearn)",
        gnb_sklearn,
        X_train,
        y_train,
        X_test,
        y_test,
    )

    # 2) Softmax Logistic Regression (scratch vs sklearn)
    log_scratch = WineClassificationExperiment.SoftmaxLogisticRegressionScratch(lr=0.1, n_iter=2000)
    log_sklearn = LogisticRegression(
        max_iter=5000,
        multi_class="multinomial",
        solver="lbfgs",
    )

    evaluate_model(
        "Softmax Logistic (scratch)",
        log_scratch,
        X_train_std,
        y_train,
        X_test_std,
        y_test,
    )
    evaluate_model(
        "Logistic Regression (sklearn)",
        log_sklearn,
        X_train_std,
        y_train,
        X_test_std,
        y_test,
    )

    # 3) kNN (scratch vs sklearn)
    knn_scratch = WineClassificationExperiment.KNNScratch(k=5)
    knn_sklearn = KNeighborsClassifier(n_neighbors=5)

    evaluate_model(
        "kNN (scratch)",
        knn_scratch,
        X_train_std,
        y_train,
        X_test_std,
        y_test,
    )
    evaluate_model(
        "kNN (sklearn)",
        knn_sklearn,
        X_train_std,
        y_train,
        X_test_std,
        y_test,
    )
    
        # 4) Neural Network (scratch vs sklearn)
    nn_scratch = WineClassificationExperiment.NeuralNetScratch(
        hidden_size=32,
        lr=0.01,
        n_epochs=2000,
        random_state=42
    )

    nn_sklearn = MLPClassifier(
        hidden_layer_sizes=(32,),
        activation="relu",
        solver="adam",
        max_iter=2000,
        random_state=42
    )

    evaluate_model(
        "NN (scratch)",
        nn_scratch,
        X_train_std,
        y_train,
        X_test_std,
        y_test,
    )

    evaluate_model(
        "NN (sklearn)",
        nn_sklearn,
        X_train_std,
        y_train,
        X_test_std,
        y_test,
    )

    # ==========================
    # Extra: graphs for the report
    # ==========================

    exp = WineClassificationExperiment(
        test_size=0.2,
        random_state=42,
        k_neighbors=5,
        lr=0.1,
        n_iter=2000,
    )
    exp.run_all()
    exp.print_results_summary()

    # Confusion matrices (only scratch models for the report)
    exp.plot_confusion_matrices(["NB_scratch", "Log_scratch", "kNN_scratch", "NN_scratch"])

    # Metric comparison charts
    exp.plot_metric_bars("accuracy")
    exp.plot_metric_bars("f1")
    exp.plot_metric_bars("train_time_ms")

    # Decision regions for logistic regression (PCA 2D)
    exp.plot_decision_regions_nb_scratch()
    exp.plot_decision_regions_logistic_scratch()
    exp.plot_decision_regions_knn_scratch()
    exp.plot_decision_regions_nn_scratch()
