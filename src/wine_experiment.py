import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier


class WineClassificationExperiment:
    """
    Loads Wine Quality dataset from CSV and:
      - trains 3 models (scratch + sklearn)
      - collects metrics & timings
      - plots confusion matrices, metric bars, decision regions (PCA-2D)
    """

    # ==========================
    #  Scratch models
    # ==========================

    class GaussianNaiveBayesScratch:
        def fit(self, X, y):
            self.classes_ = np.unique(y)
            n_classes = len(self.classes_)
            n_features = X.shape[1]

            self.means_ = np.zeros((n_classes, n_features))
            self.vars_ = np.zeros((n_classes, n_features))
            self.priors_ = np.zeros(n_classes)

            for idx, c in enumerate(self.classes_):
                X_c = X[y == c]
                self.means_[idx, :] = X_c.mean(axis=0)
                self.vars_[idx, :] = X_c.var(axis=0) + 1e-9
                self.priors_[idx] = X_c.shape[0] / X.shape[0]
            return self

        def _log_gaussian(self, class_idx, X):
            mean = self.means_[class_idx]
            var = self.vars_[class_idx]
            return -0.5 * np.sum(
                np.log(2.0 * np.pi * var) + ((X - mean) ** 2) / var,
                axis=1,
            )

        def predict(self, X):
            log_posteriors = []
            for idx, _ in enumerate(self.classes_):
                log_prior = np.log(self.priors_[idx])
                log_likelihood = self._log_gaussian(idx, X)
                log_posteriors.append(log_prior + log_likelihood)
            log_posteriors = np.vstack(log_posteriors).T
            best_idx = np.argmax(log_posteriors, axis=1)
            return self.classes_[best_idx]

    class SoftmaxLogisticRegressionScratch:
        def __init__(self, lr=0.1, n_iter=2000):
            self.lr = lr
            self.n_iter = n_iter

        def _softmax(self, Z):
            Z_shift = Z - np.max(Z, axis=1, keepdims=True)
            exp_Z = np.exp(Z_shift)
            return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

        def fit(self, X, y):
            n_samples, n_features = X.shape
            self.classes_ = np.unique(y)
            n_classes = len(self.classes_)

            class_to_index = {c: i for i, c in enumerate(self.classes_)}
            y_idx = np.array([class_to_index[c] for c in y])

            Y_onehot = np.zeros((n_samples, n_classes))
            Y_onehot[np.arange(n_samples), y_idx] = 1.0

            self.W = np.zeros((n_features, n_classes))
            self.b = np.zeros((1, n_classes))

            for _ in range(self.n_iter):
                logits = X @ self.W + self.b
                probs = self._softmax(logits)

                error = probs - Y_onehot
                dW = (X.T @ error) / n_samples
                db = np.sum(error, axis=0, keepdims=True) / n_samples

                self.W -= self.lr * dW
                self.b -= self.lr * db

            return self

        def predict_proba(self, X):
            logits = X @ self.W + self.b
            probs = self._softmax(logits)
            return probs

        def predict(self, X):
            probs = self.predict_proba(X)
            idx = np.argmax(probs, axis=1)
            return self.classes_[idx]
        
    class KNNScratch:
        def __init__(self, k=5):
            self.k = k

        def fit(self, X, y):
            self.X_train = np.array(X)
            self.y_train = np.array(y)
            return self

        def _euclidean_distances(self, x):
            return np.sqrt(np.sum((self.X_train - x) ** 2, axis=1))

        def predict(self, X):
            X = np.array(X)
            predictions = []
            for x in X:
                dists = self._euclidean_distances(x)
                nn_idx = np.argsort(dists)[: self.k]
                nn_labels = self.y_train[nn_idx]
                counts = np.bincount(nn_labels)
                predictions.append(np.argmax(counts))
            return np.array(predictions)
    class NeuralNetScratch:
        """
        Simple fully-connected neural network with:
        - 1 hidden layer (ReLU)
        - softmax output
        - trained with full-batch gradient descent

        Works with multi-class targets (e.g. wine quality 3..8).
        Interface: fit(X, y), predict(X), predict_proba(X).
        """

        def __init__(self, hidden_size=32, lr=0.01, n_epochs=2000, random_state=42):
            self.hidden_size = hidden_size
            self.lr = lr
            self.n_epochs = n_epochs
            self.random_state = random_state

        # ---------- helpers ----------

        def _softmax(self, Z):
            # Z: (n_samples, n_classes)
            Z_shift = Z - np.max(Z, axis=1, keepdims=True)  # numerical stability
            exp_Z = np.exp(Z_shift)
            return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

        # ---------- training ----------

        def fit(self, X, y):
            """
            X: (n_samples, n_features), recommend standardized features (StandardScaler)
            y: integer labels (e.g. 3..8 for wine quality)
            """
            rng = np.random.RandomState(self.random_state)
            n_samples, n_features = X.shape

            # classes and one-hot targets
            self.classes_ = np.unique(y)
            n_classes = len(self.classes_)
            class_to_idx = {c: i for i, c in enumerate(self.classes_)}
            y_idx = np.array([class_to_idx[c] for c in y])

            Y_onehot = np.zeros((n_samples, n_classes))
            Y_onehot[np.arange(n_samples), y_idx] = 1.0

            # He initialization for ReLU
            self.W1 = rng.randn(n_features, self.hidden_size) * np.sqrt(2.0 / n_features)
            self.b1 = np.zeros((1, self.hidden_size))

            self.W2 = rng.randn(self.hidden_size, n_classes) * np.sqrt(2.0 / self.hidden_size)
            self.b2 = np.zeros((1, n_classes))

            # full-batch gradient descent
            for epoch in range(self.n_epochs):
                # forward pass
                Z1 = X @ self.W1 + self.b1              # (n_samples, hidden_size)
                A1 = np.maximum(0, Z1)                  # ReLU
                logits = A1 @ self.W2 + self.b2         # (n_samples, n_classes)
                probs = self._softmax(logits)

                # gradient of cross-entropy loss w.r.t logits
                dlogits = (probs - Y_onehot) / n_samples  # (n_samples, n_classes)

                # backprop to W2, b2
                dW2 = A1.T @ dlogits                     # (hidden_size, n_classes)
                db2 = np.sum(dlogits, axis=0, keepdims=True)

                # backprop to hidden layer
                dA1 = dlogits @ self.W2.T                # (n_samples, hidden_size)
                dZ1 = dA1 * (Z1 > 0)                     # ReLU derivative

                dW1 = X.T @ dZ1                          # (n_features, hidden_size)
                db1 = np.sum(dZ1, axis=0, keepdims=True)

                # gradient step
                self.W2 -= self.lr * dW2
                self.b2 -= self.lr * db2
                self.W1 -= self.lr * dW1
                self.b1 -= self.lr * db1

            return self

        # ---------- inference ----------

        def _forward(self, X):
            Z1 = X @ self.W1 + self.b1
            A1 = np.maximum(0, Z1)
            logits = A1 @ self.W2 + self.b2
            probs = self._softmax(logits)
            return probs

        def predict_proba(self, X):
            return self._forward(X)

        def predict(self, X):
            probs = self._forward(X)
            idx = np.argmax(probs, axis=1)
            return self.classes_[idx]

    # ==========================
    #  Experiment wrapper
    # ==========================

    def __init__(
        self,
        csv_path="data/winequality-red.csv",
        sep=";",
        test_size=0.2,
        random_state=42,
        k_neighbors=5,
        lr=0.1,
        n_iter=2000,
    ):
        self.csv_path = csv_path
        self.sep = sep
        self.test_size = test_size
        self.random_state = random_state
        self.k_neighbors = k_neighbors
        self.lr = lr
        self.n_iter = n_iter

        self._load_and_prepare_data()
        self.results = {}  # name -> metrics

    def _load_and_prepare_data(self):
        # Read Wine Quality dataset
        df = pd.read_csv(self.csv_path, sep=self.sep)
        X = df.drop("quality", axis=1).values
        y = df["quality"].values

        self.class_names = np.sort(df["quality"].unique()).astype(str)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )

        scaler = StandardScaler()
        X_train_std = scaler.fit_transform(X_train)
        X_test_std = scaler.transform(X_test)

        pca = PCA(n_components=2)
        X_train_2d = pca.fit_transform(X_train_std)
        X_test_2d = pca.transform(X_test_std)

        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.X_train_std = X_train_std
        self.X_test_std = X_test_std
        self.X_train_2d = X_train_2d
        self.X_test_2d = X_test_2d

    def _evaluate_model(self, name, model, X_train, X_test):
        start = time.perf_counter()
        model.fit(X_train, self.y_train)
        train_time = (time.perf_counter() - start) * 1000.0

        start = time.perf_counter()
        y_pred = model.predict(X_test)
        infer_time = (time.perf_counter() - start) * 1000.0

        acc = accuracy_score(self.y_test, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(
            self.y_test,
            y_pred,
            average="macro",
            zero_division=0,
        )
        cm = confusion_matrix(self.y_test, y_pred)

        self.results[name] = {
            "model": model,
            "train_time_ms": train_time,
            "infer_time_ms": infer_time,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "confusion_matrix": cm,
        }

    def run_all(self):
        nb_scratch = self.GaussianNaiveBayesScratch()
        log_scratch = self.SoftmaxLogisticRegressionScratch(
            lr=self.lr, n_iter=self.n_iter
        )
        knn_scratch = self.KNNScratch(k=self.k_neighbors)

        nb_sklearn = GaussianNB()
        log_sklearn = LogisticRegression(
            max_iter=5000,
            multi_class="multinomial",
            solver="lbfgs",
        )
        knn_sklearn = KNeighborsClassifier(n_neighbors=self.k_neighbors)

        # NEW: neural networks
        nn_scratch = self.NeuralNetScratch(
            hidden_size=32,
            lr=0.01,
            n_epochs=2000,
            random_state=42,
        )
        nn_sklearn = MLPClassifier(
            hidden_layer_sizes=(32,),
            activation="relu",
            solver="adam",
            max_iter=2000,
            random_state=42,
        )

        feature_sets = {
            "NB_scratch":   (self.X_train,      self.X_test),
            "NB_sklearn":   (self.X_train,      self.X_test),
            "Log_scratch":  (self.X_train_std,  self.X_test_std),
            "Log_sklearn":  (self.X_train_std,  self.X_test_std),
            "kNN_scratch":  (self.X_train_std,  self.X_test_std),
            "kNN_sklearn":  (self.X_train_std,  self.X_test_std),
            # NEW: NN uses standardized features
            "NN_scratch":   (self.X_train_std,  self.X_test_std),
            "NN_sklearn":   (self.X_train_std,  self.X_test_std),
        }

        models = {
            "NB_scratch":   nb_scratch,
            "NB_sklearn":   nb_sklearn,
            "Log_scratch":  log_scratch,
            "Log_sklearn":  log_sklearn,
            "kNN_scratch":  knn_scratch,
            "kNN_sklearn":  knn_sklearn,
            # NEW:
            "NN_scratch":   nn_scratch,
            "NN_sklearn":   nn_sklearn,
        }

        for name, model in models.items():
            Xtr, Xte = feature_sets[name]
            self._evaluate_model(name, model, Xtr, Xte)


    def print_results_summary(self):
        if not self.results:
            print("No results yet. Call run_all() first.")
            return

        print("\n=== SUMMARY (macro metrics, Wine Quality) ===")
        header = (
            f"{'Model':<12}  {'Acc':>6}  {'F1':>6}  "
            f"{'Train ms':>10}  {'Infer ms':>10}"
        )
        print(header)
        print("-" * len(header))
        for name, res in self.results.items():
            print(
                f"{name:<12}  "
                f"{res['accuracy']:.3f}  "
                f"{res['f1']:.3f}  "
                f"{res['train_time_ms']:.2f}  "
                f"{res['infer_time_ms']:.2f}"
            )

    # ---------- plots ----------

    def plot_confusion_matrices(self, model_names=None):
        if not self.results:
            print("No results yet. Call run_all() first.")
            return

        if model_names is None:
            model_names = list(self.results.keys())

        for name in model_names:
            res = self.results[name]
            cm = res["confusion_matrix"]
            plt.figure(figsize=(5, 4))
            plt.imshow(cm, interpolation="nearest", cmap="Blues")
            plt.title(f"Confusion Matrix — {name}")
            plt.colorbar()
            tick_marks = np.arange(len(self.class_names))
            plt.xticks(tick_marks, self.class_names, rotation=45)
            plt.yticks(tick_marks, self.class_names)
            plt.xlabel("Predicted")
            plt.ylabel("Actual")
            plt.tight_layout()
            plt.show()

    def plot_metric_bars(self, metric="accuracy"):
        if not self.results:
            print("No results yet. Call run_all() first.")
            return

        valid_metrics = {
            "accuracy",
            "f1",
            "precision",
            "recall",
            "train_time_ms",
            "infer_time_ms",
        }
        if metric not in valid_metrics:
            raise ValueError(f"Unknown metric '{metric}'")

        names = list(self.results.keys())
        values = [self.results[n][metric] for n in names]

        plt.figure(figsize=(8, 4))
        plt.bar(names, values)
        plt.xticks(rotation=45)
        plt.title(f"{metric} comparison (Wine Quality)")
        plt.tight_layout()
        plt.show()

    def plot_decision_regions_logistic_scratch(self):
        # Logistic on PCA-2D
        model_2d = self.SoftmaxLogisticRegressionScratch(
            lr=self.lr, n_iter=self.n_iter
        )
        model_2d.fit(self.X_train_2d, self.y_train)

        X = self.X_test_2d
        y = self.y_test

        h = 0.1
        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
        xx, yy = np.meshgrid(
            np.arange(x_min, x_max, h),
            np.arange(y_min, y_max, h),
        )

        grid_points = np.c_[xx.ravel(), yy.ravel()]
        Z = model_2d.predict(grid_points)
        Z = Z.reshape(xx.shape)

        plt.figure(figsize=(6, 4))
        plt.contourf(xx, yy, Z, alpha=0.3, cmap="viridis")
        for cls in np.unique(y):
            plt.scatter(
                X[y == cls, 0],
                X[y == cls, 1],
                label=f"quality {cls}",
            )
        plt.title("Decision regions — Softmax Logistic (Wine, PCA-2D)")
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.legend()
        plt.tight_layout()
        plt.show()
        
    def plot_decision_regions_knn_scratch(self):
        """
        Plot decision regions for kNN (scratch) on PCA-reduced data (2D).
        """
        # Fit KNN on PCA-transformed training data
        model_2d = self.KNNScratch(k=self.k_neighbors)
        model_2d.fit(self.X_train_2d, self.y_train)

        X = self.X_test_2d
        y = self.y_test

        h = 0.1
        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

        xx, yy = np.meshgrid(
            np.arange(x_min, x_max, h),
            np.arange(y_min, y_max, h),
        )

        grid_points = np.c_[xx.ravel(), yy.ravel()]
        Z = model_2d.predict(grid_points)
        Z = Z.reshape(xx.shape)

        plt.figure(figsize=(6, 4))
        plt.contourf(xx, yy, Z, alpha=0.3, cmap="viridis")

        # scatter real points
        for cls in np.unique(y):
            plt.scatter(
                X[y == cls, 0],
                X[y == cls, 1],
                label=f"quality {cls}"
            )

        plt.title("Decision regions — kNN (Wine, PCA-2D)")
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.legend()
        plt.tight_layout()
        plt.show()
        
    def plot_decision_regions_nb_scratch(self):
        """
        Plot decision regions for Naive Bayes (scratch) on PCA-reduced data (2D).
        """
        # Fit NB on PCA-transformed training data
        model_2d = self.GaussianNaiveBayesScratch()
        model_2d.fit(self.X_train_2d, self.y_train)

        X = self.X_test_2d
        y = self.y_test

        h = 0.1
        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

        xx, yy = np.meshgrid(
            np.arange(x_min, x_max, h),
            np.arange(y_min, y_max, h),
        )

        grid_points = np.c_[xx.ravel(), yy.ravel()]
        Z = model_2d.predict(grid_points)
        Z = Z.reshape(xx.shape)

        plt.figure(figsize=(6, 4))
        plt.contourf(xx, yy, Z, alpha=0.3, cmap="viridis")

        for cls in np.unique(y):
            plt.scatter(
                X[y == cls, 0],
                X[y == cls, 1],
                label=f"quality {cls}"
            )

        plt.title("Decision regions — Naive Bayes (Wine, PCA-2D)")
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.legend()
        plt.tight_layout()
        plt.show()
    def plot_decision_regions_nn_scratch(self):
        """
        Plot decision regions for NeuralNetScratch on PCA-reduced data (2D).
        Uses self.X_train_2d / self.X_test_2d (2 principal components).
        """
        # Train NN on 2D PCA representation
        model_2d = self.NeuralNetScratch(
            hidden_size=16,   # smaller hidden layer is enough for 2D
            lr=0.01,
            n_epochs=2000,
            random_state=42,
        )
        model_2d.fit(self.X_train_2d, self.y_train)

        X = self.X_test_2d
        y = self.y_test

        h = 0.1
        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

        xx, yy = np.meshgrid(
            np.arange(x_min, x_max, h),
            np.arange(y_min, y_max, h),
        )

        grid_points = np.c_[xx.ravel(), yy.ravel()]
        Z = model_2d.predict(grid_points)
        Z = Z.reshape(xx.shape)

        plt.figure(figsize=(6, 4))
        plt.contourf(xx, yy, Z, alpha=0.3, cmap="viridis")

        # scatter true points
        for cls in np.unique(y):
            plt.scatter(
                X[y == cls, 0],
                X[y == cls, 1],
                label=f"quality {cls}",
            )

        plt.title("Decision regions — Neural Net (scratch, Wine, PCA-2D)")
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.legend()
        plt.tight_layout()
        plt.show()


