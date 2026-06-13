import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)
from csa_optimizer import CrowSearchOptimizer


class BinaryTreeSVM:
    """
    Three-node Binary Tree SVM classifier for NSL-KDD intrusion detection.

    Each node is a separate RBF-kernel SVC.
    CSA is used to find the optimal C and gamma for each node independently.
    """

    CLASSES = ["Normal", "DoS", "Probe", "R2L"]

    def __init__(self, use_csa=True, n_crows=15, csa_iterations=30,
                 random_state=42):
        """
        Parameters
        ----------
        use_csa        : if True, run CSA to find best C/gamma per node
        n_crows        : flock size for CSA
        csa_iterations : how many rounds CSA runs per node
        random_state   : for reproducibility
        """
        self.use_csa       = use_csa
        self.n_crows       = n_crows
        self.csa_iterations= csa_iterations
        self.random_state  = random_state

        # The three SVM nodes — each is a trained SVC after train() is called
        self.svm1 = None   # Normal vs Attack
        self.svm2 = None   # DoS vs Probe+R2L
        self.svm3 = None   # Probe vs R2L

        # Store the chosen parameters for each node (for reporting)
        self.params = {"svm1": {}, "svm2": {}, "svm3": {}}

    # ----------------------------------------------------------------
    # Training
    # ----------------------------------------------------------------
    def train(self, X_train, y_train):
        """
        Train all three SVM nodes.
        For each node:
          1. Build the appropriate binary label set
          2. Run CSA to find (C, gamma) — or use defaults if use_csa=False
          3. Train the SVC on the full node training data
        """
        print("=" * 55)
        print("  STEP 3 — Binary Tree SVM Training")
        print("=" * 55)

        # ---- NODE 1: Normal vs Attack ----
        print("\n[3.1] Training SVM1 — Normal vs Attack")
        y1       = np.where(y_train == "Normal", "Normal", "Attack")
        C1, g1   = self._find_best_params(X_train, y1, node_name="SVM1")
        self.params["svm1"] = {"C": C1, "gamma": g1}
        self.svm1 = self._build_and_fit(X_train, y1, C1, g1)
        print(f"      SVM1 ready — C={C1:.4f}, gamma={g1:.6f}")

        # ---- NODE 2: DoS vs Probe+R2L (only attack samples) ----
        print("\n[3.2] Training SVM2 — DoS vs Probe+R2L")
        attack_mask = y_train != "Normal"
        X2  = X_train[attack_mask]
        y2  = np.where(y_train[attack_mask] == "DoS", "DoS", "Probe_R2L")
        C2, g2  = self._find_best_params(X2, y2, node_name="SVM2")
        self.params["svm2"] = {"C": C2, "gamma": g2}
        self.svm2 = self._build_and_fit(X2, y2, C2, g2)
        print(f"      SVM2 ready — C={C2:.4f}, gamma={g2:.6f}")

        # ---- NODE 3: Probe vs R2L (only Probe/R2L samples) ----
        print("\n[3.3] Training SVM3 — Probe vs R2L")
        pr_mask = np.isin(y_train, ["Probe", "R2L"])
        X3  = X_train[pr_mask]
        y3  = y_train[pr_mask]
        C3, g3  = self._find_best_params(X3, y3, node_name="SVM3")
        self.params["svm3"] = {"C": C3, "gamma": g3}
        self.svm3 = self._build_and_fit(X3, y3, C3, g3)
        print(f"      SVM3 ready — C={C3:.4f}, gamma={g3:.6f}")

        print("\n      All SVM nodes trained successfully.")
        print("=" * 55)

    # ----------------------------------------------------------------
    # Prediction
    # ----------------------------------------------------------------
    def predict(self, X):
        """
        Pass samples through the binary tree to get final predictions.

        Returns
        -------
        predictions : numpy array, each value in {Normal, DoS, Probe, R2L}
        """
        if self.svm1 is None:
            raise RuntimeError("Call train() before predict().")

        n           = len(X)
        predictions = np.empty(n, dtype=object)

        # Stage 1 — SVM1 separates Normal from all attacks
        stage1 = self.svm1.predict(X)
        normal_mask = stage1 == "Normal"
        attack_mask = ~normal_mask
        predictions[normal_mask] = "Normal"

        # Stage 2 — SVM2 separates DoS from Probe+R2L
        if attack_mask.any():
            stage2      = self.svm2.predict(X[attack_mask])
            attack_idx  = np.where(attack_mask)[0]

            dos_local       = stage2 == "DoS"
            probe_r2l_local = ~dos_local

            predictions[attack_idx[dos_local]] = "DoS"

            # Stage 3 — SVM3 separates Probe from R2L
            if probe_r2l_local.any():
                X_pr    = X[attack_mask][probe_r2l_local]
                stage3  = self.svm3.predict(X_pr)
                pr_idx  = attack_idx[probe_r2l_local]
                predictions[pr_idx] = stage3

        return predictions

    def predict_single(self, x):
        """Predict the label for one sample (1D numpy array)."""
        return self.predict(x.reshape(1, -1))[0]

    # ----------------------------------------------------------------
    # Evaluation
    # ----------------------------------------------------------------
    def evaluate(self, X_test, y_test):
        """
        Compute and print a full evaluation report.
        Returns a dict with accuracy, the report string, and confusion matrix.
        """
        print("=" * 55)
        print("  STEP 4 — Model Evaluation")
        print("=" * 55)

        y_pred = self.predict(X_test)
        acc    = accuracy_score(y_test, y_pred)
        report = classification_report(
            y_test, y_pred, labels=self.CLASSES, zero_division=0
        )
        cm = confusion_matrix(y_test, y_pred, labels=self.CLASSES)

        print(f"\n  Overall Accuracy : {acc:.4f}  ({acc*100:.2f}%)\n")
        print("  Classification Report:")
        print(report)
        print("  Confusion Matrix (rows=actual, cols=predicted):")
        print(f"  Labels: {self.CLASSES}")
        print(cm)
        print("=" * 55)

        return {
            "accuracy":  acc,
            "report":    report,
            "confusion": cm,
            "y_pred":    y_pred,
        }

    # ----------------------------------------------------------------
    # Private helpers
    # ----------------------------------------------------------------
    def _find_best_params(self, X, y, node_name):
        """
        If use_csa=True: run CSA to find the best C and gamma.
        Otherwise:       return sensible default values.
        """
        if not self.use_csa or len(X) < 100:
            print(f"      [{node_name}] Using default params (C=10, gamma=0.01)")
            return 10.0, 0.01

        print(f"      [{node_name}] Running Crow Search Algorithm...")

        # Build the fitness function that CSA will call
        def fitness(C, gamma):
            svm    = SVC(kernel="rbf", C=C, gamma=gamma,
                         random_state=self.random_state)
            # Subsample for speed — CSA calls this many times
            n_sub  = min(len(X), 1500)
            idx    = np.random.choice(len(X), n_sub, replace=False)
            scores = cross_val_score(svm, X[idx], y[idx],
                                     cv=3, scoring="accuracy", n_jobs=-1)
            return scores.mean()

        csa     = CrowSearchOptimizer(
            n_crows    = self.n_crows,
            max_iter   = self.csa_iterations
        )
        C_opt, g_opt = csa.optimize(fitness)
        return C_opt, g_opt

    def _build_and_fit(self, X, y, C, gamma):
        """Instantiate and train a single RBF-kernel SVC."""
        svm = SVC(
            kernel       = "rbf",
            C            = C,
            gamma        = gamma,
            random_state = self.random_state,
            probability  = False,
        )
        svm.fit(X, y)
        return svm
