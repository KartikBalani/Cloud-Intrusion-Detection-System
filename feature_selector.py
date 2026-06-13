import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # Prevents GUI window on headless machines
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder


class FeatureSelector:
    """
    Uses XGBoost's built-in feature importance to reduce 41 NSL-KDD
    features down to the top-K most informative ones.

    Why XGBoost for feature selection?
      - Handles correlated features better than filter methods (chi2, MI)
      - importance = average gain from splits on that feature across all trees
      - Fast: 150 trees on NSL-KDD trains in under 30 seconds
    """

    def __init__(self, top_k=20, random_state=42):
        self.top_k          = top_k
        self.random_state   = random_state
        self.selected_idx   = []      # Indices of selected features
        self.importances    = None    # Raw importance array (len = n_features)
        self.all_names      = []      # All 41 feature names

        # XGBoost hyperparameters are kept simple — the goal is ranking, not
        # perfect accuracy, so we don't need to tune these heavily
        self.xgb = XGBClassifier(
            n_estimators    = 150,
            max_depth       = 6,
            learning_rate   = 0.1,
            subsample       = 0.8,
            colsample_bytree= 0.8,
            use_label_encoder=False,
            eval_metric     = "mlogloss",
            random_state    = self.random_state,
            n_jobs          = -1,   # Use all CPU cores
        )
        self._label_enc = LabelEncoder()

    # ----------------------------------------------------------------
    # Step 1 — Fit: train XGBoost and record feature importances
    # ----------------------------------------------------------------
    def fit(self, X_train, y_train, feature_names):
        """
        Train XGBoost on the full feature set.
        After this call, self.selected_idx contains the top-K indices.

        Parameters
        ----------
        X_train      : array of shape (n_samples, 41)
        y_train      : array of string labels
        feature_names: list of 41 column names
        """
        print("=" * 55)
        print("  STEP 2 — Feature Selection with XGBoost")
        print("=" * 55)

        self.all_names = feature_names
        print(f"\n[2.1] Training XGBoost on all {X_train.shape[1]} features...")

        # XGBoost needs integer labels, not strings
        y_encoded = self._label_enc.fit_transform(y_train)
        self.xgb.fit(X_train, y_encoded)

        # Retrieve the importance array from the trained model
        self.importances = self.xgb.feature_importances_

        # Rank features highest → lowest and take the first top_k
        ranked_indices    = np.argsort(self.importances)[::-1]
        self.selected_idx = ranked_indices[:self.top_k].tolist()

        self._print_importance_table()
        print("=" * 55)

    # ----------------------------------------------------------------
    # Step 2 — Transform: keep only the selected columns
    # ----------------------------------------------------------------
    def transform(self, X):
        """
        Reduce any dataset to the top-K selected features.
        Works on both training and test data.
        """
        if not self.selected_idx:
            raise RuntimeError("Call fit() before transform().")
        return X[:, self.selected_idx]

    def fit_transform(self, X_train, y_train, feature_names):
        """Convenience: fit on training data then immediately transform it."""
        self.fit(X_train, y_train, feature_names)
        return self.transform(X_train)

    # ----------------------------------------------------------------
    # Accessors
    # ----------------------------------------------------------------
    def get_selected_names(self):
        """Return the names of the chosen features in ranked order."""
        return [self.all_names[i] for i in self.selected_idx]

    def get_importance_table(self):
        """Return a tidy DataFrame of all features sorted by importance."""
        df = pd.DataFrame({
            "rank":       range(1, len(self.all_names) + 1),
            "feature":    self.all_names,
            "importance": self.importances,
        }).sort_values("importance", ascending=False).reset_index(drop=True)
        df["rank"] = df.index + 1
        return df

    # ----------------------------------------------------------------
    # Visualization
    # ----------------------------------------------------------------
    def save_importance_chart(self, path="feature_importances.png"):
        """
        Save a horizontal bar chart showing the top-K feature scores.
        Useful for reports and presentations.
        """
        names  = self.get_selected_names()
        scores = [self.importances[i] for i in self.selected_idx]

        # Reverse so highest importance is at the top of the chart
        names_rev  = names[::-1]
        scores_rev = scores[::-1]

        fig, ax = plt.subplots(figsize=(10, 7))
        bars = ax.barh(names_rev, scores_rev, color="#3B82F6", edgecolor="white")

        # Add value labels at the end of each bar
        for bar, score in zip(bars, scores_rev):
            ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
                    f"{score:.4f}", va="center", fontsize=8, color="#374151")

        ax.set_xlabel("XGBoost Importance Score (avg gain)")
        ax.set_title(f"Top-{self.top_k} Selected Features — NSL-KDD",
                     fontweight="bold", fontsize=13)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"\n[2.3] Feature importance chart saved → {path}")

    # ----------------------------------------------------------------
    # Private helper
    # ----------------------------------------------------------------
    def _print_importance_table(self):
        """Print a readable table of the top-K features and their scores."""
        print(f"\n[2.2] Top-{self.top_k} features by XGBoost importance score:\n")
        print(f"  {'Rank':<5} {'Feature':<35} {'Score':>8}")
        print(f"  {'-'*5} {'-'*35} {'-'*8}")
        for rank, idx in enumerate(self.selected_idx, start=1):
            name  = self.all_names[idx]
            score = self.importances[idx]
            print(f"  {rank:<5} {name:<35} {score:>8.5f}")
