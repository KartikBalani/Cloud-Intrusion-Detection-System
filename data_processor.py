import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# ------------------------------------------------------------------
# NSL-KDD column names (41 features + label + difficulty score)
# ------------------------------------------------------------------
NSL_KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count",
    "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty"
]

# The three categorical (text) columns in NSL-KDD
CATEGORICAL_COLUMNS = ["protocol_type", "service", "flag"]

# ------------------------------------------------------------------
# Map all 38 NSL-KDD attack labels → 4 broader categories
# Source: Tavallaee et al. (2009) NSL-KDD paper
# ------------------------------------------------------------------
ATTACK_CATEGORY_MAP = {
    # Normal traffic
    "normal": "Normal",

    # DoS — Denial of Service attacks
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "mailbomb": "DoS",
    "apache2": "DoS", "processtable": "DoS", "udpstorm": "DoS",

    # Probe — Surveillance / scanning attacks
    "ipsweep": "Probe", "mscan": "Probe", "nmap": "Probe",
    "portsweep": "Probe", "saint": "Probe", "satan": "Probe",

    # R2L — Remote to Local attacks (unauthorized access attempts)
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L",
    "multihop": "R2L", "named": "R2L", "phf": "R2L",
    "sendmail": "R2L", "snmpgetattack": "R2L", "snmpguess": "R2L",
    "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "worm": "R2L", "xlock": "R2L", "xsnoop": "R2L",
    "httptunnel": "R2L", "rusersd": "R2L", "xterm": "R2L",
}


# ------------------------------------------------------------------
# Main DataProcessor class
# ------------------------------------------------------------------
class DataProcessor:
    """
    Loads and prepares the NSL-KDD dataset for machine learning.

    Steps performed:
      1. Load raw CSV with NSL-KDD column headers
      2. Remove duplicates and handle missing values
      3. Map attack labels to 4 categories
      4. Label-encode 3 categorical feature columns
      5. Normalize all 41 numeric features with StandardScaler
      6. Split into train / test sets
    """

    def __init__(self, filepath, test_size=0.2, random_state=42):
        self.filepath     = filepath
        self.test_size    = test_size
        self.random_state = random_state

        # These are saved so the dashboard can reuse them at prediction time
        self.scaler          = StandardScaler()
        self.label_encoders  = {}    # One LabelEncoder per categorical column
        self.feature_columns = []    # The 41 feature column names

    # ----------------------------------------------------------------
    # Public method — call this to run the full pipeline
    # ----------------------------------------------------------------
    def load_and_prepare(self):
        """
        Run all preprocessing steps in order.
        Returns: X_train, X_test, y_train, y_test (as numpy arrays)
        """
        print("=" * 55)
        print("  STEP 1 — Data Loading & Preprocessing")
        print("=" * 55)

        df = self._load_csv()
        df = self._remove_duplicates(df)
        df = self._handle_missing_values(df)
        df = self._map_attack_labels(df)
        df = self._encode_categorical_columns(df)

        X, y = self._separate_features_and_labels(df)
        X    = self._normalize_features(X)

        return self._split_data(X, y)

    # ----------------------------------------------------------------
    # Private helpers — each one does exactly one preprocessing step
    # ----------------------------------------------------------------

    def _load_csv(self):
        """
        NSL-KDD files have NO header row.
        We supply the column names from NSL_KDD_COLUMNS.
        """
        print(f"\n[1.1] Loading file: {self.filepath}")
        df = pd.read_csv(
            self.filepath,
            header=None,
            names=NSL_KDD_COLUMNS
        )
        # Drop the difficulty score — it is not a network feature
        df.drop(columns=["difficulty"], inplace=True)

        print(f"      Rows loaded  : {len(df):,}")
        print(f"      Columns      : {len(df.columns)} (41 features + label)")
        return df

    def _remove_duplicates(self, df):
        """Remove exact duplicate rows to avoid data leakage."""
        before = len(df)
        df = df.drop_duplicates()
        removed = before - len(df)
        print(f"\n[1.2] Duplicate rows removed : {removed:,}")
        return df

    def _handle_missing_values(self, df):
        """
        NSL-KDD rarely has missing values, but we handle them anyway
        to make the code robust to real-world CSV variations.
        - Numeric columns  → fill with column median
        - Categorical cols → fill with most frequent value (mode)
        """
        numeric_cols     = df.select_dtypes(include=[np.number]).columns
        categorical_cols = df.select_dtypes(include=['object']).columns

        df[numeric_cols]     = df[numeric_cols].fillna(df[numeric_cols].median())
        df[categorical_cols] = df[categorical_cols].apply(
            lambda col: col.fillna(col.mode()[0])
        )

        remaining_nulls = df.isnull().sum().sum()
        print(f"\n[1.3] Missing values remaining after fill : {remaining_nulls}")
        return df

    def _map_attack_labels(self, df):
        """
        Replace the 38 specific attack names with 4 broad categories.
        Any label not in our map is treated as R2L (conservative default).
        """
        df["label"] = df["label"].str.strip().str.lower()
        df["label"] = df["label"].map(
            lambda x: ATTACK_CATEGORY_MAP.get(x, "R2L")
        )

        print("\n[1.4] Label distribution after mapping:")
        counts = df["label"].value_counts()
        for label, count in counts.items():
            pct = count / len(df) * 100
            print(f"      {label:<10} : {count:>6,}  ({pct:.1f}%)")
        return df

    def _encode_categorical_columns(self, df):
        """
        The three text columns (protocol_type, service, flag) must be
        converted to integers before feeding into the SVM.
        We save each LabelEncoder so unseen data can be transformed later.
        """
        print("\n[1.5] Encoding categorical columns:")
        for col in CATEGORICAL_COLUMNS:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le
            print(f"      {col:<20} → {len(le.classes_)} unique values")
        return df

    def _separate_features_and_labels(self, df):
        """Split the DataFrame into feature matrix X and label vector y."""
        self.feature_columns = [c for c in df.columns if c != "label"]
        X = df[self.feature_columns].values.astype(np.float64)
        y = df["label"].values
        print(f"\n[1.6] Feature matrix shape : {X.shape}")
        return X, y

    def _normalize_features(self, X):
        """
        StandardScaler: subtract mean, divide by std.
        This ensures features like src_bytes (0–10M) and logged_in (0–1)
        are on the same scale for the SVM kernel computation.
        """
        print("\n[1.7] Normalizing features with StandardScaler...")
        X_scaled = self.scaler.fit_transform(X)
        print(f"      Feature means (first 5): "
              f"{np.round(self.scaler.mean_[:5], 3)}")
        return X_scaled

    def _split_data(self, X, y):
        """Stratified split so each class appears in both train and test."""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y
        )
        print(f"\n[1.8] Train / Test split ({int((1-self.test_size)*100)}/"
              f"{int(self.test_size*100)}):")
        print(f"      Training samples : {len(X_train):,}")
        print(f"      Testing samples  : {len(X_test):,}")
        print("=" * 55)
        return X_train, X_test, y_train, y_test
