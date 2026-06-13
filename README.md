# 🛡️ NSL-KDD Intrusion Detection System

ML-based IDS using Binary Tree SVM, XGBoost Feature Selection, and Crow Search Algorithm.

---

## Team Member Responsibilities

| # | File | Who presents it | What to explain |
|---|------|----------------|-----------------|
| 1 | `data_processor.py` | Member 1 | NSL-KDD format, 41 features, label mapping, StandardScaler |
| 2 | `feature_selector.py` | Member 2 | XGBoost importance, top-20 selection, importance chart |
| 3 | `csa_optimizer.py` | Member 3 | Crow Search Algorithm, position update equation, convergence |
| 4 | `svm_classifier.py` | Member 4 | Binary tree architecture, SVM1/2/3, RBF kernel, evaluation |
| 5 | `response_engine.py` + `dashboard.py` | Member 5 | Severity mapping, Docker isolation, Streamlit UI |

---

## Setup & Running

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download the NSL-KDD dataset
Get the dataset from: https://www.unb.ca/cic/datasets/nsl.html

You need: `KDDTrain+.txt` and `KDDTest+.txt`

These files have **no header row** — the data processor handles this automatically.

### 3. Train the model

```bash
# Full training with Crow Search Algorithm (recommended)
python train.py KDDTrain+.txt

# Fast training — skip CSA, use default SVM parameters
python train.py KDDTrain+.txt --fast

# Custom settings
python train.py KDDTrain+.txt --k 20 --crows 20 --iters 40
```

### 4. Launch the dashboard

```bash
streamlit run dashboard.py
```

Open your browser at http://localhost:8501

---

## NSL-KDD Attack Categories

| Label | Examples | Severity | Response |
|-------|----------|----------|----------|
| Normal | — | None | No action |
| Probe | nmap, portsweep, satan | Low | Monitoring |
| DoS | neptune, smurf, teardrop | Medium | Alert security team |
| R2L | guess_passwd, ftp_write, imap | High | Container isolation |

---

## Expected Accuracy (NSL-KDD full dataset)

| Metric | Expected Range |
|--------|---------------|
| Overall Accuracy | 92 – 97% |
| DoS Detection | 98%+ |
| Probe Detection | 88 – 93% |
| R2L Detection | 80 – 88% |

Performance improves with more CSA iterations and a larger flock.

---

## Project References

- Askarzadeh (2016) — Crow Search Algorithm — *Computers & Structures 169*
- Chen & Guestrin (2016) — XGBoost — *KDD '16*
- Tavallaee et al. (2009) — NSL-KDD dataset — *CISDA '09*
