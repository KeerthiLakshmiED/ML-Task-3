# 🚗 EV Car Price Prediction (Ridge Regression) — ML Task 3

A machine learning notebook (`ML_Task_3.ipynb`) that predicts Indian electric vehicle (EV) prices (`Price`) from vehicle specifications (`Range`, `Power`, `Battery`) using **Ridge Regression** in `scikit-learn`, complete with feature scaling, train/test evaluation, and regularization (`alpha`) tuning.

---

## 📊 Dataset Overview

- **Source File:** `ev_car_India_dataset (1) - ev_car_India_dataset (1).csv`
- **Samples:** `26` EV records across `12` brands (led by Tata and MG with 5 each, followed by Mahindra and BYD with 3 each)
- **Features (`X`):** `Range`, `Power`, `Battery`
- **Target (`y`):** `Price` (mean: `28.77`, min: `3.25`, max: `75.00`)

---

## 🛠️ Tech Stack

- **Python 3** (Google Colab)
- **pandas** & **numpy** — data loading, missing-value imputation, metrics
- **scikit-learn** — `train_test_split`, `StandardScaler`, `Ridge`, regression metrics

---

## ⚙️ Pipeline & Workflow

1. **Load & Inspect:** Read the CSV and review `head()`, `describe()`, and `Brand` value counts.
2. **Preprocessing:** Select `Range`, `Power`, and `Battery` as features and `Price` as target; fill missing values with column medians.
3. **Train/Test Split:** `80/20` split (`test_size=0.2`, `random_state=42`).
4. **Scaling:** Standardize features with `StandardScaler` (`fit_transform` on train, `transform` on test).
5. **Model Training:** Fit `Ridge(alpha=1.0)` and generate train/test predictions.
6. **Evaluation:** Compute **MAE**, **RMSE**, and **R² Score**, plus a side-by-side Actual vs. Predicted table.
7. **Hyperparameter Tuning:** Sweep `alpha` across `[0.01, 1, 10, 100, 1000]` and compare test MAE.

---

## 📈 Results

### Model Performance (`alpha = 1.0`)

| Split | MAE | RMSE | R² Score |
| :--- | :---: | :---: | :---: |
| 🏋️ Train | `6.73` | `8.00` | `0.85` |
| 🧪 Test | `12.93` | `13.84` | `0.64` |

### Alpha Tuning (Test MAE)

| `alpha` | Test MAE |
| :---: | :---: |
| `0.01` | `12.28` |
| `1` | `12.93` |
| `10` | `13.10` |
| `100` | `16.31` |
| `1000` | `20.66` |

### Sample Predictions (Test Set)

| Actual Price | Predicted Price |
| :---: | :---: |
| `21.49` | `38.58` |
| `17.29` | `31.54` |
| `15.99` | `22.06` |
| `72.50` | `51.93` |
| `3.25` | `-7.39` |
| `7.99` | `-0.98` |

---

## 🔍 Key Takeaways & Next Steps

- **Small-sample variance:** With only 26 rows and 6 test samples, predictions are sensitive to split choice and luxury/budget outliers (including negative predicted values on low-priced EVs).
- **Regularization trend:** Lower `alpha` (`0.01`) slightly improves test MAE (`12.28`), while heavy regularization (`100+`) underfits sharply.
- **Ideas to improve:** Try log-transforming `Price` (prevents negative predictions), use cross-validation (`KFold` / `LeaveOneOut`), or add categorical encoding for `Brand`.

---

## ▶️ How to Run

1. Open `ML_Task_3.ipynb` in **Google Colab**.
2. Upload `ev_car_India_dataset (1) - ev_car_India_dataset (1).csv` to `/content/`.
3. Click **Runtime → Run all** (or run cells `1` through `14` in order).
