from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    f1_score,
    precision_recall_curve,
    auc,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Поиск файла с данными
folder = Path(__file__).parent
file = folder / "data" / "ppe_data.csv"
if not file.exists():
    file = folder / "ppe_data.csv"

if not file.exists():
    raise FileNotFoundError("Не найден data/ppe_data.csv")

# 2. Загрузка данных и создание признака days_to_expiry
data = pd.read_csv(file)
data = data.dropna(subset=["target_shortage"])
data["days_to_expiry"] = (
    pd.to_datetime(data["expiry_date"], errors="coerce")
    - pd.to_datetime(data["date"], errors="coerce")
).dt.days

y = data["target_shortage"].astype(int)
X = data[[
    "ppe_type",
    "stock_balance",
    "supplier_lead_time",
    "issued_qty",
    "days_to_expiry",
]].copy()

RANDOM_SEED = 42

# 3. Разделение на train (60%), validation (20%) и test (20%)
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_SEED
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=RANDOM_SEED
)

# 4. Заполнение пропусков (только по данным train, чтобы не было утечки)
category_mode = X_train["ppe_type"].mode()[0]
numeric_columns = ["stock_balance", "supplier_lead_time", "issued_qty", "days_to_expiry"]
medians = X_train[numeric_columns].median()

for part in (X_train, X_val, X_test):
    part["ppe_type"] = part["ppe_type"].fillna(category_mode)
    part[numeric_columns] = part[numeric_columns].fillna(medians)

# 5. One-hot encoding для категориального признака
X_train = pd.get_dummies(X_train, columns=["ppe_type"], drop_first=True, dtype=int)
X_val = pd.get_dummies(X_val, columns=["ppe_type"], drop_first=True, dtype=int)
X_test = pd.get_dummies(X_test, columns=["ppe_type"], drop_first=True, dtype=int)

# Выравниваем колонки, чтобы в val и test были те же признаки, что в train
X_val = X_val.reindex(columns=X_train.columns, fill_value=0)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

# 6. Масштабирование признаков
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# 7. Обучение модели Gradient Boosting
model = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=RANDOM_SEED
)
model.fit(X_train, y_train)

# 8. Обучение базовой модели (DummyClassifier) для сравнения
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

# 9. Функция для вывода нужных вам метрик (F1, PR-AUC и матрица ошибок)
def print_metrics(name, y_true, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)
    cm = confusion_matrix(y_true, predictions)

    # Считаем PR-AUC
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    pr_auc = auc(recall, precision)

    print(name)
    print("F1-score:", round(f1_score(y_true, predictions), 3))
    print("PR-AUC:", round(pr_auc, 3))
    print("Confusion Matrix:")
    print(cm)
    print()

# 10. Вывод результатов
print("GRADIENT BOOSTING")
print("Validation (20%)")
print_metrics("Gradient Boosting", y_val, model.predict_proba(X_val)[:, 1])
print("Test (20%)")
print_metrics("Gradient Boosting", y_test, model.predict_proba(X_test)[:, 1])

print("BASELINE")
print("Validation (20%)")
print_metrics("Baseline", y_val, baseline.predict_proba(X_val)[:, 1])
print("Test (20%)")
print_metrics("Baseline", y_test, baseline.predict_proba(X_test)[:, 1])
