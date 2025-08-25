import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

PATH = "kc1.csv"
df = pd.read_csv(PATH)

# === 2) Features/Label ===
# برچسب: defects (True/False) → 0/1
y = df["defects"].astype(int)
X = df.drop(columns=["defects"])

X = X.select_dtypes(include=["number"])

# === 3) Train/Test Split ===
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# === 4) Model ===
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# === 5) Evaluate ===
y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
cm = confusion_matrix(y_test, y_pred)

print("=== KC1 - RandomForest (Vanilla) ===")
print(f"Accuracy : {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall   : {rec:.4f}")
print(f"F1-score : {f1:.4f}")
print("Confusion Matrix (rows=true, cols=pred):")
print(cm)
print(f"Positive rate (defective): {y.mean():.3f}")

# --- Evaluation Metrics Explanation ---
# Accuracy:
#   کل پیش‌بینی‌های درست (چه سالم چه معیوب) تقسیم بر کل نمونه‌ها.
#   معیار کلی درستی مدل است اما در دیتاست‌های نامتوازن ممکن است گمراه‌کننده باشد.

# Precision:
#   از بین تمام ماژول‌هایی که مدل «معیوب» پیش‌بینی کرده،
#   چه درصدی واقعا معیوب بوده‌اند.
#   معیار کنترل هشدارهای غلط (False Positive).

# Recall:
#   از بین تمام ماژول‌های واقعا معیوب در دیتاست،
#   چه درصدی توسط مدل کشف شده‌اند.
#   معیار مهم برای شناسایی باگ‌ها (True Positive rate).

# F1-score:
#   میانگین هماهنگ Precision و Recall.
#   یک معیار متعادل برای زمانی که بین Precision و Recall تبادل وجود دارد.

# Confusion Matrix:
#   جدول 2x2 شامل:
#     - True Negative (TN): سالم درست تشخیص داده شده
#     - False Positive (FP): سالم اشتباه معیوب تشخیص داده شده
#     - True Positive (TP): معیوب درست تشخیص داده شده
#     - False Negative (FN): معیوب اشتباه سالم تشخیص داده شده
#   این جدول کمک می‌کند بفهمیم مدل دقیقا کجاها اشتباه می‌کند.
