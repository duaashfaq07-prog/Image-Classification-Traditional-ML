# ============================================================
# Image Classification Using Traditional ML
# Dataset: Sklearn Digits Dataset
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ============================================================
# 1. Load Dataset
# ============================================================

print("Loading Digits dataset...")

digits = load_digits()
X = digits.data
y = digits.target

print("Dataset loaded successfully!")
print("Total Samples:", X.shape[0])

# ============================================================
# 2. Train-Test Split
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================================================
# 3. Feature Scaling
# ============================================================

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ============================================================
# 4. Train Models
# ============================================================

# ---------------- SVM ----------------
print("\nTraining SVM...")
svm = SVC()
svm.fit(X_train, y_train)
svm_pred = svm.predict(X_test)

# ---------------- KNN ----------------
print("Training KNN...")
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
knn_pred = knn.predict(X_test)

# ---------------- Random Forest ----------------
print("Training Random Forest...")
rf = RandomForestClassifier()
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

# ============================================================
# 5. Evaluation
# ============================================================

print("\n================ RESULTS ================\n")

svm_acc = accuracy_score(y_test, svm_pred)
knn_acc = accuracy_score(y_test, knn_pred)
rf_acc = accuracy_score(y_test, rf_pred)

print("SVM Accuracy:", svm_acc)
print("KNN Accuracy:", knn_acc)
print("Random Forest Accuracy:", rf_acc)

print("\nSVM Classification Report:\n")
print(classification_report(y_test, svm_pred))

# ============================================================
# 6. Confusion Matrix (SVM)
# ============================================================

cm = confusion_matrix(y_test, svm_pred)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - SVM")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ============================================================
# 7. Save Best Model
# ============================================================

best_model = max(
    {"SVM": svm_acc, "KNN": knn_acc, "RF": rf_acc},
    key={"SVM": svm_acc, "KNN": knn_acc, "RF": rf_acc}.get
)

if best_model == "SVM":
    joblib.dump(svm, "best_model.pkl")
elif best_model == "KNN":
    joblib.dump(knn, "best_model.pkl")
else:
    joblib.dump(rf, "best_model.pkl")

print("\nBest model saved as best_model.pkl")
print("Project Completed Successfully!")

