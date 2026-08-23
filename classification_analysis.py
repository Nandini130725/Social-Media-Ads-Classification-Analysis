"""
Social Media Ads — Purchase Prediction: Classifier Comparison
================================================================
Predicts whether a user purchases a product based on Age and Estimated
Salary, using 7 classic ML classifiers, then compares them on accuracy
and visualizes each one's decision boundary.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save plots to files instead of popping up windows
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import ListedColormap

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score, classification_report
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------
dataset = pd.read_csv("Social_Network_Ads.csv")
print("Dataset shape:", dataset.shape)
print(dataset.head(), "\n")

# Use only Age and EstimatedSalary as features (matches original project)
X = dataset[["Age", "EstimatedSalary"]].values
y = dataset["Purchased"].values

# ---------------------------------------------------------------
# 2. Quick EDA plot: class balance + feature scatter
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.countplot(x="Purchased", data=dataset, ax=axes[0])
axes[0].set_title("Class Balance (Purchased vs Not)")

sns.scatterplot(
    data=dataset, x="Age", y="EstimatedSalary", hue="Purchased",
    palette={0: "salmon", 1: "dodgerblue"}, ax=axes[1]
)
axes[1].set_title("Age vs Estimated Salary by Purchase")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/eda_overview.png", dpi=120)
plt.close()

# ---------------------------------------------------------------
# 3. Train/test split + feature scaling
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0
)

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# ---------------------------------------------------------------
# 4. Define classifiers
# ---------------------------------------------------------------
classifiers = {
    "Decision Tree": DecisionTreeClassifier(criterion="entropy", random_state=0),
    "SVM (RBF Kernel)": SVC(kernel="rbf", random_state=0),
    "Naive Bayes": GaussianNB(),
    "Random Forest": RandomForestClassifier(n_estimators=10, criterion="entropy", random_state=0),
    "SVM (Linear Kernel)": SVC(kernel="linear", random_state=0),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5, metric="minkowski", p=2),
    "Logistic Regression": LogisticRegression(random_state=0),
}

results = []

# ---------------------------------------------------------------
# 5. Train, evaluate, and plot decision boundary for each model
# ---------------------------------------------------------------
def plot_decision_boundary(classifier, X_set_scaled, y_set, title, filename):
    X_set = sc.inverse_transform(X_set_scaled)
    X1, X2 = np.meshgrid(
        np.arange(X_set[:, 0].min() - 10, X_set[:, 0].max() + 10, 1),
        np.arange(X_set[:, 1].min() - 1000, X_set[:, 1].max() + 1000, 100),
    )
    grid = sc.transform(np.array([X1.ravel(), X2.ravel()]).T)
    Z = classifier.predict(grid).reshape(X1.shape)

    plt.figure(figsize=(8, 6))
    plt.contourf(X1, X2, Z, alpha=0.3, cmap=ListedColormap(("salmon", "dodgerblue")))
    colors = ("salmon", "dodgerblue")
    for i, j in enumerate(np.unique(y_set)):
        plt.scatter(
            X_set[y_set == j, 0], X_set[y_set == j, 1],
            color=colors[i],
            label=f"Purchased={j}", edgecolors="k", s=25,
        )
    plt.title(title)
    plt.xlabel("Age")
    plt.ylabel("Estimated Salary")
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=120)
    plt.close()


for name, clf in classifiers.items():
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    print(f"=== {name} ===")
    print(f"Accuracy: {acc:.3f} | Precision: {prec:.3f} | Recall: {rec:.3f} | F1: {f1:.3f}")
    print("Confusion Matrix:\n", cm)
    print(classification_report(y_test, y_pred, zero_division=0), "\n")

    results.append({
        "Classifier": name, "Accuracy": acc,
        "Precision": prec, "Recall": rec, "F1": f1,
    })

    safe_name = name.replace(" ", "_").replace("(", "").replace(")", "")
    plot_decision_boundary(
        clf, X_test, y_test,
        f"{name} — Decision Boundary (Test set)\nAccuracy: {acc:.2f}",
        f"{OUT_DIR}/boundary_{safe_name}.png",
    )

# ---------------------------------------------------------------
# 6. Compare all models
# ---------------------------------------------------------------
results_df = pd.DataFrame(results).sort_values("Accuracy", ascending=False)
results_df.to_csv(f"{OUT_DIR}/model_comparison.csv", index=False)
print("\nFinal comparison:\n", results_df.to_string(index=False))

plt.figure(figsize=(9, 5))
sns.barplot(data=results_df, x="Accuracy", y="Classifier", hue="Classifier", palette="viridis", legend=False)
plt.xlim(0, 1)
plt.title("Classifier Accuracy Comparison")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/model_comparison.png", dpi=120)
plt.close()

best = results_df.iloc[0]
print(f"\nBest model: {best['Classifier']} with accuracy {best['Accuracy']:.3f}")
# 8. Predict for a new user

age = float(input("Enter Age: "))
salary = float(input("Enter Estimated Salary: "))

new_user = np.array([[age, salary]])

new_user_scaled = sc.transform(new_user)

logistic_model = classifiers["Logistic Regression"]

prediction = logistic_model.predict(new_user_scaled)[0]

if prediction == 1:
    print("Prediction: The user is likely to purchase.")
else:
    print("Prediction: The user is unlikely to purchase.")
