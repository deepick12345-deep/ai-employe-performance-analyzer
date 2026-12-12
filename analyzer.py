import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


def load_and_process_data(csv_path: str = "data/employee_performance.csv") -> pd.DataFrame:
    """1. Employee Data Management, 2. KPI Calculation, 3. Performance Scoring, 5. Categorization"""
    df = pd.read_csv(csv_path)

    # KPI Calculation: task completion rate (%)
    df["task_completion_rate"] = np.where(
        df["tasks_assigned"] > 0,
        (df["tasks_completed"] / df["tasks_assigned"]) * 100,
        0.0,
    )

    # Performance Scoring (weighted score out of 100 using NumPy/Pandas)
    raw_score = (
        0.40 * df["task_completion_rate"]
        + 0.30 * df["attendance_pct"]
        + 0.30 * df["kpi_score"]
    )
    df["performance_score"] = np.clip(np.round(raw_score, 2), 0, 100)

    # Employee Categorization
    conditions = [
        df["performance_score"] >= 88,
        df["performance_score"] >= 75,
        df["performance_score"] >= 60,
    ]
    categories = ["High Performer", "Strong Performer", "Average Performer"]
    df["category"] = np.select(conditions, categories, default="Needs Improvement")

    return df


def train_and_predict_performance(df: pd.DataFrame) -> pd.DataFrame:
    """4. Performance Prediction using Scikit-learn"""
    features = ["task_completion_rate", "attendance_pct", "kpi_score"]
    X = df[features]
    y = df["category"]

    # Train model on available data
    if len(df) >= 5 and y.nunique() > 1:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        model = RandomForestClassifier(n_estimators=50, random_state=42)
        model.fit(X_train, y_train)
        preds_test = model.predict(X_test)
        acc = accuracy_score(y_test, preds_test)
        print(f"Model Validation Accuracy: {acc:.2f}")

        model.fit(X, y)
        df["predicted_category"] = model.predict(X)
    else:
        df["predicted_category"] = df["category"]

    return df


def generate_report_and_charts(df: pd.DataFrame) -> None:
    """6. Performance Report Generation & Visualization (Matplotlib / Seaborn)"""
    print("\n=== EMPLOYEE PERFORMANCE REPORT ===")
    print(
        df[[
            "employee_id",
            "name",
            "department",
            "task_completion_rate",
            "performance_score",
            "category",
            "predicted_category",
        ]].to_string(index=False)
    )

    print("\n=== DEPARTMENT-WISE AVERAGE SCORE ===")
    print(df.groupby("department")["performance_score"].mean().round(2))

    # Visualization with Matplotlib & Seaborn
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(8, 5))
    sns.barplot(data=df, x="name", y="performance_score", hue="category", dodge=False)
    plt.title("Employee Performance Scores")
    plt.xlabel("Employee")
    plt.ylabel("Performance Score (0-100)")
    plt.xticks(rotation=25)
    plt.tight_layout()
    plt.savefig("performance_scores.png")
    plt.close()
    print("\nSaved chart to performance_scores.png")


if __name__ == "__main__":
    data = load_and_process_data("data/employee_performance.csv")
    data = train_and_predict_performance(data)
    generate_report_and_charts(data)
  
