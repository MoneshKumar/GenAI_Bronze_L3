"""Classify employee attrition with a scaled, categorical-aware KNN model."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def main() -> None:
    """Train and evaluate the KNN attrition classifier and predict an example.

    Args:
        None.
    Returns:
        None.
    """
    data = pd.DataFrame(
        [
            [29, "Sales Executive", 4800, 3, 4, 1],
            [35, "Research Scientist", 6000, 4, 8, 0],
            [40, "Laboratory Technician", 3400, 2, 6, 0],
            [28, "Sales Executive", 4300, 3, 3, 1],
            [45, "Manager", 11000, 4, 15, 0],
            [25, "Research Scientist", 3500, 1, 2, 1],
            [50, "Manager", 12000, 4, 20, 0],
            [30, "Sales Executive", 5000, 2, 5, 0],
            [37, "Laboratory Technician", 3100, 2, 9, 0],
            [26, "Research Scientist", 4500, 3, 2, 1],
        ],
        columns=[
            "Age",
            "JobRole",
            "MonthlyIncome",
            "JobSatisfaction",
            "YearsAtCompany",
            "Attrition",
        ],
    )
    data["JobRole"] = data["JobRole"].str.strip()
    features = data.drop(columns="Attrition")
    target = data["Attrition"]
    numeric_features = [
        "Age",
        "MonthlyIncome",
        "JobSatisfaction",
        "YearsAtCompany",
    ]

    # KNN uses distances, so scale numeric values and encode job roles numerically.
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            ("job_role", OneHotEncoder(handle_unknown="ignore"), ["JobRole"]),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", KNeighborsClassifier(n_neighbors=3)),
        ]
    )
    # Stratification keeps the attrition/stayed ratio similar in both subsets.
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.3, random_state=42, stratify=target
    )
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    print(f"Test accuracy: {accuracy_score(y_test, predictions):.2%}")
    print("\nTest classification report:")
    print(
        classification_report(
            y_test, predictions, labels=[0, 1], target_names=["Stayed", "Left"], zero_division=0
        )
    )

    new_employee = pd.DataFrame(
        [
            {
                "Age": 32,
                "JobRole": "Sales Executive",
                "MonthlyIncome": 5000,
                "JobSatisfaction": 3,
                "YearsAtCompany": 5,
            }
        ]
    )
    attrition = int(model.predict(new_employee)[0])
    print(
        "\nExample employee prediction: "
        f"{'likely to leave' if attrition else 'likely to stay'} (Attrition={attrition})"
    )


if __name__ == "__main__":
    main()
