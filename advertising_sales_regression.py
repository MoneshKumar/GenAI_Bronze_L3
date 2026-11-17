"""Predict sales from TV, radio, and newspaper advertising budgets."""

import argparse

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def main() -> None:
    """Train and evaluate the sales model, then predict for the supplied budgets.

    Args:
        None. Budget values are read from command-line options.
    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tv-budget", type=float, default=100.0)
    parser.add_argument("--radio-budget", type=float, default=25.0)
    parser.add_argument("--newspaper-budget", type=float, default=30.0)
    args = parser.parse_args()

    features = np.array(
        [
            [230.1, 37.8, 69.2],
            [44.5, 39.3, 45.1],
            [17.2, 45.9, 69.3],
            [151.5, 41.3, 58.5],
            [180.8, 10.8, 58.4],
            [8.7, 48.9, 75.0],
            [57.5, 32.8, 23.5],
            [120.2, 19.6, 11.6],
            [144.1, 16.0, 40.3],
            [111.6, 12.6, 37.9],
        ]
    )
    sales = np.array([22.1, 10.4, 9.3, 18.5, 12.9, 7.2, 11.8, 13.2, 15.6, 12.2])

    # Keep a held-out sample for evaluation; the fixed seed makes results repeatable.
    x_train, x_test, y_train, y_test = train_test_split(
        features, sales, test_size=0.3, random_state=42
    )
    model = LinearRegression()
    model.fit(x_train, y_train)

    test_predictions = model.predict(x_test)
    print(f"Test MAE: {mean_absolute_error(y_test, test_predictions):.2f} sales units")
    print(f"Test RMSE: {np.sqrt(mean_squared_error(y_test, test_predictions)):.2f} sales units")
    print(f"Test R^2: {r2_score(y_test, test_predictions):.3f}")
    print("\nModel coefficients (sales units per budget dollar):")
    for channel, coefficient in zip(("TV", "Radio", "Newspaper"), model.coef_):
        print(f"  {channel}: {coefficient:.4f}")
    print(f"  Intercept: {model.intercept_:.4f}")

    budget = [[args.tv_budget, args.radio_budget, args.newspaper_budget]]
    prediction = model.predict(budget)[0]
    print(
        "\nPredicted sales for "
        f"TV=${args.tv_budget:.2f}, Radio=${args.radio_budget:.2f}, "
        f"Newspaper=${args.newspaper_budget:.2f}: {prediction:.2f} units"
    )


if __name__ == "__main__":
    main()
