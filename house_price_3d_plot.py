"""Fit a house-price regression model and plot its two-feature surface."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


def main() -> None:
    """Fit and evaluate the house-price model, then save its 3D plot.

    Args:
        None. Data and output paths are read from command-line options.
    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).with_name("home.csv"),
        help="CSV file containing square feet, bedrooms, and price",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("house_price_3d_plot.png"),
        help="Path for the 3D plot",
    )
    parser.add_argument("--show", action="store_true", help="Display the plot after saving it")
    args = parser.parse_args()

    if not args.data.is_file():
        parser.error(f"data file not found: {args.data}")
    data = pd.read_csv(args.data, header=None, names=["SquareFeet", "Bedrooms", "Price"])
    if data.shape[1] != 3 or data.empty or data.isna().any().any():
        parser.error("house data must contain non-empty rows of square feet, bedrooms, and price")

    features = data[["SquareFeet", "Bedrooms"]]
    target = data["Price"]
    # Reserve held-out houses for an unbiased estimate of prediction error.
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.25, random_state=0
    )
    model = LinearRegression()
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    print(f"Test MAE: ${mean_absolute_error(y_test, predictions):,.2f}")
    print(f"Test R^2: {r2_score(y_test, predictions):.3f}")
    print(
        "Model: "
        f"price = {model.coef_[0]:.2f} * square feet + "
        f"{model.coef_[1]:.2f} * bedrooms + {model.intercept_:.2f}"
    )

    # Predict across a feature grid to render the fitted regression plane.
    square_feet = np.linspace(data["SquareFeet"].min(), data["SquareFeet"].max(), 40)
    bedrooms = np.linspace(data["Bedrooms"].min(), data["Bedrooms"].max(), 40)
    x_grid, y_grid = np.meshgrid(square_feet, bedrooms)
    grid = pd.DataFrame(
        {"SquareFeet": x_grid.ravel(), "Bedrooms": y_grid.ravel()}
    )
    z_grid = model.predict(grid).reshape(x_grid.shape)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    surface = ax.plot_surface(x_grid, y_grid, z_grid, cmap="viridis", alpha=0.72)
    ax.scatter(
        x_test["SquareFeet"],
        x_test["Bedrooms"],
        y_test,
        color="crimson",
        s=42,
        label="Held-out actual prices",
    )
    ax.set_xlabel("Square feet")
    ax.set_ylabel("Bedrooms")
    ax.set_zlabel("Price ($)")
    ax.set_title("House Price Linear Regression")
    ax.view_init(elev=25, azim=45)
    ax.legend()
    fig.colorbar(surface, ax=ax, shrink=0.6, label="Predicted price ($)")
    fig.tight_layout()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, bbox_inches="tight")
    print(f"3D plot saved to: {args.output}")
    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
