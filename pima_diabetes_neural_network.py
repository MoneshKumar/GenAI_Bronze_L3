"""Train a multilayer perceptron and draw its Pima diabetes network."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_NAMES = [
    "Pregnancies",
    "Glucose",
    "Blood pressure",
    "Skin thickness",
    "Insulin",
    "BMI",
    "Diabetes pedigree",
    "Age",
]
LAYER_SIZES = (8, 12, 8, 1)


def draw_network(output_path: Path) -> None:
    """Draw the network architecture and save it to the requested image path.

    Args:
        output_path (Path): Destination file for the network diagram.
    Returns:
        None.
    """
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_title("Pima Indians Diabetes Prediction Neural Network")
    ax.axis("off")

    y_positions = [
        [0.5 + (count - 1) / 2 - index for index in range(count)]
        for count in LAYER_SIZES
    ]
    x_positions = [0.08, 0.38, 0.68, 0.92]

    # Connect every node to every node in the next layer to show a dense MLP.
    for layer_index in range(len(LAYER_SIZES) - 1):
        for source_y in y_positions[layer_index]:
            for target_y in y_positions[layer_index + 1]:
                ax.plot(
                    [x_positions[layer_index], x_positions[layer_index + 1]],
                    [source_y, target_y],
                    color="#9aa0a6",
                    linewidth=0.45,
                    alpha=0.55,
                    zorder=1,
                )

    for layer_index, (count, ys) in enumerate(zip(LAYER_SIZES, y_positions)):
        ax.scatter(
            [x_positions[layer_index]] * count,
            ys,
            s=440,
            color="#dbeafe" if layer_index in (0, len(LAYER_SIZES) - 1) else "#bfdbfe",
            edgecolors="#1d4ed8",
            linewidths=1.2,
            zorder=2,
        )
        if layer_index == 0:
            labels = FEATURE_NAMES
        elif layer_index == len(LAYER_SIZES) - 1:
            labels = ["Diabetes\nprobability"]
        else:
            labels = [f"Neuron {index + 1}" for index in range(count)]

        for y, label in zip(ys, labels):
            ax.annotate(
                label,
                (x_positions[layer_index], y),
                xytext=(-12 if layer_index == 0 else 12, 0),
                textcoords="offset points",
                ha="right" if layer_index == 0 else "left",
                va="center",
                fontsize=8,
                zorder=3,
            )

    for x, y, title in zip(
        x_positions,
        (max(y) + 1 for y in y_positions),
        ("Input layer (8)", "Hidden layer 1 (12)", "Hidden layer 2 (8)", "Output (1)"),
    ):
        ax.text(x, y, title, ha="center", va="bottom", fontsize=9, weight="bold")

    ax.set_xlim(-0.2, 1.15)
    ax.set_ylim(min(min(ys) for ys in y_positions) - 1, max(max(ys) for ys in y_positions) + 2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Train and evaluate the diabetes classifier, then save its network diagram.

    Args:
        None. Data and output paths are read from command-line options.
    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).with_name("pima-indians-diabetes.csv"),
        help="CSV file with 8 feature columns followed by the outcome column",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("pima_diabetes_neural_network.png"),
        help="Path for the neural-network diagram",
    )
    parser.add_argument("--show", action="store_true", help="Display the diagram after saving it")
    args = parser.parse_args()

    if not args.data.is_file():
        parser.error(f"data file not found: {args.data}")
    data = pd.read_csv(args.data, header=None)
    if data.shape[1] != 9:
        parser.error(f"expected 9 CSV columns (8 features and outcome); found {data.shape[1]}")

    features = data.iloc[:, :8]
    target = data.iloc[:, 8].astype(int)
    # Preserve the diabetes/non-diabetes balance in the held-out evaluation set.
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42, stratify=target
    )
    model = Pipeline(
        steps=[
            # Scaling helps the MLP optimizer train across features with different units.
            ("scaler", StandardScaler()),
            (
                "classifier",
                MLPClassifier(
                    hidden_layer_sizes=LAYER_SIZES[1:-1],
                    activation="relu",
                    solver="adam",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    print(f"Test accuracy: {accuracy_score(y_test, predictions):.2%}")
    print("\nTest classification report:")
    print(classification_report(y_test, predictions, zero_division=0))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    draw_network(args.output)
    print(f"Neural-network diagram saved to: {args.output}")
    if args.show:
        image = plt.imread(args.output)
        plt.figure(figsize=(12, 7))
        plt.imshow(image)
        plt.axis("off")
        plt.show()


if __name__ == "__main__":
    main()
