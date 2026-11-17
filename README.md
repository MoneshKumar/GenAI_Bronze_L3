# GenAI Bronze Badge Programs

This folder contains four standalone machine-learning examples. Run commands
from this folder after installing the dependencies:

```bash
python3 -m pip install -r requirements.txt
```

## Programs

| Script | Description | Inputs | Outputs |
|---|---|---|---|
| `advertising_sales_regression.py` | Fits a multiple linear regression model to predict product sales from TV, radio, and newspaper budgets. | Advertising and sales examples are included in the script. Optional command-line budgets default to TV `$100`, radio `$25`, and newspaper `$30`. | Prints test metrics, model coefficients, and predicted sales. |
| `employee_attrition_knn.py` | Uses K-nearest neighbors to classify whether an employee may leave, with numeric features scaled and job roles encoded. | The small employee dataset and example employee are included in the script. | Prints test accuracy, a classification report, and the example prediction. |
| `pima_diabetes_neural_network.py` | Trains a multilayer perceptron to predict diabetes and draws its network architecture. | [`pima-indians-diabetes.csv`](pima-indians-diabetes.csv), containing eight feature columns followed by the outcome column. | Prints test metrics and saves `pima_diabetes_neural_network.png`. |
| `house_price_3d_plot.py` | Fits a linear regression model using house square footage and bedroom count, then plots the predicted price surface. | [`home.csv`](home.csv), containing square feet, bedrooms, and price, in that column order. | Prints test metrics and saves `house_price_3d_plot.png`. |

## Run

```bash
python3 advertising_sales_regression.py
python3 employee_attrition_knn.py
python3 pima_diabetes_neural_network.py
python3 house_price_3d_plot.py
```

To supply different advertising budgets:

```bash
python3 advertising_sales_regression.py --tv-budget 150 --radio-budget 35 --newspaper-budget 20
```

The Pima and house-price scripts accept `--data PATH` and `--output PATH` to
choose different input or output files. Add `--show` to either script to display
its plot in addition to saving it. Run `python3 SCRIPT_NAME.py --help` for the
available options.
