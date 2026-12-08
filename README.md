# GenAI Bronze Badge Programs

This folder contains four Jupyter notebooks with the assignment solutions.

## Notebooks

| Notebook | Description | Inputs | Outputs |
|---|---|---|---|
| [advertising_sales_regression.ipynb](advertising_sales_regression.ipynb) | Fits a multiple linear regression model to predict product sales from TV, radio, and newspaper budgets. | The advertising and sales examples are included in the notebook. The last cell has editable budget values. | Displays test metrics, model coefficients, and predicted sales. |
| [employee_attrition_knn.ipynb](employee_attrition_knn.ipynb) | Uses K-nearest neighbors to classify employee attrition, scaling numeric features and encoding job roles. | The employee dataset and example employee are included in the notebook. | Displays test accuracy, a classification report, and the example prediction. |
| [pima_diabetes_neural_network.ipynb](pima_diabetes_neural_network.ipynb) | Trains a multilayer perceptron to predict diabetes and draws its network architecture. | [pima-indians-diabetes.csv](pima-indians-diabetes.csv), with eight feature columns followed by the outcome. | Displays test metrics and the network diagram; saves [pima_diabetes_neural_network.png](pima_diabetes_neural_network.png). |
| [house_price_3d_plot.ipynb](house_price_3d_plot.ipynb) | Fits a linear regression model using house square footage and bedroom count, then plots the predicted price surface. | [home.csv](home.csv), with square feet, bedrooms, and price in that column order. | Displays test metrics and a 3D plot; saves [house_price_3d_plot.png](house_price_3d_plot.png). |

## Install and execute

From this folder, install the dependencies and start Jupyter:

```bash
python3 -m pip install -r requirements.txt
jupyter notebook
```

Alternatively, open this folder in VS Code with the Python and Jupyter
extensions installed, or upload the notebooks and CSV files to Google Colab.
Open any notebook and choose **Run All** (or execute its cells in order).

To try a different advertising budget, edit `TV_BUDGET`, `RADIO_BUDGET`, and
`NEWSPAPER_BUDGET` in the last cell of the advertising notebook and rerun it.
The Pima and house-price notebooks read their CSV files from this folder and
save their plots here.
