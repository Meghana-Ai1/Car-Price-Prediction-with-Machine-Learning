# Car Price Prediction (Used Cars)

A machine learning project that predicts the resale price of used cars from features such as present price, kilometres driven, fuel type, transmission, number of previous owners and car age. Three regression models are trained and compared, and the best one is used to predict the price of a new car.

## Dataset

- **Source:** [Car Price Prediction – Used Cars (Kaggle)](https://www.kaggle.com/datasets/vijayaadithyanvg/car-price-predictionused-cars)
- **File:** `car data.csv`
- **Size:** 301 rows, 9 columns, no missing values
- **Target:** `Selling_Price` (in lakhs)

| Column | Description |
|---|---|
| Car_Name | Name of the car (dropped before modelling) |
| Year | Year of purchase (converted to `Car_Age`) |
| Selling_Price | Price the car is sold at, in lakhs (target) |
| Present_Price | Current ex-showroom price of the car, in lakhs |
| Driven_kms | Kilometres driven |
| Fuel_Type | Petrol, Diesel or CNG |
| Selling_type | Dealer or Individual |
| Transmission | Manual or Automatic |
| Owner | Number of previous owners |

## Approach

1. **Load and inspect** the data (shape, types, missing values, summary statistics).
2. **Exploratory data analysis (EDA):** price distribution, price vs present price, fuel type and transmission comparisons, kilometres vs price.
3. **Preprocessing:**
   - Created `Car_Age = 2024 - Year` and dropped `Car_Name` and `Year`.
   - Label-encoded `Fuel_Type` (CNG=0, Diesel=1, Petrol=2), `Selling_type` (Dealer=0, Individual=1) and `Transmission` (Automatic=0, Manual=1).
4. **Correlation analysis** with a heatmap.
5. **Train/test split:** 80/20 (240 train, 61 test, `random_state=42`), with `StandardScaler` fitted on the training data only to avoid data leakage.
6. **Models:** Linear Regression, Random Forest (100 trees) and Gradient Boosting (100 trees, learning rate 0.1, max depth 4).
7. **Evaluation:** MAE, RMSE, R² on the test set, plus 5-fold cross-validated R² on the training set.

## Results

Prices are in lakhs.

| Model | MAE | RMSE | R² (test) | CV R² (5-fold) |
|---|---|---|---|---|
| Linear Regression | 1.2219 | 1.8792 | 0.8467 | 0.8440 |
| Random Forest | 0.6167 | 0.9327 | 0.9622 | 0.8823 |
| **Gradient Boosting** | **0.4943** | **0.7893** | **0.9730** | **0.8957** |

**Best model: Gradient Boosting**, with an average error of about 0.49 lakhs on the test set.

### Key findings

- `Present_Price` is by far the strongest predictor: its correlation with `Selling_Price` is 0.88, and it has the highest importance in the Random Forest.
- `Car_Age` (correlation -0.24) and `Driven_kms` come next in importance. `Owner`, `Selling_type` and `Fuel_Type` add little.
- Tree-based models beat Linear Regression by a wide margin, so the price relationship is not purely linear.
- The test R² (0.973) is higher than the cross-validated R² (0.896). The test set has only 61 cars and a few high-priced ones, so the cross-validated score is the more cautious estimate of real performance.

### Plots

| | |
|---|---|
| ![EDA](eda_plots.png) | ![Correlation heatmap](correlation_heatmap.png) |
| ![Model comparison](model_comparison.png) | ![Feature importance](feature_importance.png) |

## Project structure

```
car-price-prediction/
├── car_data.py              # full pipeline: load, EDA, preprocess, train, evaluate, predict
├── Untitled.ipynb           # notebook version with outputs (rename, e.g. car_price_analysis.ipynb)
├── car data.csv             # dataset (download from Kaggle if not included)
├── eda_plots.png
├── correlation_heatmap.png
├── model_comparison.png
├── feature_importance.png
└── README.md
```

## How to run

1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/car-price-prediction.git
   cd car-price-prediction
   ```
2. Install the requirements:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```
3. Put `car data.csv` in the same folder (download it from the Kaggle link above).
4. Run the script:
   ```bash
   python car_data.py
   ```
   It prints the evaluation results, saves the four plots as PNG files, and ends with a price prediction for a sample car.

## Predict a new car

Edit the values in `predict_new()` in `car_data.py`:

```python
"Present_Price": 5.59,   # lakhs
"Kms_Driven"   : 27000,
"Fuel_Type"    : 2,      # CNG=0, Diesel=1, Petrol=2
"Seller_Type"  : 0,      # Dealer=0, Individual=1
"Transmission" : 1,      # Automatic=0, Manual=1
"Owner"        : 0,
"Car_Age"      : 10      # 2024 - year of purchase
```

## Limitations and future work

- The dataset is small (301 cars), so results can change with a different split. Repeated cross-validation would give a steadier estimate.
- Almost all of the predictive power comes from `Present_Price`. Adding features such as car model, city and condition could help.
- Hyperparameter tuning (for example `GridSearchCV`) and models such as XGBoost have not been tried yet.
- The model could be deployed as a small web app with Streamlit or FastAPI.

## Tech stack

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn


