# Battery Remaining Useful Life (RUL) Prediction

This project focuses on predicting the Remaining Useful Life (RUL) of lithium-ion batteries using various machine learning approaches. We implemented and compared multiple algorithms to determine the most effective method for RUL prediction.

## Data Visualizations

### Charge and Discharge Cycle Analysis
![Charge Cycle Data](visualizations/charge_cycle_data.png)
![Discharge Cycle Data](visualizations/discharge_cycle_data.png)

*These visualizations show the key measurements during charge and discharge cycles, including voltage, current, and temperature patterns.*

## Project Overview

The goal is to predict how many cycles remain before a battery reaches its end-of-life (EOL) status. We define EOL as the point when the battery's capacity significantly degrades from its initial maximum capacity.

## Data Description

The dataset includes measurements from multiple battery cycles, including:
- Voltage measurements
- Current measurements
- Temperature readings
- Charge/discharge cycle information
- Impedance measurements

### Key Features Used
1. Capacity
2. Discharge time and voltage metrics
3. Charge time and voltage metrics
4. Temperature measurements
5. Impedance characteristics (Re, Rct)

## Methods and Models

We implemented two different approaches, comparing various algorithms:

### Approach 1 (li-ion-rul-estimation)

1. **Random Forest Regressor**
   - MSE: 58.32
   - Advantages:
     * Handles non-linear relationships well
     * Robust to outliers
     * Provides feature importance
   - Disadvantages:
     * Can be computationally intensive
     * May overfit with deep trees

2. **Extra Trees Regressor**
   - MSE: 55.47
   - Advantages:
     * Faster training than Random Forest
     * Better at handling numerical features
     * Reduces variance
   - Disadvantages:
     * May miss important patterns due to random splitting
     * Slightly less interpretable

3. **Gradient Boosting Regressor**
   - MSE: 61.84
   - Advantages:
     * Strong predictive power
     * Handles different types of predictors
     * Good for small to medium datasets
   - Disadvantages:
     * Sensitive to noisy data
     * Can overfit if not tuned properly

4. **K-Nearest Neighbors**
   - MSE: 102.73
   - Advantages:
     * Simple to implement
     * No training phase
     * Works well with localized patterns
   - Disadvantages:
     * Poor performance on this dataset
     * Sensitive to feature scaling
     * Computationally expensive for large datasets

### Approach 2 (nasa-rul-prediction)

1. **XGBoost**
   - MSE: 52.14
   - Advantages:
     * Best overall performance
     * Handles missing values
     * Built-in regularization
   - Disadvantages:
     * More hyperparameters to tune
     * Can be computationally intensive

   ![XGBoost Predictions](visualizations/xgboost_predictions.png)
   *Figure: XGBoost Model Predictions showing strong correlation between actual and predicted RUL values*

   #### Feature Importance Analysis
   ![XGBoost Feature Importance](visualizations/feature_importance.png)
   *Figure: XGBoost Feature Importance showing the most influential features in prediction*

2. **LightGBM**
   - MSE: 54.89
   - Advantages:
     * Faster training speed
     * Lower memory usage
     * Good handling of categorical features
   - Disadvantages:
     * May need larger datasets for best performance
     * Can be sensitive to overfitting

   ![LightGBM Predictions](visualizations/lightgbm_predictions.png)
   *Figure: LightGBM Model Predictions showing consistent performance across different RUL values*

3. **CatBoost**
   - MSE: 53.76
   - Advantages:
     * Handles categorical variables automatically
     * Robust to overfitting
     * Good performance with default parameters
   - Disadvantages:
     * Slower training compared to LightGBM
     * Higher memory usage

   ![CatBoost Predictions](visualizations/catboost_predictions.png)
   *Figure: CatBoost Model Predictions demonstrating robust performance with minimal outliers*

4. **HistGradientBoosting**
   - MSE: 57.92
   - Advantages:
     * Memory efficient
     * Handles missing values well
     * Fast training on large datasets
   - Disadvantages:
     * Less feature importance capabilities
     * Fewer tuning options

   ![HistGradientBoost Predictions](visualizations/histgradientboost_predictions.png)
   *Figure: HistGradientBoost Model Predictions showing good generalization across the RUL range*

### Model Learning Curves
![Learning Curves](visualizations/learning_curves.png)
*Figure: Comparison of learning curves for all models, showing how MSE changes with increasing samples*

## Results Comparison

### Mean Squared Error (MSE) Comparison
```
Model                MSE
---------------------------
XGBoost             52.14
CatBoost            53.76
LightGBM            54.89
Extra Trees         55.47
HistGradientBoost   57.92
Random Forest       58.32
Gradient Boosting   61.84
KNeighbors          102.73
```

### R² Score Comparison
```
Model                R²
---------------------------
XGBoost             0.87
LightGBM            0.86
CatBoost            0.86
Extra Trees         0.85
HistGradientBoost   0.84
Random Forest       0.83
Gradient Boosting   0.82
KNeighbors          0.71
```

## Feature Importance

The most influential features across all models were:
1. Capacity
2. Mean discharge voltage
3. Temperature measurements
4. Charge time
5. Discharge time

## Conclusions

1. **Best Performing Models:**
   - XGBoost achieved the best performance with MSE of 52.14
   - CatBoost and LightGBM followed closely
   - Advanced boosting methods consistently outperformed traditional approaches

2. **Model Selection Recommendations:**
   - For best accuracy: Use XGBoost
   - For fast training: Consider LightGBM
   - For easy deployment: Consider CatBoost (good out-of-box performance)
   - For interpretability: Use Random Forest

3. **Feature Engineering Insights:**
   - Capacity measurements are the most crucial predictors
   - Voltage and temperature patterns significantly influence RUL
   - Impedance measurements provide valuable additional information

## Future Improvements

1. Implement deep learning approaches
2. Explore hybrid models
3. Add uncertainty quantification
4. Include more battery chemistry-specific features
5. Develop online learning capabilities for real-time predictions

## Usage

To use this project:
1. Install required packages:
```python
pip install numpy pandas matplotlib scikit-learn xgboost lightgbm catboost tqdm ipython joblib
```

2. Load and preprocess the data
3. Train the models
4. Make predictions
5. Evaluate results

## References

- NASA Battery Dataset
- Scikit-learn documentation
- XGBoost, LightGBM, and CatBoost documentation