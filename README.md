# AAPL Time Series Forecasting using CNN/MLP Models

**Stock Price Prediction with Trend Removal, Date-Aligned Visualization, and Autocorrelation Analysis**

This project provides a complete, production-oriented pipeline for forecasting Apple (AAPL) stock prices using deep learning models. The notebook delivers a clean, modular implementation designed to be extendable for research and real-world experimentation.

The workflow includes data acquisition, preprocessing, optional trend removal, supervised sequence generation, model training, date-aligned evaluation plots, autocorrelation diagnostics, and correlation-by-lag visualizations.

## Key Features

### 1. Flexible Model Architecture
- Supports 1D Convolutional Neural Network (CNN)
- Supports Fully-Connected (MLP) architecture
- Can be switched by changing one parameter

### 2. Batch-ready Dataset Pipeline
- Proper tf.data implementation
- Works with any batch_size != 1
- Supports shuffling, caching, prefetching

### 3. Trend Removal via Differencing
- Optional first-order differencing
- Helps achieve more stationary behavior
- Includes reconstruction of absolute prices for visualization

### 4. Real-Date Forecast Plots
- Predictions are aligned with actual calendar dates
- No relative indexing
- Clean, publication-level graphs

### 5. Autocorrelation Diagnostics
- Corrected ACF plots (clean, non-empty)
- Includes reliability fixes for NaN handling
- True and predicted ACF compared side-by-side

### 6. Correlation-by-Lag Visualization
- Custom implementation of lag-based correlations
- Useful for deeper statistical evaluation
- Great for validating model smoothness and seasonality

### 7. Modern Model Saving
- Saved in native .keras format
- Scaler stored as .npz
- Ready for deployment or further training

## Project Structure

```
AAPL time series forecasting/
│
├── AAPL_Forecast_Colab.ipynb   # Main notebook
├── README.md                    # Documentation (this file)
│
├── aapl_model.keras             # Saved model (optional)
└── scaler.npz                   # Saved normalization parameters
```

## How It Works

### 1. Data Loading
The notebook downloads AAPL historical data using yfinance.

### 2. Preprocessing
- Optional differencing
- Min-max scaling
- Windowed sequence generation

### 3. Model Training
- CNN or Dense model
- Early stopping
- MSE & MAE metrics

### 4. Evaluation
- Real-date aligned graph of predictions
- ACF plots (true vs predicted)
- Correlation-by-lag plot

### 5. Saving
- Model saved in modern .keras format
- Scaler parameters saved in .npz

## Example Outputs

### Training Loss Curve
Shows convergence behavior and model stability.

### Actual vs Predicted (Date-Aligned)
Displays actual stock prices and predicted values on the same timeline.

### Autocorrelation Plots
Evaluates similarity to an ideal ACF shape.

### Lag Correlation Plot
Visualizes correlation coefficients for lags up to a chosen maximum.