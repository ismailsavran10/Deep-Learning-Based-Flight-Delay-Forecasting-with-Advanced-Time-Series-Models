# Deep-Learning-Based-Flight-Delay-Forecasting-with-Advanced-Time-Series-Models
A deep learning-based multivariate time series project comparing Transformer, TCN, N-BEATS, TFT, TimeLLM, and TimesFM architectures for forecasting flight arrival delays using operational and meteorological features.

## 🚀 **1. Project Overview**

This repository contains the implementation and results of:

### **“FORECASTING FLIGHT DELAYS USING DEEP LEARNING-BASED TIME SERIES MODELS: A COMPARATIVE ANALYSIS OF TRANSFORMER AND CONVOLUTIONAL ARCHITECTURES”**

The goal is to forecast short- and mid-term flight arrival delays using:

- ✔️ **Operational Flight Data (BTS)**  
- ✔️ **Meteorological Weather Attributes (Meteostat)**  
- ✔️ **Extensive Feature Engineering**  
- ✔️ **Modern Deep Learning Time Series Models**

The study evaluates which architectures best capture **temporal dependencies, seasonality, and nonlinear dynamics** in multivariate time series.

---

## 📦 **2. Dataset Description**

We combined multiple feature sources into a unified multivariate dataset:

### ✈️ **Operational Flight Data**
- Arrival delay (target)
- Departure / arrival timestamps  
- Airline / tail number  
- Flight distance, origin/destination  

### 🌦️ **Meteorological Variables**
- Temperature  
- Pressure, humidity  
- Wind speed & direction  
- Visibility  
- Weather condition codes  

### 🧪 **Feature Engineering**
- Lag features (t−1, t−2, …)  
- Rolling means (3, 7, 14)  
- Log transformations  
- Cyclical time encodings (hour, month)  
- Holiday & seasonal indicators

---

## 🧠 **3. Models Implemented**

This project evaluates a wide variety of modern architectures:

### 🔹 **Transformer-Based**
- Vanilla Transformer  
- **Temporal Fusion Transformer (TFT)**
- **TimeLLM (GPT-2 Time Series Edition)**
- **TimesFM (Custom Decoder-Only Forecaster)**

### 🔹 **Convolution-Based**
- TCN  
- BiTCN  

### 🔹 **Other Architectures**
- N-BEATS  
- Multilayer Perceptron (MLP)  

All models were trained with **TimeSeriesSplit (5-fold CV)** for robust evaluation.

---

## 🏆 **4. Key Findings**

- **TimesFM achieved the best overall performance**, capturing nonlinear temporal patterns effectively.  
- **TFT performed strongly**, especially with exogenous features.  
- **TCN/BiTCN** captured local patterns well.  
- **MLP and Vanilla Transformer** underperformed due to limited temporal context handling.

These results highlight the importance of hybrid attention + convolutional structures for complex aviation forecasting tasks.

---

## 📊 **5. Evaluation Metrics**

Models were assessed using:

| Metric | Description |
|--------|-------------|
| MAE    | Mean Absolute Error |
| RMSE   | Root Mean Squared Error |
| R²     | Variance Explained |
| MAPE   | Relative Error (%) |
| CV     | Cross-validation performance |

Additional visualizations:

- Actual vs Predicted plots  
- Error distribution  
- Rolling horizon analysis  
- TFT feature importances  


