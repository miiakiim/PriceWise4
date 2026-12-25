# PriceWise4 — California House Price Prediction

PriceWise4 is a machine learning web application that predicts California house prices using a trained Random Forest Regressor.

Built with Python and Streamlit, the application allows users to explore house price predictions, compare two houses, investigate how individual features affect predictions, and visualize housing locations across California.

## Features

- Predict California house prices using a trained Random Forest model.
- Adjust all 8 input features using interactive sidebar sliders.
- Compare the predicted prices of two houses side by side.
- Display the price difference between two houses.
- Visualize the California house price distribution with prediction markers.
- Explore how changing one feature affects predicted prices using the What-if Explorer.
- Generate predictions for 30 different values of a selected feature.
- Display the current feature value on the What-if chart.
- Visualize 2,000 randomly sampled housing locations on an interactive California map.
- Display Random Forest feature importance to explain which features contribute most to model predictions.
- Validate user inputs before making predictions.
- Handle missing model files with a clear error message.
- Load the trained model efficiently using Streamlit caching.
- Display a warning about the historical nature of the dataset.

## Machine Learning Model

**Model:** Random Forest Regressor

**Dataset:** California Housing Dataset

**Target variable:** `MedHouseVal`

The model uses the following 8 features:

| Feature | Description |
|---|---|
| MedInc | Median income in the area |
| HouseAge | Median house age |
| AveRooms | Average number of rooms |
| AveBedrms | Average number of bedrooms |
| Population | Block group population |
| AveOccup | Average number of household members |
| Latitude | Geographic latitude |
| Longitude | Geographic longitude |

The target values are expressed in units of $100,000. Predictions are multiplied by 100,000 to display estimated prices in dollars.

## Model Performance

The final Random Forest model achieved the following results:

| Metric | Value |
|---|---:|
| Cross-validation MAE | 0.3480 |
| Test MAE | 0.3459 |

The MAE values are expressed in units of $100,000.

## Week 2 Model Comparison

During Week 2, several regression models were evaluated using cross-validation.

| Model | Cross-validation MAE |
|---|---:|
| Linear Regression | 0.5291 |
| Decision Tree | 0.4641 |
| Random Forest | 0.3342 |

Lower MAE indicates better predictive performance.

Random Forest achieved the lowest cross-validation MAE among these models and was selected for the final application.

## What-if Analysis

The What-if Explorer allows users to select one of the eight input features and examine how changing its value affects the model's predicted house price.

The application:

- Generates 30 values across the selected feature's dataset range.
- Keeps the other seven features fixed.
- Predicts a house price for each value.
- Displays the results in a line chart.
- Marks the current feature value on the chart.

This analysis illustrates model sensitivity to individual features. It does not establish causal relationships.

## Feature Importance

The application visualizes the feature importance values provided by the trained Random Forest model.

This helps users understand which features contribute most to the model's predictions.

In the trained model, median income (`MedInc`) is the most influential feature.

Feature importance represents the model's internal feature contribution measure and should not be interpreted as causation.

## California Housing Map

The application displays 2,000 randomly sampled geographic locations from the California Housing dataset using latitude and longitude coordinates.

The map allows users to explore the geographic distribution of the dataset.

## Dataset Limitations

The California Housing dataset is based on the 1990 U.S. Census.

Therefore:

- Predictions reflect historical housing patterns rather than current market conditions.
- The model should not be used as a reliable estimate of present-day property values.
- Geographic and housing features represent census block groups, not necessarily individual properties.

## Project Structure

```text
PriceWise4/
│
├── app.py
├── price_model.joblib
├── requirements.txt
├── README.md
│
├── PriceWise_Week2_Better_Models.ipynb
├── test_saved_model.ipynb
│
└── screenshots/
    ├── prediction.png
    ├── what-if.png
    ├── map.png
    └── feature-importance.png
```

## Installation and Usage

1. Clone the repository:

```bash
git clone https://github.com/miiakiim/PriceWise4.git
```

2. Navigate to the project directory:

```bash
cd PriceWise4
```

3. Install the required dependencies:

```bash
py -m pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run app.py
```

5. Open the local URL displayed in your terminal.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Streamlit

## Testing

The application was tested with five different input combinations, including typical, low-income, high-income, low-feature-value, and extreme-value scenarios.

| Test | Scenario | Predicted Price |
|---|---|---:|
| 1 | Typical input | $142,820.40 |
| 2 | Low-income area | $53,679.42 |
| 3 | High-income area | $467,310.81 |
| 4 | Low feature values | $278,471.53 |
| 5 | Extreme feature values | $342,527.83 |

Additional tests included:

- Comparing the app's prediction with the saved model's prediction in the original notebook.
- Checking input validation for impossible bedroom-to-room combinations.
- Testing the application when the model file is missing.
- Testing single-house prediction and two-house comparison modes.
- Testing the What-if Explorer with different features.
- Checking the display of the interactive housing map and feature importance chart.


## Demo Video

Watch the PriceWise4 application demo:

[▶ Watch PriceWise4 Demo](demo/PriceWise4-demo.mp4)

## Screenshots

### House Price Prediction

![Prediction](screenshots/prediction.png)

### What-if Explorer

![What-if Explorer](screenshots/what-if.png)

### California Housing Map

![Housing Map](screenshots/map.png)

### Feature Importance

![Feature Importance](screenshots/feature-importance.png)

## Limitations

- Predictions are estimates based on historical California housing data from 1990.
- The model may produce unexpected results for unusual combinations of input features.
- Average room and bedroom features describe geographic block groups, not individual houses.
- What-if analysis shows model sensitivity, not causal effects.
- The model is intended for educational and demonstration purposes, not real estate valuation.

## Author

GitHub: [@miiakiim](https://github.com/miiakiim)
