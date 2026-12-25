import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.datasets import fetch_california_housing
import numpy as np



# 1. Page Setup
st.set_page_config(
    page_title="PriceWise",
    page_icon="🏠",
    layout="centered"
)

st.title("PriceWise — House Price Prediction")
st.caption("Adjust the features in the sidebar to estimate a California house price.")
st.info("""
**Important Note:**
This model is trained on California housing data
from the 1990 census. Its predictions reflect
historical patterns and should not be considered
accurate estimates of current market prices.
""")

compare_mode = st.sidebar.toggle("Compare two houses")



# 2. Load Model and Dataset
@st.cache_resource
def load_model():
    """Load the trained Random Forest model once."""
    try:
        return joblib.load("price_model.joblib")
    except FileNotFoundError:
        st.error("Model file not found. Please check price_model.joblib.")
        st.stop()


@st.cache_data
def load_housing_data():
    """Load the California Housing dataset."""
    return fetch_california_housing(as_frame=True).frame


model = load_model()
housing_data = load_housing_data()

# Prepare map data
map_data = housing_data[["Latitude", "Longitude"]].sample(
    n=2000,
    random_state=42
)


# 3. House Input Function
def house_inputs(prefix):
    """Collect input features for one house."""

    st.sidebar.subheader(f"House {prefix}")

    med_inc = st.sidebar.slider(
        "Median Income",
        0.4999, 15.0001, 1.68, 0.0001,
        key=f"{prefix}_med_inc"
    )

    house_age = st.sidebar.slider(
        "House Age",
        1.0, 52.0, 25.0, 1.0,
        key=f"{prefix}_house_age"
    )

    ave_rooms = st.sidebar.slider(
        "Average Rooms",
        0.888889, 141.909091, 4.19, 0.01,
        key=f"{prefix}_ave_rooms"
    )

    ave_bedrms = st.sidebar.slider(
        "Average Bedrooms",
        0.333333, 25.636364, 1.02, 0.01,
        key=f"{prefix}_ave_bedrms"
    )

    population = st.sidebar.slider(
        "Population",
        3, 35682, 1392, 1,
        key=f"{prefix}_population"
    )

    ave_occup = st.sidebar.slider(
        "Average Occupation",
        0.692308, 1243.333333, 3.87, 0.01,
        key=f"{prefix}_ave_occup"
    )

    latitude = st.sidebar.slider(
        "Latitude",
        32.55, 41.95, 36.06, 0.01,
        key=f"{prefix}_latitude"
    )

    longitude = st.sidebar.slider(
        "Longitude",
        -124.35, -114.31, -119.01, 0.01,
        key=f"{prefix}_longitude"
    )

    return {
        "MedInc": med_inc,
        "HouseAge": house_age,
        "AveRooms": ave_rooms,
        "AveBedrms": ave_bedrms,
        "Population": population,
        "AveOccup": ave_occup,
        "Latitude": latitude,
        "Longitude": longitude,
    }



def what_if_predictions(current_inputs, feature):
    values = np.linspace(
        housing_data[feature].min(),
        housing_data[feature].max(),
        30
    )

    what_if_data = pd.DataFrame(
        [current_inputs] * 30,
        columns=model.feature_names_in_
    )

    what_if_data[feature] = values

    predictions = model.predict(what_if_data) * 100_000

    return pd.DataFrame({
        feature: values,
        "PredictedPrice": predictions
    })

# 4. User Inputs
st.sidebar.subheader("House Features")

if compare_mode:
    col1, col2 = st.columns(2)

    with col1:
        house_a = house_inputs("A")

    with col2:
        house_b = house_inputs("B")

else:
    house_a = house_inputs("A")



# 5. Prepare Model Inputs
input_data_a = pd.DataFrame([house_a])

if compare_mode:
    input_data_b = pd.DataFrame([house_b])



# 6. Prediction and Validation
st.subheader("Prediction")

valid_a = house_a["AveBedrms"] <= house_a["AveRooms"]
valid_b = True

if compare_mode:
    valid_b = house_b["AveBedrms"] <= house_b["AveRooms"]

if not valid_a:
    st.warning("House A: Average bedrooms cannot exceed average rooms.")

if compare_mode and not valid_b:
    st.warning("House B: Average bedrooms cannot exceed average rooms.")


# Store prices only when predictions are valid
price_a = None
price_b = None
price_dollars = None

if valid_a and valid_b:

    prediction_a = model.predict(input_data_a)[0]
    price_a = prediction_a * 100_000

    if compare_mode:
        prediction_b = model.predict(input_data_b)[0]
        price_b = prediction_b * 100_000

        col1, col2 = st.columns(2)

        with col1:
            st.metric("House A", f"${price_a:,.2f}")

        with col2:
            st.metric("House B", f"${price_b:,.2f}")

        difference = abs(price_a - price_b)

        st.metric("Price Difference", f"${difference:,.2f}")

    else:
        price_dollars = price_a

        st.metric(
            label="Estimated House Price",
            value=f"${price_dollars:,.2f}"
        )



# 7. House Price Distribution
st.subheader("House Price Distribution")

fig, ax = plt.subplots(figsize=(10, 5))

ax.hist(
    housing_data["MedHouseVal"] * 100_000,
    bins=50,
    edgecolor="black"
)

if valid_a and valid_b:

    if compare_mode:
        ax.axvline(
            price_a,
            color="red",
            linestyle="--",
            label="House A"
        )

        ax.axvline(
            price_b,
            color="green",
            linestyle="--",
            label="House B"
        )

    else:
        ax.axvline(
            price_dollars,
            color="red",
            linestyle="--",
            label="Your Prediction"
        )

ax.set_xlabel("House Price ($)")
ax.set_ylabel("Frequency")
ax.set_title("California House Price Distribution")
ax.legend()

st.pyplot(fig)

# 8. What-if Explorer

st.subheader("What-if Explorer")

feature_options = {
    "Median Income": "MedInc",
    "House Age": "HouseAge",
    "Average Rooms": "AveRooms",
    "Average Bedrooms": "AveBedrms",
    "Population": "Population",
    "Average Occupation": "AveOccup",
    "Latitude": "Latitude",
    "Longitude": "Longitude"
}

selected_label = st.selectbox(
    "Choose a feature to explore:",
    list(feature_options.keys())
)

selected_feature = feature_options[selected_label]


if not compare_mode and valid_a:

    result = what_if_predictions(
        current_inputs=house_a,
        feature=selected_feature
    )

    current_value = house_a[selected_feature]

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        result[selected_feature],
        result["PredictedPrice"],
        marker="o"
    )

    ax.axvline(
        current_value,
        color="red",
        linestyle="--",
        label="Current Value"
    )

    ax.set_xlabel(selected_label)
    ax.set_ylabel("Predicted House Price ($)")
    ax.set_title(f"What-if Analysis: {selected_label}")
    ax.legend()
    ax.grid(True)

    st.pyplot(fig)


# 9. California Housing Map

st.subheader("California Housing Map")

st.caption("Locations of 2,000 houses from the California Housing dataset.")

st.map(
    map_data,
    latitude="Latitude",
    longitude="Longitude"
)


# 10. Feature Importance

st.subheader("What Influences House Prices?")

importance = pd.DataFrame({
    "Feature": model.feature_names_in_,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=True
)

fig, ax = plt.subplots(figsize=(10, 5))

ax.barh(
    importance["Feature"],
    importance["Importance"]
)

ax.set_xlabel("Importance")
ax.set_title("Random Forest Feature Importance")

st.pyplot(fig)


st.markdown("""
### Key Insights

- Median Income is the most influential feature
  in the model's house price predictions.

- Average Occupancy is the second most important
  feature.

- Geographic location (Latitude and Longitude)
  also plays an important role.

- Bedroom count has relatively low importance
  compared to other features.

These results describe the model's behavior,
not causal relationships.
""")
