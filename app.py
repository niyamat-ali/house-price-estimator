import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Pakistan House Price Estimator", page_icon="🏠", layout="wide")

GREEN, ORANGE = "#1B5E4B", "#C2410C"
MARLA_SQFT = 272.25
PAGES = ["🏠 Home", "💰 Price Predictor", "📊 Market Explorer", "🧪 Model Performance", "ℹ️ About"]
PTYPES = ["House", "Flat", "Upper Portion", "Lower Portion"]

st.markdown(
    f"""
    <style>
    .estimate {{background:{GREEN}; color:#fff; border-radius:14px; padding:1.4rem 1.6rem; margin-bottom:1rem;}}
    .estimate .label {{font-size:0.95rem; opacity:0.85;}}
    .estimate .value {{font-size:2.5rem; font-weight:700; line-height:1.2;}}
    .estimate .range {{font-size:1rem; opacity:0.9; margin-top:0.2rem;}}
    div[data-testid="stMetric"] {{background:rgba(27,94,75,0.07); border:1px solid rgba(27,94,75,0.25);
        border-radius:8px; padding:0.8rem 1rem;}}
    </style>
    """,
    unsafe_allow_html=True,
)


def pkr(x):
    return f"PKR {x / 1e7:.2f} crore" if x >= 1e7 else f"PKR {x / 1e5:.1f} lakh"


@st.cache_resource
def load_model():
    model = joblib.load("price_model.joblib")
    frequent = set(joblib.load("frequent_locations.joblib"))
    lookup = pd.read_csv("location_lookup.csv", index_col=0).rename_axis("location_key")
    lookup = lookup.drop(index="Other", errors="ignore").reset_index()
    lookup[["city", "location"]] = lookup["location_key"].str.split(" - ", n=1, expand=True)
    with open("metrics.json") as f:
        meta = json.load(f)
    return model, frequent, lookup, meta


@st.cache_data
def load_data():
    return pd.read_csv("eda_sample.csv")


try:
    MODEL, FREQUENT, LOC, META = load_model()
    DATA = load_data()
except FileNotFoundError as e:
    st.error(f"Missing file: {e.filename}. Upload all files from the export step to the same GitHub folder as app.py.")
    st.stop()

CITIES = sorted(LOC["city"].unique())

# ---------------------------------------------------------------- sidebar
st.sidebar.title("🏠 House Price Estimator")
page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption("Trained on Zameen.com asking prices from Aug 2018 to Jul 2019. "
                   "Today's prices are likely higher, so treat results as a rough guide.")


# ---------------------------------------------------------------- pages
def home():
    st.title("Pakistan House Price Estimator")
    st.write("Pick a city, neighbourhood and property details, and get an estimated asking price "
             "with a likely range, plus charts that show how the market compares.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Listings analysed", f"{META['n_listings']:,}")
    c2.metric("Cities", len(CITIES))
    c3.metric("Neighbourhoods", f"{len(LOC):,}")
    c4.metric("Typical error", "about 13%")

    st.subheader("Median asking price by city")
    d = DATA.groupby(["city", "property_type"])["price"].median().reset_index()
    d["Median price (crore PKR)"] = d["price"] / 1e7
    fig = px.bar(d, x="city", y="Median price (crore PKR)", color="property_type", barmode="group",
                 labels={"city": "City", "property_type": "Property type"})
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig)

    st.subheader("How to use this app")
    st.markdown("- **Price Predictor**: enter a property and get an estimate and range.\n"
                "- **Market Explorer**: browse prices by city, neighbourhood, size and map.\n"
                "- **Model Performance**: see how accurate the model is and what drives prices.")


def predictor():
    st.header("Price Predictor")
    left, right = st.columns([1, 1.5], gap="large")
    with left:
        st.subheader("Property details")
        city = st.selectbox("City", CITIES)
        location = st.selectbox("Neighbourhood", sorted(LOC.loc[LOC["city"] == city, "location"]))
        ptype = st.selectbox("Property type", PTYPES)
        c1, c2 = st.columns(2)
        size = c1.number_input("Area", min_value=0.5, max_value=100.0, value=5.0, step=0.5)
        unit = c2.selectbox("Unit", ["Marla", "Kanal"])
        bedrooms = st.slider("Bedrooms", 1, 10, 3)
        baths = st.slider("Bathrooms", 1, 10, 3)

    sqft = size * MARLA_SQFT * (20 if unit == "Kanal" else 1)
    key = f"{city} - {location}"
    coords = LOC.loc[LOC["location_key"] == key].iloc[0]
    row = pd.DataFrame([{
        "property_type": ptype, "city": city,
        "location_key": key if key in FREQUENT else "Other",
        "latitude": coords["latitude"], "longitude": coords["longitude"],
        "baths": baths, "bedrooms": bedrooms, "log_area": np.log1p(sqft),
    }])
    log_pred = float(MODEL.predict(row)[0])
    price = float(np.expm1(log_pred))
    low, high = float(np.expm1(log_pred + META["q10"])), float(np.expm1(log_pred + META["q90"]))

    with right:
        st.subheader("Estimate")
        st.markdown(
            f"""<div class="estimate"><div class="label">Estimated asking price</div>
            <div class="value">{pkr(price)}</div>
            <div class="range">Likely range: {pkr(low)} to {pkr(high)}</div></div>""",
            unsafe_allow_html=True)
        lo_a, hi_a = DATA["area_sqft"].quantile([0.005, 0.995])
        if not lo_a <= sqft <= hi_a:
            st.warning(f"This size is unusual for the training data ({lo_a:,.0f} to {hi_a:,.0f} sq ft), "
                       "so the estimate is less reliable.")

        peers = DATA[(DATA["location_key"] == key) & (DATA["property_type"] == ptype)]
        scope = f"{ptype.lower()} listings in {location}"
        if len(peers) < 15:
            peers = DATA[DATA["location_key"] == key]
            scope = f"all listings in {location}"
        if len(peers) < 15:
            peers = DATA[(DATA["city"] == city) & (DATA["property_type"] == ptype)]
            scope = f"{ptype.lower()} listings in {city}"

        m1, m2, m3 = st.columns(3)
        m1.metric("Price per sq ft", f"PKR {price / sqft:,.0f}")
        m2.metric("Area", f"{sqft:,.0f} sq ft")
        m3.metric("Compared with", f"{len(peers):,} listings")

        st.markdown(f"**Where your estimate sits among {scope}**")
        fig = px.histogram(peers, x="price", nbins=30, color_discrete_sequence=[GREEN],
                           labels={"price": "Listed price (PKR)"})
        fig.add_vline(x=price, line_dash="dash", line_color=ORANGE, annotation_text="Your estimate")
        fig.update_layout(height=320, margin=dict(l=0, r=0, t=30, b=0), yaxis_title="Listings")
        st.plotly_chart(fig)

        city_med = DATA[(DATA["city"] == city) & (DATA["property_type"] == ptype)]["price"].median()
        ref = pd.DataFrame({"Benchmark": ["Your estimate", f"Median: {scope}", f"Median: {ptype.lower()} in {city}"],
                            "Price (crore PKR)": [price / 1e7, peers["price"].median() / 1e7, city_med / 1e7]})
        fig2 = px.bar(ref, x="Price (crore PKR)", y="Benchmark", orientation="h",
                      color="Benchmark", color_discrete_sequence=[ORANGE, GREEN, "#7FA89B"])
        fig2.update_layout(height=240, margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
        st.plotly_chart(fig2)
        st.caption("The range covers the middle 80% of errors the model made on listings it had never seen.")


def explorer():
    st.header("Market Explorer")
    f1, f2 = st.columns(2)
    cities = f1.multiselect("Cities", CITIES, default=CITIES)
    ptypes = f2.multiselect("Property types", PTYPES, default=PTYPES)
    d = DATA[DATA["city"].isin(cities) & DATA["property_type"].isin(ptypes)]
    if d.empty:
        st.warning("No listings match these filters. Select at least one city and one property type.")
        return
    t1, t2, t3, t4 = st.tabs(["Cities and types", "Neighbourhoods", "Size vs price", "Map"])

    with t1:
        med = d.groupby("city")["price"].median().reset_index()
        med["Median price (crore PKR)"] = med["price"] / 1e7
        st.plotly_chart(px.bar(med, x="city", y="Median price (crore PKR)", color_discrete_sequence=[GREEN],
                               title="Median asking price by city", labels={"city": "City"}))
        st.plotly_chart(px.box(d, x="property_type", y="price", log_y=True, color="property_type",
                               title="Price spread by property type (log scale)",
                               labels={"price": "Price (PKR)", "property_type": "Property type"}))

    with t2:
        min_n = st.slider("Minimum listings per neighbourhood", 5, 100, 15)
        g = d.groupby("location_key")["price"].agg(["count", "median"]).reset_index()
        g = g[g["count"] >= min_n].nlargest(15, "median").sort_values("median")
        g["Median price (crore PKR)"] = g["median"] / 1e7
        if g.empty:
            st.info("No neighbourhood has that many listings. Lower the minimum.")
        else:
            st.plotly_chart(px.bar(g, x="Median price (crore PKR)", y="location_key", orientation="h",
                                   color_discrete_sequence=[GREEN], title="15 most expensive neighbourhoods",
                                   labels={"location_key": ""}))

    with t3:
        s = d.sample(min(len(d), 5000), random_state=1)
        st.plotly_chart(px.scatter(s, x="area_sqft", y="price", color="property_type", opacity=0.45,
                                   log_x=True, log_y=True, title="Area vs price (both axes log scale)",
                                   labels={"area_sqft": "Area (sq ft)", "price": "Price (PKR)",
                                           "property_type": "Property type"}))

    with t4:
        m = d.sample(min(len(d), 8000), random_state=1).copy()
        m["log10 price"] = np.log10(m["price"])
        fig = px.scatter_map(m, lat="latitude", lon="longitude", color="log10 price", zoom=4.2,
                             center=dict(lat=30, lon=69.5), map_style="carto-positron", height=560,
                             hover_data={"city": True, "property_type": True, "price": ":,.0f",
                                         "log10 price": False, "latitude": False, "longitude": False},
                             color_continuous_scale="YlGnBu")
        st.plotly_chart(fig)
        st.caption("Darker markers are more expensive. Showing a random sample of listings.")


def performance():
    st.header("Model Performance")
    st.write("The final model is XGBoost, tested on properties whose exact specifications it never saw in training.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("R² (log price)", "0.935")
    c2.metric("Median error", "12.9%")
    c3.metric("Mean error (MAE)", "PKR 4.1M")
    c4.metric("Always-guess-median error", "58.8%")

    table = pd.DataFrame({
        "Model": ["Linear Regression", "Random Forest", "XGBoost", "XGBoost (tuned, final)"],
        "R² (log price)": [0.905, 0.931, 0.935, 0.935],
        "RMSE (log)": [0.299, 0.256, 0.247, 0.248],
        "MAE (PKR)": [5275234, 4115445, 4161505, 4132752],
        "Median % error": [16.9, 12.5, 12.7, 12.9],
    })
    if "comparison" in META:
        table = pd.DataFrame(META["comparison"])
    st.subheader("Model comparison (strict test)")
    st.dataframe(table, hide_index=True)

    cmp = pd.DataFrame({
        "Model": ["Linear Regression", "Random Forest", "XGBoost"] * 2,
        "Test": ["Random split"] * 3 + ["Strict split (final)"] * 3,
        "Median % error": [16.3, 9.4, 11.5, 16.9, 12.5, 12.7],
    })
    st.plotly_chart(px.bar(cmp, x="Model", y="Median % error", color="Test", barmode="group",
                           color_discrete_sequence=["#7FA89B", GREEN],
                           title="Median error: random split vs strict split"))
    st.info("A random split gave better-looking scores, but many test listings had near-identical twins in the "
            "training data. The strict split keeps identical specifications on one side only, so it is the honest estimate.")

    imp = pd.DataFrame({"Feature": ["Area", "Latitude", "Property type", "Longitude", "Neighbourhood",
                                    "Bedrooms", "Bathrooms", "City"],
                        "Importance": [0.8089, 0.1400, 0.1191, 0.0721, 0.0439, 0.0314, 0.0154, 0.0035]})
    st.subheader("What drives the price?")
    st.plotly_chart(px.bar(imp.sort_values("Importance"), x="Importance", y="Feature", orientation="h",
                           color_discrete_sequence=[GREEN], title="Permutation importance (drop in R² when shuffled)"))
    st.caption("Latitude, longitude, neighbourhood and city all describe location and overlap, so each looks weaker "
               "alone than location does as a group. Area is the strongest single factor.")


def about():
    st.header("About this project")
    st.markdown(
        """
**Goal:** estimate a fair asking price for a house or flat in Pakistan's five largest property markets.

**Data:** *Property Data for Pakistan* on [Open Data Pakistan](https://opendata.com.pk/dataset/property-data-for-pakistan),
licensed CC BY, originally listings from Zameen.com. After keeping sale listings of houses, flats and portions and
removing invalid rows and outliers, about 117,000 listings remained.

**Method:** areas converted to square feet, price modelled on a log scale, missing bedrooms and bathrooms filled
inside a scikit-learn pipeline, rare neighbourhoods grouped, and models compared on a strict test split.

**Limits:**
- Prices are asking prices from 2018 to 2019, not sale prices, and have not been adjusted for inflation.
- Estimates for unusual properties or small neighbourhoods are less reliable.
- This is a learning project and not a professional valuation.

Built by **[Your Name]** | [GitHub](https://github.com/your-username) | [LinkedIn](https://linkedin.com/in/your-profile)
        """
    )


{"🏠 Home": home, "💰 Price Predictor": predictor, "📊 Market Explorer": explorer,
 "🧪 Model Performance": performance, "ℹ️ About": about}[page]()
