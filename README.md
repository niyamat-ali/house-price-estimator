# 🏠 Pakistan House Price Estimator

A machine learning web app that estimates the asking price of a house or flat in five major Pakistani cities (Karachi, Lahore, Islamabad, Rawalpindi and Faisalabad), with a likely price range and interactive market charts.

**Live demo:** [add your Streamlit link here](https://your-app-name.streamlit.app)

<!-- Add 2-3 screenshots: create an "images" folder, upload them, and uncomment the lines below
![Price Predictor](images/predictor.png)
![Market Explorer](images/explorer.png)
-->

---

## Why this project

Buying a house is one of the biggest financial decisions a person makes, and asking prices vary hugely between cities, neighbourhoods and property types. This project builds an end-to-end solution: it cleans real listing data, compares several models, evaluates them honestly, and ships the best one as a web app anyone can use.

## Key results

Evaluated on **22,044 listings the model never saw**, using a strict split (see [Evaluation](#evaluation-and-avoiding-leakage)):

| Model | R² (log price) | RMSE (log) | MAE (PKR) | Median % error |
|---|---|---|---|---|
| Dummy (always predicts the median) | see notebook output | | | about 59% |
| Linear Regression | 0.905 | 0.299 | 5.28M | 16.9% |
| Random Forest | 0.931 | 0.256 | 4.12M | 12.5% |
| XGBoost | 0.935 | 0.247 | 4.16M | 12.7% |
| **XGBoost (tuned, final)** | **0.935** | **0.248** | **4.13M** | **12.9%** |

- The final model's typical (median) prediction is within about **13%** of the listed price, compared with about 59% for guessing the median.
- Tree models beat linear regression by roughly 4 percentage points of median error.
- Hyperparameter tuning gave no meaningful gain, which suggests the remaining error comes from noise in asking prices rather than model settings.

> Fill in the Dummy row from your own `colab_full_pipeline.py` output (it prints a comparison table).

## App features

- **Price Predictor:** choose city, neighbourhood, property type, area (marla or kanal), bedrooms and bathrooms, and get an estimate, a likely range, price per sq ft, and charts comparing it with similar listings.
- **Market Explorer:** filter by city and property type, then explore median prices, the most expensive neighbourhoods, area vs price, and a map of listings.
- **Model Performance:** model comparison, random vs strict evaluation, and what drives price.
- **About:** data source, method and limitations.

## Dataset

- **Source:** [Property Data for Pakistan](https://opendata.com.pk/dataset/property-data-for-pakistan) on Open Data Pakistan (file `Zameen Updated.csv`), listings originally from Zameen.com.
- **License:** Creative Commons Attribution (CC BY). Credit goes to Open Data Pakistan and the dataset authors.
- **Size:** 168,446 listings, 20 columns, collected between August 2018 and July 2019.
- **Note:** these are **asking prices**, not final sale prices, and are not adjusted for inflation.

## Methodology

### 1. Data cleaning

| Step | Rows remaining |
|---|---|
| Original file | 168,446 |
| Sale listings only (rentals have a completely different price scale) | 120,655 |
| Removed zero prices and zero areas, kept House, Flat, Upper Portion and Lower Portion | about 119,700 |
| Removed coordinates outside Pakistan | 119,711 |
| Removed extreme price-per-sq-ft outliers (1% tails, computed per city) | **117,413** |

Other decisions:
- Converted all areas to square feet (1 marla = 272.25 sq ft, 1 kanal = 20 marla).
- Treated zeros in bedrooms and bathrooms as **missing values** rather than real zeros, and treated more than 10 as entry errors.
- Dropped IDs, URLs, agent and agency names, date, and redundant area columns.
- Dropped rare property types (farm houses, rooms, penthouses) because they behave very differently and have few samples.
- Combined city and neighbourhood into one key (for example `Lahore - Gulberg`), because names such as "Gulberg" or "Bahria Town" repeat across cities.

### 2. Feature engineering

- `log_area` (log of area in square feet)
- `location_key` with neighbourhoods having fewer than 10 training listings grouped as "Other" (569 neighbourhoods kept)
- Median imputation for missing bedrooms and bathrooms, plus missing-value indicators
- One-hot encoding for property type, city and neighbourhood

The target is **log(price)**, because prices are heavily right-skewed. Predictions are converted back to rupees.

### 3. Evaluation and avoiding leakage

My first evaluation used a random train/test split and gave a median error of 9.4% for Random Forest. I then checked whether it was too optimistic: **81% of test listings had a twin in the training data** (same neighbourhood, type, bedrooms, bathrooms and size), and the score on listings without a twin was noticeably lower.

I re-split the data so that listings with identical specifications stay on the same side of the split, which forces the model to price properties it has not effectively seen. Scores dropped slightly (Random Forest median error 9.4% to 12.5%), and **these stricter numbers are the ones reported above.**

All preprocessing (imputing, scaling, encoding, rare-location grouping) is fit on training data only and wrapped in a scikit-learn `Pipeline`, so the same steps run identically in the app.

### 4. What drives the price

Permutation importance on the final model showed **property size is by far the strongest factor**, followed by location. Latitude, longitude, neighbourhood and city overlap with each other, so each looks weaker on its own than location does as a group.

## Limitations

- Prices are asking prices from 2018 to 2019. Current prices are likely higher.
- The estimate range (middle 80% of test errors) is a guide, not a guarantee. Individual listings can be much further off.
- Unusual properties and small neighbourhoods are less reliable.
- The worst errors on the test set were mostly over-predictions of very cheap listings, many of which look like data-entry mistakes.
- This is a learning project, not a professional property valuation.

## Project structure

```
house-price-estimator/
├── app.py                       # Streamlit web app
├── colab_full_pipeline.py       # Full pipeline: cleaning, training, comparison, export
├── requirements.txt             # Python dependencies (pinned model libraries)
├── price_model.joblib           # Trained XGBoost pipeline
├── frequent_locations.joblib    # Neighbourhoods kept (others become "Other")
├── location_lookup.csv          # Typical coordinates for each neighbourhood
├── eda_sample.csv               # 40,000-listing sample used for the charts
├── metrics.json                 # Error range and model comparison used by the app
├── .streamlit/
│   └── config.toml              # App theme
└── README.md
```

## Run it locally

```bash
git clone https://github.com/your-username/house-price-estimator.git
cd house-price-estimator
pip install -r requirements.txt
streamlit run app.py
```

## Reproduce the model

1. Download `Zameen Updated.csv` from [Open Data Pakistan](https://opendata.com.pk/dataset/property-data-for-pakistan) and save it as `zameen-updated.csv`.
2. Open Google Colab, paste `colab_full_pipeline.py` into one cell, and run it.
3. It cleans the data, trains and compares all four models, and downloads the files the app needs.

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, Plotly, Streamlit, joblib, Google Colab, GitHub.

## Possible improvements

- Add more recent listings to reduce the age of the data.
- Add features extracted from listing text, such as amenities.
- Predict with quantile models for better-calibrated price ranges.
- Compare against a rent estimate for the same property.

## Author

**Niyamat ali murtaza**
[LinkedIn](https://linkedin.com/in/niyamat-ali) | [GitHub](https://github.com/niyamat-ali) | niyamat.tech@gmail.com

## Acknowledgements

Dataset by [Open Data Pakistan](https://opendata.com.pk) under CC BY, with listings originally from Zameen.com.
