import json  # 1. Load configuration settings from meta.json
import lightgbm as lgb  # 2. Load and run saved LightGBM .txt models
import numpy as np  # 3. Math helpers such as np.expm1 to invert log1p
import pandas as pd  # 4. Build input DataFrames matching training features
import streamlit as st  # 5. Build the interactive web UI

# 6. Configure page title and layout
st.set_page_config(
    page_title="E-Commerce Price & Event Predictor",
    layout="wide",
)


# 7. Cache models and meta.json once per session/process for faster inference
@st.cache_resource
def load_artifacts(meta_path: str = "meta.json"):
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    # 8. Load price and event LightGBM boosters
    price_model = lgb.Booster(model_file=meta.get("price_model_file", "price_model.txt"))
    event_model = lgb.Booster(model_file=meta.get("event_model_file", "event_model.txt"))
    return meta, price_model, event_model


meta, price_model, event_model = load_artifacts()

# 9. Read feature names, classes, and UI options from meta.json with safe fallbacks
price_features = meta.get("price_features", price_model.feature_name())
event_features = meta.get("event_features", event_model.feature_name())
event_classes = meta.get("event_classes", ["view", "cart", "purchase"])
categories = meta.get("categories", ["electronics", "appliances", "computers"])
brands = meta.get("brands", ["samsung", "apple", "xiaomi", "other"])

st.title("E-Commerce Price & Event Predictor")
st.caption("Interactive Streamlit app powered by LightGBM models")

# 10. Split UI into two columns: price prediction and event prediction
col_price, col_event = st.columns(2)

with col_price:
    st.subheader("1. Product Price Prediction")
    cat_input = st.selectbox("Category", options=categories)
    brand_input = st.selectbox("Brand", options=brands)
    views_input = st.number_input("Views", min_value=0, value=100, step=10)
    carts_input = st.number_input("Carts", min_value=0, value=10, step=1)
    purchases_input = st.number_input("Purchases", min_value=0, value=2, step=1)
    n_users_input = st.number_input("Unique Users (n_users)", min_value=1, value=80, step=5)

    if st.button("Predict Price", type="primary"):
        # 11. Initialize all expected features to 0, then populate available inputs
        row_p = {feat: 0 for feat in price_features}
        for k, v in {
            "category_id": cat_input,
            "brand": brand_input,
            "views": views_input,
            "carts": carts_input,
            "purchases": purchases_input,
            "n_users": n_users_input,
        }.items():
            if k in row_p:
                row_p[k] = v

        df_p = pd.DataFrame([row_p])[price_features]
        # 12. Cast string/object columns to category dtype for LightGBM
        for col in df_p.select_dtypes(include=["object", "string"]).columns:
            df_p[col] = df_p[col].astype("category")

        # 13. Model predicts log_price; invert with np.expm1 for original price scale
        pred_log_price = float(price_model.predict(df_p)[0])
        pred_price = max(0.0, float(np.expm1(pred_log_price)))
        st.success(f"Predicted Price: **{pred_price:,.2f}**")

with col_event:
    st.subheader("2. Event Type Prediction (View / Cart / Purchase)")
    session_sec = st.number_input("Session Duration (session_sec)", min_value=0.0, value=120.0, step=10.0)
    events_before = st.number_input("Events Before Session", min_value=0, value=5, step=1)
    prev_carts = st.number_input("Previous Carts", min_value=0, value=1, step=1)
    prev_purchases = st.number_input("Previous Purchases", min_value=0, value=0, step=1)
    item_price = st.number_input("Product Price", min_value=0.0, value=150.0, step=5.0)
    hour_val = st.slider("Hour of Day", min_value=0, max_value=23, value=14)
    weekday_val = st.slider("Day of Week (0=Mon)", min_value=0, max_value=6, value=2)

    if st.button("Predict Event"):
        row_e = {feat: 0 for feat in event_features}
        for k, v in {
            "session_sec": session_sec,
            "events_before_session": events_before,
            "prev_carts": prev_carts,
            "prev_purchases": prev_purchases,
            "price": item_price,
            "hour": hour_val,
            "weekday": weekday_val,
        }.items():
            if k in row_e:
                row_e[k] = v

        df_e = pd.DataFrame([row_e])[event_features]
        for col in df_e.select_dtypes(include=["object", "string"]).columns:
            df_e[col] = df_e[col].astype("category")

        # 14. Multiclass LGBMClassifier outputs class probabilities
        probs = event_model.predict(df_e)[0]
        best_idx = int(np.argmax(probs))
        best_class = event_classes[best_idx] if best_idx < len(event_classes) else str(best_idx)

        st.info(f"Most Likely Event: **{best_class}**")
        prob_df = pd.DataFrame({
            "Event": event_classes[: len(probs)],
            "Probability": np.round(probs, 4),
        })
        st.dataframe(prob_df, use_container_width=True, hide_index=True)
