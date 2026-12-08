import streamlit as st
import pandas as pd
import numpy as np
import joblib, json, os

st.set_page_config(page_title="Hotel Cancellation Prediction", layout="wide")

# ---------- Load artifacts ----------
@st.cache_resource
def load_artifacts():
    model = joblib.load("rf_model.pkl") if os.path.exists("rf_model.pkl") else None
    feats = json.load(open("feature_columns.json")) if os.path.exists("feature_columns.json") else None
    metrics = json.load(open("model_metrics.json")) if os.path.exists("model_metrics.json") else {}
    dash = json.load(open("dashboard_stats.json")) if os.path.exists("dashboard_stats.json") else {}
    return model, feats, metrics, dash

model, feature_cols, metrics, dash = load_artifacts()

st.title("Hotel Booking Cancellation Prediction")
st.caption("Decision-support tool for reservation managers - City Hotels & Resort Group")

if model is None or feature_cols is None:
    st.error("Model artifacts not found. Keep rf_model.pkl and feature_columns.json beside app.py.")
    st.stop()

tab1, tab2 = st.tabs(["Dashboard", "Predict a booking"])

# ================= DASHBOARD =================
with tab1:
    st.subheader("Cancellation Overview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total bookings", f"{dash.get('total_bookings', 0):,}")
    c2.metric("Overall cancellation rate", f"{dash.get('overall_cancel_rate', 0)*100:.1f}%")
    c3.metric("Avg. ADR", f"{dash.get('adr_mean', 0):.0f}")

    colA, colB = st.columns(2)
    with colA:
        st.markdown("**Cancellation rate by deposit type**")
        if dash.get("cancel_by_deposit"):
            st.bar_chart(pd.Series(dash["cancel_by_deposit"]))
    with colB:
        st.markdown("**Cancellation rate by market segment**")
        if dash.get("cancel_by_market"):
            st.bar_chart(pd.Series(dash["cancel_by_market"]))

    st.markdown("**Cancellation rate by hotel type**")
    if dash.get("cancel_by_hotel"):
        st.bar_chart(pd.Series(dash["cancel_by_hotel"]))

    st.info("Non-Refund deposits and long lead times are the strongest cancellation signals in the data.")

# ================= PREDICTION =================
with tab2:
    st.subheader("Enter booking characteristics")
    col1, col2, col3 = st.columns(3)
    with col1:
        hotel = st.selectbox("Hotel", ["City Hotel", "Resort Hotel"])
        lead_time = st.number_input("Lead time (days)", 0, 500, 80)
        adr = st.number_input("ADR (avg daily rate)", 0.0, 500.0, 100.0)
        adults = st.number_input("Adults", 1, 6, 2)
        children = st.number_input("Children", 0, 5, 0)
    with col2:
        deposit_type = st.selectbox("Deposit type", ["No Deposit", "Non Refund", "Refundable"])
        market_segment = st.selectbox("Market segment",
            ["Online TA","Offline TA/TO","Direct","Groups","Corporate","Complementary","Aviation"])
        customer_type = st.selectbox("Customer type", ["Transient","Transient-Party","Contract","Group"])
        stays_week = st.number_input("Week-night stays", 0, 30, 2)
        stays_weekend = st.number_input("Weekend-night stays", 0, 15, 1)
    with col3:
        previous_cancellations = st.number_input("Previous cancellations", 0, 20, 0)
        booking_changes = st.number_input("Booking changes", 0, 20, 0)
        total_of_special_requests = st.number_input("Special requests", 0, 5, 0)
        required_car_parking_spaces = st.number_input("Car parking spaces", 0, 3, 0)
        is_repeated_guest = 1 if st.selectbox("Repeated guest?", ["No","Yes"]) == "Yes" else 0

    raw = {
        "lead_time": lead_time, "adults": adults, "children": children, "babies": 0,
        "stays_in_weekend_nights": stays_weekend, "stays_in_week_nights": stays_week,
        "is_repeated_guest": is_repeated_guest, "previous_cancellations": previous_cancellations,
        "previous_bookings_not_canceled": 0, "booking_changes": booking_changes,
        "days_in_waiting_list": 0, "adr": adr,
        "required_car_parking_spaces": required_car_parking_spaces,
        "total_of_special_requests": total_of_special_requests,
        "hotel": hotel, "meal": "BB", "market_segment": market_segment,
        "distribution_channel": "TA/TO", "reserved_room_type": "A",
        "assigned_room_type": "A", "deposit_type": deposit_type, "customer_type": customer_type,
    }
    cat_feats = ["hotel","meal","market_segment","distribution_channel","reserved_room_type",
                 "assigned_room_type","deposit_type","customer_type"]
    input_df = pd.DataFrame([raw])
    st.markdown("**Input preview**"); st.dataframe(input_df, use_container_width=True)

    if st.button("Predict cancellation", type="primary"):
        X = pd.get_dummies(input_df, columns=cat_feats, drop_first=False)
        for c in feature_cols:
            if c not in X.columns:
                X[c] = 0
        X = X[feature_cols]
        pred = int(model.predict(X)[0])
        prob = float(model.predict_proba(X)[0][1])
        if pred == 1:
            st.error(f"HIGH cancellation risk - probability {prob:.0%}")
        else:
            st.success(f"LOW cancellation risk - cancellation probability {prob:.0%}")
        st.progress(prob)

        st.markdown("#### Recommended action")
        if prob >= 0.6:
            st.write("- Require a deposit or non-refundable rate to secure the booking.")
            st.write("- Send an early confirmation / reminder and allow this room in controlled overbooking.")
        elif prob >= 0.35:
            st.write("- Send a confirmation reminder and offer a small prepaid-rate incentive.")
            st.write("- Monitor; keep flexible inventory.")
        else:
            st.write("- Standard handling; low intervention needed.")

    st.divider()
    st.subheader("Model & performance")
    st.write(f"**Model:** {metrics.get('model','Random Forest (real data)')}")
    mc = st.columns(5)
    for col,(k,label) in zip(mc, [("Accuracy","Accuracy"),("Precision","Precision"),
                                   ("Recall","Recall"),("F1","F1"),("ROC_AUC","ROC-AUC")]):
        if k in metrics: col.metric(label, f"{metrics[k]:.3f}")

    st.subheader("Recommendations for reservation managers")
    st.markdown(
        "- **Target high-risk bookings** (long lead time, Non-Refund already excepted, OTA channel) with deposits and reminders.\\n"
        "- **Use controlled overbooking** on segments the model flags as high-risk to protect occupancy.\\n"
        "- **Protect revenue** by converting risky bookings to prepaid/partially-refundable rates.\\n"
        "- **Reduce uncertainty** by feeding daily predicted cancellation rates into revenue and staffing plans.")
