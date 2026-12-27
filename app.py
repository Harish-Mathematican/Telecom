"""Shows the churn score that the trained model gives to one customer."""
import streamlit as st

from churn import load_data, make_models, split

st.set_page_config(page_title="Customer churn", layout="wide")
st.title("Will this customer leave?")
st.write("Change the details on the left. The score comes from the trained logistic regression model.")


@st.cache_resource
def trained_model():
    train_x, _, train_y, _ = split(load_data())
    model = make_models(train_x)["Logistic regression"].fit(train_x, train_y)
    # The other answers stay at the most common value in the data.
    return model, train_x.mode().iloc[0]


model, usual = trained_model()
customer = usual.copy()
side = st.sidebar
customer["tenure"] = side.slider("Months as a customer", 0, 72, 12)
customer["Contract"] = side.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
customer["InternetService"] = side.selectbox("Internet", ["Fiber optic", "DSL", "No"])
customer["MonthlyCharges"] = side.slider("Monthly bill ($)", 18.0, 120.0, 75.0)
customer["PaymentMethod"] = side.selectbox(
    "Payment method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
)
customer["PaperlessBilling"] = side.selectbox("Paperless billing", ["Yes", "No"])
customer["TotalCharges"] = customer["tenure"] * customer["MonthlyCharges"]

extras = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
if customer["InternetService"] == "No":
    for name in extras:
        customer[name] = "No internet service"
else:
    for name in extras:
        customer[name] = "No"
    customer["TechSupport"] = side.selectbox("Tech support", ["No", "Yes"])

score = model.predict_proba(customer.to_frame().T)[0, 1]
st.metric("Risk score", f"{score * 100:.0f} out of 100")
if score >= 0.5:
    st.warning("The model expects this customer to leave.")
else:
    st.success("The model expects this customer to stay.")
st.caption(
    "Use the score to rank customers. It is not an exact chance of leaving, because the model was "
    "trained to give customers who leave extra weight."
)
