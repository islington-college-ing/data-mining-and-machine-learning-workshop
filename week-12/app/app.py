"""A small capstone application: should we phone this guest?

Run from the top folder of the repository:  streamlit run week-12/app/app.py
The data is synthetic and the costs are assumptions.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pandas as pd
import streamlit as st
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from dmml.datasets import load

NUMBERS = ["lead_time_days", "nights", "guests", "price_per_night_npr", "booking_value", "repeat_guest", "previous_cancellations"]
LABELS = ["town", "month", "guest_type", "channel", "deposit"]
MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


@st.cache_resource
def train():
    """Train once when the app starts. The notebook explains why this model was chosen."""
    data = load("hotel_bookings")
    data["booking_value"] = data["nights"] * data["price_per_night_npr"]
    prepare = make_column_transformer((StandardScaler(), NUMBERS), (OneHotEncoder(handle_unknown="ignore"), LABELS))
    model = make_pipeline(prepare, LogisticRegression(max_iter=1000))
    return model.fit(data[NUMBERS + LABELS], data["cancelled"]), data


def reasons(model, row):
    """How far each fact moves the log-odds away from an average booking."""
    prepare, clf = model[0], model[-1]
    effect = prepare.transform(row)
    effect = (effect.toarray() if hasattr(effect, "toarray") else effect)[0] * clf.coef_[0]
    average = prepare.transform(data[NUMBERS + LABELS])
    average = (average.toarray() if hasattr(average, "toarray") else average).mean(axis=0) * clf.coef_[0]
    names = [n.split("__", 1)[1] for n in prepare.get_feature_names_out()]
    total = {}
    for name, value in zip(names, effect - average):
        source = next(c for c in NUMBERS + LABELS if name == c or name.startswith(c + "_"))
        total[source] = total.get(source, 0) + value
    return pd.Series(total).sort_values(key=abs, ascending=False)


st.set_page_config(page_title="Booking check", layout="centered")
st.title("Should we phone this guest?")
st.caption("Capstone example. Synthetic data and assumed costs, not advice for a real hotel.")
model, data = train()

left, right = st.columns(2)
town = left.selectbox("Town", sorted(data["town"].unique()))
month = MONTHS.index(right.selectbox("Month of stay", MONTHS, 9)) + 1
lead = left.number_input("Days booked ahead", 0, 400, 45)
nights = right.number_input("Nights", 1, 30, 2)
guests = left.number_input("Guests", 1, 10, 2)
price = right.number_input("Price per night (Rs)", 500, 60000, 4500, 100)
deposit = left.selectbox("Deposit paid", ["None", "Partial", "Full"])
channel = right.selectbox("Booked through", sorted(data["channel"].unique()))
kind = left.selectbox("Guest type", sorted(data["guest_type"].unique()))
earlier = right.number_input("Earlier cancellations", 0, 20, 0)
repeat = left.checkbox("Has stayed with us before")
with st.expander("Costs (assumptions you can change)"):
    call = st.number_input("Cost of one call (Rs)", 0, 1000, 60)
    save = st.slider("Share of cancelling guests that a call saves", 0.0, 1.0, 0.25, 0.05)

row = pd.DataFrame(
    [
        {
            "lead_time_days": lead, "nights": nights, "guests": guests, "price_per_night_npr": price,
            "booking_value": nights * price, "repeat_guest": int(repeat), "previous_cancellations": earlier,
            "town": town, "month": month, "guest_type": kind, "channel": channel, "deposit": deposit,
        }
    ]
)  # fmt: skip
p = model.predict_proba(row)[0, 1]
gain = p * save * nights * price - call

a, b = st.columns(2)
a.metric("Chance of cancelling", f"{p:.0%}", f"{p - data['cancelled'].mean():+.0%} against average", delta_color="inverse")
b.metric("Expected gain from a call", f"Rs {gain:,.0f}")
if gain > 0:
    st.success("A call is expected to pay for itself. Phone the highest gains first if time is short.")
else:
    st.info("A call is not expected to pay for itself.")

strange = [c.replace("_", " ") for c in NUMBERS if not data[c].min() <= row[c].iloc[0] <= data[c].max()]
if strange:
    st.warning(f"The model has never seen a value like this for: {', '.join(strange)}. Do not rely on its answer.")

st.subheader("Main reasons")
for name, value in reasons(model, row).head(4).items():
    st.markdown(f"- **{name.replace('_', ' ').capitalize()}** {'raises' if value > 0 else 'lowers'} the chance")
st.caption("The model gives a probability, not a verdict. Reception decides.")
