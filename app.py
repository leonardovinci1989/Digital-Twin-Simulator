
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt

st.set_page_config(layout="wide", page_title="Sales Digital Twin — Cloud Safe Version")

st.title("Sales Digital Twin — Incremental Bookings (Cloud Safe Version)")
st.markdown("Model retrains on each load to avoid Python version pickle issues.")

df = pd.read_csv("data.csv")

features = ["marketing","discount","deal_size","tam","has_AM"]

# Train model on startup
X = df[features]
y = df["booking_k"]
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X, y)

st.sidebar.header("Levers")
num_AMs = st.sidebar.number_input("Total AMs", 0, 500, int(df["has_AM"].sum()))
marketing = st.sidebar.slider("Marketing ($K)", 0.0, 10000.0, float(df["marketing"].mean()))
discount = st.sidebar.slider("Discount %", 0.0, 80.0, float(df["discount"].mean()))
deal = st.sidebar.slider("Avg Deal Size ($K)", 1.0, 2000.0, float(df["deal_size"].mean()))
num_SEs = st.sidebar.slider("Number of SEs", 0, 100, 5)
new_product = st.sidebar.checkbox("New Product Launch")
iters = st.sidebar.slider("Monte Carlo iterations", 100, 2000, 500)

# Baseline
Xb = df[features]
pred_baseline = model.predict(Xb)
baseline = pred_baseline.sum()

df_s = df.copy()
df_s["marketing"] = marketing
df_s["discount"] = discount
df_s["deal_size"] = deal

current_AMs = int(df["has_AM"].sum())
delta = num_AMs - current_AMs
if delta > 0:
    idx = df_s[df_s["has_AM"]==0].index[:delta]
    df_s.loc[idx, "has_AM"] = 1
elif delta < 0:
    idx = df_s[df_s["has_AM"]==1].index[:abs(delta)]
    df_s.loc[idx, "has_AM"] = 0

Xs = df_s[features]
pred_scn = model.predict(Xs)
scenario = pred_scn.sum()

uplift = 1 + 0.01*(num_SEs-5)
if new_product:
    uplift *= 1.10

scenario_adj = scenario * uplift
incremental = scenario_adj - baseline

st.subheader("Results")
st.metric("Baseline (K USD)", f"{baseline:,.0f}")
st.metric("Scenario (K USD)", f"{scenario_adj:,.0f}")
st.metric("Incremental (K USD)", f"{incremental:,.0f}")

# Charts
fig, ax = plt.subplots()
ax.bar(["Baseline","Scenario"], [baseline, scenario_adj])
ax.set_ylabel("Bookings (K USD)")
st.pyplot(fig)

# Monte Carlo
sim = []
rng = np.random.RandomState(42)
for _ in range(iters):
    df_mc = df_s.copy()
    df_mc["marketing"] *= rng.normal(1,0.1,len(df_mc))
    df_mc["deal_size"] *= rng.normal(1,0.1,len(df_mc))
    df_mc["discount"] *= rng.normal(1,0.05,len(df_mc))
    Xm = df_mc[features]
    mc_pred = model.predict(Xm).sum() * uplift
    sim.append(mc_pred)

st.subheader("Monte Carlo Simulation")
st.write(pd.Series(sim).describe())

fig2, ax2 = plt.subplots()
ax2.hist(sim, bins=40)
ax2.set_xlabel("Bookings K USD")
st.pyplot(fig2)
