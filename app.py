import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from var_calculator import run_simulation

st.set_page_config(page_title="Monte Carlo VaR", layout="wide")
st.title("Monte Carlo VaR Calculator")
st.caption("Portfolio risk analysis using correlated return simulation")

st.sidebar.header("Portfolio Setup")
portfolio_value = st.sidebar.number_input("Portfolio Value (£)", value=1000000, step=100000)
num_sims = st.sidebar.slider("Number of Simulations", 1000, 50000, 10000, step=1000)
num_days = st.sidebar.slider("Holding Period (days)", 1, 30, 10)
confidence = st.sidebar.selectbox("Confidence Level", [0.90, 0.95, 0.99], index=1)

st.sidebar.header("Asset 1")
r1 = st.sidebar.number_input("Daily Return (%)", value=0.05, step=0.01, key="r1", format="%.4f")
v1 = st.sidebar.number_input("Daily Vol (%)", value=2.0, step=0.1, key="v1", format="%.2f")
w1 = st.sidebar.number_input("Weight (%)", value=50.0, step=5.0, key="w1")

st.sidebar.header("Asset 2")
r2 = st.sidebar.number_input("Daily Return (%)", value=0.03, step=0.01, key="r2", format="%.4f")
v2 = st.sidebar.number_input("Daily Vol (%)", value=1.7, step=0.1, key="v2", format="%.2f")
w2 = st.sidebar.number_input("Weight (%)", value=30.0, step=5.0, key="w2")

st.sidebar.header("Asset 3")
r3 = st.sidebar.number_input("Daily Return (%)", value=0.02, step=0.01, key="r3", format="%.4f")
v3 = st.sidebar.number_input("Daily Vol (%)", value=1.4, step=0.1, key="v3", format="%.2f")
w3 = st.sidebar.number_input("Weight (%)", value=20.0, step=5.0, key="w3")

st.sidebar.header("Correlations")
corr12 = st.sidebar.slider("Asset 1 ↔ 2", -1.0, 1.0, 0.5, step=0.05)
corr13 = st.sidebar.slider("Asset 1 ↔ 3", -1.0, 1.0, 0.3, step=0.05)
corr23 = st.sidebar.slider("Asset 2 ↔ 3", -1.0, 1.0, 0.4, step=0.05)

mean_returns = np.array([r1 / 100, r2 / 100, r3 / 100])
vol = np.array([v1 / 100, v2 / 100, v3 / 100])
weights = np.array([w1, w2, w3]) / 100

corr_matrix = np.array([
    [1.0, corr12, corr13],
    [corr12, 1.0, corr23],
    [corr13, corr23, 1.0],
])
cov_matrix = np.outer(vol, vol) * corr_matrix

try:
    result = run_simulation(
        mean_returns, cov_matrix, weights, portfolio_value, num_sims, num_days, confidence
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("VaR", f"£{result['var']:,.0f}")
    with col2:
        st.metric("CVaR", f"£{result['cvar']:,.0f}")
    with col3:
        st.metric("Mean P&L", f"£{result['mean_pnl']:,.0f}")
    with col4:
        st.metric("Std P&L", f"£{result['std_pnl']:,.0f}")

    st.subheader("P&L Distribution")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(result["pnl"], bins=100, color="steelblue", edgecolor="white", alpha=0.8)
    ax.axvline(result["var"], color="red", linewidth=2, linestyle="--", label=f"VaR ({confidence:.0%}): £{result['var']:,.0f}")
    ax.axvline(result["cvar"], color="darkred", linewidth=2, linestyle=":", label=f"CVaR ({confidence:.0%}): £{result['cvar']:,.0f}")
    ax.axvline(0, color="grey", linewidth=1, linestyle="-")
    ax.set_xlabel("P&L (£)")
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)

    st.subheader("Interpretation")
    st.markdown(
        f"With **{confidence:.0%}** confidence, over a **{num_days}-day** holding period, "
        f"the portfolio is not expected to lose more than **£{abs(result['var']):,.0f}**. "
        f"If losses do exceed VaR, the average loss (CVaR) would be **£{abs(result['cvar']):,.0f}**."
    )

except np.linalg.LinAlgError:
    st.error("Correlation matrix is not valid. Adjust the correlation sliders so the matrix is positive semi-definite.")
