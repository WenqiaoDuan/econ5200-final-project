
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

with open(Path(__file__).parent / "results.json") as f:
    r = json.load(f)

st.set_page_config(page_title="Consulting Report", layout="wide")
st.title(r["question"])
st.caption(f"{r['design']}, {r['estimand']}, N = {r['n']:,}")

# Original RD results
st.header("Original RD Results")

st.write(f"RD estimate: ${r['estimate']:,.2f}")
st.write(f"Clustered conventional standard error: ${r['se']:,.2f}")
st.write(f"Robust 95% CI: [${r['ci_lower']:,.2f}, ${r['ci_upper']:,.2f}]")
st.write(f"Optimal bandwidth: {r['bandwidth']:,.3f} meters")

# Client-controlled inputs
st.sidebar.header("Your scenario")

property_value = st.sidebar.number_input(
    "Reference property value ($)",
    min_value=100000,
    value=r["reference_property_value"],
    step=50000
)

premium = st.sidebar.slider(
    "Property premium (%)",
    0.0, 20.0, r["decision_threshold"] * 100, 0.5
)

bias = st.sidebar.slider(
    "Hidden bias you are willing to assume (share of the estimate)",
    -1.0, 1.0, 0.0, 0.01,
    help="0 assumes no hidden bias. 0.5 assumes half the estimate is confounding."
)

# Calculate the adjusted estimate and confidence interval
assumed_bias = r["estimate"] * bias

est = r["estimate"] - assumed_bias
lo = r["ci_lower"] - assumed_bias
hi = r["ci_upper"] - assumed_bias

threshold = property_value * premium / 100

# Housing size benchmark
benchmark_share = r["housing_size_benchmark"] / r["estimate"]

# Display results
st.header("What-if Analysis")

c1, c2, c3 = st.columns(3)

c1.metric("Adjusted RD Estimate", f"${est:,.2f}")
c2.metric("Assumed Hidden Bias", f"${assumed_bias:,.2f}")
c3.metric("Selected Property Premium", f"${threshold:,.2f}")

st.write(f"Adjusted robust 95% CI: [${lo:,.2f}, ${hi:,.2f}]")

st.write(
    f"Housing size benchmark: ${r['housing_size_benchmark']:,.2f} "
    f"({benchmark_share:.2%} of the original RD estimate)"
)

# Decision for homebuyers
st.header("Decision for Homebuyers")

if est >= threshold:
    st.write("The adjusted point estimate meets the selected premium.")
else:
    st.write("The adjusted point estimate is below the selected premium.")

if lo >= threshold:
    st.write("The entire confidence interval meets the selected premium.")
elif hi < threshold:
    st.write("The entire confidence interval is below the selected premium.")
else:
    st.write("The confidence interval includes the selected premium.")

# Sensitivity analysis figure
grid = np.linspace(-1, 1, 81)

mid = r["estimate"] * (1 - grid)
upper = r["ci_upper"] - r["estimate"] * grid
lower = r["ci_lower"] - r["estimate"] * grid

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=grid, y=upper,
    mode="lines",
    line=dict(width=0),
    showlegend=False
))

fig.add_trace(go.Scatter(
    x=grid, y=lower,
    mode="lines",
    line=dict(width=0),
    fill="tonexty",
    fillcolor="rgba(46,109,180,0.2)",
    name="Robust 95% CI"
))

fig.add_trace(go.Scatter(
    x=grid, y=mid,
    mode="lines",
    line=dict(color="#2E6DB4"),
    name="Adjusted RD Estimate"
))

fig.add_hline(
    y=0,
    line_dash="dot",
    line_color="grey"
)

fig.add_hline(
    y=threshold,
    line_dash="dash",
    line_color="green",
    annotation_text="Selected premium"
)

fig.add_vline(
    x=bias,
    line_dash="dash",
    line_color="#b03a2e"
)

fig.add_vline(
    x=benchmark_share,
    line_dash="dot",
    line_color="orange",
    annotation_text="Housing size benchmark"
)

fig.update_layout(
    xaxis_title="Assumed hidden bias (share of the estimate)",
    yaxis_title=r["unit"],
    template="plotly_white"
)

fig.update_xaxes(tickformat=".0%")

st.plotly_chart(fig)

# Limitations
st.header("Limitations")

st.write(
    "The results provide suggestive evidence only. "
    "Housing size, municipal differences, and other factors "
    "may affect assessed property values. "
    "Standard errors are clustered by school district boundary, "
    "but spatial correlation across different boundaries may still exist. "
    "The adjusted confidence interval assumes a fixed and known bias. "
    "The results apply to houses near the school district boundaries "
    "in this study, rather than all houses in Massachusetts. "
    "Assessed property values are not actual sale prices. "
    "Changing the reference property value changes the decision "
    "threshold, not the estimated RD effect."
)
