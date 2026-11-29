import streamlit as st
import matplotlib.pyplot as plt
import numpy as np

from part_2 import p, get_potential_fig, time_evolution

st.sidebar.title("AMOC Box Model (Cessi, P., 1994)")
plot_choice = st.sidebar.selectbox(
    "Plot",
    ["Potential / Salinity", "Time evolution"]
)

st.sidebar.divider() 
st.sidebar.subheader("Parameters")

F_bar = st.sidebar.slider("F̄ [m/yr]", min_value=0.0, max_value=5.0, value=2.93, step=0.01)
    

if plot_choice == "Potential / Salinity":
    fig = get_potential_fig(F_bar)
    st.pyplot(fig)
    

if plot_choice == "Time evolution": 
    dS0 = st.sidebar.number_input("Initial condition dS0", value=1.0, step=0.2)
    N = st.sidebar.number_input("Setps (N)", value=300000, step=50000)

    fig = time_evolution(F_bar=F_bar, dS0=dS0, N=int(N))
    st.pyplot(fig)

with st.sidebar.expander("Physical constants"):
    p.H = st.number_input("Ocean deepness H [m]", value=4500.0, step=None)
    p.L = st.number_input("Meridional scale L [m]", value=825e4, format="%.2e", step=None)
    p.delta_w = st.number_input("Western current width δ_w [m]", value=3e5, format="%.2e", step=None)
    p.kappa_H = st.number_input("Horizontal diffusion κ_H [m²/s]", value=1000.0, step=None)
    p.transport = st.number_input("Advective transport [m³/s]", value=12e6, format="%.2e")
    p.theta = st.number_input("Prescribed temp. value. θ [°C]", value=20.0, step=None)
    p.alpha_S = st.number_input("Haline expension α_S [psu⁻¹]", value=0.75e-3, format="%.2e", step=None)
    p.alpha_T = st.number_input("Thermal expension α_T [°C⁻¹]", value=0.17e-3, format="%.2e", step=None)
    p.S_0 = st.number_input("Reference salinity. S_0 [psu]", value=35.0, step=None)