import streamlit as st
import matplotlib.pyplot as plt
import numpy as np

from part_2 import get_potential_fig, time_evolution

st.sidebar.title("AMOC Box Model (Cessi, P., 1994)")
plot_choice = st.sidebar.selectbox(
    "Plot",
    ["Potential / Salinity", "Time evolution"]
)

st.sidebar.divider() 
st.sidebar.subheader("Parameters")

@st.fragment
def display_potential():
    F_bar = st.sidebar.slider("F̄ [m/yr]", min_value=0.0, max_value=5.0, value=2.93, step=0.01)
    fig = get_potential_fig(F_bar)
    
    st.pyplot(fig)

if plot_choice == "Potential / Salinity":
    display_potential()
    

if plot_choice == "Time evolution": 
    F_bar = st.sidebar.slider("F̄ [m/yr]", 0.0, 5.0, 3.25, 0.01)
    y0 = st.sidebar.number_input("Condition initiale y0", value=0.2, step=0.05)
    N = st.sidebar.number_input("Nombre de pas (N)", value=300000, step=50000)
    
    fig = time_evolution(F_bar=F_bar, y0=y0, N=int(N))
    st.pyplot(fig)