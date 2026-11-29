import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from dataclasses import asdict
import pandas as pd

from part_2 import p, get_potential_fig, time_evolution, monte_carlo

st.sidebar.title("AMOC Box Model (Cessi, P., 1994)")
plot_choice = st.sidebar.selectbox(
    "Plot",
    ["Potential / Salinity", "Time evolution"]
)

st.sidebar.divider() 
st.sidebar.subheader("Parameters")

F_bar = st.sidebar.slider("F̄ [m/yr]", min_value=0.0, max_value=5.0, value=3.25, step=0.01)
    

if plot_choice == "Potential / Salinity":
    fig = get_potential_fig(F_bar)
    st.pyplot(fig)
    

if plot_choice == "Time evolution": 
    dS0 = st.sidebar.number_input("Initial condition dS0", value=1.0, step=0.2)
    N = st.sidebar.number_input("Setps (N)", value=300000, step=50000)

    fig = time_evolution(F_bar=F_bar, dS0=dS0, N=int(N))
    st.pyplot(fig)


    # Monte Carlo for mean time
    st.divider()
    st.subheader("Mean transition time (Monte Carlo)")
    
    col1, col2 = st.columns([1, 2])
    with col1:
        n_runs = st.number_input("Monte Carlo runs (N)", min_value=10, max_value=2000, value=500, step=50)
    
    with col2:
        st.write("") # just to align button
        st.write("")
        run_mc = st.button("Compute average transition time", use_container_width=True)

    if run_mc:
        with st.spinner(f"Running {int(n_runs)} simulations..."):
            try:
                mean_time = monte_carlo(F_bar=F_bar, N=int(n_runs), max_sim_lenght=int(N))
                st.success(f"**Mean waiting time :** {mean_time:,.1f} years")
            except Exception as e:
                st.error(f"Simulation failed: {e}")


@st.dialog("⚙️ Physical constants (can be edited but not advised)")
def constants_box():
    # getting every constants fgrom p exept f_bar
    constants = {k: v for k, v in asdict(p).items() if k != "F_bar"}
    
    df_params = pd.DataFrame( list(constants.items()), columns=["Constant", "Value"] ) # creating a dataframe with the constants to put on the table
    
    edited_df = st.data_editor(
        df_params,
        disabled=["Constant"],
        hide_index=True,
        use_container_width=True,
        height=450
    )
    
    # Updating p 
    if st.button("Apply", use_container_width=True):
        for _, row in edited_df.iterrows():
            setattr(p, row["Constant"], float(row["Value"]))
        st.rerun()

if st.sidebar.button("⚙️ Physical constants", use_container_width=True):
    constants_box()