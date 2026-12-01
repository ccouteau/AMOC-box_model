import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from dataclasses import asdict
import pandas as pd

from part_2 import p, get_potential_fig, time_evolution, monte_carlo
year = 365.25*86400.0

#####  CHOOSING MODEL DESCRIPTION  #####

## Title with article hypertext link ##
st.sidebar.markdown(  # Copié collé de gemini #
    """
    <h2 style="margin-bottom: 0;">
        <a href="https://doi.org/10.1175/1520-0485(1994)024%3C1911:ASBMOS%3E2.0.CO;2" 
           target="_blank" 
           style="color: #1f77b4; text-decoration: none;">
           AMOC Box Model (Cessi, P., 1994)
        </a>
    </h2>
    """,
    unsafe_allow_html=True
)

st.sidebar.subheader("Model description")

## Choosing to plot the potential or the time volution ##
plot_choice = st.sidebar.selectbox(
    "Plot",
    ["Potential / Salinity", "Time evolution"]
)


## Choosing F̄ as constant or time-dependent for question 3 ##
if plot_choice == "Potential / Salinity":
    F_choice = "Constant (F̄)"

elif plot_choice == "Time evolution":
    F_choice = st.sidebar.selectbox(
        "F(t)",
        ["Constant (F̄)", "Sinusoidal (F̄ + A.sin(ωt))", "Linear (F̄ + αt)", "Exponential (F̄.eᵝᵗ)"]
    )

else:
    raise ValueError("String must be included in st.numberinput")

if F_choice == "Constant (F̄)":
    p.F_func = lambda t: p.F_constant(t)

elif F_choice == "Linear (F̄ + αt)":
    alpha_kyr = st.sidebar.number_input("α [m yr⁻¹ kyr⁻¹]", min_value=-0.2, max_value=0.2, value=0.002, step=0.0002, format="%.4f")
    alpha = alpha_kyr/(1000.0*(year)**2) # m/s²

    p.F_func = lambda t: p.F_linear(t, alpha)

elif F_choice == "Exponential (F̄.eᵝᵗ)":
    beta_kyr = st.sidebar.number_input("β [kyr⁻¹]", min_value=-2.0, max_value=2.0, value=0.005, step=0.001, format="%.4f")
    beta = beta_kyr/(1000.0*year) # 1/s
    p.F_func = lambda t: p.F_exponential(t, beta)

elif F_choice == "Sinusoidal (F̄ + A.sin(ωt))":
    A_yr = st.sidebar.number_input("A [m yr⁻¹]", min_value=0.5, max_value=6.0, value=1.5, step=0.2)
    T_kyr = st.sidebar.number_input("Period T [kyr] (try low like 0.05 kyr !)", min_value=0.01, max_value=150.0, value=10.0, step=2.0)
    
    omega = 2*np.pi/(T_kyr*1000.0*year) # rad/s
    A = A_yr/year
    p.F_func = lambda t: p.F_sinusoidal(t, A, omega)

else:
    raise ValueError("String must be included in st.numberinput")


st.sidebar.divider() 
st.sidebar.subheader("Parameters")

F_bar = st.sidebar.slider("F̄ [m/yr]", min_value=0.0, max_value=5.0, value=3.25, step=0.01)


#####  PLOTTING  #####

if plot_choice == "Potential / Salinity":
    fig = get_potential_fig(F_bar)
    st.pyplot(fig)
    

if plot_choice == "Time evolution": 
    dS0 = st.sidebar.number_input("Initial condition ΔS0", value=1.0, step=0.2)
    N = st.sidebar.number_input("Setps (N)", value=300000, step=50000)

    toggle_seed = st.toggle("Constant seed for Gaussian noise (useful for comparisons)", value = False)
    if toggle_seed : 
        seed = 67
    if not toggle_seed :
        seed = None

    fig = time_evolution(F_bar=F_bar, dS0=dS0, N=int(N), seed=seed)
    st.pyplot(fig)


    # Monte Carlo for mean time
    st.divider()
    st.subheader("Mean transition time (Monte-Carlo)")
    
    col1, col2 = st.columns([1, 2])
    with col1:
        n_runs = st.number_input("Monte-Carlo runs (N)", min_value=10, max_value=2000, value=500, step=50)
    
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
    constants = {k: v for k, v in asdict(p).items() if k not in ("F_bar", "F_func")}
    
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