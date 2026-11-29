import numpy as np 
from dataclasses import dataclass
import matplotlib.pyplot as plt 
from matplotlib.widgets import Slider

@dataclass
class Params:
    ## Physical/geometric constants ##
    alpha_S: float = 0.75e-3  # psu^(-1)   haline expansion coeff
    alpha_T: float = 0.17e-3  # °C^(-1)    thermal expansion coeff
    rho_0: float = 1029.0  # kg/m^3
    S_0: float = 35.0  # psu
    T_0: float = 5.0  # °C
    H: float = 4500.0  # m          ocean depth
    L: float = 825e4  # m          meridional scale
    delta_w: float = 3e5  # m          western boundary current width
    kappa_H: float = 1000.0  # m²/s       horizontal diffusion coeff
    t_r: float = 25.0 * 86400.0  # s          temperature relaxation timescale
    transport: float = 12e6  # m^3/s      advective transport
    theta: float = 20.0  # °C               prescribed temperature diff
    F_bar: float = 3.25 * 3.168874e-8  # m/s        mean freshwater flux (3.5 m/yr)

    # Derivated valued 
    @property
    def q(self) -> float:
      return self.transport / (self.alpha_T * self.theta) ** 2

    @property
    def V_vol(self) -> float:
      return self.L * self.delta_w * self.H

    @property
    def t_d(self) -> float:
      return self.L**2 / (self.kappa_H * np.pi**2)

    @property
    def t_a(self) -> float:
      return self.V_vol / self.transport

    @property
    def mu2(self) -> float:
      return self.t_d / self.t_a

    @property
    def P_bar(self) -> float:
      return (
          self.F_bar
          * self.alpha_S
          * self.S_0
          * self.t_d
          / (self.alpha_T * self.theta * self.H)
      )

    @property
    def sigma_F(self) -> float:
      return 3.0 * self.F_bar

    @property
    def sigma_P(self) -> float:
      return 3.0 * self.P_bar

    # ratios to switch bewteen adimentional and dimentional (t <-> t', y <-> ΔS and V(y) <-> V(ΔS))
    @property
    def t_d_years(self) -> float:
      return self.t_d / (365.25 * 86400.0)

    @property
    def scale_S(self) -> float:
      return (self.alpha_T * self.theta) / self.alpha_S  # Cessi eq. 2.5

    @property
    def scale_V(self) -> float:
      return (self.scale_S**2 / self.t_d_years)  # d(ΔS)/dt = (scale_S**2/td) * (-dy/dt') derivated from Cessi eqs. (2.5) and (4.3)  


###### PART 2 ######

p = Params()

def potential(y, p_bar, mu2): 
    return mu2*((y**4)/4 - 2*(y**3)/3 + (y**2)/2) + (y**2)/2 - p_bar*y  # Cessi eq. 2.9

# Checking equilibriums of V(y) by taking the real roots of its derivative 
def equilibriums(p_bar, mu2):
    coeffs = [mu2, -2*mu2, mu2 + 1, -p_bar]  # coeff vor dV/dy
    roots = np.roots(coeffs) 
    real_y = np.sort(roots[np.isclose(roots.imag, 0.0)].real)
    
    d2V = mu2 * (3*real_y**2 - 4*real_y + 1) + 1   # equation for d²V/dy² to check if the zero is a local min or max
    is_stable = d2V > 0

    return real_y, is_stable


############################    
## PLOTTING THE POTENTIAL ##    
############################     

#Setting up the plot
def set_plot():
    fig, ax = plt.subplots(figsize=(9, 6))
    plt.subplots_adjust(bottom=0.25)
    line, = ax.plot([], [], color="navy", lw=2, label=r"$V(\Delta S)$")
    pt_stable, = ax.plot([], [], "o", color="forestgreen", markersize=8, label="Stable equilibriums")
    pt_unstable, = ax.plot([], [], "o", color="crimson", markersize=8, label="Unstable equilibrium")

    ax.set_xlabel(r"Salinity Difference $\Delta S = S_1 - S_2$ [psu]")
    ax.set_ylabel(r"Potential $V(\Delta S)$ [$\mathrm{psu^2\,yr^{-1}}$]")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right")

    return fig, ax, line, pt_stable, pt_unstable

# Updating the plot when Fbar changes (with the slider defined next)
def update_plot(F_val_yr, mu2, fig, ax, line, pt_stable, pt_unstable):

    p.F_bar = F_val_yr / (365.25 * 86400.0)

    # Setting plot scale
    y_eqs, is_stable = equilibriums(p.P_bar, mu2)
    y_max = max(1.25 * y_eqs[-1], 1.2)
    y = np.linspace(0.0, y_max, 500)

    # Dimentional potential
    delta_S = p.scale_S * y
    V_dim = p.scale_V * potential(y, p.P_bar, mu2)

    delta_S_eqs = p.scale_S * y_eqs
    V_dim_eqs = p.scale_V * potential(y_eqs, p.P_bar, mu2)

    # Updating lines and dots
    line.set_data(delta_S, V_dim)
    pt_stable.set_data(delta_S_eqs[is_stable], V_dim_eqs[is_stable])
    pt_unstable.set_data(delta_S_eqs[~is_stable], V_dim_eqs[~is_stable])

    # Updating plot dimentions
    ax.set_xlim(0.0, p.scale_S * y_max)
    v_min, v_max = np.min(V_dim), np.max(V_dim)
    pad = 0.1 * (v_max - v_min)
    ax.set_ylim(v_min - pad, v_max + pad)

    ax.set_title(rf"Potential($\bar{{p}}$ = {p.P_bar:.2f}, $\mu$² = {p.mu2:.2f})")
    fig.canvas.draw_idle()

# Matplotlib slider
def set_slider(F_init, callback):
    ax_slider = plt.axes([0.18, 0.1, 0.65, 0.03])
    slider = Slider(
        ax=ax_slider,
        label=r"$\bar{F}$ [$\mathrm{m\,yr^{-1}}$]",
        valmin=0.0,
        valmax=5.0,
        valinit=F_init,
        valstep=0.01,
    )
    slider.on_changed(callback)
    return slider

# Plotting everything and defining slider callback
def plot_potential():
    F_init = 2.93 
    fig, ax, line, pt_stable, pt_unstable = set_plot()

    callback = lambda val: update_plot(val, p.mu2, fig, ax, line, pt_stable, pt_unstable)
    slider = set_slider(F_init, callback) # slider object needs to be attributed to a var even if not used

    update_plot(F_init, p.mu2, fig, ax, line, pt_stable, pt_unstable)
    plt.show()


#### This is just to be used in the main.py window ####
def get_potential_fig(F_val_yr=2.93):
    fig, ax, line, pt_stable, pt_unstable = set_plot()
    plt.subplots_adjust(bottom=0.15) 
    update_plot(F_val_yr, p.mu2, fig, ax, line, pt_stable, pt_unstable)
    return fig



##################################  
## TIME EVOLUTION OF THE SYSTEM ##
##################################



## Basic euler scheme that returns a fig to be plotted
def time_evolution(F_bar=3.25, dS0=1.0, dt=3.33e-3, N = 300000, seed=None):
    rng = np.random.default_rng(seed)

    p.F_bar = F_bar / (365.25 * 86400.0)
    y0 = dS0/p.scale_S

    time_adim = np.linspace(0, N*dt, N+1)
    y_values = np.zeros(N+1)
    y_values[0] = y0

    noise = rng.normal(0, p.sigma_P, size=N)

    
    for i in range(N):
        y = y_values[i]
        y_values[i+1] = y + dt*(-(1+p.mu2*(y-1)**2)*y + p.P_bar + noise[i] )
        
    fig, ax = plt.subplots(figsize=(9, 5))

    time = time_adim*p.t_d_years
    dS_values = y_values*p.scale_S

    ax.plot(time, dS_values, linewidth=0.7, color='firebrick')
    ax.set_xlabel("Time [yr]")
    ax.set_ylabel(r"Salinity difference $\Delta S$ [psu]")
    ax.set_title(fr"Graph of $\Delta S$ evolution with gaussian noise ($\bar{{p}}$ = {p.P_bar:.2f}, $\mu$² = {p.mu2:.2f})")
    ax.grid(True, linestyle="--", alpha=0.5)

    return fig



##################################  
## MEAN TIME OF TRANSITIONNING  ##
##################################

def time_of_transition(F_bar=3.25, dt=3.33e-3, N = 300000, seed=None):
    rng = np.random.default_rng(seed)

    p.F_bar = F_bar / (365.25 * 86400.0)

    eqs, is_stable = equilibriums(p.P_bar, p.mu2)
    if len(eqs) != 3 or not (is_stable[0] and is_stable[2]):
        raise RecursionError("Can't have quilibrium with theses values of F̄ and mu")

    y0 = eqs[0]  # we take the first equilibrium as a starting point
  

    time_adim = np.linspace(0, N*dt, N+1)
    y_values = np.zeros(N+1)
    y_values[0] = y0

    noise = rng.normal(0, p.sigma_P, size=N)
    
    for i in range(N):
        y = y_values[i]
        y_values[i+1] = y + dt * (-(1+p.mu2*(y-1)**2)*y + p.P_bar + noise[i])

        if y >= eqs[2] - (eqs[2] - eqs[1])/3 :   # for now i check if y went behind a certain point of the potential gap 
           return time_adim[i]*p.t_d_years
    
    raise RecursionError("Can't have quilibrium with theses values of F̄ and mu or this lenght of simulation")

    

def monte_carlo(F_bar=3.25, dt=3.33e-3, N = 100, max_sim_lenght = 300000):
   
    total_time = 0
    for i in range(N):
      time_i = time_of_transition(F_bar=F_bar, dt=dt, N=max_sim_lenght)
      total_time += time_i

    return total_time/N


if __name__ == "__main__":
    plot_potential()
    time_evolution()
    plt.show()
    print(monte_carlo(N = 500))