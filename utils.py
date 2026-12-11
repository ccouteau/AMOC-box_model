import numpy as np 
from dataclasses import dataclass
import matplotlib.pyplot as plt 
from matplotlib.widgets import Slider
from collections.abc import Callable

__all__ = [
    "p",
    "get_residual_fig",
    "find_critical_F",
    "get_potential_fig",
    "time_evolution",
    "new_monte_carlo",
    "theoretical_average",
]

@dataclass
class Params:
    ## Physical/geometric constants ##
    year: float = 365.25*86400.0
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
    F_bar: float = 3.25/year  # m/s        mean freshwater flux (3.25 m/yr)
    
    ## The next functions are for when Fbar depends on time
    F_func: Callable[[float], float] = None 

    def __post_init__(self):              # If no function is chose we keep Fbar as constant 
        if self.F_func is None :
            self.F_func = self.F_constant  

    def F_constant(self, t):
        return self.F_bar

    def F_linear(self, t, alpha):
        return self.F_bar + alpha*t

    def F_exponential(self, t, beta):
        return self.F_bar*np.exp(beta*t)

    def F_sinusoidal(self, t, A, omega):
        return self.F_bar + A*np.sin(omega*t)
    
    def P_func(self, t: float) -> float:
        return self.F_to_P * self.F_func(t)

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
    def P_bar(self) -> float:
      return self.F_bar*self.F_to_P

    @property
    def Q(self) -> float:
      return 1/self.t_d + (self.q/self.V_vol) * self.drho**2

    @property
    def delta_T(self) -> float:
        return self.theta / (1 + self.t_r * self.Q)

    @property
    def delta_S(self) -> float:
        return self.F_bar * self.S_0 / (self.H * self.Q)

    @property
    def residual(self) -> float: 
        return self.drho - (self.alpha_S * self.delta_S
                            - self.alpha_T * self.delta_T)

    @property
    def mu2(self) -> float:
      return self.t_d / self.t_a

    @property
    def F_to_P(self):
       return(
          self.alpha_S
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
      return self.t_d / self.year

    @property
    def scale_S(self) -> float:
      return (self.alpha_T * self.theta) / self.alpha_S  # Cessi eq. 2.5

    @property
    def scale_V(self) -> float:
      return (self.scale_S**2 / self.t_d_years)  # d(ΔS)/dt = (scale_S**2/td) * (-dy/dt') derivated from Cessi eqs. (2.5) and (4.3)  


p = Params()


# --------------------------------------------------
# PART 1: F(t) CONSTANT
# --------------------------------------------------


# 1] Plot for F = 3.25 and F = 2.3 m/year


def get_residual_fig(F_val_yr=3.25):
    """ Plot residual R(Δρ) for a given F [m yr⁻¹] and return the figure."""

    scale_rho = p.alpha_T * p.theta

    # Range of Δrho
    x = np.linspace(-3 * scale_rho,
                    3 * scale_rho, 5000)

    # Set the freshwater forcing
    p.F_bar = F_val_yr / p.year

    # Calculate the residual
    p.drho = x
    R = p.residual

    # Detect the intersections with the x-axis
    indices = np.where(R[:-1] * R[1:] < 0)[0]

    # Create the plot
    fig, ax = plt.subplots()
    ax.grid(linestyle="--", alpha=0.5)
    ax.axhline(0, linestyle="--", color="k")
    ax.plot(x, R)

    ax.set_xlim(-1.2 * scale_rho, 0.7 * scale_rho)
    ax.set_ylim(-0.5 * scale_rho, 0.5 * scale_rho)

    ax.set_xlabel("Δρ = ρ/ρ₀ - 1 [-]")
    ax.set_ylabel("R(Δρ)")
    ax.set_title(f"Residual of Δρ for F = {F_val_yr} [m yr⁻¹]")
    
    # Label the intersections
    for n, i in enumerate(indices):
        ax.annotate(
            f"E{n+1}",
            (x[i], 0),
            xytext=(5, 10),
            textcoords="offset points",
            color="red"
        )

    return fig


def find_critical_F():
    """ Finding the critical values of F and returning the log lines."""
   
    # Range of Δrho
    x = np.linspace(-3 * p.alpha_T * p.theta,
                    3 * p.alpha_T * p.theta, 5000)
    F_values = np.arange(0.1, 5.01, 0.01)

    previous_count = None
    previous_F = None
    messages = []

    for F in F_values:
        p.F_bar = F / p.year
        p.drho = x
        R = p.residual

        # Count the intersections with the x-axis
        indices = np.where(R[:-1] * R[1:] < 0)[0]
        number_roots = len(indices)

        if number_roots != previous_count:
            if previous_count is None:
                messages.append(f"**F = {F:.2f} [m yr⁻¹]:** {number_roots} intersection(s)")
            else:
                messages.append(
                    f"**Between F = {previous_F:.2f} and F = {F:.2f} [m yr⁻¹]:** "
                    f"change from {previous_count} to {number_roots} intersection(s)"
                )

        previous_count = number_roots
        previous_F = F

    return messages


def run_part1():
    """ Executes Part 1 locally: plots residual figures and prints critical F values."""
    for F in [3.25, 2.3]:
        get_residual_fig(F)
    plt.show()

    print("\nSearching for critical values:")
    for msg in find_critical_F():
        print(msg)

# 3] This part is done with part 2 exercice 2 by setting the noise to 0


# ---------------------------------------------------------------------------------
# PART 2: F(t) = F̄ + F'(t) where F' is a stochastic forcing described by a gaussian 
# --------------------------------------------------------------------------------- 

def potential(y, p_bar, mu2): 
    return mu2*((y**4)/4 - 2*(y**3)/3 + (y**2)/2) + (y**2)/2 - p_bar*y  # Cessi eq. 2.9

def d2_potential(y, mu2):
  """Second deriavtive of the potential V_yy(y)."""
  return mu2 * (3.0 * y**2 - 4.0 * y + 1.0) + 1.0

def equilibriums(p_bar, mu2):
    """Returns equilibriums of V(y) in adimentional unit (y) """
    coeffs = [mu2, -2*mu2, mu2 + 1, -p_bar]  # coeff vor dV/dy
    roots = np.roots(coeffs) 
    real_y = np.sort(roots[np.isclose(roots.imag, 0.0)].real)
    
    d2V = mu2 * (3*real_y**2 - 4*real_y + 1) + 1   # equation for d²V/dy² to check if the zero is a local min or max
    is_stable = d2V > 0

    return real_y, is_stable
 

# 1] Plotting the potential

def set_plot():
    """ Generates the plot for local execution """
    fig, ax = plt.subplots(figsize=(9, 6))
    plt.subplots_adjust(bottom=0.25)
    line, = ax.plot([], [], color="navy", lw=2, label="V(ΔS)")
    pt_stable, = ax.plot([], [], "o", color="forestgreen", markersize=8, label="Stable equilibria")
    pt_unstable, = ax.plot([], [], "o", color="crimson", markersize=8, label="Unstable equilibrium")

    ax.set_xlabel("Salinity Difference ΔS = S₁ - S₂ [psu]")
    ax.set_ylabel("Potential V(ΔS) [psu² yr⁻¹]")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right")

    return fig, ax, line, pt_stable, pt_unstable


def update_plot(F_val_yr, mu2, fig, ax, line, pt_stable, pt_unstable):
    """ Updating the plot for a new F_bar value """
    p.F_bar = F_val_yr / p.year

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

    ax.set_title(f"Potential V(ΔS) for F̄ = {p.F_bar*p.year:.2f} (p̄ = {p.P_bar:.2f}, μ² = {p.mu2:.2f})")
    fig.canvas.draw_idle()


def set_slider(F_init, callback):
    """ Setting the matplotlib slider for local execution"""
    ax_slider = plt.axes([0.18, 0.1, 0.65, 0.03])
    slider = Slider(
        ax=ax_slider,
        label="F̄ [m yr⁻¹]",
        valmin=0.0,
        valmax=5.0,
        valinit=F_init,
        valstep=0.01,
    )
    slider.on_changed(callback)
    return slider


def plot_potential():
    """ Plotting the potential for local execution"""
    F_init = 2.93 
    fig, ax, line, pt_stable, pt_unstable = set_plot()

    callback = lambda val: update_plot(val, p.mu2, fig, ax, line, pt_stable, pt_unstable)
    slider = set_slider(F_init, callback) # slider object needs to be attributed to a var even if not used

    update_plot(F_init, p.mu2, fig, ax, line, pt_stable, pt_unstable)
    plt.show()


def get_potential_fig(F_val_yr=2.93):
    """ Returns the potential figure to display with streamlit """
    fig, ax, line, pt_stable, pt_unstable = set_plot()
    plt.subplots_adjust(bottom=0.15) 
    update_plot(F_val_yr, p.mu2, fig, ax, line, pt_stable, pt_unstable)
    return fig



# 2] Time volution of the system

# 2.1) Plotting 

def time_evolution(F_bar=3.25, dS0=1.0, dt=3.33e-3, N = 300000, noise = True, seed=None):
    """ Basic euler scheme that returns a fig to be plotted """
    rng = np.random.default_rng(seed)

    p.F_bar = F_bar / (p.year)
    y0 = dS0/p.scale_S

    time_adim = np.linspace(0, N*dt, N+1)
    y_values = np.zeros(N+1)
    y_values[0] = y0

    if noise:
        noise_array = rng.normal(0, p.sigma_P, size=N)
        noise_text = rf"under stochastic forcing $\sigma_F$ = 3$\bar{{F}}$ "
    if not noise:
        noise_array = np.zeros(N+1)
        noise_text = ""
    
    for i in range(N):
        t_sec = time_adim[i]*p.t_d
        P_t = p.P_func(t_sec)           # This is for the bonus, letting P_bar be dependent of time

        y = y_values[i]
        y_values[i+1] = y + dt*(-(1+p.mu2*(y-1)**2)*y + P_t + noise_array[i] )
        
    fig, ax = plt.subplots(figsize=(9, 5))

    time = time_adim*p.t_d_years 
    dS_values = y_values*p.scale_S

    eqs, is_stable = equilibriums(p.P_bar, p.mu2)

    dS_eqs = eqs*p.scale_S
    ax.hlines(y=dS_eqs[is_stable], xmin=0, xmax=time[-1], linestyles="--", colors="forestgreen", alpha = 0.7, label="Stable equilibria")
    ax.hlines(y=dS_eqs[~is_stable], xmin=0, xmax=time[-1], linestyles="--", colors="crimson", alpha = 0.7, label="Unstable equilibria")
    ax.grid(True, linestyle="--", alpha=0.5)
    
    ax.plot(time, dS_values, linewidth=0.7, color='firebrick')
    ax.set_xlabel("Time [yr]")
    ax.set_ylabel("Salinity difference ΔS [psu]")
    ax.set_title(rf"Time evolution of ΔS {noise_text} ($\bar{{F}}$ = {p.F_bar*p.year:.2f} [m yr⁻¹], p̄ = {p.P_bar:.2f}, μ² = {p.mu2:.2f})")
    ax.legend(loc="best")

    return fig


# 2.2) Calculating mean transitionning time with Monte-Carlo approach

def time_of_transition(F_bar=3.25, dt=3.33e-3, N = 300000, seed=None):
    """ Simulate until there is a phase transition and returns the time it took"""
    rng = np.random.default_rng(seed)
    p.F_bar = F_bar / (p.year)

    eqs, is_stable = equilibriums(p.P_bar, p.mu2)
    if len(eqs) != 3 or not (is_stable[0] and is_stable[2]):
        raise ValueError("The system does not have two stable equilibria for these parameters.")

    y0 = eqs[0]  # we take the first equilibrium as a starting point
  

    time_adim = np.linspace(0, N*dt, N+1)
    y_values = np.zeros(N+1)
    y_values[0] = y0

    noise = rng.normal(0, p.sigma_P, size=N)
    
    for i in range(N):
        t_sec = time_adim[i]*p.t_d
        P_t = p.P_func(t_sec)

        y = y_values[i]
        y_values[i+1] = y + dt * (-(1+p.mu2*(y-1)**2)*y + P_t + noise[i])

        if y >= eqs[2] - (eqs[2] - eqs[1])/3 :   # for now i check if y went behind a certain point of the potential gap 
           return time_adim[i]*p.t_d_years
    
    return np.nan

def monte_carlo(F_bar=3.25, dt=3.33e-3, N = 100, max_sim_lenght = 300000):
    """ Runs N simulations for the time of transition and returns the mean transitionning time """
    total_time = 0
    n_trans = 0
    for i in range(N):
      time_i = time_of_transition(F_bar=F_bar, dt=dt, N=max_sim_lenght, seed=None)
      if np.isfinite(time_i):
        total_time += time_i
        n_trans += 1
    
    mean_time = total_time / n_trans if n_trans > 0 else np.nan
    return mean_time , n_trans


def new_monte_carlo(F_bar=3.25, dt=3.33e-3, N = 100, max_sim_lenght = 300000, seed=None):
    """ Runs N simulations for the time of transition and returns the mean transitionning time""" # but more efficient since it was takig a longg time
    rng = np.random.default_rng(seed)
    p.F_bar = F_bar / (p.year)

    eqs, is_stable = equilibriums(p.P_bar, p.mu2)
    if len(eqs) != 3 or not (is_stable[0] and is_stable[2]):
        raise ValueError("The system does not have two stable equilibria for these parameters.")
    
    # we dont want to call @property each time
    mu2 = p.mu2
    sigma_P = p.sigma_P
    t_d = p.t_d
    t_d_years = p.t_d_years
    P_func = p.P_func
    threshold = eqs[2] - (eqs[2] - eqs[1]) / 3.0

    y = np.full(N, eqs[0], dtype = np.float64)  # we deal with all simulation at the same time in an array
    active_indices = np.arange(N)

    steps = [] #list of number of steps for each simulation 

    for i in range(max_sim_lenght):
        n_active = len(active_indices)
        if n_active == 0:
            break
        noise = rng.normal(0, p.sigma_P, n_active) # only generate the noise that we use

        t_sec = i*dt*t_d
        P_t = P_func(t_sec)

        y_act = y[active_indices]
        y_act += dt*(-(1 + mu2*(y_act - 1)**2) * y_act + P_t + noise)
        y[active_indices] = y_act

        crossed = y_act >= threshold
        if np.any(crossed):
            n_crossed = np.sum(crossed)
            steps.extend([i]*n_crossed)   # we ad thecurrent step, n_crossed times
            active_indices = active_indices[~crossed]
    n_trans = len(steps)
    mean_time = np.mean(steps)*dt*t_d_years

    if n_trans == 0:
       return np.nan, 0
    
    return mean_time, n_trans

def theoretical_average(F_bar=3.25, dt=3.33e-3):
    p.F_bar = F_bar/p.year

    eqs, is_stable = equilibriums(p.P_bar, p.mu2)
    if len(eqs) != 3 :
        raise ValueError("System is not bistable for these parameters")

    y_a, y_b = eqs[0], eqs[1]

    V_a = potential(y_a, p.P_bar, p.mu2)
    V_b = potential(y_b, p.P_bar, p.mu2)
    V_yy_a = d2_potential(y_a, p.mu2)
    V_yy_b = d2_potential(y_b, p.mu2)

    D = 0.5 * (p.sigma_P**2) * dt   # (Cessi eq. 4.5)

    t_adim = (2 * np.pi / np.sqrt(-V_yy_a * V_yy_b) * np.exp((V_b - V_a) / D)) 
    return t_adim*p.t_d_years, D, V_b-V_a

if __name__ == "__main__":
    run_part1()
    plot_potential()
    time_evolution()
    plt.show()
    
    #print(monte_carlo(N = 500))