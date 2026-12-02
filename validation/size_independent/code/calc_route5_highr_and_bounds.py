import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import gamma as sp_gamma, erfc

# ==============================================================================
# Validated CMB Readability Engine (TE80, profiled, adjustable sigma_E!)
# ==============================================================================
rng = np.random.default_rng(20261201)
N_SHAPES = 200000
A_samp = rng.rayleigh(1.0, size=N_SHAPES)
th_samp = rng.uniform(-np.pi / 6.0, np.pi / 6.0, size=N_SHAPES)

A_grid = np.array([0.25, 0.5, 1.0, np.sqrt(2.0), 2.0])
u_obl = np.array([1.03375, 1.02985, 1.0271, 1.0266, 1.0289])
u_tri = np.array([1.02915, 1.02355, 1.0262, 1.02675, 1.02805])
u_pro = np.array([1.02365, 1.0261, 1.0287, 1.02945, 1.0304])

def interp_u_max(A, th):
    def interp_1d(y_arr):
        val = np.interp(A, A_grid, y_arr)
        low = A < A_grid[0]
        slope = (y_arr[1] - y_arr[0]) / (A_grid[1] - A_grid[0])
        val[low] = y_arr[0] + slope * (A[low] - A_grid[0])
        return val
    ym, y0, yp = interp_1d(u_obl), interp_1d(u_tri), interp_1d(u_pro)
    s = np.sin(3.0 * th)
    return y0 + 0.5 * (yp - ym) * s + 0.5 * (yp + ym - 2.0 * y0) * s**2

u_max_samp = interp_u_max(A_samp, th_samp)
u_min = 0.985
c_min_samp = np.minimum(np.cos(th_samp - np.pi/6.0),
                        np.minimum(np.cos(th_samp - 5.0*np.pi/6.0),
                                   np.cos(th_samp - 3.0*np.pi/2.0)))

def P_cond_exp_exact(alpha, sigma_E=0.1041):
    min_b = np.sqrt(2.0 / 3.0) * A_samp * sigma_E * c_min_samp
    y_c = np.log(u_min) - min_b
    y_u = np.log(u_max_samp) - min_b
    # Note: e^{-alpha y_c} - e^{-alpha y_u} = e^{-alpha y_c} * (1 - (u_min/u_max)^alpha)!
    # Wait: that means for pure exponential prior p(y) ~ e^{-alpha y},
    # P_cond = < e^{-alpha y_c} (1 - (u_min/u_max)^alpha) > / < e^{-alpha y_c} > !!
    # Notice it depends ONLY weakly on sigma_E through correlation of y_c and u_max!
    w = np.exp(-alpha * (y_c - np.min(y_c)))
    return np.sum(w * (1.0 - (u_min / u_max_samp)**alpha)) / np.sum(w)

# Constants
D = 29.92
A_s_obs = 2.10e-9
c_E = np.sqrt(12.0) * sp_gamma(0.25)**2 / (6.0 * np.sqrt(2.0 * np.pi))
tau0_H = np.sqrt(np.pi) * sp_gamma(0.75) / sp_gamma(0.25)
h_star = 6.1159966e-6
Heff_ref = 0.98949 * h_star
sqrt23 = np.sqrt(2.0 / 3.0)
V_end_star = 3.0 * h_star**2 * (1.0 - np.exp(-sqrt23 * 0.940))**2
rho_end_star = 1.5 * V_end_star
H_star_ref = 6.034e-6
k_star_dLSS = 1386.1

def N_star_instant(H_piv, rho_end):
    return 55.722 + np.log(H_piv / H_star_ref) - 0.25 * np.log(rho_end / rho_end_star)

def analyze_inflaton_family(name, f_fn, df_fn, d2f_fn, phi_init_guess, phi_hi=50.0, D_val=D, f_zm_val=0.30):
    # Find phi_end where eps_V = 1
    phi_end = brentq(lambda p: 0.5 * (df_fn(p) / f_fn(p))**2 - 1.0, 1e-4, phi_init_guess)
    # Iterate for instant-reheating N_*
    N_star = 55.7
    for _ in range(8):
        sol_sr = solve_ivp(lambda N, y: [df_fn(y[0]) / f_fn(y[0])], [0.0, N_star], [phi_end], rtol=1e-12, atol=1e-14)
        phi_star = sol_sr.y[0, -1]
        eps_s = 0.5 * (df_fn(phi_star) / f_fn(phi_star))**2
        eta_s = d2f_fn(phi_star) / f_fn(phi_star)
        V0 = 24.0 * np.pi**2 * A_s_obs * eps_s / f_fn(phi_star)
        H_piv = np.sqrt(V0 * f_fn(phi_star) / 3.0)
        rho_end = 1.5 * V0 * f_fn(phi_end)
        N_star = N_star_instant(H_piv, rho_end)

    n_s = 1.0 - 6.0 * eps_s + 2.0 * eta_s
    r_tens = 16.0 * eps_s

    # Now find phi_b where N_post = N_crit(d_LSS)!
    # Iterate because Lb depends slightly on V(phi_b):
    Lb = (D_val / (V0 * f_fn(phi_star)))**0.25
    for _ in range(6):
        N_crit = N_star + np.log(k_star_dLSS / (Lb * H_piv))
        sol_b = solve_ivp(lambda N, y: [df_fn(y[0]) / f_fn(y[0])], [0.0, N_crit], [phi_end], rtol=1e-12, atol=1e-14)
        phi_b = sol_b.y[0, -1]
        Vb = V0 * f_fn(phi_b)
        Lb = (D_val / Vb)**0.25

    Heff = np.sqrt(Vb / 3.0)
    X = Lb**3 * Heff
    eps_b = 0.5 * (df_fn(phi_b) / f_fn(phi_b))**2
    S_E = c_E * D_val**0.75 * Vb**(-0.25)
    # Exact local slope of p(N) = |dphi_b/dN| * exp(+2 S_E(phi_b)):
    # -d/dN [2 S_E + ln(dphi/dN)] = S_E * eps_b - d/dN ln(sqrt(2 eps_b))
    # Note d ln(sqrt(2 eps_b)) / dN = 2 eps_b - eta_b (small O(0.01))
    eta_b = d2f_fn(phi_b) / f_fn(phi_b)
    alpha_HH = S_E * eps_b - (2.0 * eps_b - eta_b)
    sig_N_floor = np.sqrt(tau0_H / (2.0 * eps_b * X))
    sig_E = 0.1041 * (Heff / Heff_ref)**0.25 * (D_val / D)**(-3.0 / 8.0)
    mu_b_GeV = 2.435e18 / Lb
    # Shift in critical top mass from r (paper prd_s09 line 23: 1e-3 <= r <= 1e-2 shifts m_t by +-0.067 GeV,
    # i.e. ~ +0.067 * log10(r / 0.0035) GeV)
    P_cond = P_cond_exp_exact(alpha_HH, sig_E)
    print(f"{name:30s} | n_s={n_s:.4f} r={r_tens:.4f} | N_c={N_crit:5.2f} Lb={Lb:5.1f} sigE={sig_E:.3f} | S_E={S_E:7.0f} eps_b={eps_b:.2e} | a_HH={alpha_HH:6.2f} sigN={sig_N_floor:.3f} | P_cond={P_cond*100:5.1f}%")
    return alpha_HH, P_cond, n_s, r_tens, sig_N_floor

print("=== 1. Route V-A: Monomial / Axion Monodromy V(phi) ~ phi^p ===")
for p in [0.2, 1.0/3.0, 0.4, 0.5, 2.0/3.0, 1.0]:
    f = lambda x, pp=p: x**pp
    df = lambda x, pp=p: pp * x**(pp - 1.0)
    d2f = lambda x, pp=p: pp * (pp - 1.0) * x**(pp - 2.0)
    analyze_inflaton_family(f"Monomial p={p:.3f}", f, df, d2f, 5.0)

print("\n=== 2. Route V-B: alpha-Attractors (E-model & T-model) ===")
for alpha_att in [1.0, 7.0/3.0, 5.0, 7.0, 9.0]:
    k = np.sqrt(2.0 / (3.0 * alpha_att))
    f = lambda x, kk=k: (1.0 - np.exp(-kk * x))**2
    df = lambda x, kk=k: 2.0 * kk * (1.0 - np.exp(-kk * x)) * np.exp(-kk * x)
    d2f = lambda x, kk=k: 2.0 * kk**2 * np.exp(-kk * x) * (2.0 * np.exp(-kk * x) - 1.0)
    analyze_inflaton_family(f"E-model alpha={alpha_att:.2f}", f, df, d2f, 10.0)

for alpha_att in [1.0, 7.0/3.0, 5.0, 7.0, 9.0]:
    k = 1.0 / np.sqrt(6.0 * alpha_att)
    f = lambda x, kk=k: np.tanh(kk * x)**2
    df = lambda x, kk=k: 2.0 * kk * np.tanh(kk * x) / np.cosh(kk * x)**2
    d2f = lambda x, kk=k: 2.0 * kk**2 * (1.0 - 2.0 * np.sinh(kk * x)**2) / np.cosh(kk * x)**4
    analyze_inflaton_family(f"T-model alpha={alpha_att:.2f}", f, df, d2f, 10.0)

print("\n=== 3. Route V-C: Steepening Starobinsky V = 3h^2 [(1-e^{-sqrt(2/3)phi})^2 + c_st * e^{+sqrt(2/3)phi}] ===")
# Note: in f(R) = R + R^2/(6m^2) - c_3 R^3, the leading correction on the plateau scales as +c_st * exp(+sqrt(2/3)*phi)!
for c_st in [0.0, 1e-6, 3e-6, 1e-5, 2e-5, 3e-5, 5e-5]:
    f = lambda x, cs=c_st: (1.0 - np.exp(-sqrt23 * x))**2 + cs * np.exp(sqrt23 * x)
    df = lambda x, cs=c_st: 2.0 * sqrt23 * (1.0 - np.exp(-sqrt23 * x)) * np.exp(-sqrt23 * x) + cs * sqrt23 * np.exp(sqrt23 * x)
    d2f = lambda x, cs=c_st: 2.0 * (2.0/3.0) * np.exp(-sqrt23 * x) * (2.0 * np.exp(-sqrt23 * x) - 1.0) + cs * (2.0/3.0) * np.exp(sqrt23 * x)
    analyze_inflaton_family(f"Star + c_st={c_st:.0e} e^(+k phi)", f, df, d2f, 5.0)

print("\n=== 4. Route V-D: Extra Light Dark Conformal Degrees of Freedom (varying D = C_eff) ===")
for mult in [1.0, 3.0, 10.0, 25.0]:
    f = lambda x: (1.0 - np.exp(-sqrt23 * x))**2
    df = lambda x: 2.0 * sqrt23 * (1.0 - np.exp(-sqrt23 * x)) * np.exp(-sqrt23 * x)
    d2f = lambda x: 2.0 * (2.0/3.0) * np.exp(-sqrt23 * x) * (2.0 * np.exp(-sqrt23 * x) - 1.0)
    analyze_inflaton_family(f"Starobinsky, D = {mult:.0f}x D_SM", f, df, d2f, 5.0, D_val=mult * D)

# ==============================================================================
# PART 5: Exact 2D WDW Shooting Solution with P_phi(L->0) = 0 (Dirichlet psi_0(phi)=1)
# ==============================================================================
print("\n=== 5. Exact 2D WDW Shooting (P_phi(0)=0 -> turning point L_b, phi_b) ===")
def V_star(phi):
    return 3.0 * h_star**2 * (1.0 - np.exp(-sqrt23 * phi))**2
def dV_star(phi):
    e = np.exp(-sqrt23 * phi)
    return 6.0 * h_star**2 * sqrt23 * (1.0 - e) * e

def shoot_from_zero(phi0):
    # Integrate OUTWARD from L = eps_L with P_phi(0) = 0:
    # Let u = L; dphi/dL = P_phi / (L^3 |H_E| L) ... better in tau_out (L growing from 0 to Lb)!
    # Note: 3 H_E^2 = 0.5 phi'^2 + D/L^4 - V(phi), with H_E > 0 (L growing),
    # phi'' + 3 H_E phi' - V'(phi) = 0 (Euclidean EOM is invariant under tau -> -tau!).
    # Wait: starting at L->0 with phi(0)=phi0, P_phi(0)=0:
    # As L->0, 3 (L'/L)^2 = D/L^4 => L(tau) = (4 D / 3)^(1/4) * tau^(1/2).
    # Then d/dtau (L^3 phi') = L^3 V'(phi0) => L^3 phi' = V'(phi0) * (4D/3)^(3/4) * (2/5) * tau^(5/2),
    # so phi'(tau) = (2/5) V'(phi0) tau, and phi(tau) = phi0 + (1/5) V'(phi0) tau^2!
    # CHECK THE SIGN! phi INCREASES slightly as L grows from 0 to L_b!
    # Start at tiny tau_i = 1e-4 / h_star:
    tau_i = 1e-4  # dimensionless h*tau
    a0 = (4.0 * D / (3.0 * h_star**2))**0.25  # L = a0 * sqrt(tau_dimless)
    Li = a0 * np.sqrt(tau_i)
    Hhi = 0.5 / tau_i  # H_E / h = (L'/L)/h = 1/(2 tau_dimless)
    dV0 = dV_star(phi0) / h_star**2
    phii = phi0 + 0.2 * dV0 * tau_i**2
    vi = 0.4 * dV0 * tau_i  # (dphi/dtau_dimless)

    def rhs(tau, y):
        L, Hh, phi, v, S_acc = y
        dL = Hh * L
        dHh = -0.5 * v**2 - (2.0 / 3.0) * D / (h_star**2 * L**4)
        dv = -3.0 * Hh * v + dV_star(phi) / h_star**2
        # Canonical action S_HJ = int (p_L dL + P_phi dphi) = int (-6 L L'^2 + L^3 phi'^2) dtau
        # Wait: moving outward (L growing), p_L dL = (-6 L L') dL = -6 L L'^2 dtau;
        # we want positive S_E = int (2 D/L - 2 L^3 V) dtau!
        dS = (2.0 * D / L - 2.0 * L**3 * V_star(phi)) / h_star
        return [dL, dHh, v, dv, dS]

    def hit_turn(tau, y):
        return y[1]  # Hh = 0!
    hit_turn.terminal = True
    hit_turn.direction = -1

    # Add tiny initial piece [0, tau_i] of S_acc: int_0^{tau_i} (2D / (a0 sqrt(tau))) dtau / h = 4 D sqrt(tau_i) / (a0 h)
    S_init = 4.0 * D * np.sqrt(tau_i) / (a0 * h_star)
    sol = solve_ivp(rhs, [tau_i, 2.0], [Li, Hhi, phii, vi, S_init],
                    events=hit_turn, rtol=1e-12, atol=1e-14)
    L_b, Hh_b, phi_b, v_b, S_2d = sol.y_events[0][0]
    P_b = L_b**3 * (h_star * v_b)
    S_1d = c_E * D**0.75 * V_star(phi_b)**(-0.25)
    return phi_b, L_b, P_b, S_1d, S_2d, S_2d - S_1d

for p0 in [4.9, 5.3, 5.579, 5.9, 6.3]:
    pb, Lb, Pb, S1, S2, dS = shoot_from_zero(p0)
    print(f"  phi(0)={p0:.4f} -> phi_b={pb:.6f} (dphi={pb-p0:+.2e}), P_phi(Lb)={Pb:+.4f}, S_1D={S1:.5f}, S_2D={S2:.5f}, dS={dS:+.5f}")
