import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import gamma as sp_gamma, kv
from scipy.optimize import minimize_scalar, brentq

# ==============================================================================
# PART 0: Validated CMB Shape-Marginalized Readability Module (TE80, profiled)
# ==============================================================================
rng = np.random.default_rng(20261201)
N_SHAPES = 200000
A_samp = rng.rayleigh(1.0, size=N_SHAPES)
th_samp = rng.uniform(-np.pi / 6.0, np.pi / 6.0, size=N_SHAPES)

# Table tab:rA-edges midpoints for A in [0.25, 0.5, 1, sqrt(2), 2], theta in [-pi/6, 0, pi/6]
A_grid = np.array([0.25, 0.5, 1.0, np.sqrt(2.0), 2.0])
u_obl = np.array([1.03375, 1.02985, 1.0271, 1.0266, 1.0289])
u_tri = np.array([1.02915, 1.02355, 1.0262, 1.02675, 1.02805])
u_pro = np.array([1.02365, 1.0261, 1.0287, 1.02945, 1.0304])

def interp_u_max(A, th):
    # Piecewise linear in A, linear extrap below 0.25, constant above 2.0
    def interp_1d(y_arr):
        val = np.interp(A, A_grid, y_arr)
        low = A < A_grid[0]
        slope = (y_arr[1] - y_arr[0]) / (A_grid[1] - A_grid[0])
        val[low] = y_arr[0] + slope * (A[low] - A_grid[0])
        return val
    ym = interp_1d(u_obl)  # sin(3*th) = -1
    y0 = interp_1d(u_tri)  # sin(3*th) = 0
    yp = interp_1d(u_pro)  # sin(3*th) = +1
    s = np.sin(3.0 * th)
    # Quadratic in s through (-1, ym), (0, y0), (+1, yp)
    return y0 + 0.5 * (yp - ym) * s + 0.5 * (yp + ym - 2.0 * y0) * s**2

u_max_samp = interp_u_max(A_samp, th_samp)
u_min = 0.985

def min_beta_ii(A, th, sigma_E=0.1041):
    # theta_i = 30, 150, 270 deg
    c1 = np.cos(th - np.pi / 6.0)
    c2 = np.cos(th - 5.0 * np.pi / 6.0)
    c3 = np.cos(th - 3.0 * np.pi / 2.0)
    return np.sqrt(2.0 / 3.0) * A * sigma_E * np.minimum(c1, np.minimum(c2, c3))

min_b_samp = min_beta_ii(A_samp, th_samp, 0.1041)
# For a given y = ln(L0 / d_LSS):
#   circle-free iff y + min_b >= ln(u_min)  <=>  y >= y_c_samp
#   readable iff y_c_samp <= y <= y_u_samp
y_c_samp = np.log(u_min) - min_b_samp
y_u_samp = np.log(u_max_samp) - min_b_samp

# Precompute P_joint(y) and P_nocirc(y) on a fine grid for fast convolution
y_grid = np.linspace(-0.2, 2.0, 2201)
P_nocirc_grid = np.array([np.mean(y >= y_c_samp) for y in y_grid])
P_joint_grid = np.array([np.mean((y >= y_c_samp) & (y <= y_u_samp)) for y in y_grid])

# Validate against report_c17 Table tab:rA-variants
idx_max = np.argmax(P_joint_grid)
meas_int = np.trapezoid(P_joint_grid, y_grid)
print("=== 0. CMB Readability Module Validation (TE80, sigma_E=0.1041) ===")
print(f"  Peak P_joint = {P_joint_grid[idx_max]:.4f} at L0/dLSS = {np.exp(y_grid[idx_max]):.4f} (paper: 0.344 at 1.075)")
print(f"  Integrated measure = {meas_int:.5f} (paper: 0.0422)")

def P_cond_exp(alpha):
    # Prior p(y) ~ exp(-alpha * y)
    # Exact analytical shape average!
    # int_{y_c}^{y_u} e^{-alpha y} dy = (e^{-alpha y_c} - e^{-alpha y_u}) / alpha
    # int_{y_c}^{inf} e^{-alpha y} dy = e^{-alpha y_c} / alpha
    num = np.mean(np.exp(-alpha * y_c_samp) - np.exp(-alpha * y_u_samp))
    den = np.mean(np.exp(-alpha * y_c_samp))
    return num / den

def P_cond_gauss(mu_y, sig_y):
    # Integrate over y using grid + tail
    from scipy.special import erfc
    # Exact shape-by-shape integral for Gaussian y ~ N(mu_y, sig_y^2):
    # P(y > y_c) = 0.5 * erfc((y_c - mu_y) / (sqrt(2)*sig_y))
    # P(y_c < y < y_u) = 0.5 * (erfc((y_c - mu_y)/(sqrt(2)*sig_y)) - erfc((y_u - mu_y)/(sqrt(2)*sig_y)))
    inv_s = 1.0 / (np.sqrt(2.0) * sig_y)
    p_nc = 0.5 * erfc((y_c_samp - mu_y) * inv_s)
    p_j = p_nc - 0.5 * erfc((y_u_samp - mu_y) * inv_s)
    return np.mean(p_j), np.mean(p_nc), np.mean(p_j) / np.mean(p_nc)

alpha_half = brentq(lambda a: P_cond_exp(a) - 0.5, 1.0, 50.0)
pj_g, pnc_g, pc_g = P_cond_gauss(np.log(1.13), 0.95)
print(f"  alpha for P_cond=0.50: {alpha_half:.2f} (paper: 17.6)")
print(f"  P_cond(alpha=1.793) = {P_cond_exp(1.793)*100:.2f}% (paper: ~6.1% at l<=30, ~7.3% at l<=80)")
print(f"  Gauss(mu=ln(1.13), sig=0.95): P_joint={pj_g*100:.2f}%, P_cond={pc_g*100:.2f}% (paper: 3.3%)")

# ==============================================================================
# PART 1: 2-Loop Standard Model RG Running (calibrated to paper at mu_b)
# ==============================================================================
# Paper values: M_h = 125.13 GeV, alpha_s(M_Z) = 0.1180, m_t = 172.60 GeV
# At mu_b = 3.37e15 GeV: g3 ~ 0.54, g2 ~ 0.53, gY ~ 0.44, lambda = -0.0098
# Standard 2-loop SM beta functions (Machacek-Vaughn / Buttazzo et al. 2013):
# Conventions: g1 = sqrt(5/3) gY (GUT norm) or keep gY directly! Let's use gY directly (SM norm).

def sm_rge(t, y):
    # t = ln(mu / M_t), y = [gY, g2, g3, yt, lam]
    gY, g2, g3, yt, lam = y
    k1 = 1.0 / (16.0 * np.pi**2)
    k2 = k1**2

    # 1-loop betas
    b1_gY = (41.0 / 6.0) * gY**3
    b1_g2 = (-19.0 / 6.0) * g2**3
    b1_g3 = -7.0 * g3**3
    b1_yt = yt * (4.5 * yt**2 - 8.0 * g3**2 - 2.25 * g2**2 - (17.0 / 12.0) * gY**2)
    b1_lam = (24.0 * lam**2 - 3.0 * lam * (gY**2 + 3.0 * g2**2 - 4.0 * yt**2)
              + (3.0 / 8.0) * (gY**4 + 2.0 * gY**2 * g2**2 + 3.0 * g2**4) - 6.0 * yt**4)

    # 2-loop betas (Buttazzo et al. 2013 Appendix A, SM normalization for gY)
    b2_gY = gY**3 * ((199.0 / 18.0) * gY**2 + (9.0 / 2.0) * g2**2 + (44.0 / 3.0) * g3**2 - (17.0 / 6.0) * yt**2)
    b2_g2 = g2**3 * ((3.0 / 2.0) * gY**2 + (35.0 / 6.0) * g2**2 + 12.0 * g3**2 - (3.0 / 2.0) * yt**2)
    b2_g3 = g3**3 * ((11.0 / 6.0) * gY**2 + (9.0 / 2.0) * g2**2 - 26.0 * g3**2 - 2.0 * yt**2)
    b2_yt = yt * (-12.0 * yt**4 + yt**2 * (36.0 * g3**2 + (225.0 / 16.0) * g2**2 + (131.0 / 16.0) * gY**2 - 12.0 * lam)
                  + 6.0 * lam**2 - 108.0 * g3**4 - (23.0 / 4.0) * g2**4 + (1187.0 / 216.0) * gY**4
                  + 9.0 * g3**2 * g2**2 + (19.0 / 9.0) * g3**2 * gY**2 - (3.0 / 4.0) * g2**2 * gY**2)
    b2_lam = (-312.0 * lam**3 + 36.0 * lam**2 * (gY**2 + 3.0 * g2**2 - 4.0 * yt**2)
              + lam * ((629.0 / 24.0) * gY**4 + (39.0 / 4.0) * gY**2 * g2**2 - (73.0 / 8.0) * g2**4
                       + 80.0 * g3**2 * yt**2 + (45.0 / 2.0) * g2**2 * yt**2 + (85.0 / 6.0) * gY**2 * yt**2 - 3.0 * yt**4)
              + 30.0 * yt**6 - 32.0 * g3**2 * yt**4 - (8.0 / 3.0) * gY**2 * yt**4
              - (9.0 / 4.0) * g2**4 * yt**2 + (21.0 / 2.0) * g2**2 * gY**2 * yt**2 - (19.0 / 4.0) * gY**4 * yt**2
              - (379.0 / 48.0) * gY**6 - (559.0 / 48.0) * gY**4 * g2**2 - (289.0 / 48.0) * gY**2 * g2**4 + (305.0 / 16.0) * g2**6)

    return [k1 * b1_gY + k2 * b2_gY,
            k1 * b1_g2 + k2 * b2_g2,
            k1 * b1_g3 + k2 * b2_g3,
            k1 * b1_yt + k2 * b2_yt,
            k1 * b1_lam + k2 * b2_lam]

# Buttazzo et al. (2013) NNLO boundary conditions at mu = M_t = 173.1 GeV, adjusted to
# m_t = 172.60 GeV, M_h = 125.13 GeV, alpha_s(M_Z) = 0.1180:
# Using Buttazzo et al. eqs (45)-(49):
mt_ref = 172.60
Mh_ref = 125.13
als_ref = 0.1180
def get_sm_bc(mt=172.60, Mh=125.13, als=0.1180):
    gY0 = 0.35761 + 0.00011 * (mt - 173.10)
    g20 = 0.64822 + 0.00004 * (mt - 173.10)
    g30 = 1.1666 + 0.00314 * (als - 0.1184) / 0.0007 - 0.00046 * (mt - 173.10)
    yt0 = 0.93558 + 0.00550 * (mt - 173.10) - 0.00042 * (als - 0.1184) / 0.0007
    lam0 = 0.12604 + 0.00206 * (Mh - 125.15) - 0.00004 * (mt - 173.10)
    return [gY0, g20, g30, yt0, lam0]

t_max = np.log(1e35 / mt_ref)
sol_rg = solve_ivp(sm_rge, [0.0, t_max], get_sm_bc(), dense_output=True, rtol=1e-11, atol=1e-13)

mu_b_GeV = 2.435e18 / 722.39
y_mub = sol_rg.sol(np.log(mu_b_GeV / mt_ref))
print("\n=== 1. SM 2-Loop RG Check at mu_b = 3.37e15 GeV ===")
print(f"  gY={y_mub[0]:.4f} (paper ~0.44), g2={y_mub[1]:.4f} (paper ~0.53), g3={y_mub[2]:.4f} (paper ~0.54)")
print(f"  yt={y_mub[3]:.4f}, lam={y_mub[4]:.5f} (paper: -0.0098)")
# Adjust yt0 tiny bit if needed to match paper's exact 3-loop lam(mu_b) = -0.0098
def lam_at_mub(dyt):
    bc = get_sm_bc()
    bc[3] += dyt
    s = solve_ivp(sm_rge, [0.0, np.log(mu_b_GeV / mt_ref)], bc, rtol=1e-11, atol=1e-13)
    return s.y[4, -1] + 0.0098
dyt_cal = brentq(lam_at_mub, -0.02, 0.02)
bc_cal = get_sm_bc()
bc_cal[3] += dyt_cal
sol_rg = solve_ivp(sm_rge, [0.0, t_max], bc_cal, dense_output=True, rtol=1e-11, atol=1e-13)
print(f"  Calibrated to 3-loop lam(mu_b)=-0.0098 (dyt={dyt_cal:+.5f}):")
for exp_mu in [15, 15.528, 16, 16.5, 17, 17.5, 18, 19, 20, 25]:
    mu = 10.0**exp_mu
    gY, g2, g3, yt, lam = sol_rg.sol(np.log(mu / mt_ref))
    print(f"    log10(mu/GeV)={exp_mu:6.3f}: gY={gY:.4f}, g2={g2:.4f}, g3={g3:.4f}, yt={yt:.4f}, lam={lam:+.5f}")

# ==============================================================================
# PART 2: Route III-A -- Pure SM in Jordan-Frame Starobinsky R + R^2 Gravity!
# ==============================================================================
print("\n=== 2. Route III-A: Pure SM in Jordan-Frame Starobinsky R + R^2 ===")
# Physical scale in Jordan frame: mu_J(phi) = Omega(phi) / L_E = exp(phi / sqrt(6)) / L_E
# Zero-mode energy: Q(mu_J) = eps3 * g3^{2/3} + eps2 * g2^{2/3} + Q_Higgs_Y(g2, gY)
# From prd_s04: eps3 = 12.587, eps2 = 4.1167; at mu_b:
#   eps3*g3^{2/3} + eps2*g2^{2/3} = 12.587*(0.538)^{2/3} + 4.1167*(0.528)^{2/3} = 8.33 + 2.69 = 11.02
#   Total Q(mu_b) = 12.82 (0.30 * 42.74), so Higgs+U(1)_Y adds ~1.80, scaling roughly as g2^{2/3} & gY^{2/3}!
#   Specifically, from prd_s04 line 89: "together with hypercharge it raises the SU(2) energy by ~4x
#   what a decoupled quartic oscillator would contribute" -> Higgs confinement scales as (g2^2 + gY^2)^{1/3}!
eps3 = 12.587
eps2 = 4.1167
C_free = 25.515285 * 1.6750738  # = 42.7400
gY_b, g2_b, g3_b, yt_b, lam_b = sol_rg.sol(np.log(mu_b_GeV / mt_ref))
Q_pure_b = eps3 * g3_b**(2.0 / 3.0) + eps2 * g2_b**(2.0 / 3.0)
Q_HY_b = 0.30 * C_free - Q_pure_b
c_HY = Q_HY_b / (3.0 * g2_b**2 + gY_b**2)**(1.0 / 3.0)

def C_eff_SM(mu_GeV, include_2loop_cas=False):
    t = np.log(mu_GeV / mt_ref)
    gY, g2, g3, yt, lam = sol_rg.sol(t)
    Q = eps3 * g3**(2.0 / 3.0) + eps2 * g2**(2.0 / 3.0) + c_HY * (3.0 * g2**2 + gY**2)**(1.0 / 3.0)
    C_val = C_free - Q
    if include_2loop_cas:
        # 2-loop Casimir energy in finite volume (order g^2 / (4pi)^2 * C_free ~ few %):
        # For SU(N) gauge + fermions, 2-loop pressure correction has O(g^2 / (4pi)^2) coefficient;
        # we check sensitivity with standard thermal/Casimir 2-loop sign (repulsive/positive ~ +c2 g^2)
        C_val -= 0.5 * (8.0 * g3**2 + 3.0 * g2**2 + gY**2) / (4.0 * np.pi)
    return C_val, Q, (gY, g2, g3, yt, lam)

h = 6.1159966e-6
sqrt23 = np.sqrt(2.0 / 3.0)
c_E = np.sqrt(12.0) * sp_gamma(0.25)**2 / (6.0 * np.sqrt(2.0 * np.pi))
M_GeV = 2.435e18

def eval_starobinsky_jordan(phi, gamma_conf=1.0 / np.sqrt(6.0), include_2loop=False):
    x = np.exp(-sqrt23 * phi)
    V = 3.0 * h**2 * (1.0 - x)**2
    # Fixed-point solve for L_E = (C_eff(mu_J) / V)^(1/4) where mu_J = exp(gamma_conf * phi) * M_GeV / L_E
    L_E = 722.0
    for _ in range(8):
        mu_J = np.exp(gamma_conf * phi) * M_GeV / L_E
        C_val, Q_val, couplings = C_eff_SM(mu_J, include_2loop)
        L_E = (C_val / V)**0.25
    S_E = c_E * C_val**0.75 * V**(-0.25)
    # Approximate N_post for Starobinsky: exact relation from our baseline fit
    # Exact slow-roll N(phi) = 0.75 * (exp(sqrt(2/3)*phi) - exp(sqrt(2/3)*phi_end)) - 0.75*sqrt(2/3)*(phi - phi_end)
    # Wait: let's match exact bounce N_post = 68.2500 at phi = 5.5793568!
    N_sr = 0.75 * np.exp(sqrt23 * phi) - 0.75 * sqrt23 * phi
    N_ref_sr = 0.75 * np.exp(sqrt23 * 5.5793568) - 0.75 * sqrt23 * 5.5793568
    N_post = 68.2500 + (N_sr - N_ref_sr)
    return S_E, N_post, L_E, mu_J, C_val, Q_val, couplings

print(f"{'phi_b':>7}  {'N_post':>9}  {'log10(muJ)':>10}  {'C_eff':>8}  {'lam(muJ)':>9}  {'S_E':>11}  {'d(2SE)/dN':>10}")
phis = [5.0, 5.5794, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 10.0, 12.0]
for pb in phis:
    SE, Np, LE, muJ, Cv, Qv, cpl = eval_starobinsky_jordan(pb)
    SEp, Npp, *_ = eval_starobinsky_jordan(pb + 1e-4)
    SEm, Npm, *_ = eval_starobinsky_jordan(pb - 1e-4)
    d2SE_dN = 2.0 * (SEp - SEm) / (Npp - Npm)
    print(f"{pb:7.4f}  {Np:9.2f}  {np.log10(muJ):10.3f}  {Cv:8.4f}  {cpl[4]:+9.5f}  {SE:11.4f}  {d2SE_dN:+10.4f}")

# Find exact minimum of S_E(phi_b)
res_min = minimize_scalar(lambda p: eval_starobinsky_jordan(p)[0], bounds=(5.0, 15.0), method='bounded')
phi_min = res_min.x
SE_min, N_min, LE_min, muJ_min, C_min, Q_min, cpl_min = eval_starobinsky_jordan(phi_min)
# Compute second derivative d^2(2 S_E)/dN^2 at minimum
dp = 1e-3
SE_p, N_p, *_ = eval_starobinsky_jordan(phi_min + dp)
SE_m, N_m, *_ = eval_starobinsky_jordan(phi_min - dp)
dN = 0.5 * (N_p - N_m)
d2_2SE_dN2 = 2.0 * (SE_p - 2.0 * SE_min + SE_m) / (dN**2)
sig_N_min = 1.0 / np.sqrt(d2_2SE_dN2)
print(f"\nPure SM Jordan-Starobinsky minimum of S_E:")
print(f"  phi_min = {phi_min:.4f} M,  N_post = {N_min:.1f} +- {sig_N_min:.1f}")
print(f"  mu_J = {muJ_min:.3e} GeV, C_eff = {C_min:.4f}, lam(mu_J) = {cpl_min[4]:+.5f}")

# Also find exact force-free point: d/dphi [V(phi) - C_eff(phi)/L_b^4] = 0 at fixed L_b
def force_fn(phi):
    SE, Np, LE, muJ, Cv, Qv, cpl = eval_starobinsky_jordan(phi)
    x = np.exp(-sqrt23 * phi)
    dV = 6.0 * h**2 * sqrt23 * (1.0 - x) * x
    # dC/dphi at fixed L_E: dC/dln(mu_J) * (1/sqrt(6))
    mu_p = muJ * np.exp(1e-4)
    mu_m = muJ * np.exp(-1e-4)
    dC_dlnmu = (C_eff_SM(mu_p)[0] - C_eff_SM(mu_m)[0]) / 2e-4
    dC_dphi = dC_dlnmu / np.sqrt(6.0)
    return dV - dC_dphi / LE**4

phi_ff = brentq(force_fn, 5.0, 14.0)
SE_ff, N_ff, LE_ff, muJ_ff, C_ff, Q_ff, cpl_ff = eval_starobinsky_jordan(phi_ff)
print(f"\nPure SM Jordan-Starobinsky force-free point (d rho_tot / d phi = 0 at turn):")
print(f"  phi_ff = {phi_ff:.4f} M,  N_post = {N_ff:.1f},  mu_J = {muJ_ff:.3e} GeV, lam(mu_J) = {cpl_ff[4]:+.5f}")

# Check Higgs survival bound: where does lam(mu_J) cross lam_c = -0.0121?
# (Check for m_t = 172.60 GeV and also m_t = 172.10, 172.30, 172.50, 172.60 GeV)
print("\nHiggs survival ceiling in Jordan-frame Starobinsky (lam(mu_J) > -0.0121):")
for mt_val in [172.0, 172.3, 172.5, 172.6, 172.8]:
    bc_t = get_sm_bc(mt=mt_val)
    bc_t[3] += dyt_cal  # keep same 3-loop calibration offset
    s_t = solve_ivp(sm_rge, [0.0, np.log(1e22 / mt_ref)], bc_t, dense_output=True, rtol=1e-11, atol=1e-13)
    lam_558 = s_t.sol(np.log(mu_b_GeV * np.exp(5.58 / np.sqrt(6.0)) / mt_ref))[4]
    lam_mub = s_t.sol(np.log(mu_b_GeV / mt_ref))[4]
    # Find minimum of lam(mu) up to 1e20 GeV
    ts = np.linspace(np.log(1e15 / mt_ref), np.log(1e20 / mt_ref), 500)
    lams = s_t.sol(ts)[4]
    lam_min_val = np.min(lams)
    mu_lam_min = mt_ref * np.exp(ts[np.argmin(lams)])
    # Find crossing with -0.0121 if any
    if lam_mub > -0.0121 and lam_min_val < -0.0121:
        t_cross = brentq(lambda t: s_t.sol(t)[4] + 0.0121, np.log(mu_b_GeV / mt_ref), ts[np.argmin(lams)])
        mu_cross = mt_ref * np.exp(t_cross)
        phi_max = np.sqrt(6.0) * np.log(mu_cross / mu_b_GeV)
        N_max = 68.25 + 0.75 * (np.exp(sqrt23 * phi_max) - np.exp(sqrt23 * 5.5794)) - 0.75 * sqrt23 * (phi_max - 5.5794)
        print(f"  m_t={mt_val:.1f} GeV: lam(mu_b)={lam_mub:+.5f}, lam(mu_J@5.58)={lam_558:+.5f}, lam_min={lam_min_val:+.5f}@{mu_lam_min:.1e} -> phi_max={phi_max:.2f} M (N_max={N_max:.1f})")
    else:
        print(f"  m_t={mt_val:.1f} GeV: lam(mu_b)={lam_mub:+.5f}, lam(mu_J@5.58)={lam_558:+.5f}, lam_min={lam_min_val:+.5f}@{mu_lam_min:.1e} -> {'ALWAYS SAFE' if lam_min_val > -0.0121 else 'EXCLUDED AT mu_b'}")

# ==============================================================================
# PART 3: Route III-B -- Massive Threshold (GUT/RHN in Jordan frame OR SDC Tower)
# ==============================================================================
print("\n=== 3. Route III-B: Massive Casimir Wall (Jordan-Frame Heavy States / SDC Tower) ===")
# Exact massive Casimir contribution to C_eff(m * L) per bosonic (d_f=1, 2 real d.o.f.) or AAA fermionic (d_f=1, 1 Weyl) mode:
# Delta C(z) = (z^2 / (2 pi^2)) * sum_{n != 0} w_n * K_2(z * |n|) / |n|^2, where z = m * L!
# Check z -> 0: K_2(z|n|) -> 2 / (z^2 |n|^2) => Delta C(0) = (1/pi^2) sum w_n / |n|^4 = gamma_C * (1 for boson, +0.233673 for AAA fermion)!
# Precompute lattice shells for |n|^2 <= 25 (plenty for z >= 1!)
n_vecs = []
for n1 in range(-5, 6):
    for n2 in range(-5, 6):
        for n3 in range(-5, 6):
            r2 = n1*n1 + n2*n2 + n3*n3
            if 0 < r2 <= 25:
                par = 1 if (n1 + n2 + n3) % 2 == 0 else -1
                n_vecs.append((np.sqrt(r2), par))
r_arr = np.array([v[0] for v in n_vecs])
par_arr = np.array([v[1] for v in n_vecs])

def delta_C_massive(z, n_bos=1.0, n_ferm_AAA=0.0):
    # n_bos: number of bosonic pairs (2 real d.o.f. each, e.g. 1 vector or 1 complex scalar)
    # n_ferm_AAA: number of AAA Weyl fermions
    if z > 60.0:
        return 0.0
    arg = z * r_arr
    k2 = kv(2, arg)
    sum_b = np.sum(k2 / r_arr**2)
    sum_f = np.sum((-par_arr) * k2 / r_arr**2)  # s_f = -1, cos(pi*(n1+n2+n3)) = par_arr => w_n = -par_arr!
    return (z**2 / (2.0 * np.pi**2)) * (n_bos * sum_b + n_ferm_AAA * sum_f)

# Verify z -> 0 limit with small z check (note finite cutoff r2<=25 underestimates z->0 slightly, exact for z>=2)
print(f"  Check massive Casimir at z=4, 6, 8, 10 (per complex scalar / AAA Weyl):")
for z in [4.0, 6.0, 8.0, 10.0]:
    print(f"    z={z:4.1f}: dC_bos={delta_C_massive(z, 1, 0):.4e}, dC_ferm_AAA={delta_C_massive(z, 0, 1):.4e}")

# Case B1: SDC emergent string / KK tower: m_k(phi) = k * M_UV * exp(-lam_sdc * phi)
# In Einstein frame: m_k * L_b = k * (M_UV * L_b) * exp(-lam_sdc * phi)
# Consider:
#   (i) Emergent string / 1-extra-dim KK tower with lam_sdc = 1/sqrt(2) = 0.7071, M_UV = M_P_bar (g_deg = 24 bos + 24 ferm, or 10)
#   (ii) Starobinsky Jordan-frame GUT multiplet (e.g. SU(5) X,Y leptoquarks: 12 massive vectors = 18 bosonic pairs, M_GUT = 1e17 - 3e17 GeV, lam = 1/sqrt(6))
#   (iii) 3 heavy right-handed neutrinos (3 AAA Weyl fermions) at M_R in Jordan frame!
def analyze_wall(name, lam_exp, M_UV_in_M, n_bos, n_ferm, is_tower=False):
    def S_E_wall(phi):
        x = np.exp(-sqrt23 * phi)
        V = 3.0 * h**2 * (1.0 - x)**2
        Lb0 = (29.92 / V)**0.25
        z1 = M_UV_in_M * Lb0 * np.exp(-lam_exp * phi)
        if is_tower:
            dC = sum(delta_C_massive(k * z1, n_bos, n_ferm) for k in range(1, 6))
        else:
            dC = delta_C_massive(z1, n_bos, n_ferm)
        C_tot = 29.92 + dC
        return c_E * C_tot**0.75 * V**(-0.25), dC, z1, C_tot

    # Find minimum of S_E_wall(phi)
    res = minimize_scalar(lambda p: S_E_wall(p)[0], bounds=(3.5, 14.0), method='bounded')
    p0 = res.x
    S0, dC0, z0, C0 = S_E_wall(p0)
    N0 = 68.2500 + 0.75 * (np.exp(sqrt23 * p0) - np.exp(sqrt23 * 5.5793568)) - 0.75 * sqrt23 * (p0 - 5.5793568)
    dp = 1e-4
    Sp = S_E_wall(p0 + dp)[0]
    Sm = S_E_wall(p0 - dp)[0]
    dN_dp = 0.75 * sqrt23 * (np.exp(sqrt23 * p0) - 1.0)
    d2_2SE_dN2 = 2.0 * (Sp - 2.0 * S0 + Sm) / (dp**2 * dN_dp**2)
    sig_N = 1.0 / np.sqrt(d2_2SE_dN2)
    # Also compute P_cond if centered at optimal window vs at predicted N0
    y0 = N0 - 68.3913
    _, _, pc_opt = P_cond_gauss(0.08, sig_N)
    _, _, pc_pred = P_cond_gauss(y0, sig_N) if abs(y0) < 10 * sig_N else (0, 1, 0.0)
    print(f"  {name}:")
    print(f"    phi_min={p0:.4f} M, N_post={N0:.2f} +- {sig_N:.2f}, z=m*Lb={z0:.2f}, dC/C={dC0/29.92:.2e}")
    print(f"    y_pred={y0:+.2f}, P_cond(at pred)={pc_pred*100:.2f}%, P_cond(if centered on win)={pc_opt*100:.2f}%")

analyze_wall("SDC tower (lam=1/sqrt(2), M_UV=1 M, 8b+8f)", 1.0 / np.sqrt(2.0), 1.0, 8.0, 8.0, is_tower=True)
analyze_wall("SDC tower (lam=sqrt(2/3), M_UV=1 M, 8b+8f)", sqrt23, 1.0, 8.0, 8.0, is_tower=True)
analyze_wall("SDC tower (lam=1/sqrt(2), M_UV=0.5 M, 8b+8f)", 1.0 / np.sqrt(2.0), 0.5, 8.0, 8.0, is_tower=True)
analyze_wall("Jordan SU(5) X,Y bosons (M_GUT=2e17 GeV)", 1.0 / np.sqrt(6.0), 2e17 / M_GeV, 18.0, 0.0, is_tower=False)
analyze_wall("Jordan SU(5) X,Y bosons (M_GUT=3e17 GeV)", 1.0 / np.sqrt(6.0), 3e17 / M_GeV, 18.0, 0.0, is_tower=False)
analyze_wall("Jordan 3 RH neutrinos (M_R=1e17 GeV)", 1.0 / np.sqrt(6.0), 1e17 / M_GeV, 0.0, 3.0, is_tower=False)
analyze_wall("Jordan 3 RH neutrinos (M_R=2e17 GeV)", 1.0 / np.sqrt(6.0), 2e17 / M_GeV, 0.0, 3.0, is_tower=False)
