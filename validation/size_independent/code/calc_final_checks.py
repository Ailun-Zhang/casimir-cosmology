import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.special import gamma as sp_gamma, kv, erfc
from scipy.optimize import brentq, minimize_scalar

# ==============================================================================
# Validated CMB Readability Engine (TE80, profiled)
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

def make_shape_bounds(sigma_E=0.1041):
    min_b = np.sqrt(2.0 / 3.0) * A_samp * sigma_E * c_min_samp
    return np.log(u_min) - min_b, np.log(u_max_samp) - min_b

y_c_bench, y_u_bench = make_shape_bounds(0.1041)

def eval_density_probs(y_vals, p_vals, y_c=y_c_bench, y_u=y_u_bench):
    """Given normalized density p(y) on grid y_vals, compute exact shape-marginalized P_joint, P_nocirc, P_cond."""
    # Precompute P_joint(y) and P_nocirc(y) on y_vals by sorted searchsorted!
    yc_s = np.sort(y_c)
    yu_s = np.sort(y_u)
    n = len(yc_s)
    # P_nocirc(y) = mean(y >= y_c) = searchsorted(yc_s, y, 'right') / n
    # P_above_u(y) = mean(y > y_u) = searchsorted(yu_s, y, 'right') / n
    # Wait: y_c < y_u always, so P_joint(y) = mean(y >= y_c) - mean(y > y_u) EXACTLY!
    p_nc_y = np.searchsorted(yc_s, y_vals, side='right') / n
    p_gt_u = np.searchsorted(yu_s, y_vals, side='right') / n
    p_j_y = p_nc_y - p_gt_u
    P_joint = np.trapezoid(p_vals * p_j_y, y_vals)
    P_nocirc = np.trapezoid(p_vals * p_nc_y, y_vals)
    P_cond = P_joint / P_nocirc if P_nocirc > 0 else 0.0
    return P_joint, P_nocirc, P_cond

# ==============================================================================
# 1. Exact Cigar Cap S^2_+ x T^2 Lorentzian Roll-off & Action Numbers
# ==============================================================================
print("=== 1. Exact Cigar Cap S^2_+ x T^2 Analysis ===")
h = 6.1159966e-6
sqrt23 = np.sqrt(2.0 / 3.0)
phi_ref = 5.5793568
V_ref = 3.0 * h**2 * (1.0 - np.exp(-sqrt23 * phi_ref))**2
Heff_ref = np.sqrt(V_ref / 3.0)
eps_ref = 0.5 * (2.0 * sqrt23 * np.exp(-sqrt23 * phi_ref) / (1.0 - np.exp(-sqrt23 * phi_ref)))**2

for label, c2 in [("Free SM (c2 = 73/3 * G)", 22.288496), ("Zero-mode reduced (0.70*c2)", 0.70 * 22.288496)]:
    B0 = (c2 / V_ref)**0.25
    R_S2 = 1.0 / np.sqrt(2.0 * V_ref)
    f_eq = 2.0 * np.pi * R_S2
    I_E = -2.0 * np.pi * B0**2
    alpha_cap = 2.0 * abs(I_E) * eps_ref
    # Quantum fluctuation of the breathing mode B around B0 on dS_2 x T^2:
    # Action for homogeneous B(t), f(t): S = int dt [ -f Bdot^2 - 2 B Bdot fdot - f B^2 V + c2 f / B^2 ]
    # Linearize B = B0 (1 + u) at fixed f = f_eq initially (or coupled via Hamiltonian constraint!):
    # Let's check exact Lorentzian Einstein eqs for ds^2 = -dt^2 + f(t)^2 dtheta^2 + B(t)^2 (dy^2 + dz^2):
    #   G^0_0 = (Bdot/B)^2 + 2 (fdot/f)(Bdot/B) = V - c2 / B^4
    #   G^th_th = 2 Bddot/B + (Bdot/B)^2 = V - c2 / B^4
    #   G^y_y = fddot/f + Bddot/B + (fdot/f)(Bdot/B) = V + c2 / B^4
    # Around B=B0, f=f_eq cosh(H2 t) with H2 = sqrt(2V):
    #   Bddot/B0 = (2 c2 / B0^4) * u = 2 V * u = H2^2 * u  (Wait: u = dB/B0 => d(-c2/B^4) = +4 c2/B0^4 * u = +4 V u,
    #   and 2 Bddot/B0 = +4 V u => u_ddot = 2 V u = H2^2 u !! Wait: no Hubble friction on B?!
    #   CHECK G^th_th = 2 Bddot/B + (Bdot/B)^2! Wait: G^th_th has NO fdot/f term!!
    #   WAIT A SECOND! Check Bianchi identity:
    #   d/dt(f B^2 G^0_0) = fdot B^2 G^th_th + 2 f B Bdot G^y_y? Let's check!
    #   With ds^2 = -dt^2 + f^2 dth^2 + B^2(dy^2+dz^2):
    #     G^t_t = -(Bdot/B)^2 - 2 (fdot/f)(Bdot/B) = -rho = -(V - c2/B^4)
    #     G^th_th = -(2 Bddot/B + (Bdot/B)^2) = p_th = -V + c2/B^4   (Wait: p_th = -rho_core = +c2/B^4!)
    #     => 2 Bddot/B + (Bdot/B)^2 = V - c2/B^4! YES! NO fdot/f FRICTION AT LINEAR ORDER!
    #   CHECK THE ACTION FOR u = dB/B0!
    #     S_kin = int dt [ -f Bdot^2 - 2 B fdot Bdot ] => at t=0 (fdot=0), m_u = 2 f_eq B0^2 (negative sign = conformal factor? No, check Hamiltonian constraint!)
    #     Actually, on constraint G^t_t = -rho: fdot/f = (V - c2/B^4 - (Bdot/B)^2) / (2 Bdot/B),
    #     Wait: at t=0, u_0 > 0 gives B > B0, so V - c2/B^4 = 4 V u_0 > 0, and if u_dot(0) = 0, constraint gives fdot(0) = 0 ONLY at u=0;
    #     for u_0 > 0, we need either fdot(0) != 0 or u_dot(0) != 0, OR B_dot^2/B^2 + 2(fdot/f)(Bdot/B) = 4 V u_0!
    #   Let's integrate exact Lorentzian roll-off starting from u(0) = delta_B (say 1e-4, 1e-3, 1e-2) with fdot(0) satisfying constraint!
    #   Natural quantum scale for u = dB/B0: from 1/(2 * m_u * omega) with m_u ~ f_eq B0^2, omega = sqrt(2V):
    sig_u = 1.0 / np.sqrt(2.0 * f_eq * B0**2 * np.sqrt(2.0 * V_ref))
    # Integrate exact Lorentzian ODE from t=0 with u_0 = sig_u, bdot = 0? No, constraint: bdot*(bdot + 2 H_f) = 4 V u_0!
    # Choose time-symmetric perturbation? At t=0, bdot=0, fdot=0 requires u_0 = 0!
    # For a real time-symmetric perturbation with K_ij = 0, B = B0 is EXACTLY fixed by constraint unless we perturb T^2 shape beta!
    # WAIT A SECOND!! CHECK A T^2 SHAPE PERTURBATION (B_y = B0 e^b, B_z = B0 e^{-b}) AT FIXED AREA B_y B_z = B0^2!
    # At fixed B0^2, T^2 Casimir energy becomes MORE NEGATIVE (report_c21 line 62: aspect Hessian < 0),
    # which lowers c2 -> c2(1 + k2 * b^2) so V - c2(b)/B0^4 < 0 -> requires B > B0 at the K_ij = 0 equator!!
    # Specifically: B_eq(b) = B0 * (1 + 0.25 * k2 * b^2) > B0, with K_ij = 0 EXACTLY!
    print(f"  {label}:")
    print(f"    B0 = {B0:.2f}/M (mu = {2.435e18/B0:.2e} GeV), R_S2 = {R_S2:.1f}/M, f_eq = {f_eq:.1f}/M")
    print(f"    f_eq / B0 = {f_eq/B0:.1f}")
    print(f"    I_E = {I_E:.4e}, alpha_cap = 2*|I_E|*eps_b = {alpha_cap:.1f}")
    print(f"    Quantum breathing scale sig_u ~ {sig_u:.2e}")
    # Integrate roll-off from u(0) = sig_u (with small initial H_f = sqrt(2 V u_0) to satisfy constraint):
    # Rescale time tau = sqrt(V_ref) * t, b = B / B0, F = f / f_eq:
    #   b'' = 0.5 * b * (1 - 1/b^4 - (b'/b)^2)
    #   F'' = F * (1 + 1/b^4 - b''/b - (F'/F)(b'/b))
    def lor_rhs(tau, y):
        b, bp, F, Fp = y
        cas = 1.0 / b**4 if b < 1e4 else 0.0
        bpp = 0.5 * b * (1.0 - cas - (bp / b)**2)
        Fpp = F * (1.0 + cas - bpp / b - (Fp / F) * (bp / b))
        return [bp, bpp, Fp, Fpp]
    # Constraint at tau=0: bp^2/b^2 + 2*(Fp/F)*(bp/b) = 1 - 1/b^4
    # Take symmetric initial velocity bp = Fp/F = sqrt((1 - 1/b0^4)/3):
    b_i = 1.0 + sig_u
    H_i = np.sqrt((1.0 - 1.0 / b_i**4) / 3.0)
    sol_l = solve_ivp(lor_rhs, [0.0, 25.0], [b_i, b_i * H_i, 1.0, H_i], rtol=1e-11, atol=1e-13)
    bf, Ff = sol_l.y[0, -1], sol_l.y[2, -1]
    ratio_final = (f_eq / B0) * (Ff / bf)
    print(f"    After roll-off into 4D dS: frozen aspect ratio f/B = {ratio_final:.2e} (extra boost {Ff/bf:.2e}x)!")

# ==============================================================================
# 2. Exact Convolution of Route III-B (Massive Wall) with Theta-Gaussian Kernel
# ==============================================================================
print("\n=== 2. Route III-B: Exact Convolution with Theta-Gaussian (sigma_N = 0.96) ===")
c_E = np.sqrt(12.0) * sp_gamma(0.25)**2 / (6.0 * np.sqrt(2.0 * np.pi))
D = 29.92
y_anchor = 68.3913

n_vecs = []
for n1 in range(-4, 5):
    for n2 in range(-4, 5):
        for n3 in range(-4, 5):
            r2 = n1*n1 + n2*n2 + n3*n3
            if 0 < r2 <= 16:
                par = 1 if (n1 + n2 + n3) % 2 == 0 else -1
                n_vecs.append((np.sqrt(r2), par))
r_arr = np.array([v[0] for v in n_vecs])
par_arr = np.array([v[1] for v in n_vecs])

def dC_mass(z, nb, nf):
    if z > 50.0:
        return 0.0
    k2 = kv(2, z * r_arr)
    return (z**2 / (2.0 * np.pi**2)) * (nb * np.sum(k2 / r_arr**2) + nf * np.sum((-par_arr) * k2 / r_arr**2))

def convolve_wall_and_eval(name, lam_exp, M_UV_M, nb, nf, is_tower=True, sig_kern=0.96):
    # Evaluate exact p_center(N) ~ |dphi/dN| * exp(-2 * S_E(phi(N))) on N in [35, 160]
    N_grid = np.linspace(35.0, 160.0, 2501)
    # Invert N_post(phi) accurately: N_post = 68.2500 + 0.75*(exp(sqrt23*phi) - exp(sqrt23*5.5793568)) - 0.75*sqrt23*(phi - 5.5793568)
    C_ref = 68.2500 - 0.75 * np.exp(sqrt23 * 5.5793568) + 0.75 * sqrt23 * 5.5793568
    phi_grid = np.zeros_like(N_grid)
    for i, Nv in enumerate(N_grid):
        phi_grid[i] = brentq(lambda p: 0.75 * np.exp(sqrt23 * p) - 0.75 * sqrt23 * p + C_ref - Nv, 3.0, 9.0)
    S_grid = np.zeros_like(N_grid)
    jac_grid = np.zeros_like(N_grid)
    for i, p in enumerate(phi_grid):
        x = np.exp(-sqrt23 * p)
        V = 3.0 * h**2 * (1.0 - x)**2
        Lb0 = (D / V)**0.25
        z1 = M_UV_M * Lb0 * np.exp(-lam_exp * p)
        dC = sum(dC_mass(k * z1, nb, nf) for k in range(1, 5)) if is_tower else dC_mass(z1, nb, nf)
        S_grid[i] = c_E * (D + dC)**0.75 * V**(-0.25)
        jac_grid[i] = 1.0 / (0.75 * sqrt23 * (np.exp(sqrt23 * p) - 1.0))

    S_min = np.min(S_grid)
    idx_m = np.argmin(S_grid)
    N_peak = N_grid[idx_m]
    log_p = np.log(jac_grid) - 2.0 * (S_grid - S_min)
    p_raw = np.exp(log_p - np.max(log_p))
    p_raw /= np.trapezoid(p_raw, N_grid)
    mu_vals = N_grid - y_anchor
    N_mean = np.trapezoid(N_grid * p_raw, N_grid)
    N_std = np.sqrt(np.trapezoid((N_grid - N_mean)**2 * p_raw, N_grid))

    # Convolve p_raw(mu) with Gaussian N(0, sig_kern^2) onto y_eval grid
    y_eval = np.linspace(-30.0, 90.0, 2401)
    dmu = mu_vals[1] - mu_vals[0]
    # Direct convolution
    p_conv = np.zeros_like(y_eval)
    for i, yv in enumerate(y_eval):
        kern = np.exp(-0.5 * ((yv - mu_vals) / sig_kern)**2) / (np.sqrt(2.0 * np.pi) * sig_kern)
        p_conv[i] = np.trapezoid(p_raw * kern, mu_vals)
    p_conv /= np.trapezoid(p_conv, y_eval)

    Pj_raw, Pnc_raw, Pc_raw = eval_density_probs(mu_vals, p_raw)
    Pj_c, Pnc_c, Pc_c = eval_density_probs(y_eval, p_conv)
    print(f"  {name:38s} | N_pk={N_peak:5.2f} (mean={N_mean:5.2f}+-{N_std:4.2f}) | raw: P(nc)={Pnc_raw:.2e}, P_c={Pc_raw*100:5.2f}% | conv(0.96): P(nc)={Pnc_c:.2e}, P_j={Pj_c*100:4.2f}%, P_c={Pc_c*100:5.2f}%")

convolve_wall_and_eval("SDC lam=sqrt(2/3), M_UV=1.00 M", sqrt23, 1.00, 8, 8, True)
convolve_wall_and_eval("SDC lam=sqrt(2/3), M_UV=1.10 M", sqrt23, 1.10, 8, 8, True)
convolve_wall_and_eval("SDC lam=sqrt(2/3), M_UV=1.16 M", sqrt23, 1.16, 8, 8, True)
convolve_wall_and_eval("SDC lam=sqrt(2/3), M_UV=1.20 M", sqrt23, 1.20, 8, 8, True)
convolve_wall_and_eval("SDC lam=1/sqrt(2), M_UV=0.65 M", 1/np.sqrt(2), 0.65, 8, 8, True)
convolve_wall_and_eval("SDC lam=1/sqrt(2), M_UV=0.70 M", 1/np.sqrt(2), 0.70, 8, 8, True)
convolve_wall_and_eval("Jordan SU(5) M_GUT=2.5e17 GeV", 1/np.sqrt(6), 2.5e17/2.435e18, 18, 0, False)
convolve_wall_and_eval("Jordan SU(5) M_GUT=2.65e17 GeV", 1/np.sqrt(6), 2.65e17/2.435e18, 18, 0, False)

# ==============================================================================
# 3. Route IV-H5 (Steep Hilltop-to-Plateau): Exact P_joint and P_cond!
# ==============================================================================
print("\n=== 3. Route IV-H5: Exact Shape-Marginalized P_joint & P_cond for Hilltop -ln|Z|/lam+ ===")
# For y = y_0 - ln|Z| / lam_+ where Z ~ N(0,1), density of u = -ln|Z|/lam_+ is:
# p(u) = sqrt(2/pi) * lam_+ * exp(-lam_+*u - 0.5*exp(-2*lam_+*u))
for eta0, lam_p in [(1.0, 0.7913), (5.0, 2.6533), (10.0, 4.1789), (25.0, 7.2749), (50.0, 10.806)]:
    u_grid = np.linspace(-3.0 / lam_p, 15.0 / lam_p, 4000)
    p_u = np.sqrt(2.0 / np.pi) * lam_p * np.exp(-lam_p * u_grid - 0.5 * np.exp(-2.0 * lam_p * u_grid))
    p_u /= np.trapezoid(p_u, u_grid)
    sig_N = 1.11072 / lam_p
    # Optimize shift y_0 to maximize P_joint, and also evaluate when median is at y_med = 0.08 (L0 = 1.08 dLSS)
    best_pj, best_pc, best_y0 = 0.0, 0.0, 0.0
    for y0 in np.linspace(-0.5 / lam_p, 0.3, 41):
        pj, pnc, pc = eval_density_probs(u_grid + y0, p_u)
        if pj > best_pj:
            best_pj, best_pc, best_y0, best_pnc = pj, pc, y0, pnc
    # Also evaluate when peak of p(u) (at u = 0, since d/du(-lam*u - 0.5 e^{-2 lam u})=0 at u=0!) is at y = 0.075
    pj_pk, pnc_pk, pc_pk = eval_density_probs(u_grid + 0.075, p_u)
    print(f"  |eta0|={eta0:4.1f}, lam+={lam_p:6.3f}, sig_N={sig_N:.3f} | opt P_joint={best_pj*100:5.2f}% (P_nc={best_pnc*100:4.1f}%, P_cond={best_pc*100:5.2f}%) | mode@1.08: P_j={pj_pk*100:5.2f}%, P_c={pc_pk*100:5.2f}%")

# ==============================================================================
# 4. Route V (Weak Decay N_*=50.33 check for Monomial p=0.4, 0.5 & alpha-attractor)
# ==============================================================================
print("\n=== 4. Route V with Weak Decay (dN_* = -5.39) ===")
A_s_obs = 2.10e-9
k_star_dLSS = 1386.1
tau0_H = np.sqrt(np.pi) * sp_gamma(0.75) / sp_gamma(0.25)
for name, p in [("Monomial p=0.333 (weak decay)", 1/3), ("Monomial p=0.400 (weak decay)", 0.4), ("Monomial p=0.500 (weak decay)", 0.5)]:
    N_star = 50.33
    phi_end = p / np.sqrt(2.0)
    phi_star = np.sqrt(phi_end**2 + 2.0 * p * N_star)
    eps_s = 0.5 * (p / phi_star)**2
    eta_s = p * (p - 1.0) / phi_star**2
    n_s = 1.0 - 6.0 * eps_s + 2.0 * eta_s
    r_t = 16.0 * eps_s
    V_s = 24.0 * np.pi**2 * A_s_obs * eps_s
    H_s = np.sqrt(V_s / 3.0)
    Lb = (D / V_s)**0.25
    for _ in range(5):
        N_crit = N_star + np.log(k_star_dLSS / (Lb * H_s))
        phi_b = np.sqrt(phi_end**2 + 2.0 * p * N_crit)
        Vb = V_s * (phi_b / phi_star)**p
        Lb = (D / Vb)**0.25
    eps_b = 0.5 * (p / phi_b)**2
    S_E = c_E * D**0.75 * Vb**(-0.25)
    alpha_HH = S_E * eps_b
    Heff = np.sqrt(Vb / 3.0)
    sig_E = 0.1041 * (Heff / Heff_ref)**0.25
    yc, yu = make_shape_bounds(sig_E)
    w = np.exp(-alpha_HH * (yc - np.min(yc)))
    P_cond = np.sum(w * (1.0 - (u_min / u_max_samp)**alpha_HH)) / np.sum(w)
    print(f"  {name:32s} | n_s={n_s:.4f} r={r_t:.4f} | N_c={N_crit:.2f} Lb={Lb:.1f} sigE={sig_E:.3f} | a_HH={alpha_HH:5.2f} | P_cond={P_cond*100:5.1f}%")

# ==============================================================================
# 5. Route VI: Exact Holographic / Eternal Inflation Cutoffs on Canonical 1/N Measure
# ==============================================================================
print("\n=== 5. Route VI: Exact Holographic & Eternal-Inflation Cutoffs ===")
# Present radiation entropy density: s_0 = (2 pi^2 / 45) * g_{*s,0} * T_0^3
# g_{*s,0} = 3.938, T_0 = 2.7255 K = 2.3486e-4 eV, hbar*c = 1.97327e-5 eV*cm
# => T_0 / (hbar c) = 11.902 cm^-1 => s_0 = (2*pi^2/45) * 3.938 * 11.902^3 = 2912 cm^-3
s0_cm3 = (2.0 * np.pi**2 / 45.0) * 3.938 * (2.3486e-4 / 1.97327e-5)**3
dLSS_cm = 27.80e9 * 3.08568e18  # 27.80 Gpc in cm (check: 6/H0 / 0.96 for H0=67.4 -> 27.79 Gpc)
S_rad_dLSS = s0_cm3 * dLSS_cm**3
# Asymptotic de Sitter horizon entropy: S_dS = 3 pi / (G Lambda) = pi / (H_0^2 Omega_L l_P^2)
# H_0 = 67.4 km/s/Mpc = 2.184e-18 s^-1, Omega_L = 0.685, l_P = 1.616255e-33 cm, c = 2.99792e10 cm/s
H0_inv_cm = 2.99792458e10 / 2.1842e-18
R_dS_cm = H0_inv_cm / np.sqrt(0.685)
S_dS_Lambda = np.pi * (R_dS_cm / 1.616255e-33)**2
y_max_rad = np.log((S_dS_Lambda / S_rad_dLSS)**(1.0 / 3.0))
N_max_rad = y_anchor + y_max_rad
# With SMBH entropy (~3e104 inside observable universe ~ (4/3 pi (dLSS/2)^3) = pi/6 dLSS^3 => ~5.7e104 in dLSS^3):
S_SMBH_dLSS = 5.7e104
y_max_smbh = np.log((S_dS_Lambda / S_SMBH_dLSS)**(1.0 / 3.0))
N_max_smbh = y_anchor + y_max_smbh
# Eternal inflation: P_zeta(N) = P_zeta(N_*) * (N/N_*)^2 = 1 => N_et = 55.722 / sqrt(2.1e-9)
N_et = 55.722 / np.sqrt(2.10e-9)
# Flat dphi measure: p(N) = 1 / (N * ln(N_max / N_lo)) -> P_cond ~ 0.0422 / (N_lo * ln(N_max / N_lo))
for label, Nmax in [("Holographic SMBH cutoff", N_max_smbh), ("Holographic radiation cutoff", N_max_rad), ("Eternal inflation cutoff", N_et)]:
    pc_1N = 0.04224 / (y_anchor * np.log(Nmax / y_anchor))
    print(f"  {label:30s}: S_dS={S_dS_Lambda:.2e}, N_max={Nmax:10.2f} (y_max={Nmax-y_anchor:+.2f}), P_cond(1/N)={pc_1N*100:.4f}%")
print(f"  Check S_rad(dLSS^3) = {S_rad_dLSS:.3e}, S_dS_Lambda = {S_dS_Lambda:.3e}")
