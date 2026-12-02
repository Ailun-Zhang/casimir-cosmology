import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq, minimize_scalar
from scipy.special import gamma as sp_gamma

D = 29.92
A_s_obs = 2.10e-9
h_star = 6.1159966e-6
Heff_ref = 0.98949 * h_star
sqrt23 = np.sqrt(2.0 / 3.0)
V_end_star = 3.0 * h_star**2 * (1.0 - np.exp(-sqrt23 * 0.940))**2
rho_end_star = 1.5 * V_end_star
H_star_ref = 6.034e-6
k_star_dLSS = 1386.1
c_E = np.sqrt(12.0) * sp_gamma(0.25)**2 / (6.0 * np.sqrt(2.0 * np.pi))

def N_star_instant(H_piv, rho_end):
    return 55.722 + np.log(H_piv / H_star_ref) - 0.25 * np.log(rho_end / rho_end_star)

def compute_hilltop_transfer(eta0_abs):
    lam_p = 1.5 * (np.sqrt(1.0 + (4.0 / 3.0) * eta0_abs) - 1.0)
    lam_m = -1.5 * (np.sqrt(1.0 + (4.0 / 3.0) * eta0_abs) + 1.0)
    def rhs(tau, y):
        u, pu = y
        c2 = np.cosh(2.0 * tau)
        return [pu / (c2**1.5), 3.0 * eta0_abs * (c2**1.5) * u]
    tau_end = min(max(10.0, 3.0 / max(lam_p, 0.05)), 25.0)
    s1 = solve_ivp(rhs, [0.0, tau_end], [1.0, 0.0], rtol=1e-12, atol=1e-14)
    s2 = solve_ivp(rhs, [0.0, tau_end], [0.0, 1.0], rtol=1e-12, atol=1e-14)
    def get_Cp(sol):
        tf = sol.t[-1]
        uf = sol.y[0, -1]
        duf = sol.y[1, -1] / (np.cosh(2.0 * tf)**1.5)
        return (duf - lam_m * uf) / (lam_p - lam_m) * np.exp(-lam_p * tf)
    c1, c2 = get_Cp(s1), get_Cp(s2)
    w = np.sqrt(3.0 * eta0_abs)
    f_floor = np.sqrt(abs(c1 * c2))
    f_B3 = np.sqrt(0.5 * (c1**2 / w + c2**2 * w))
    return lam_p, c1, c2, f_floor, f_B3

print("=== 1. Quadratic Hilltop Linear Transfer Check ===", flush=True)
for eta in [0.01, 0.017, 0.05, 0.2, 0.5, 1.0, 5.0, 10.0]:
    lp, c1, c2, ff, fb = compute_hilltop_transfer(eta)
    print(f"  |eta0|={eta:6.3f}: lam+={lp:6.4f}, c1={c1:7.4f}, c2={c2:7.4f}, f_floor={ff:7.4f}, f_B3={fb:7.4f} (ratio={fb/ff:.4f})", flush=True)

def analyze_hilltop(name, f_fn, df_fn, d2f_fn, phi_min_pot, is_quartic=False):
    phi_end = brentq(lambda p: 0.5 * (df_fn(p) / f_fn(p))**2 - 1.0, 1e-4 * phi_min_pot, 0.9999 * phi_min_pot)
    N_star = 55.0
    for _ in range(6):
        # Integrate backward from phi_end toward 0: dphi/dN = df/f < 0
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
    H0 = np.sqrt(V0 / 3.0)
    Lb = (D / V0)**0.25
    X = Lb**3 * H0
    N_crit = N_star + np.log(k_star_dLSS / (Lb * H_piv))
    sig_E = 0.1041 * (H0 / Heff_ref)**0.25
    mu_b_GeV = 2.435e18 / Lb

    if not is_quartic:
        eta0_abs = abs(d2f_fn(0.0) / f_fn(0.0))
        lam_p, c1, c2, f_floor, f_B3 = compute_hilltop_transfer(eta0_abs)
        w_nat = np.sqrt(3.0 * eta0_abs)
        sig_phi0 = 1.0 / np.sqrt(2.0 * X * w_nat)
        sig_pu0 = np.sqrt(w_nat / (2.0 * X))
        # Exact analytical growing mode distribution!
        # After the bounce (tau_m = 6), phi(tau) = C_+ exp(lam_+ tau), where C_+ ~ N(0, sig_Cp^2)
        # with sig_Cp = f_B3 / sqrt(X)!
        # Let's check nonlinear exact N_post(C_+) by integrating from phi_0 = |C_+| * exp(lam_+ * 0)
        # Wait: at tau=6, N(6) = 0.5*ln(cosh(12)) = 5.6534, and phi(6) = |C_+| * exp(lam_+ * 6)!
        # Even better: compute exact N_post from bounce ODE for 15 values of |C_+| and interpolate,
        # OR sample directly using exact linear-bounce -> exact slow-roll integral!
        sig_Cp = f_B3 / np.sqrt(X)
        # Exact slow-roll N from phi_ref_small to phi_end:
        phi_ref_s = min(0.05 * phi_end, 10.0 * sig_Cp)
        # Integrate N from phi_ref_s to phi_end:
        N_ref_s, _ = quad(lambda p: -f_fn(p) / df_fn(p), phi_ref_s, phi_end, limit=200)
        # Note: for phi < phi_ref_s, phi grows as exp(lam_+ * N) with N = tau - 0.5*ln(2) (since L ~ Lb/sqrt(2) e^tau)!
        # Wait: let's verify exact offset by running ONE exact full bounce ODE at phi_i = sig_Cp / c1, pu_i = 0!
        def rhs4(tau, y):
            N, Hh, phi, v = y
            cas = 2.0 * np.exp(-4.0 * N) if N < 40.0 else 0.0
            return [Hh, -0.5 * v**2 + cas, v, -3.0 * Hh * v - 3.0 * df_fn(phi)]
        sol_b = solve_ivp(rhs4, [0.0, 8.0], [0.0, 0.0, sig_Cp / c1, 0.0], rtol=1e-11, atol=1e-13)
        N_8, H_8, phi_8, v_8 = sol_b.y[:, -1]
        # Exact remaining slow-roll e-folds from phi_8 to phi_end:
        N_rem_8, _ = quad(lambda p: -f_fn(p) / df_fn(p), abs(phi_8), phi_end, limit=200)
        N_at_1sig = N_8 + N_rem_8
        # For any draw Z ~ N(0,1), |C_+| = sig_Cp * |Z|, so:
        # N_post(Z) = N_at_1sig - (1/lam_+) * ln|Z| !
        # Exact properties of -ln|Z| for Z ~ N(0,1):
        #   median(-ln|Z|) = -ln(0.67449) = +0.39380
        #   mean(-ln|Z|) = (gamma_E + ln(2)) / 2 = +0.63518
        #   std(-ln|Z|) = pi / sqrt(8) = 1.11072
        #   16th, 84th pct of -ln|Z|: -ln(1.40507)=-0.3401, -ln(0.20189)=+1.6000
        N_med = N_at_1sig + 0.39380 / lam_p
        N_mean = N_at_1sig + 0.63518 / lam_p
        N_std = 1.11072 / lam_p
        N_q16 = N_at_1sig - 0.3401 / lam_p
        N_q84 = N_at_1sig + 1.6000 / lam_p
        # Exact P(readable | no circles) for this exact density!
        # Let u = -ln|Z| / lam_+; density of u is p(u) = sqrt(2/pi) * lam_+ * exp(-lam_+*u - 0.5*exp(-2*lam_+*u))
        # Wait: sample 200k Z draws!
        Z = np.random.default_rng(123).normal(0.0, 1.0, 200000)
        N_samp = N_at_1sig - np.log(np.abs(Z) + 1e-300) / lam_p
        y_samp = N_samp - N_crit
        # Approximate P_cond using single typical window [0.0, 0.0422] and also exact P(y>0)
        p_nc = np.mean(y_samp >= 0.0)
        p_win = np.mean((y_samp >= 0.0) & (y_samp <= 0.0422))
        p_cond_approx = p_win / p_nc if p_nc > 0 else 0.0
    else:
        # Quartic hilltop: f(phi) = 1 - (c4/4) phi^4 + ...
        eps_q = 1e-3 * phi_min_pot
        c4 = 4.0 * (1.0 - f_fn(eps_q)) / eps_q**4
        lam4 = 3.0 * H0**2 * c4
        m_phi = Lb**3
        res_s = minimize_scalar(
            lambda ls: 1.0/(32*m_phi**2*np.exp(4*ls)) + 6*m_phi**2*lam4**2*np.exp(8*ls) + 0.75*lam4*np.exp(2*ls),
            bounds=(-12.0, 2.0), method='bounded')
        sig_phi0 = np.exp(res_s.x)
        sig_pu0 = 1.0 / (2.0 * sig_phi0 * X)
        # During the bounce (tau=0..6), potential force ~ c4 * phi^3 is tiny!
        # So phi freezes at phi_f = phi_0 + tau0_H * pu_0!
        # Wait: let's check with exact bounce ODE for 500 draws up to tau=6, then exact slow-roll quad!
        tau0_H = np.sqrt(np.pi) * sp_gamma(0.75) / sp_gamma(0.25)
        sig_phi_f = np.sqrt(sig_phi0**2 + (tau0_H * sig_pu0)**2)
        Z = np.random.default_rng(123).normal(0.0, 1.0, 20000)
        phi_f_samp = np.abs(Z) * sig_phi_f
        # For quartic f(phi) = (1 - (phi/mu)^4)^2, exact slow-roll N from phi_f to phi_end:
        # -f/df = (1 - u^4)/(8 u^3) * mu => int (1/(8 u^3) - u/8) mu^2 du = mu^2 * [1/(16 u^2) - u^2/16]
        # Let's compute via exact formula or fast lookup table!
        p_grid = np.geomspace(1e-6 * phi_end, phi_end, 400)
        # Integrate from each grid point to phi_end
        N_grid = np.zeros_like(p_grid)
        for i in range(len(p_grid) - 2, -1, -1):
            dN_i, _ = quad(lambda p: -f_fn(p) / df_fn(p), p_grid[i], p_grid[i+1], limit=50)
            N_grid[i] = N_grid[i+1] + dN_i
        # For phi < p_grid[0], N(phi) ~ N_grid[0] + (1/(2 c4)) * (1/phi^2 - 1/p_grid[0]^2)
        N_samp = np.where(
            phi_f_samp >= p_grid[0],
            np.interp(np.log(np.minimum(phi_f_samp, phi_end)), np.log(p_grid), N_grid),
            N_grid[0] + (1.0 / (2.0 * c4)) * (1.0 / (phi_f_samp**2 + 1e-30) - 1.0 / p_grid[0]**2)
        )
        N_med = np.median(N_samp)
        N_mean = np.mean(np.minimum(N_samp, 1e9))
        N_q16, N_q84 = np.percentile(N_samp, [16, 84])
        N_std = 0.5 * (N_q84 - N_q16)  # robust half-IQR since 1/Z^2 has infinite variance!
        y_samp = N_samp - N_crit
        p_nc = np.mean(y_samp >= 0.0)
        p_win = np.mean((y_samp >= 0.0) & (y_samp <= 0.0422))
        p_cond_approx = p_win / p_nc if p_nc > 0 else 0.0

    print(f"{name:30s} | n_s={n_s:.4f} r={r_tens:.5f} | Lb={Lb:5.1f} sigE={sig_E:.3f} | N_c={N_crit:5.1f} | N_med={N_med:8.1f} [{N_q16:7.1f}, {N_q84:8.1f}] | P(nc)={p_nc*100:5.1f}% P_cond~{p_cond_approx*100:.2f}%", flush=True)

print("\n=== 2. Clean 1-Parameter Z2-Symmetric Hilltop Models ===", flush=True)
for mu in [12.0, 15.0, 18.0, 22.0]:
    f1 = lambda p, m=mu: (1.0 - (p / m)**2)**2
    df1 = lambda p, m=mu: -4.0 * (p / m**2) * (1.0 - (p / m)**2)
    d2f1 = lambda p, m=mu: (-4.0 / m**2) * (1.0 - 3.0 * (p / m)**2)
    analyze_hilltop(f"H1 Mexican Hat mu={mu:.0f}M", f1, df1, d2f1, mu)

for f_ax in [5.0, 7.0, 10.0, 14.0]:
    f2 = lambda p, fa=f_ax: 0.5 * (1.0 + np.cos(p / fa))
    df2 = lambda p, fa=f_ax: -0.5 * np.sin(p / fa) / fa
    d2f2 = lambda p, fa=f_ax: -0.5 * np.cos(p / fa) / fa**2
    analyze_hilltop(f"H2 Natural f={f_ax:.0f}M", f2, df2, d2f2, np.pi * f_ax)

for mu in [3.0, 6.0, 10.0, 15.0, 20.0]:
    f3 = lambda p, m=mu: (1.0 - (p / m)**4)**2
    df3 = lambda p, m=mu: -8.0 * (p**3 / m**4) * (1.0 - (p / m)**4)
    d2f3 = lambda p, m=mu: -8.0 * (p**2 / m**4) * (3.0 - 7.0 * (p / m)**4)
    analyze_hilltop(f"H3 Quartic mu={mu:.0f}M", f3, df3, d2f3, mu, is_quartic=True)

# H4: Coleman-Weinberg V = V0 * [1 + (phi/v)^4 * (4 ln(phi/v) - 1)] (smooth quartic+log!)
for v_cw in [10.0, 15.0, 20.0, 25.0]:
    f4 = lambda p, v=v_cw: 1.0 + (p / v)**4 * (4.0 * np.log(max(abs(p), 1e-30) / v) - 1.0)
    df4 = lambda p, v=v_cw: (16.0 * p**3 / v**4) * np.log(max(abs(p), 1e-30) / v)
    d2f4 = lambda p, v=v_cw: (16.0 * p**2 / v**4) * (3.0 * np.log(max(abs(p), 1e-30) / v) + 1.0)
    analyze_hilltop(f"H4 Coleman-Weinberg v={v_cw:.0f}M", f4, df4, d2f4, v_cw, is_quartic=True)

# ==============================================================================
# PART 3: H5 -- Steep Hilltop onto Finite Plateau (e.g. Z2-Symmetric Hilltop-to-Plateau)
#   V(phi) = V0 * (1 - exp(-sqrt(2/3)*(phi_max - |phi|)))^2 * (1 + delta_h * sech^2(phi / w_h))
#   Wait: better smooth analytic even potential!
#   V(phi) = 3 h^2 * (1 - (cosh(phi/M_p)/cosh(phi_0/M_p))^2 ... no, simpler!)
#   Consider a Z2-symmetric "Mesa with central bump" (or double-sided Starobinsky joined at phi=0):
#   V(phi) = 3 h^2 * (1 - exp(-sqrt(2/3)*(phi_0 - sqrt(phi^2 + d^2))))^2  ?!
#   WAIT A SECOND!! LOOK AT THAT POTENTIAL:
#     V(phi) = 3 h^2 * [1 - exp(-sqrt(2/3)*(phi_0 - sqrt(phi^2 + d^2)))]^2  (with phi_0 > d)
#   - Strictly Z2 symmetric (phi -> -phi) and C^infinity smooth at phi = 0!
#   - For |phi| >> d, it is IDENTICAL to Starobinsky shifted to phi_0 - |phi|, ending at |phi| = phi_0!
#   - At phi = 0, it is a MAXIMUM (hilltop!) with curvature |eta_0| = 2*sqrt(2/3)*exp(-sqrt(2/3)*(phi_0 - d)) / d!
#   Wait: let's ALSO test a sharper central bump:
#     V(phi) = 3 h^2 * [1 - exp(-sqrt(2/3)*(phi_0 - |phi|))]^2  with smooth bump + delta_h * exp(-phi^2/(2 w^2))
# ==============================================================================
print("\n=== 3. H5: Z2-Symmetric Steep Hilltop-to-Starobinsky Plateau ===", flush=True)
# Test: V(phi) = V0 * (1 - exp(-sqrt(2/3)*(phi_0 - sqrt(phi^2 + d^2))))^2 + V0 * delta_h * exp(-phi^2 / (2 w^2))
# At phi=0, curvature |eta_0| ~ delta_h / w^2!
# Once phi rolls off the bump (width ~ w), it lands on the Starobinsky plateau at phi_land ~ 3*w
# and inflates for N_plat(phi_0 - phi_land) e-folds!
def test_hilltop_plateau(phi_0, delta_h, w_h):
    # Smooth even potential: Starobinsky plateau from 0 to phi_0, with a small central bump of height delta_h, width w_h
    d_sm = 0.05  # tiny smoothing of |phi| near 0 (negligible vs bump)
    def f(p):
        r = np.sqrt(p**2 + d_sm**2)
        s = max(phi_0 - r, 0.0)
        return (1.0 - np.exp(-sqrt23 * s))**2 + delta_h * np.exp(-0.5 * (p / w_h)**2)
    def df(p):
        r = np.sqrt(p**2 + d_sm**2)
        s = max(phi_0 - r, 0.0)
        e = np.exp(-sqrt23 * s)
        dstar = -2.0 * (1.0 - e) * e * sqrt23 * (p / r)
        dbump = -delta_h * (p / w_h**2) * np.exp(-0.5 * (p / w_h)**2)
        return dstar + dbump
    eta0_abs = (delta_h / w_h**2 + 2.0 * sqrt23 * np.exp(-sqrt23 * (phi_0 - d_sm)) / d_sm) / f(0.0)
    lam_p, c1, c2, f_floor, f_B3 = compute_hilltop_transfer(eta0_abs)
    # Use benchmark Starobinsky scale h_star
    H0 = h_star * np.sqrt(f(0.0))
    Lb = (D / (3.0 * H0**2))**0.25
    X = Lb**3 * H0
    w_nat = np.sqrt(3.0 * eta0_abs)
    sig_phi0 = 1.0 / np.sqrt(2.0 * X * w_nat)
    sig_pu0 = np.sqrt(w_nat / (2.0 * X))
    sig_Cp = f_B3 / np.sqrt(X)
    # Run exact bounce for median draw |Z|=0.6745 and 16%/84% draws!
    def run_exact(Z_val):
        phi_i = Z_val * sig_Cp / c1
        def rhs4(tau, y):
            N, Hh, phi, v = y
            cas = 2.0 * np.exp(-4.0 * N) if N < 40.0 else 0.0
            return [Hh, -0.5 * v**2 + cas, v, -3.0 * Hh * v - 3.0 * df(phi) / f(0.0)]
        def end_ev(tau, y):
            N, Hh, phi, v = y
            if abs(phi) >= phi_0 - 0.5:
                return -1.0
            if N < 2.0:
                return 1.0
            return 1.0 - 0.5 * v**2 / (Hh**2 + 1e-30)
        end_ev.terminal = True
        end_ev.direction = -1
        sol = solve_ivp(rhs4, [0.0, 200.0], [0.0, 0.0, phi_i, 0.0], events=end_ev, rtol=1e-10, atol=1e-12)
        return sol.y_events[0][0][0] if len(sol.t_events[0]) > 0 else np.nan
    N_med = run_exact(0.67449)
    N_16 = run_exact(1.40507)
    N_84 = run_exact(0.20189)
    sig_N_eff = 1.11072 / lam_p
    print(f"  phi0={phi_0:.2f}, dh={delta_h:.3f}, w={w_h:.3f} -> |eta0|={eta0_abs:5.2f}, lam+={lam_p:4.2f}, sig_N={sig_N_eff:.3f} | N_med={N_med:.2f} [{N_16:.2f}, {N_84:.2f}]", flush=True)

test_hilltop_plateau(5.60, 0.02, 0.15)
test_hilltop_plateau(5.65, 0.05, 0.10)
test_hilltop_plateau(5.70, 0.10, 0.08)

# ==============================================================================
# PART 4: Exact 2D WDW Shooting Fix (P_phi(L->0) = 0 -> turning point)
# ==============================================================================
print("\n=== 4. Exact 2D WDW Shooting (P_phi(0)=0 -> turning point) ===", flush=True)
def V_star(phi):
    return 3.0 * h_star**2 * (1.0 - np.exp(-sqrt23 * phi))**2
def dV_star(phi):
    e = np.exp(-sqrt23 * phi)
    return 6.0 * h_star**2 * sqrt23 * (1.0 - e) * e

def shoot_from_zero(phi0):
    # Integrate in y = L^2 (since L ~ sqrt(tau), y = L^2 is LINEAR in tau near L=0!!)
    # dy/dtau = 2 L L' = 2 H_E y!
    # At tau=0: y=0, dy/dtau = 2 * sqrt(D / 3) (in physical tau), so in tau_dimless = h*tau:
    # dy/dtau_dim = 2 * sqrt(D / (3 h^2)) = 2 * Lb_inf^2!
    # Check: y(tau) = Lb^2 * sin(2 tau) for frozen phi! Exact, smooth at tau=0!!
    # Equations in [y, dy, phi, P_phi, S] with tau = h * t_E:
    #   From 3 (L'/L)^2 = 0.5 phi'^2 + D/L^4 - V(phi)
    #   and d/dtau(L^3 phi') = L^3 V'(phi) => dP/dtau_dim = y^{3/2} V'(phi) / h
    #   phi' = dphi/dtau_dim = P / (h * y^{3/2})
    #   From 3 H_E^2 = 0.5 (P/y^{3/2})^2 + D/y^2 - V(phi):
    #   dy/dtau_dim = 2 y H_E / h = (2 / h) * sqrt( (D - V y^2 + 0.5 P^2 / y) / 3 ) !
    #   dS/dtau_dim = (2 D / sqrt(y) - 2 y^{3/2} V) / h !
    # Start at tiny tau_i = 1e-6:
    tau_i = 1e-6
    Lb_inf = (D / (3.0 * h_star**2))**0.25
    yi = 2.0 * Lb_inf**2 * tau_i
    # P(tau) = int_0^tau (2 Lb_inf^2 t)^{3/2} dV/h dt = (2/5) * (2 Lb_inf^2)^{3/2} (dV/h) * tau^{5/2}
    dV0 = dV_star(phi0)
    Pi = 0.4 * (2.0 * Lb_inf**2)**1.5 * (dV0 / h_star) * tau_i**2.5
    phii = phi0 + 0.2 * (dV0 / h_star**2) * tau_i**2
    Si = 4.0 * D * np.sqrt(tau_i) / (np.sqrt(2.0) * Lb_inf * h_star)

    def rhs(tau, st):
        y, phi, P, S = st
        rad = D - V_star(phi) * y**2 + 0.5 * P**2 / y
        if rad <= 0.0:
            return [0.0, 0.0, 0.0, 0.0]
        dy = (2.0 / h_star) * np.sqrt(rad / 3.0)
        dphi = P / (h_star * y**1.5)
        dP = (y**1.5) * dV_star(phi) / h_star
        dS = (2.0 * D / np.sqrt(y) - 2.0 * y**1.5 * V_star(phi)) / h_star
        return [dy, dphi, dP, dS]

    def hit_turn(tau, st):
        y, phi, P, S = st
        return D - V_star(phi) * y**2 + 0.5 * P**2 / y
    hit_turn.terminal = True
    hit_turn.direction = -1

    sol = solve_ivp(rhs, [tau_i, 1.2], [yi, phii, Pi, Si],
                    events=hit_turn, rtol=1e-12, atol=1e-14, max_step=0.005)
    yf, pb, Pb, S2d = sol.y_events[0][0]
    Lb = np.sqrt(yf)
    S1d = c_E * D**0.75 * V_star(pb)**(-0.25)
    return pb, Lb, Pb, S1d, S2d, S2d - S1d

for p0 in [4.9, 5.3, 5.579, 5.9, 6.3]:
    pb, Lb, Pb, S1, S2, dS = shoot_from_zero(p0)
    print(f"  phi(0)={p0:.4f} -> phi_b={pb:.6f} (dphi={pb-p0:+.2e}), P_phi(Lb)={Pb:+.4f}, S_1D={S1:.5f}, S_2D={S2:.5f}, dS={dS:+.5f}", flush=True)
