import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.special import gamma as sp_gamma
from scipy.optimize import brentq

# ==============================================================================
# 1. Baseline calibration of the benchmark Starobinsky model (M_P_bar = 1)
# ==============================================================================
h = 6.1159966e-6
D = 29.92  # C_eff = N_C^eff * gamma_C with f_zm = 0.30
A_s_obs = 2.10e-9
y_anchor = 68.3913  # y = ln(L0 / d_LSS) = N_post - 68.3913 (from D119, f_zm=0.30, instant reh)
sqrt23 = np.sqrt(2.0 / 3.0)

def V_star(phi):
    e = np.exp(-sqrt23 * phi)
    return 3.0 * h**2 * (1.0 - e)**2

def dV_star(phi):
    e = np.exp(-sqrt23 * phi)
    return 6.0 * h**2 * sqrt23 * (1.0 - e) * e

def d2V_star(phi):
    e = np.exp(-sqrt23 * phi)
    return 6.0 * h**2 * (2.0 / 3.0) * e * (2.0 * e - 1.0)

def integrate_post_turn(phi_b, P_b=0.0, V_fn=V_star, dV_fn=dV_star, D_val=D):
    """Integrate Friedmann + KG from turning point H=0 to end of inflation (epsilon_H = 1)."""
    # At turn: 3 H^2 = 0 => V(phi_b) + P_b^2/(2 L_b^6) = D / L_b^4
    # Solve V L^6 - D L^2 + P_b^2/2 = 0 for largest positive root L_b
    Vb = V_fn(phi_b)
    if P_b == 0.0:
        Lb = (D_val / Vb)**0.25
    else:
        # u = L^2: V u^3 - D u + P_b^2/2 = 0
        f = lambda u: Vb * u**3 - D_val * u + 0.5 * P_b**2
        u0 = np.sqrt(D_val / Vb)
        u_sol = brentq(f, u0 * 0.5, u0 * 1.5)
        Lb = np.sqrt(u_sol)

    # Variables: [N, phi, phidot] where N = ln(L/Lb), t in units of 1/h
    # Using tau = h * t
    def rhs(tau, y):
        N, phi, v = y  # v = dphi/dtau = phidot / h
        L = Lb * np.exp(N)
        rho_phi = 0.5 * (h * v)**2 + V_fn(phi)
        rho_C = -D_val / L**4
        rho = rho_phi + rho_C
        # Use H from exact second Einstein eq to avoid sqrt(0) sign issue near turn
        return None

    # Better: evolve [N, H_dimless, phi, v] where H_dimless = H / h, v = phidot / h
    def rhs4(tau, y):
        N, Hh, phi, v = y
        L = Lb * np.exp(N)
        # Hdot = -0.5 * phidot^2 + (2/3) * D / L^4
        dHh = -0.5 * h * v**2 + (2.0 / 3.0) * D_val / (h * L**4)  # wait: d(H/h)/d(ht) = Hdot / h^2
        # Check: Hdot / h^2 = -0.5 * (phidot/h)^2 + (2/3) D / (h^2 L^4)
        dHh = -0.5 * v**2 + (2.0 / 3.0) * D_val / (h**2 * L**4)
        dv = -3.0 * Hh * v - dV_fn(phi) / h**2
        return [Hh, dHh, v, dv]

    def end_infl(tau, y):
        N, Hh, phi, v = y
        if N < 2.0:
            return 1.0
        # epsilon_H = -Hdot/H^2 = 1 => 0.5 * v^2 / Hh^2 = 1 (Casimir negligible at N>2)
        return 1.0 - 0.5 * v**2 / (Hh**2 + 1e-30)
    end_infl.terminal = True
    end_infl.direction = -1

    v0 = (P_b / Lb**3) / h
    sol = solve_ivp(rhs4, [0.0, 500.0], [0.0, 0.0, phi_b, v0],
                    events=end_infl, rtol=1e-12, atol=1e-14, max_step=0.2)
    N_end = sol.y_events[0][0][0]
    phi_end = sol.y_events[0][0][2]
    H_end = sol.y_events[0][0][1] * h
    # Check constraint residual at end
    L_end = Lb * np.exp(N_end)
    v_end = sol.y_events[0][0][3]
    res = abs(3 * H_end**2 - (0.5*(h*v_end)**2 + V_fn(phi_end) - D_val/L_end**4)) / (3 * H_end**2)
    return Lb, N_end, phi_end, H_end, res

print("=== 1. Baseline Starobinsky Verification ===")
for pb in [4.9, 5.3, 5.5, 5.579356768512762, 5.58363, 5.7, 5.9, 6.3]:
    Lb, Np, pe, He, res = integrate_post_turn(pb)
    print(f"phi_b={pb:10.6f}  Lb={Lb:8.3f}  N_post={Np:8.4f}  y={Np-y_anchor:+8.4f}  res={res:.2e}")

# Verify A, B, and sigma_N_floor at ref phi_b
phi_ref = 5.579356768512762
eps_phi = 1e-6
eps_P = 1e-3
Lb0, N0, _, _, _ = integrate_post_turn(phi_ref, 0.0)
_, N_p, _, _, _ = integrate_post_turn(phi_ref + eps_phi, 0.0)
_, N_m, _, _, _ = integrate_post_turn(phi_ref - eps_phi, 0.0)
A_lin = (N_p - N_m) / (2 * eps_phi)
_, N_Pp, _, _, _ = integrate_post_turn(phi_ref, eps_P)
_, N_Pm, _, _, _ = integrate_post_turn(phi_ref, -eps_P)
B_lin = (N_Pp - N_Pm) / (2 * eps_P)
sigma_floor = np.sqrt(abs(A_lin * B_lin))
Heff0 = np.sqrt(V_star(phi_ref) / 3.0)
X0 = Lb0**3 * Heff0
tau0_H = np.sqrt(np.pi) * sp_gamma(0.75) / sp_gamma(0.25)
print(f"\nRef phi_b = {phi_ref:.6f}:")
print(f"  A = {A_lin:.4f} (D119: 57.9325)")
print(f"  B = {B_lin:.7f} (D119: 0.0150928)")
print(f"  sigma_N_floor = {sigma_floor:.5f} (D119: 0.93508)")
print(f"  tau0 * Heff = {tau0_H:.6f}, analytic B = A * tau0/Lb^3 = {A_lin * tau0_H / X0:.7f}")

# ==============================================================================
# 2. Exact 2D Euclidean (L_E, phi) integration in forbidden region L < L_b
# ==============================================================================
print("\n=== 2. Exact 2D Euclidean Solution in L < L_b ===")
c_E = np.sqrt(12.0) * sp_gamma(0.25)**2 / (6.0 * np.sqrt(2.0 * np.pi))

def solve_2d_euclidean(phi_b):
    """
    Euclidean EOM with tau_dimless = h * tau:
      3 H_E^2 = 0.5 * phi'^2 + D / L^4 - V(phi)
      L' = H_E * L  (H_E <= 0 as L shrinks from Lb to 0)
      phi'' + 3 H_E phi' - V'(phi) = 0  (Euclidean: potential inverted -> +V' drives phi up!)
      dH_E/dtau = -0.5 * phi'^2 - (2/3) D / L^4
    Check: d/dtau (3 H_E^2) = 6 H_E dH_E = -3 H_E phi'^2 - 4 H_E D / L^4
           d/dtau (0.5 phi'^2 + D/L^4 - V) = phi'(-3 H_E phi' + V') - 4 H_E D / L^4 - V' phi'
                                           = -3 H_E phi'^2 - 4 H_E D / L^4. EXACT!
    On-shell Euclidean action (with GHY boundary term):
      I_E = int_0^{tau_0} dtau * L^3 * [ -3 H_E^2 + 0.5 phi'^2 + V(phi) - D/L^4 ]
          = int_0^{tau_0} dtau * L^3 * [ 2 V(phi) - 2 D / L^4 ]
    Note: for frozen phi = phi_b, 2(L^3 V - D/L) = -2 * 3 H_E^2 L^3 = -6 L L'^2,
          so -I_E = int 6 L |L'| dL = int_0^{Lb} sqrt(12 (D - V L^4)) dL = S_E^(1D)!
    Wait: check factor of 2!
    In canonical form: S_HJ = int (p_L dL + P_phi dphi) = int (-6 L L'^2 + L^3 phi'^2) dtau
                            = int L^3 (-6 H_E^2 + phi'^2) dtau = int L^3 (2 V - 2 D/L^4) dtau!
    Wait: for frozen phi, S_HJ = -int 6 L L'^2 dtau = -int_0^{Lb} 6 L |L'| dL.
    Since 3 (L'/L)^2 = D/L^4 - V => |L'| = sqrt((D/L^2 - V L^2)/3),
    6 L |L'| = sqrt(36 L^2 (D/L^2 - V L^2)/3) = sqrt(12 (D - V L^4))!
    EXACT MATCH!! So S_E^(2D) = -I_E = int_0^{tau_0} dtau * (2 D / L - 2 L^3 V(phi))!
    """
    Vb = V_star(phi_b)
    Lb = (D / Vb)**0.25
    S_1d = c_E * D**0.75 * Vb**(-0.25)

    # Better to integrate with u = L / Lb from u = 1 down to u = 1e-6!
    # Wait: at u = 1, L' = 0 so du/dtau = 0; integrate in tau from 0 until L/Lb = 1e-5!
    def rhs(tau, y):
        # y = [L, Hh, phi, v, S_acc]  (tau = h*t_E, Hh = H_E/h <= 0, v = (dphi/dt_E)/h)
        L, Hh, phi, v, S_acc = y
        dL = Hh * L
        dHh = -0.5 * v**2 - (2.0 / 3.0) * D / (h**2 * L**4)
        dv = -3.0 * Hh * v + dV_star(phi) / h**2
        dS = (2.0 * D / L - 2.0 * L**3 * V_star(phi)) / h
        return [dL, dHh, v, dv, dS]

    def hit_small_L(tau, y):
        return y[0] / Lb - 1e-4
    hit_small_L.terminal = True
    hit_small_L.direction = -1

    sol = solve_ivp(rhs, [0.0, 2.0], [Lb, 0.0, phi_b, 0.0, 0.0],
                    events=hit_small_L, rtol=1e-12, atol=1e-14)
    L_f, Hh_f, phi_f, v_f, S_2d = sol.y[:, -1]
    P_phi_f = L_f**3 * (h * v_f)
    # Check remaining integral from L_f to 0 in kination regime:
    # 3 H_E^2 ~ 0.5 (P_phi / L^3)^2 => |H_E| ~ P_phi / (sqrt(6) L^3)
    # int_0^{L_f} (2 D / L) dL / (L |H_E|) = int_0^{L_f} (2 sqrt(6) D / P_phi) L dL = sqrt(6) D L_f^2 / P_phi
    S_tail = np.sqrt(6.0) * D * L_f**2 / abs(P_phi_f) if abs(P_phi_f) > 0 else 0.0
    # Check kinetic vs Casimir ratio at end
    kin_ratio = (0.5 * (h * v_f)**2) / (D / L_f**4)
    # Check constraint residual
    res = abs(3 * (h*Hh_f)**2 - (0.5*(h*v_f)**2 + D/L_f**4 - V_star(phi_f))) / (3*(h*Hh_f)**2)
    return S_1d, S_2d + S_tail, S_2d + S_tail - S_1d, P_phi_f, phi_f, kin_ratio, res

for pb in [4.5, 4.9, 5.3, 5.5793568, 5.9, 6.3]:
    S1, S2, dS, Ppf, phif, kr, res = solve_2d_euclidean(pb)
    print(f"phi_b={pb:9.6f}  S_1D={S1:10.4f}  S_2D={S2:10.4f}  dS={dS:+10.5f}  P_phi(0)={Ppf:9.4f}  phi(1e-4Lb)={phif:6.2f}  kin/Cas={kr:.2e}  res={res:.2e}")
