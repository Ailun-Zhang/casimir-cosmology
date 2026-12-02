import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# ==============================================================================
# 1. Exact Higgs matching shift for Route V (larger r -> smaller Lb, higher mu_b)
# ==============================================================================
mt_ref = 172.60
def sm_rge(t, y):
    gY, g2, g3, yt, lam = y
    k1 = 1.0 / (16.0 * np.pi**2)
    k2 = k1**2
    b1_gY = (41.0 / 6.0) * gY**3
    b1_g2 = (-19.0 / 6.0) * g2**3
    b1_g3 = -7.0 * g3**3
    b1_yt = yt * (4.5 * yt**2 - 8.0 * g3**2 - 2.25 * g2**2 - (17.0 / 12.0) * gY**2)
    b1_lam = (24.0 * lam**2 - 3.0 * lam * (gY**2 + 3.0 * g2**2 - 4.0 * yt**2)
              + (3.0 / 8.0) * (gY**4 + 2.0 * gY**2 * g2**2 + 3.0 * g2**4) - 6.0 * yt**4)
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
    return [k1*b1_gY+k2*b2_gY, k1*b1_g2+k2*b2_g2, k1*b1_g3+k2*b2_g3, k1*b1_yt+k2*b2_yt, k1*b1_lam+k2*b2_lam]

def get_bc(mt=172.60, dyt=-0.00118):
    return [0.35761 + 0.00011*(mt-173.1), 0.64822 + 0.00004*(mt-173.1),
            1.1666 + 0.00314*(0.1180-0.1184)/0.0007 - 0.00046*(mt-173.1),
            0.93558 + 0.00550*(mt-173.1) - 0.00042*(0.1180-0.1184)/0.0007 + dyt,
            0.12604 + 0.00206*(125.13-125.15) - 0.00004*(mt-173.1)]

sol = solve_ivp(sm_rge, [0.0, np.log(1e18 / mt_ref)], get_bc(), dense_output=True, rtol=1e-11, atol=1e-13)
print("=== 1. Higgs Matching Scale Shift Across Route V Models ===")
for name, Lb, r_t in [
    ("Benchmark Starobinsky", 722.4, 0.00346),
    ("T-model alpha=9", 432.0, 0.0267),
    ("Monomial p=0.4", 424.9, 0.0284),
    ("Monomial p=0.5", 401.2, 0.0354),
    ("Extra dark d.o.f. (25x D)", 1627.7, 0.00346),
]:
    mu = 2.435e18 / Lb
    gY, g2, g3, yt, lam = sol.sol(np.log(mu / mt_ref))
    # eta_inf = 1.31103 / (Heff * Lb); since Heff * Lb = (C_eff/3)^(1/4) * Heff^(1/2) ~ r^{1/4} * (D/D_SM)^{1/4}
    eta_inf = 299.84 * (0.00346 / r_t)**0.25 if "dark" not in name else 299.84 * (25.0)**(-0.25)
    # Paper prd_s09 line 23: across 1e-3 <= r <= 1e-2 (1 decade in r), m_c moves by +-0.067 GeV (i.e. 0.134 GeV/decade)
    dmt_est = 0.134 * np.log10(r_t / 0.00346)
    print(f"  {name:26s}: mu_b={mu:.2e} GeV, lam(mu_b)={lam:+.5f}, g3={g3:.4f}, eta_inf={eta_inf:5.1f}, |d_mt_crit|~{abs(dmt_est):.3f} GeV")

# ==============================================================================
# 2. Check T^2 shape instability on S^2_+ x T^2 & exact flat-core Hessian
# ==============================================================================
print("\n=== 2. T^2 Aspect Hessian on S^2_+ x T^2 Cigar Cap ===")
# From report_c21 line 71: for SM on R^2 x T^2 with AAA fermions,
#   rho_core = -22.2885 / B^4
#   aspect Hessian = -401.4 / B^4, shear Hessian = +223.1 / B^4
# Normalized stiffness kappa = |Hessian| / (2 * |rho_core|) or check exact convention from T^3!
# On T^3 (free SM): rho_C = -42.74 / L^4, kappa_E = 13.53 (prd_s04 Table tab:pa-fzero).
# Check how kappa_A is defined in the shape EOM:
#   ddot(beta) + 3 H dot(beta) - kappa_A * (2 H_eff^2 / cosh^2(2 H_eff t)) * beta = 0
# From L = 0.5 L^3 dot(beta)^2 - L^3 * rho_C(beta), with rho_C(beta) = rho_C(0) * (1 + c_A beta^2):
#   EOM: ddot(beta) + 3 H dot(beta) + (2 c_A rho_C(0) / L^0) beta = 0
#   Wait: at turn, rho_C(0) = -3 H_eff^2 (L_b/L)^4, so +2 c_A rho_C(0) = -6 c_A H_eff^2 / cosh^2(2 H_eff t)
#   => kappa_A = 3 * c_A = (3 / 2) * (d^2 rho_C / d beta^2) / |rho_C|  (with rho_C = -|rho_C| - 0.5 |Hess| beta^2)!
# Let's check for T^2:
#   On T^2, B_y = B e^{beta}, B_z = B e^{-beta} (or B e^{beta/sqrt(2)}, B e^{-beta/sqrt(2)} for unit-norm X = diag(1,-1)/sqrt(2)):
#   |Hess| / |rho_core| = 401.4 / 22.2885 = 18.01!
#   So kappa_T2_aspect ~ 18.01 (or 1.5 * 18.01 = 27.0 depending on normalization) -- EVEN MORE UNSTABLE than T^3!
print(f"  |Hess_aspect| / |rho_core| on R^2 x T^2 = {401.4 / 22.2885:.2f}")
print(f"  |Hess_shear|  / |rho_core| on R^2 x T^2 = {223.1 / 22.2885:.2f}")

# ==============================================================================
# 3. Check 2D Squeezed Non-Gaussian Theta-Cat State Energy Cost (Route VIII)
# ==============================================================================
print("\n=== 3. Non-Gaussian Theta-Squeezed Cat State Check ===")
A_lin = 57.9325
B_lin = 0.0150928
Lb0 = 722.388
E_C = 29.92 / Lb0  # = 0.041418 M
sig_floor = np.sqrt(A_lin * B_lin)
# To squeeze Q = A dphi + B dP to width dQ = 0.021 (half window),
# we need dQbar >= sig_floor^2 / dQ = 0.8744 / 0.021 = 41.6 e-folds!
# In the cat state |psi> = (|zeta> + Theta|zeta>)/sqrt(2), with <Q^2>_zeta = dQ^2 and <Qbar^2>_zeta = dQbar^2:
#   dphi = (Q + Qbar)/(2 A) => sig_phi ~ dQbar / (2 A)
#   dP   = (Q - Qbar)/(2 B) => sig_P   ~ dQbar / (2 B)
for dQ in [0.021, 0.05, 0.10]:
    dQbar = sig_floor**2 / dQ
    squeeze_er = sig_floor / dQ
    sig_phi = dQbar / (2.0 * A_lin)
    sig_P = dQbar / (2.0 * B_lin)
    E_kin = 0.5 * sig_P**2 / Lb0**3
    print(f"  dQ={dQ:.3f}: e^r={squeeze_er:5.1f}, dQbar={dQbar:5.1f} e-folds, sig_phi={sig_phi:.3f} M, sig_P={sig_P:7.1f}, E_kin/|E_C|={E_kin/E_C*100:6.2f}%")
