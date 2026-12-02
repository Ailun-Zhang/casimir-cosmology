import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, root

# ==============================================================================
# Route II: Self-consistent Euclidean Cigar Cap D^2 x T^2
# Metric: ds^2 = drho^2 + f(rho)^2 dtheta^2 + B(rho)^2 (dy^2 + dz^2)
# with theta, y, z in [0, 1]. Smooth tip at rho=0: f(0)=0, f'(0)=2*pi, B(0)=B0, B'(0)=0.
# Equator at rho=rho_max: K_ij = 0 => f'(rho_max) = 0, B'(rho_max) = 0.
#
# Euclidean Einstein equations (M_P_bar = 1):
#   I_E = int d^4x sqrt(g) [ -0.5 R + V + rho_Cas ]  (plus GHY = 0 at K_ij=0)
#   G^rho_rho   = B'^2/B^2 + 2 f' B'/(f B) = -V + T^rho_rho
#   G^theta_theta = 2 B''/B + B'^2/B^2     = -V + T^theta_theta
#   G^y_y = G^z_z = f''/f + B''/B + f' B'/(f B) = -V + T^y_y
#
# Check Bianchi identity (conservation nabla_mu T^mu_nu = 0):
#   d/drho (f B^2 T^rho_rho) = f' B^2 T^theta_theta + 2 f B B' T^y_y
#   i.e., T^rho_rho' + (f'/f)(T^rho_rho - T^theta_theta) + 2(B'/B)(T^rho_rho - T^y_y) = 0.
#
# Check exact flat-core (R^2 x T^2) stress tensor (report_c21 eq. v21-core):
#   Free SM (AAA on T^2, B=15, F=45): rho_core = -(73/3)*G / B^4 = -22.288496 / B^4.
#   Check! On R^2 x T^2, action density is -c_2 / B^4, so:
#     I_Cas = int drho f B^2 (-c_2 / B^4) = -c_2 int drho f / B^2.
#   Varying with respect to metric g_{ab}:
#     T_ab = (2/sqrt(g)) delta I_Cas / delta g^{ab}  (check sign: for I_V = +int sqrt(g) V,
#     delta(sqrt(g) V)/delta g^{ab} = -0.5 sqrt(g) g_ab V => T^a_b = -V delta^a_b. Matches!)
#   For I_Cas = -c_2 int drho sqrt(g_rr) sqrt(g_tt) (g_yy g_zz)^{-1/2}:
#     g^{rr}: delta/delta g^{rr} = -0.5 g_rr * (-c_2 / B^4) => T^rho_rho = +c_2 / B^4
#     g^{tt}: T^theta_theta = +c_2 / B^4
#     g^{yy}: sqrt(g_yy)^{-1} has power -1/2 in g_yy => +1/2 in g^{yy} =>
#             (2/sqrt(g)) * (+0.5 g_yy) * (-c_2 f / B^2) = -c_2 / B^4 => T^y_y = T^z_z = -c_2 / B^4!
#   Check conservation: T^rho_rho' = -4 c_2 B'/B^5.
#     (f'/f)(T^r - T^t) = 0.
#     2(B'/B)(T^r - T^y) = 2(B'/B)(2 c_2 / B^4) = +4 c_2 B'/B^5.
#     Sum = 0! EXACTLY CONSERVED FOR ANY f(rho), B(rho)!!
#   Check trace: T^r + T^t + T^y + T^z = c_2/B^4 + c_2/B^4 - c_2/B^4 - c_2/B^4 = 0! EXACT!
#
# Now let's ALSO check a conserved cigar+T^2 stress tensor that interpolates
# to the exact T^3 Casimir energy when f >= B!
# Actually, first let's solve the EXACT flat-core-stress model (c_2 / B^4) AND
# then an exact conserved functional I_Cas = -int drho f B^2 * [F(f/B) / B^4],
# wait: on a curved cigar, report_c21 line 69 says:
#   "Its magnitude changes by 0.26% for a cigar radius R_0 = L/2 and by less for larger radii."
# Wait: for a local functional I_Cas = -int drho (f/B^2) * Phi(u) where u = f/B?
# Wait: if f -> 0 at tip, on a flat torus u = f/B -> 0 would blow up, whereas on a
# smooth cigar the tip is R^2 x T^2 where Phi -> c_2 = 22.2885! And at the equator
# where f = B (cube), the T^3 Casimir coefficient is C_free = 42.74 (or C_eff = 29.92)!
# Let's first solve the EXACT ODE with pure R^2 x T^2 stress (c_2/B^4) -- which is
# exact for f >> B? No, exact for f << B (near tip) and gives an exact analytical test --
# AND THEN with an exact conserved smooth interpolation Phi(f/B) from c_2 (at tip) to C_eff (at f=B)!
# ==============================================================================

h = 6.1159966e-6
V0 = 3.0 * (0.98949 * h)**2  # V(phi_b) at reference phi_b = 5.5794
C_eff = 29.92
Lb_ref = (C_eff / V0)**0.25
c2_free = 22.288496
c2_eff = 0.70 * c2_free  # approx zero-mode reduction, also test free

print(f"Reference V0 = {V0:.6e}, Lb_ref = {Lb_ref:.3f}")
print(f"2*pi*Lb_ref^2 = {2*np.pi*Lb_ref**2:.4e}")

def solve_cigar_pure_core(B0, c2, V):
    """
    Integrate from rho = eps (near tip) outward with pure R^2 x T^2 stress:
      T^r = T^t = +c2 / B^4,  T^y = T^z = -c2 / B^4.
    ODEs:
      B'' = 0.5 * B * (-V + c2/B^4 - B'^2/B^2)
      f'' = f * (-V - c2/B^4 - B''/B - f' B'/(f B))
    Near rho=0:
      B(rho) = B0 + 0.5 * B2 * rho^2,  2 B2 / B0 = -V + c2/B0^4
      f(rho) = 2*pi * rho * (1 + (1/6) * f3 * rho^2),
        where f3 + B2/B0 = -V - c2/B0^4 => f3 = -0.5*V - 1.5*c2/B0^4
    """
    # Rescale to dimensionless units!
    # Natural length scale: L_s = (c2 / V)^(1/4), Wait: f'(0)=2*pi is dimensionless!
    # Look at the scaling symmetry of the ODE:
    # Let rho = L_s * r, B = L_s * b, f = L_s * F!
    # Wait: if we rescale ALL lengths by L_s = (c2/V)^(1/4):
    #   b''/b = 0.5 * (L_s^2 V) * (-1 + 1/b^4) - 0.5*(b'/b)^2
    # Wait: L_s^2 V = sqrt(c2 * V) = sqrt(c2) * sqrt(3) * Heff !!
    # So define the curvature length scale R_s = 1 / sqrt(V) = 1 / (sqrt(3) * Heff)!
    # Let rho = R_s * r,  B = L_s * b,  f = R_s * F (note f'(0) = 2*pi => dF/dr(0) = 2*pi!).
    # HOLD ON! CHECK THAT RESCALING!!
    #   dB/drho = (L_s / R_s) db/dr,  so B'/B = (1/R_s) (b'/b)!
    #   f'/f = (1/R_s) (F'/F)!
    #   G^r_r = (1/R_s^2) [ (b'/b)^2 + 2 (F'/F)(b'/b) ] = V [ -1 + 1/b^4 ]!
    #   Since 1/R_s^2 = V, V CANCELS COMPLETELY FROM THE ODEs!!
    #   AND ONLY ONE DIMENSIONLESS PARAMETER ENTERS: the ratio f_max / B_max = (R_s / L_s) * (F_max / b_max)!
    #   WAIT A SECOND!! CHECK R_s / L_s!!
    #   R_s / L_s = 1 / (sqrt(V) * (c2/V)^(1/4)) = 1 / (c2 * V)^(1/4) ~ 130 !!
    L_s = (c2 / V)**0.25
    R_s = 1.0 / np.sqrt(V)
    b0 = B0 / L_s

    eps = 1e-6
    b2 = 0.5 * b0 * (-1.0 + 1.0 / b0**4)
    f3 = -0.5 - 1.5 / b0**4
    b_init = b0 + 0.5 * b2 * eps**2
    bp_init = b2 * eps
    F_init = 2.0 * np.pi * eps * (1.0 + (1.0 / 6.0) * f3 * eps**2)
    Fp_init = 2.0 * np.pi * (1.0 + 0.5 * f3 * eps**2)

    # Action integral:
    # I_E = int drho f B^2 [ -0.5 R + V - c2/B^4 ]
    # Trace of Einstein eq: -R = G^mu_mu = -4 V + T^mu_mu = -4 V  (since Casimir is traceless!)
    # WAIT A SECOND!! CHECK THAT!!
    # R = 4 V EVERYWHERE!! (Because Casimir stress is traceless: T^mu_mu = 0 => R = -G^mu_mu = 4 V!)
    # Therefore: -0.5 R + V - c2/B^4 = -2 V + V - c2/B^4 = -V - c2/B^4 !!
    # (Wait: check GHY boundary term! At smooth tip rho=0, no boundary. At K_ij=0 equator, K=0 => GHY=0!)
    # So on-shell:
    #   I_E = -int_0^{r_max} (R_s dr) (R_s F) (L_s^2 b^2) * V * (1 + 1/b^4)
    #       = -(R_s^2 L_s^2 V) * int_0^{r_max} dr * F * b^2 * (1 + 1/b^4)
    #       = -L_s^2 * int_0^{r_max} dr * F * (b^2 + 1/b^2)  !!
    # WAIT A SECOND!! CHECK R_s^2 * L_s^2 * V = (1/V) * L_s^2 * V = L_s^2 = sqrt(c2 / V) !!
    # OH!! MY!! GOD!! IT SCALES AS M^2 * L_s^2 = M^2 * sqrt(c2 / V) ~ 5e5 !!

    def rhs(r, y):
        b, bp, F, Fp, I_dim = y
        bpp = 0.5 * b * (-1.0 + 1.0 / b**4 - (bp / b)**2)
        Fpp = F * (-1.0 - 1.0 / b**4 - bpp / b - (Fp / F) * (bp / b))
        dI = -F * (b**2 + 1.0 / b**2)
        return [bp, bpp, Fp, Fpp, dI]

    def hit_Fp0(r, y):
        return y[3]
    hit_Fp0.terminal = False
    hit_Fp0.direction = -1

    def hit_bp0(r, y):
        return y[1] if r > 1e-4 else 1.0
    hit_bp0.terminal = False
    hit_bp0.direction = -1

    def hit_F0(r, y):
        return y[2] if r > 1e-3 else 1.0
    hit_F0.terminal = True
    hit_F0.direction = -1

    sol = solve_ivp(rhs, [eps, 10.0], [b_init, bp_init, F_init, Fp_init, 0.0],
                    events=[hit_Fp0, hit_bp0, hit_F0], rtol=1e-11, atol=1e-13, max_step=0.02)
    return sol, L_s, R_s

print("\n=== Scanning b0 = B0 / L_s for pure R^2 x T^2 Casimir stress ===")
print(f"{'b0':>8}  {'r(Fp=0)':>9}  {'b(Fp=0)':>9}  {'bp(Fp=0)':>10}  {'F(Fp=0)':>9}  {'r(bp=0)':>9}  {'Fp(bp=0)':>10}  {'I_dim':>10}  {'f_eq/B_eq':>10}")
for b0 in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:
    L_s = (c2_eff / V0)**0.25
    sol, L_s, R_s = solve_cigar_pure_core(b0 * L_s, c2_eff, V0)
    r_F = sol.t_events[0][0] if len(sol.t_events[0]) > 0 else np.nan
    y_F = sol.y_events[0][0] if len(sol.y_events[0]) > 0 else [np.nan]*5
    r_b = sol.t_events[1][0] if len(sol.t_events[1]) > 0 else np.nan
    y_b = sol.y_events[1][0] if len(sol.y_events[1]) > 0 else [np.nan]*5
    ratio = (R_s / L_s) * y_F[2] / y_F[0] if not np.isnan(r_F) else np.nan
    print(f"{b0:8.3f}  {r_F:9.5f}  {y_F[0]:9.5f}  {y_F[1]:+10.5f}  {y_F[2]:9.5f}  {r_b:9.5f}  {y_b[3]:+10.5f}  {y_F[4]:+10.4f}  {ratio:10.3f}")
