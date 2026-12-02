# PROVENANCE: 04_calculations/code/20261201_restructure/E9_beginnings/t0_checks.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
"""t0: validation of e9lib against known numbers (cube, BCC, kappa, limits) and of the equations of motion."""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import e9lib as E

out = {}
cd = E.CasDiag()
cg = E.Cas()
t0 = time.perf_counter()

# ---- cube
F1, dF1 = cd(np.ones(3))
F1g, dF1g = cg(np.eye(3))
out["Z_cube_diag"] = F1
out["Z_cube_general"] = F1g
out["Z_cube_ref"] = 421.82711072027
print("cube  Z diag %.11f  general %.11f  ref 421.82711072027" % (F1, F1g))
print("      dF/dln a =", dF1, " (-4F/3 = %.9f)" % (-4 * F1 / 3))
# lam independence
for lam in (0.4, 1.0, 2.5):
    print("      lam %.1f: diag %.12f general %.12f" % (lam, cd(np.ones(3), lam)[0], cg(np.eye(3), lam)[0]))

# ---- BCC: primitive vectors (-1,1,1)/2 etc; Gram matrix normalised to det 1
A = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], float) / 2
G = A @ A.T
G /= np.linalg.det(G) ** (1 / 3)
Fb, dFb = cg(G)
out["Z_bcc"] = Fb
print("BCC   Z %.11f  ref 367.83596045036" % Fb)

# ---- gradient check by finite differences (general, random shape)
rng = np.random.default_rng(1)
B = rng.normal(size=(3, 3)) * 0.3
h = (np.eye(3) + B) @ (np.eye(3) + B).T * 1.3
F, dF = cg(h)
num = np.zeros((3, 3))
eps = 1e-5
for i in range(3):
    for j in range(i, 3):
        dh = np.zeros((3, 3))
        dh[i, j] = dh[j, i] = eps
        num_ij = (cg(h + dh, grad=False)[0] - cg(h - dh, grad=False)[0]) / (2 * eps)
        num[i, j] = num[j, i] = num_ij / (1.0 if i == j else 2.0)
print("grad check general: max abs diff %.2e (rel to max %.2e)" % (np.max(np.abs(num - dF)), np.max(np.abs(dF))))
print("      homogeneity tr(h dF) + 2F = %.2e" % (np.trace(h @ dF) + 2 * F))
out["grad_err_general"] = float(np.max(np.abs(num - dF)) / np.max(np.abs(dF)))

# ---- diagonal vs general for an anisotropic box, and gradient
a = np.array([2.3, 0.7, 1.1])
Fd, dFd = cd(a)
Fg, dFg = cg(np.diag(a ** 2))
print("diag vs general: F %.10f %.10f ; dF/dln a %s vs %s" % (Fd, Fg, dFd, 2 * a ** 2 * np.diag(dFg)))
out["diag_vs_general"] = float(abs(Fd - Fg) / abs(Fg))
num = np.array([(cd(a * np.exp(eps * np.eye(3)[i]))[0] - cd(a * np.exp(-eps * np.eye(3)[i]))[0]) / (2 * eps) for i in range(3)])
print("grad check diag: ", np.max(np.abs(num - dFd)))

# ---- kappa at the cube: Hessian of Z along beta_d, beta_d2 (diag) and along X_A (general) by differences of grads
def Zbeta(vec):
    from scipy.linalg import expm
    Gm = expm(2 * np.einsum("a,aij->ij", vec, E.BASIS))
    return cg(Gm, grad=False)[0]
d = 2e-3
kap = []
for A_ in range(5):
    e = np.zeros(5)
    e[A_] = d
    lamA = (Zbeta(e) - 2 * F1g + Zbeta(-e)) / d ** 2
    kap.append(3 * lamA / F1g)
print("kappa (free): ", np.round(kap, 5), " ref +13.52858 (x2), -6.35239 (x3); sum %.4f" % sum(kap))
out["kappa_free"] = kap

# ---- decompactification limits
c2 = E.c2_SM()
print("c2 (square T^2, AA, B=15, F=45) = %.8f ; 25 G = %.8f" % (c2, 25 * E.CATALAN))
print("c2 with B=14 (no graviton)      = %.8f ; 73 G/3 = %.8f" % (E.c2_SM(wB=14.0), 73 * E.CATALAN / 3))
c1 = E.c1_SM()
print("c1 (A cycle) = %.8f" % c1)
out.update(c2=c2, c1=c1)
for r in (4.0, 16.0, 64.0, 256.0, 1000.0):
    Fr, dFr = cd(np.array([1.0, 1.0, r]))
    print("rod r=%7.1f: F/pi^2 = %.8f ; c2 + 5 pi/r^2 = %.8f ; diff %.2e" % (r, Fr / np.pi ** 2, c2 + 5 * np.pi / r ** 2,
                                                                          Fr / np.pi ** 2 - c2 - 5 * np.pi / r ** 2))
z32 = 9.0336217   # sum' (m^2+n^2)^(-3/2) = 4 zeta(3/2) beta(3/2)
for r in (4.0, 16.0, 64.0, 256.0):
    Fr, dFr = cd(np.array([1.0, r, r]))
    lead = c1 + 15 * (np.pi / 2) * z32 / r ** 3 / np.pi ** 2
    print("slab r=%6.1f: F/pi^2 = %.8f ; c1 + (15/2pi) Z_{3/2}/r^3 = %.8f ; diff %.2e" % (r, Fr / np.pi ** 2, lead,
                                                                                    Fr / np.pi ** 2 - lead))

# ---- dynamics: cubic turning solution L = sqrt(cosh 2t), and constraint conservation
for f0 in (0.0, 0.3):
    m = E.DiagModel(f0)
    y0 = m.turn_data(np.zeros(3))
    from scipy.integrate import solve_ivp
    sol = solve_ivp(m.rhs, (0, 3.0), y0, method="DOP853", rtol=1e-11, atol=1e-13)
    L = np.exp(sol.y[0, -1])
    print("f0=%.1f cube: a(0) = %.12f, a(3)/sqrt(cosh 6) - 1 = %.2e, constraint %.2e" %
          (f0, np.exp(y0[0]), L / np.sqrt(np.cosh(6.0)) - 1, m.constraint(sol.y[:, -1])))
# linear transfer m11 for a small aspect offset, f0 = 0.3: expect 10.5542 (kappa_E = 19.3237)
m = E.DiagModel(0.3, rtol=1e-11, atol=1e-13)
eps = 1e-5
y0 = m.turn_data(E.g_from_aspect(0.0, eps))
r = m.evolve(y0)
bd, bd2 = E.aspect_from_g(r["x_final"])
print("m11 (aspect, f0=0.3) = %.5f (ref 10.5542), fate %s" % (bd2 / eps, r["fate"]))
out["m11_aspect_f03"] = bd2 / eps
m0 = E.DiagModel(0.0, rtol=1e-11, atol=1e-13)
r = m0.evolve(m0.turn_data(E.g_from_aspect(0.0, eps)))
out["m11_aspect_free"] = E.aspect_from_g(r["x_final"])[1] / eps
print("m11 (aspect, free)   = %.5f" % out["m11_aspect_free"])

# general model vs diagonal model on an anisotropic start
mf = E.FullModel(0.3)
g = E.g_from_aspect(0.03, 0.02)
yd = m.turn_data(g)
yf = mf.turn_data(np.diag(np.exp(2 * g)))
rd = m.evolve(yd)
rf = mf.evolve(yf)
print("diag vs full fate:", rd["fate"], rf["fate"], " final g diag:", rd.get("x_final"),
      " full:", 0.5 * np.log(np.diag(rf["G_final"])) if "G_final" in rf else None)
print("full-model constraint at end: %.2e ; nfev diag %d, full %d" % (mf.constraint(rf["y"]), rd["nfev"], rf["nfev"]))
print("wall %.1f s" % (time.perf_counter() - t0))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # package: shape chain shim
import _shape_paths as WP  # noqa: E402
json.dump(out, open(os.path.join(str(WP.wdir("v13/E9_beginnings")), "t0_checks.json"), "w"), indent=1, default=float)
