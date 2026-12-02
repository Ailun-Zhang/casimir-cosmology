# PROVENANCE: 04_calculations/code/20261201_restructure/E2_survival_bound/b_eigen.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
"""Task B: concentration eigenvalue lambda_0 of 1_D(X) 1_D(Y) 1_D(X), [Y_A, X_B] = i hbar delta_AB, two modes.

lambda_0 = ||A||^2 with (A f)(y) = (2 pi hbar)^-1 int_D exp(-i y.x/hbar) f(x) d^2x on L^2(D)
(A^* A has the kernel K(x,x') = (2 pi hbar)^-2 int_D exp(i y.(x-x')/hbar) d^2y of the brief; the sign of the
exponent only conjugates K and leaves the spectrum unchanged).

Discretisation (Nystrom with symmetric weights, lambda_0 = sigma_max^2 of sqrt(w_i) A(x_i,x_j) sqrt(w_j)):
  * region D: boundary r = R(theta) piecewise linear between the bisected directions (48 + cusp refinement);
    angular Gauss-Legendre panels between consecutive knots (R is smooth inside each panel), radial Gauss-Legendre
    in rho = r/R(theta); node numbers per panel scale with the local phase range R^2/hbar; convergence by a x1.5
    refinement of every node number.
  * disk checks: (i) the same panel code with R = a, (ii) the independent Hankel form (m = 0 sector, which holds the
    top eigenvalue): kernel hbar^-1 J0(k r/hbar) on L^2([0,a], r dr), (iii) small-c limit lambda_0 -> (c/2)^2, c = a^2/hbar.
  * D contains its inscribed disk (radius min R) and lies in its circumscribed disk (radius max R), and lambda_0 is
    monotone in the region, so the two Hankel values bracket lambda_0(D); where the 2D matrix would exceed NMAX nodes
    (small G, lambda_0 -> 1) the inscribed-disk value is reported as a lower bound and B is quoted as >= that.

    python b_eigen.py            (reads RES/fatemap, writes RES/B_lambda0.csv, B_disk_checks.csv, B_lambda0.json)
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from scipy.special import j0
from scipy.sparse.linalg import svds
from scipy.interpolate import CubicSpline

from e2lib import RES  # noqa: E402  (package: work tree of this step, see e2lib.py)
NMAX = 7000
LAM_SKIP = 0.999      # inscribed-disk lambda_0 above this: B >= 0.99975, 2D solve skipped (near-degenerate top cluster)


def top_sv2(Mat):
    if Mat.shape[0] <= 1500:
        return float(np.linalg.svd(Mat.astype(np.complex128), compute_uv=False)[0] ** 2)
    s = svds(Mat, k=1, return_singular_vectors=False, tol=1e-7, ncv=40)
    return float(s[0] ** 2)


def build(P, W, hbar):
    n = len(W)
    sw = np.sqrt(W)
    Mat = np.empty((n, n), np.complex64)
    for i0 in range(0, n, 1000):
        ph = (P[i0:i0 + 1000] @ P.T) / hbar
        Mat[i0:i0 + 1000] = ((sw[i0:i0 + 1000, None] * sw[None, :] / (2 * np.pi * hbar)) * np.exp(-1j * ph)).astype(np.complex64)
    return Mat


def panel_nodes(th_k, R_k, hbar, fac=1.0):
    """Nodes for the star-shaped region with piecewise-linear R(theta) through the periodic knots (th_k, R_k)."""
    thp = np.r_[th_k, th_k[0] + 2 * np.pi]
    Rp = np.r_[R_k, R_k[0]]
    P, W = [], []
    for a in range(len(th_k)):
        t0, t1, r0, r1 = thp[a], thp[a + 1], Rp[a], Rp[a + 1]
        cmax = max(r0, r1) ** 2 / hbar
        m = max(2, int(np.ceil(fac * (1 + 0.8 * cmax * (t1 - t0)))))
        nr = int(np.ceil(fac * (6 + 0.7 * cmax)))
        xt, wt = np.polynomial.legendre.leggauss(m)
        tt = t0 + 0.5 * (t1 - t0) * (xt + 1)
        wtt = 0.5 * (t1 - t0) * wt
        Rt = r0 + (r1 - r0) * (tt - t0) / (t1 - t0)
        xr, wr = np.polynomial.legendre.leggauss(nr)
        rho, wrho = 0.5 * (xr + 1), 0.5 * wr
        RHO, TT = np.meshgrid(rho, tt, indexing="ij")
        RR = np.broadcast_to(Rt, RHO.shape)
        W.append(((wrho[:, None] * wtt[None, :]) * RHO * RR ** 2).ravel())
        P.append(np.c_[(RHO * RR * np.cos(TT)).ravel(), (RHO * RR * np.sin(TT)).ravel()])
    return np.vstack(P), np.concatenate(W)


def lam0_panels(th_k, R_k, hbar, fac=1.0, count_only=False):
    P, W = panel_nodes(th_k, R_k, hbar, fac)
    if count_only:
        return len(W)
    return top_sv2(build(P, W, hbar)), len(W)


def lam0_disk_hankel(a, hbar, fac=1.0):
    n = int(np.ceil(fac * (30 + 1.2 * a * a / hbar)))
    x, w = np.polynomial.legendre.leggauss(n)
    r, wr = 0.5 * a * (x + 1), 0.5 * a * w
    sw = np.sqrt(wr * r)
    Mat = sw[:, None] * j0(np.outer(r, r) / hbar) / hbar * sw[None, :]
    return float(np.linalg.svd(Mat, compute_uv=False)[0] ** 2)


def load_D(refine=True):
    rows = []
    for p in sorted((RES / "fatemap" / "bisect").glob("dir_*.json")):
        d = json.loads(p.read_text())
        rows.append((d["spec"]["theta"], d["result"]["a_crit"]))
    if refine:
        # cusp refinement near the rod direction 30 deg, mapped to all six images by the D3 symmetry of the E doublet
        # (rotations by 120 deg, reflection theta -> 180 deg - theta), which the 48-direction map obeys exactly
        for p in sorted((RES / "fatemap" / "refine").glob("ref_*.json")):
            d = json.loads(p.read_text())
            ph, a = d["spec"]["theta"], d["result"]["a_crit"]
            for k in range(3):
                for img in (ph, np.pi - ph):
                    rows.append((float(np.mod(img + 2 * np.pi * k / 3, 2 * np.pi)), a))
    rows.sort()
    th = np.array([r[0] for r in rows])
    R = np.array([r[1] for r in rows])
    return th, R


def make_Rfun(th, R, kind="linear"):
    thp = np.r_[th, 2 * np.pi]
    Rp = np.r_[R, R[0]]
    if kind == "spline":
        cs = CubicSpline(thp, Rp, bc_type="periodic")
        return lambda t: cs(np.mod(t, 2 * np.pi))
    return lambda t: np.interp(np.mod(t, 2 * np.pi), thp, Rp)


def main():
    import e2lib as E
    sf2 = E.SIG_FLOOR2
    Gs = np.unique(np.r_[np.geomspace(1, 400, 49), [2.395, 8.263, 45.10, 313.8], np.linspace(12, 30, 19)])
    out = {"sigma_floor2": sf2, "hbar_eff": "2 G sigma_floor^2", "NMAX": NMAX}
    t0 = time.time()
    # ---- disk checks
    disk = []
    a = 1.0
    thd = 2 * np.pi * np.arange(48) / 48
    for c in (0.1, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0):
        hb = a * a / c
        lh, lh2 = lam0_disk_hankel(a, hb), lam0_disk_hankel(a, hb, 1.5)
        l2, n1 = lam0_panels(thd, np.full(48, a), hb)
        l2b, n2 = lam0_panels(thd, np.full(48, a), hb, 1.5)
        disk.append(dict(c=c, hankel=lh, hankel_x1p5=lh2, panels2d=l2, panels2d_x1p5=l2b, nodes=[n1, n2],
                         small_c=(c / 2) ** 2))
        print("disk c=%5.2f hankel %.10f (x1.5 %.10f) 2D %.10f (x1.5 %.10f) N=%d,%d (c/2)^2 %.4g" % (
            c, lh, lh2, l2, l2b, n1, n2, (c / 2) ** 2), flush=True)
    out["disk_checks"] = disk
    # ---- region D
    variants = {"main": load_D(True), "unrefined48": load_D(False)}
    rows = []
    for kind, (th, R) in variants.items():
        Rmin, Rmax = float(R.min()), float(R.max())
        area = 0.5 * float(np.sum([(np.r_[R, R[0]][k] ** 2 + np.r_[R, R[0]][k] * np.r_[R, R[0]][k + 1] + np.r_[R, R[0]][k + 1] ** 2) / 3
                                   * (np.r_[th, th[0] + 2 * np.pi][k + 1] - np.r_[th, th[0] + 2 * np.pi][k]) for k in range(len(R))]))
        out.setdefault("areas", {})[kind] = area
        for G in Gs:
            if kind != "main" and not np.any(np.isclose(G, [8.263, 15.0, 20.0, 25.0, 45.10, 101.334, 313.8])):
                continue
            hb = 2 * G * sf2
            l_in, l_out = lam0_disk_hankel(Rmin, hb), lam0_disk_hankel(Rmax, hb)
            l_eq = lam0_disk_hankel(np.sqrt(area / np.pi), hb)
            n2 = lam0_panels(th, R, hb, 1.5, count_only=True)
            if n2 <= NMAX and l_in < LAM_SKIP:
                l1, n1 = lam0_panels(th, R, hb, 1.0)
                l2, n2 = lam0_panels(th, R, hb, 1.5)
                method, B = "panels2d", (1 + np.sqrt(l2)) / 2
            else:
                l1 = l2 = l_in
                n1 = n2 = 0
                method, B = "inscribed_disk_lower_bound", (1 + np.sqrt(l_in)) / 2
            rows.append(dict(variant=kind, G=float(G), hbar=hb, c_max=Rmax ** 2 / hb, lam0=l2, lam0_coarse=l1,
                             dlam=abs(l2 - l1), B=B, method=method, lam0_inscribed=l_in, lam0_circumscribed=l_out,
                             lam0_equal_area_disk=l_eq, nodes=[n1, n2]))
            print("%s G=%8.3f hbar=%.4g lam0=%.8f (coarse %.8f) B=%.6f %s  in %.6f out %.6f eq %.6f N=%d,%d [%.0fs]" % (
                kind, G, hb, l2, l1, B, method, l_in, l_out, l_eq, n1, n2, time.time() - t0), flush=True)
    out["rows"] = rows
    (RES / "B_lambda0.json").write_text(json.dumps(out, indent=1, default=float))
    with open(RES / "B_lambda0.csv", "w") as f:
        f.write("variant,method,G,hbar_eff,lambda0,lambda0_coarse,abs_diff,B,lambda0_inscribed_disk,"
                "lambda0_circumscribed_disk,lambda0_equal_area_disk,N_coarse,N_fine\n")
        for r in rows:
            f.write("%s,%s,%.6g,%.6g,%.10f,%.10f,%.3g,%.8f,%.10f,%.10f,%.10f,%d,%d\n" % (
                r["variant"], r["method"], r["G"], r["hbar"], r["lam0"], r["lam0_coarse"], r["dlam"], r["B"],
                r["lam0_inscribed"], r["lam0_circumscribed"], r["lam0_equal_area_disk"], r["nodes"][0], r["nodes"][1]))
    with open(RES / "B_disk_checks.csv", "w") as f:
        f.write("c,lambda0_hankel,lambda0_hankel_x1p5,lambda0_panels2d,lambda0_panels2d_x1p5,small_c_limit\n")
        for d in disk:
            f.write("%g,%.12f,%.12f,%.12f,%.12f,%.6g\n" % (d["c"], d["hankel"], d["hankel_x1p5"], d["panels2d"],
                                                         d["panels2d_x1p5"], d["small_c"]))


if __name__ == "__main__":
    main()
