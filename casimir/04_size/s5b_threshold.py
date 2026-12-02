# PROVENANCE: 04_calculations/code/20261201_restructure/SIZE_problem/fable/s5b_threshold.py (copied 2026-12-01 for package version 1.3.0)
"""s5b_threshold.py
Anomaly-coupled scalaron (matter in the Jordan frame) with one heavy species of Jordan-frame mass mJ:
its Einstein-frame mass mJ e^{-phi/sqrt6} crosses the gap of the torus on the plateau, so the Casimir
coefficient steps up with phi.  The Casimir force (towards lighter species, larger phi) then falls off
no faster than the slope of the plateau (fermions: both ~ e^{-sqrt(2/3) phi}; boson zero modes: slower),
so V_eff has NO stable minimum, only one unstable stationary point phi_u at the lower edge of the step.
Finds phi_u, N_post, the size y = ln(L0/d_LSS), the natural spread and the barrier action.
"""
import math
import numpy as np
from scipy.optimize import brentq
from s5_stationary import RModel, H, D0, U, Up, PHIREF

plain = RModel(); size_ref = plain.run(PHIREF)[1]

def eq(mJ, nB, nF, rD=0.00112):
    mdl = RModel(rD, mJ, nB, nF)
    ps = np.linspace(3.0, 9.0, 1201); f = np.array([mdl.force(p, mdl.Lb(p)) for p in ps])
    idx = [i for i in range(len(ps)-1) if f[i] < 0 and f[i+1] >= 0]
    nstab = sum(1 for i in range(len(ps)-1) if f[i] > 0 and f[i+1] <= 0)
    mdl.nstab = nstab
    if not idx: return None, mdl
    i = idx[0]; return brentq(lambda p: mdl.force(p, mdl.Lb(p)), ps[i], ps[i+1], xtol=1e-13), mdl

for nB, nF in [(6, 6), (24, 24), (2, 1)]:
    print('\n=== heavy species: nB=%d periodic real scalars, nF=%d AAA Weyl ===' % (nB, nF))
    grid = np.exp(np.linspace(math.log(0.02), math.log(0.2), 25)); ys = []
    for mJ in grid:
        pe, mdl = eq(mJ, nB, nF)
        ys.append(None if pe is None else mdl.run(pe)[1] - size_ref)
    print('  mJ/M grid -> y:', ' '.join('%.4f:%s' % (m, 'none' if y is None else '%.2f' % y) for m, y in zip(grid[::3], ys[::3])))
    br = [(grid[i], grid[i+1]) for i in range(len(grid)-1) if ys[i] is not None and ys[i+1] is not None and (ys[i]-0.087)*(ys[i+1]-0.087) < 0]
    if not br:
        print('  no stationary turning point with y = 0.087 in the grid'); continue
    yc = lambda mJ: (lambda r: r[1].run(r[0])[1] - size_ref - 0.087)(eq(mJ, nB, nF))
    mJ = brentq(yc, br[0][0], br[0][1], xtol=1e-10)
    pe, mdl = eq(mJ, nB, nF); Lb = mdl.Lb(pe); N, size = mdl.run(pe); ze = mdl.z(pe, math.log(Lb))
    d = 1e-4
    kap = (mdl.force(pe+d, Lb)-mdl.force(pe-d, Lb))/(2*d)          # -V_eff''/h^2 > 0 : unstable
    om = math.sqrt(abs(kap))*H; m = Lb**3
    sphi = math.sqrt(1/(2*m*om)); sP = math.sqrt(m*om/2)
    R = []
    for fac in (0.02, 0.04):
        e = fac*sphi; dP = fac*sP
        A_ = (mdl.run(pe+e)[1]-mdl.run(pe-e)[1])/(2*e); B_ = (mdl.run(pe, dP)[1]-mdl.run(pe, -dP)[1])/(2*dP)
        R.append(math.sqrt(A_**2*sphi**2 + B_**2*sP**2))
    dy = (yc(mJ*1.0005)-yc(mJ/1.0005))/(2*math.log(1.0005))
    print('  mJ = %.5f M = %.3e GeV ; phi_eq = %.4f  z_eq = mJ L_b e^(-phi/sqrt6) = %.3f  L_b = %.1f  N_post = %.3f  y = %.4f'
          % (mJ, mJ*2.435e18, pe, ze, Lb, N, size-size_ref))
    print('  check N ~ 0.75 (mJ L_b/z_eq)^2 = %.1f ;  Einstein-frame mass at the turn = %.3e GeV ; 2pi/L_b = %.3e GeV'
          % (0.75*(mJ*Lb/ze)**2, mJ*math.exp(-pe/math.sqrt(6))*2.435e18, 2*math.pi/Lb*2.435e18))
    print('  unstable point: -d2V_eff/dphi2 / h^2 = %.4f (stable minima found: %d)  natural sigma_phi = %.3e ;  sigma_y (natural state) = %.3f (%.3f at doubled step)' % (kap, mdl.nstab, sphi, R[0], R[1]))
    e = 0.02*sphi; A_ = (mdl.run(pe+e)[1]-mdl.run(pe-e)[1])/(2*e); B_ = (mdl.run(pe, 1.0)[1]-mdl.run(pe, -1.0)[1])/2
    print('  response A = %.2f  B = %.5f  floor sqrt|AB| = %.3f' % (A_, B_, math.sqrt(abs(A_*B_))))
    print('  dy/dln(mJ) = %.1f  -> a window of 0.042 in ln L0 needs mJ to %.1e (relative)' % (dy, 0.042/dy))
    S = [mdl.SE(pe+x) for x in (-3.0, -1.5, 0.0, 1.5, 3.0)]
    print('  barrier action S_E at phi_eq + (-3,-1.5,0,1.5,3): ' + ' '.join('%.0f' % s for s in S))
    Dl = mdl.Dtot(pe-3.0, math.log(Lb)); Dh = mdl.Dtot(pe+3.0, math.log(Lb))
    print('  Casimir coefficient at L_b below/above the step: %.2f / %.2f' % (Dl, Dh))
