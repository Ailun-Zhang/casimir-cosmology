# PROVENANCE: 04_calculations/code/20261201_restructure/SIZE_problem/fable/s5_stationary.py (copied 2026-12-01 for package version 1.3.0)
"""s5_stationary.py
Finite-volume stationarity of the inflaton zero mode at the turn, V_eff'(phi_b; L_b) = 0 with
V_eff = V(phi) - Dtot(phi, L)/L^4, in three realisations:
 (a) scalaron coupled through the trace anomaly (matter in the Jordan frame of R + R^2):
     the couplings at the turn are taken at mu = e^{phi/sqrt6}/L, so D_SM runs with phi:
     Dtot = D0 [1 + rD (phi - phi_ref) - sqrt6 rD ln(L/L_ref)],  rD = dlnD/dphi ~ +1.1e-3.
 (b) the same with a heavy species of Jordan-frame mass mJ (Einstein-frame mass mJ e^{-phi/sqrt6}),
     nB periodic real scalars and nF AAA Weyl fermions: z = mJ L e^{-phi/sqrt6}.
 (c) a Z2-symmetric hilltop: the growing-mode transfer on the turning background.
Also the energy variance of the time-symmetric Gaussian as a function of its centre (rule A8/B3).
Units M=1, time 1/h.
"""
import math
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq, minimize_scalar
from scipy.special import gamma as Gam
import casimir_massive as cm

H = 6.1159966044e-6; D0 = 29.92; A = math.sqrt(2/3); S6 = math.sqrt(6.0)
C_SE = math.sqrt(12)*Gam(0.25)**2/(6*math.sqrt(2*math.pi))
PHIREF, LREF = 5.581793, 722.38
def U(p):   return 3*(1-math.exp(-A*p))**2
def Up(p):
    e = math.exp(-A*p); return 6*A*e*(1-e)
def Upp(p):
    e = math.exp(-A*p); return 6*A*A*e*(2*e-1)


class RModel:
    """All methods take lnL = ln(L M) to avoid overflow during long inflation."""
    def __init__(s, rD=0.0, mJ=0.0, nB=0, nF=0):
        s.rD, s.mJ, s.nB, s.nF = rD, mJ, nB, nF
    def z(s, p, lnL):
        a = lnL - p/S6
        return s.mJ*math.exp(a) if a < 50 else 1e30
    def dD(s, z):  return s.nB*cm.FB(z) + s.nF*cm.FF(z) if (s.mJ > 0 and z < 60) else 0.0
    def dDp(s, z): return s.nB*cm.FBp(z) + s.nF*cm.FFp(z) if (s.mJ > 0 and z < 60) else 0.0
    def Dtot(s, p, lnL): return D0*(1 + s.rD*(p-PHIREF) - S6*s.rD*(lnL-math.log(LREF))) + s.dD(s.z(p, lnL))
    def Dphi(s, p, lnL):
        z = s.z(p, lnL); return D0*s.rD - s.dDp(z)*z/S6
    def LDL(s, p, lnL):
        z = s.z(p, lnL); return -S6*D0*s.rD + z*s.dDp(z)
    def Lb(s, p, P=0.0):
        f = lambda L: 0.5*(P/(H*L**3))**2 + U(p) - s.Dtot(p, math.log(L))/(H*H*L**4)
        return brentq(f, 300, 3000, xtol=1e-12, rtol=1e-14)
    def force(s, p, L): return -Up(p) + s.Dphi(p, math.log(L))/(H*H*L**4)       # -V_eff' / h^2
    def SE(s, p):
        Lb = s.Lb(p); V = H*H*U(p)
        f = lambda th: math.sqrt(max(12*(s.Dtot(p, math.log(max(Lb*math.sin(th), 1e-9))) - V*(Lb*math.sin(th))**4), 0.0))*Lb*math.cos(th)
        return quad(f, 0, math.pi/2, limit=400, epsrel=1e-12)[0]
    def run(s, pb, P=0.0, rtol=1e-11):
        Lb = s.Lb(pb, P); v0 = P/(H*Lb**3); lLb = math.log(Lb); E0 = 1/(H*H*Lb**4)
        def rhs(t, y):
            n, hh, p, v = y; lnL = lLb + n; E = E0*math.exp(-4*n) if n < 150 else 0.0
            return [hh, -0.5*v*v + (2*s.Dtot(p, lnL)/3 - s.LDL(p, lnL)/6)*E, v, -3*hh*v - Up(p) + s.Dphi(p, lnL)*E]
        def end(t, y): return -(y[1]**2 + rhs(t, y)[1])
        end.terminal = True; end.direction = 1
        sol = solve_ivp(rhs, [0, 40000], [0, 0, pb, v0], method='DOP853', rtol=rtol, atol=1e-13, events=end, max_step=2.0)
        n, hh, p, v = sol.y[:, -1]
        return n, lLb + n + 0.25*math.log(3*hh*hh)


def varH_min(F, k, m):
    """min over the width s=<x^2> of Var H = 1/(32 m^2 s^2) + F^2 s + k^2 s^2/2 + k/(4m)."""
    f = lambda ls: 1/(32*m*m*math.exp(2*ls)) + F*F*math.exp(ls) + k*k*math.exp(2*ls)/2 + k/(4*m)
    r = minimize_scalar(f, bounds=(-40, 5), method='bounded', options={'xatol': 1e-10})
    return r.fun, math.exp(r.x/2)


if __name__ == '__main__':
    plain = RModel()
    size_ref = plain.run(PHIREF)[1]
    print('benchmark check: N_post(phi_ref) = %.4f' % plain.run(PHIREF)[0])
    print('\n(a) anomaly-coupled scalaron: stationary point of V_eff at the turn')
    for rD in [0.0005, 0.00112, 0.0016, 0.003]:
        mdl = RModel(rD=rD)
        ps = brentq(lambda p: mdl.force(p, mdl.Lb(p)), 5.0, 14.0, xtol=1e-12)
        Lb = mdl.Lb(ps); N, size = mdl.run(ps)
        k_ = abs(Upp(ps))*H*H; m = Lb**3; om = math.sqrt(k_)
        s_nat = math.sqrt(1/(2*m*om)); e = 0.05*s_nat
        A_ = (mdl.run(ps+e)[0]-mdl.run(ps-e)[0])/(2*e); B_ = (mdl.run(ps, 1.0)[0]-mdl.run(ps, -1.0)[0])/2.0
        sN = math.sqrt(A_**2*s_nat**2 + B_**2/(4*s_nat**2))
        print(f'  rD={rD:.5f}: phi_s={ps:.4f}  N_s={N:9.2f}  1.183/rD={1.183/rD:8.1f}  natural sigma_phi={s_nat:.4f}'
              f'  A={A_:.1f} B={B_:.4f}  sigma_N(natural)={sN:.1f}  floor={math.sqrt(abs(A_*B_)):.1f}')
    # energy variance of the time-symmetric Gaussian versus its centre
    print('\n  rule A8 extended to the centre: min over width of Var H, in units of its value at phi_s (rD=0.00112)')
    mdl = RModel(rD=0.00112); ps = brentq(lambda p: mdl.force(p, mdl.Lb(p)), 5.0, 14.0)
    def vmin(mdl, p):
        Lb = mdl.Lb(p); m = Lb**3
        return varH_min(-m*H*H*mdl.force(p, Lb), m*abs(Upp(p))*H*H, m)
    v0 = vmin(mdl, ps)[0]
    for p in [5.58, 6.5, 7.5, 8.5, ps, 9.5, 10.5, 12.0, 14.0]:
        v, w = vmin(mdl, p); vb, wb = vmin(plain, p)
        print(f'   phi_b={p:7.3f}:  Var*/Var*(phi_s) = {v/v0:10.3f}  (optimal width {w:.4f});   benchmark (rD=0): {vb/v0:10.3f}')

    print('\n(b) heavy species of Jordan-frame mass mJ: trap on the upper edge of its threshold (rD=0.00112 kept)')
    for nB, nF in [(6, 6), (24, 24)]:
        def eq(mJ):
            mdl = RModel(0.00112, mJ, nB, nF)
            # scan for the stable zero of the force (upper edge): force changes from + to -
            ps = np.linspace(3.5, 9.0, 1101); f = np.array([mdl.force(p, mdl.Lb(p)) for p in ps])
            idx = [i for i in range(len(ps)-1) if f[i] > 0 and f[i+1] <= 0]
            if not idx: return None, mdl
            i = idx[0]; return brentq(lambda p: mdl.force(p, mdl.Lb(p)), ps[i], ps[i+1], xtol=1e-13), mdl
        def yc(mJ):
            pe, mdl = eq(mJ); return (mdl.run(pe)[1] - size_ref) - 0.087
        try:
            mJ = brentq(yc, 0.03, 0.2, xtol=1e-9)
        except Exception as ex:
            print('  nB,nF =', nB, nF, ': no solution', ex); continue
        pe, mdl = eq(mJ); Lb = mdl.Lb(pe); N, size = mdl.run(pe); ze = mdl.z(pe, math.log(Lb))
        d = 1e-4
        om2 = -(mdl.force(pe+d, Lb)-mdl.force(pe-d, Lb))/(2*d)*H*H; om = math.sqrt(om2); m = Lb**3
        sphi = math.sqrt(1/(2*m*om)); sP = math.sqrt(m*om/2)
        e = 0.02*sphi; dP = 0.02*sP
        A_ = (mdl.run(pe+e)[1]-mdl.run(pe-e)[1])/(2*e); B_ = (mdl.run(pe, dP)[1]-mdl.run(pe, -dP)[1])/(2*dP)
        dy = (yc(mJ*1.0005)-yc(mJ/1.0005))/(2*math.log(1.0005))
        print(f'  nB={nB} nF={nF}: mJ = {mJ:.5f} M = {mJ*2.435e18:.3e} GeV ; phi_eq={pe:.4f} z_eq={ze:.3f} L_b={Lb:.1f} N_post={N:.3f}'
              f'  [0.75 (mJ L_b/z)^2 = {0.75*(mJ*Lb/ze)**2:.1f}]')
        print(f'      omega/h={om/H:.1f}  sigma_phi={sphi:.3e}  A={A_:.3f} B={B_:.3e}  sigma_y={math.sqrt(A_**2*sphi**2+B_**2*sP**2):.4f}'
              f'  floor={math.sqrt(abs(A_*B_)):.4f} ;  dy/dln(mJ) = {dy:.1f} -> window needs dmJ/mJ = {0.042/dy:.1e}')
        Slo, Seq, Shi = mdl.SE(pe-2.5), mdl.SE(pe), mdl.SE(pe+2.5)
        print(f'      barrier action: S_E(phi_eq-2.5)={Slo:.0f}  S_E(phi_eq)={Seq:.0f}  S_E(phi_eq+2.5)={Shi:.0f}')

    print('\n(c) Z2 hilltop: growing-mode transfer on L = L_b sqrt(cosh 2ht)')
    for eta0 in [0.0175, 0.05, 0.1, 0.3, 1.0, 5.0, 25.0, 170.0]:
        kap = 3*eta0; lam = (-3 + math.sqrt(9 + 4*kap))/2
        def rhs(t, y): return [y[1], -3*math.tanh(2*t)*y[1] + kap*y[0]]
        T = 12.0 + 4.0/max(lam, 0.3)
        s1 = solve_ivp(rhs, [0, T], [1, 0], rtol=1e-11, atol=1e-30, method='DOP853')
        s2 = solve_ivp(rhs, [0, T], [0, 1], rtol=1e-11, atol=1e-30, method='DOP853')
        m11 = s1.y[0, -1]*math.exp(-lam*T); m12 = s2.y[0, -1]*math.exp(-lam*T)
        mh = LREF**3*H                                   # m*h, so that dphi/d(ht) = P/(m h)
        s_nat = math.sqrt(1/(2*mh*math.sqrt(kap)))       # natural width of the inverted oscillator
        seff = math.sqrt(m11**2*s_nat**2 + m12**2/(4*s_nat**2*mh**2))
        sopt = math.sqrt(abs(m11*m12)/mh)                # floor-optimal amplitude
        print(f'  |eta_top|={eta0:8.4f}: lambda={lam:8.4f}/e-fold  m11={m11:.4f} m12={m12:.4f}  sigma_phi(nat)={s_nat:.4f}'
              f'  growing amplitude={seff:.4f} (floor {sopt:.4f})  sigma_N = 1.1107/lambda = {1.1107/lam:8.3f}'
              f'  N_post = {1/lam:.2f}*[ln(phi_e/{seff:.4f}) + 0.635]')
