# PROVENANCE: 04_calculations/code/20261201_restructure/SIZE_problem/fable/s4_trap.py (copied 2026-12-01 for package version 1.3.0)
"""s4_trap.py
Casimir trap of the inflaton zero mode at an enhanced-symmetry point (ESP) phi_0 on the plateau:
nF Weyl fermions (AAA) and/or nB real periodic scalars with mass m = g|phi-phi_0|.
Finite-volume potential:  V_eff(phi;L) = V(phi) - [D + nB F_B(z) + nF F_F(z)]/L^4,  z = g|phi-phi_0| L.
Minisuperspace Lagrangian  L^3[-3(Ldot/L)^2 + phidot^2/2 - V] + Dtot(phi,L)/L   (M=1).
Computes: barrier action S_E(phi_b) across the ESP; the trapped time-symmetric turning point;
N_post and present size; linear response (A,B) of the size to (phi_b,P_b) and the quantum spread
of the trap ground state.
Units: time in 1/h, y = ln(L0/d_LSS) with the paper's anchor.
"""
import math, sys
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
from scipy.special import gamma as Gam
import casimir_massive as cm

H = 6.1159966044e-6; D0 = 29.92; A = math.sqrt(2/3)
C_SE = math.sqrt(12)*Gam(0.25)**2/(6*math.sqrt(2*math.pi))
def U(p):   return 3*(1-math.exp(-A*p))**2
def Up(p):
    e = math.exp(-A*p); return 6*A*e*(1-e)


class Trap:
    def __init__(s, g, phi0, nB=0, nF=4):
        s.g, s.phi0, s.nB, s.nF = g, phi0, nB, nF
    def dD(s, z):  return s.nB*cm.FB(z) + s.nF*cm.FF(z)
    def dDp(s, z): return s.nB*cm.FBp(z) + s.nF*cm.FFp(z)
    def z(s, p, L): return s.g*abs(p-s.phi0)*L
    def Dtot(s, p, L): return D0 + s.dD(s.z(p, L))
    def Dphi(s, p, L):                                   # d Dtot / d phi
        return s.dDp(s.z(p, L))*s.g*L*math.copysign(1.0, p-s.phi0)
    def Lb(s, p, P=0.0):
        f = lambda L: 0.5*(P/(H*L**3))**2 + U(p) - s.Dtot(p, L)/(H*H*L**4)
        return brentq(f, 400, 1500, xtol=1e-12, rtol=1e-14)
    def force(s, p, L):                                  # -dV_eff/dphi in units h^2
        return -Up(p) + s.Dphi(p, L)/(H*H*L**4)
    def phi_eq(s):
        """trap minimum at the turn: force = 0 on the lower side of phi_0."""
        f = lambda p: s.force(p, s.Lb(p))
        lo = s.phi0 - 3.0/(s.g*722.0)
        return brentq(f, lo, s.phi0 - 1e-12, xtol=1e-15) if f(lo)*f(s.phi0-1e-12) < 0 else None
    def SE(s, p):
        Lb = s.Lb(p); V = H*H*U(p)
        f = lambda th: math.sqrt(max(12*(s.Dtot(p, Lb*math.sin(th)) - V*(Lb*math.sin(th))**4), 0.0))*Lb*math.cos(th)
        return quad(f, 0, math.pi/2, limit=400, epsabs=1e-9, epsrel=1e-12)[0]
    def run(s, pb, P=0.0, rtol=1e-11, full=False):
        Lb = s.Lb(pb, P); v0 = P/(H*Lb**3)
        def rhs(t, y):
            n, hh, p, v = y; L = Lb*math.exp(n); E = 1/(H*H*L**4); z = s.z(p, L)
            return [hh, -0.5*v*v + (2*s.Dtot(p, L)/3 - z*s.dDp(z)/6)*E, v, -3*hh*v - Up(p) + s.Dphi(p, L)*E]
        def end(t, y):
            return -(y[1]**2 + rhs(t, y)[1])
        end.terminal = True; end.direction = 1
        sol = solve_ivp(rhs, [0, 4000], [0, 0, pb, v0], method='DOP853', rtol=rtol, atol=1e-13,
                        events=end, max_step=0.5, dense_output=full)
        n, hh, p, v = sol.y[:, -1]
        out = (n, math.log(Lb) + n + 0.25*math.log(3*hh*hh))
        return out + (sol, Lb) if full else out


if __name__ == '__main__':
    plain = Trap(1.0, 50.0, 0, 0)                         # no species: benchmark plateau
    # reference: benchmark turning point with N_post = 68.3913  <->  y = 0
    pref = brentq(lambda p: plain.run(p)[0] - 68.3913, 5.5, 5.65, xtol=1e-12)
    size_ref = plain.run(pref)[1]
    yof = lambda size: size - size_ref
    print('reference phi_b = %.6f  (y=0);   benchmark dy/dphi = %.2f' %
          (pref, (plain.run(pref+1e-4)[1]-plain.run(pref-1e-4)[1])/2e-4))
    e = 1e-4; dP = 1.0
    Ab = (plain.run(pref+e)[1]-plain.run(pref-e)[1])/(2*e); Bb = (plain.run(pref, dP)[1]-plain.run(pref, -dP)[1])/(2*dP)
    print('benchmark response: A = %.3f  B = %.6f  floor sqrt|AB| = %.4f' % (Ab, Bb, math.sqrt(abs(Ab*Bb))))

    cases = [(0.1, 0, 4), (0.3, 0, 4), (1.0, 0, 4), (0.3, 0, 16), (1.0, 0, 16), (3.0, 0, 16)]
    for g, nB, nF in cases:
        print('\n=== ESP trap: g=%.2f  nB=%d  nF=%d ===' % (g, nB, nF))
        # choose phi_0 so that the trapped history lands at y = 0.087 (centre of the readable band)
        def ycen(p0):
            t = Trap(g, p0, nB, nF); pe = t.phi_eq()
            return yof(t.run(pe)[1]) - 0.087
        try:
            p0 = brentq(ycen, 5.40, 5.62, xtol=1e-10)
        except Exception as ex:
            print('  no solution:', ex); continue
        t = Trap(g, p0, nB, nF); pe = t.phi_eq(); Lb = t.Lb(pe)
        N, size, sol, _ = t.run(pe, full=True)
        # trap frequency at the turn and ground-state widths
        d = 1e-3/(g*Lb)
        om2 = -(t.force(pe+d, Lb) - t.force(pe-d, Lb))/(2*d)*H*H        # physical units (M=1)
        om = math.sqrt(om2); m = Lb**3
        sphi = math.sqrt(1/(2*m*om)); sP = math.sqrt(m*om/2)
        print('  phi_0 = %.6f   phi_eq = phi_0 - %.3e   L_b = %.2f (benchmark 722.4)   N_post = %.4f  y = %.4f'
              % (p0, p0-pe, Lb, N, yof(size)))
        print('  dy/dphi_0 = %.2f  -> window (0.042) needs phi_0 to %.1e' %
              ((ycen(p0+2e-4)-ycen(p0-2e-4))/4e-4, 0.042/((ycen(p0+2e-4)-ycen(p0-2e-4))/4e-4)))
        print('  trap at the turn: omega/h = %.1f, omega*L_b = %.4f, gap check omega/(2pi/L_b) = %.4f' %
              (om/H, om*Lb, om*Lb/(2*math.pi)))
        print('  ground state: sigma_phi = %.3e  sigma_P = %.1f   (benchmark minimal-variance packet: 9.7e-3, 51)' % (sphi, sP))
        # release: when does phi leave the trap (z > 4)?
        ts = np.linspace(0, min(sol.t[-1], 12), 6000); Y = sol.sol(ts)
        zz = np.array([t.z(Y[2, i], Lb*math.exp(Y[0, i])) for i in range(len(ts))])
        ir = np.argmax(zz > 4.0)
        print('  release (z=4) at n = ln(L/L_b) = %.3f  (L/L_b = %.2f), ht = %.3f' % (Y[0, ir], math.exp(Y[0, ir]), ts[ir]))
        # linear response around the trapped history
        eps = 0.02*sphi; dPp = 0.02*sP
        A_ = (t.run(pe+eps)[1]-t.run(pe-eps)[1])/(2*eps); B_ = (t.run(pe, dPp)[1]-t.run(pe, -dPp)[1])/(2*dPp)
        A2 = (t.run(pe+2*eps)[1]-t.run(pe-2*eps)[1])/(4*eps); B2 = (t.run(pe, 2*dPp)[1]-t.run(pe, -2*dPp)[1])/(4*dPp)
        sy = math.sqrt(A_**2*sphi**2 + B_**2*sP**2)
        print('  response: A = %.4f (%.4f)  B = %.3e (%.3e)   floor sqrt|AB| = %.4f' % (A_, A2, B_, B2, math.sqrt(abs(A_*B_))))
        print('  sigma_y (trap ground state) = %.4f   [A sigma_phi = %.4f, B sigma_P = %.4f]' % (sy, abs(A_)*sphi, abs(B_)*sP))
        # barrier weight across the ESP
        S0 = t.SE(p0); Sfar = t.SE(p0 - 40/(g*Lb)); Sb = C_SE*D0**0.75*(H*H*U(p0))**-0.25
        print('  barrier action: S_E(phi_0) = %.1f, just outside the ESP = %.1f, benchmark formula = %.1f ;  2*Delta S_E = %.1f'
              % (S0, Sfar, Sb, 2*(S0-Sfar)))
        xs = np.linspace(0, 6, 61)/(g*Lb)
        w = np.array([2*(t.SE(p0-x)-S0) for x in xs])
        iw = np.argmax(w < -1.0)
        print('  width of exp(2S_E) peak: falls by e at |phi-phi_0| = %.2e ; (ground-state sigma_phi = %.2e)' % (xs[iw], sphi))
