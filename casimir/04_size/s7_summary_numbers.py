# PROVENANCE: 04_calculations/code/20261201_restructure/SIZE_problem/fable/s7_summary_numbers.py (copied 2026-12-01 for package version 1.3.0)
"""s7_summary_numbers.py
Window probabilities for the size distributions produced by the routes of REPORT.md.
y = ln(L0/d_LSS); shortest cycle u = L0 exp(-s), s = A sigma_E sqrt(2/3) cos(theta),
A Rayleigh, theta uniform on (-pi/3, pi/3); readable: 0.985 <= u/d_LSS <= u_max.
"""
import math
import numpy as np
from scipy.optimize import brentq

def ensemble(sigE, nA=4000, nT=600):
    Ag = (np.arange(nA)+0.5)*8.0/nA; wA = Ag*np.exp(-Ag*Ag/2)*8.0/nA
    Tg = (np.arange(nT)+0.5)/nT*(2*math.pi/3)-math.pi/3
    s = (Ag[:, None]*sigE*math.sqrt(2/3)*np.cos(Tg)[None, :]).ravel()
    w = (wA[:, None]*np.ones(nT)[None, :]/nT).ravel()
    o = np.argsort(s); return s[o], np.cumsum(w[o])/w.sum()

yc = math.log(0.985); yg = np.linspace(-0.6, 1.4, 40001); dy = yg[1]-yg[0]
def P(sigE, umax):
    s, cdf = ensemble(sigE); F = lambda x: np.interp(x, s, cdf, left=0.0, right=1.0)
    return F(yg-yc)-F(yg-math.log(umax)), F(yg-yc)

pj, pn = P(0.104, 1.027)
print('ceiling: max_y P_joint = %.3f ; for a delta-function size the best P_cond = %.3f' % (pj.max(), (pj/np.maximum(pn, 1e-9))[pj.argmax()]))
print('\n(1) regular real state on the benchmark, p ~ exp(-alpha y), alpha = 1.79 (local slope of 2S_E):')
for um in (1.021, 1.027, 1.039):
    print('    u_max = %.3f: P_cond = %.4f' % (um, 1-math.exp(-1.79*math.log(um/0.985))))
print('    alpha needed for P_cond = 1/2 (u_max=1.027): %.1f' % (math.log(2)/math.log(1.027/0.985)))
print('\n(2) ESP trap: Gaussian of width sigma_y, centred at the best place')
for sig in (0.042, 0.055, 0.068, 0.085, 0.94):
    best = (0, 0, 0)
    for mu in np.linspace(-0.1, 0.3, 801):
        g = np.exp(-0.5*((yg-mu)/sig)**2)/(sig*math.sqrt(2*math.pi))
        pr = (g*pj).sum()*dy
        if pr > best[0]: best = (pr, mu, pr/((g*pn).sum()*dy))
    # tolerance on the centre: range of mu with P >= half the maximum
    mus = np.linspace(-0.4, 0.6, 2001)
    pr = np.array([(np.exp(-0.5*((yg-m)/sig)**2)/(sig*math.sqrt(2*math.pi))*pj).sum()*dy for m in mus])
    ok = mus[pr >= 0.5*best[0]]
    print('    sigma_y = %.3f: max P(read & no circles) = %.3f at y = %.3f (P_cond %.3f); half-maximum range of the centre: %.3f .. %.3f (width %.3f)'
          % (sig, best[0], best[1], best[2], ok.min(), ok.max(), ok.max()-ok.min()))
print('\n(3) momentum filter |Gamma(1+i sqrt6 P)|^2 = pi nu/sinh(pi nu): half-maximum at |P| = %.3f M (canonical P = L^3 dphi/dt)'
      % (brentq(lambda nu: math.pi*nu/math.sinh(math.pi*nu)-0.5, 0.1, 3)/math.sqrt(6)))
H = 6.1159966044e-6; Lb = 722.39
print('    -> dphi/dt at the turn / (h M) = %.2e ;  shift of N_post = B*P = %.4f' % (0.283/(Lb**3*H), 0.015123*0.283))
print('    Fourier kernel of the filter in phi: (pi/2) sech^2(phi/(2 sqrt6)), FWHM = %.2f M' % (2*2*math.sqrt(6)*math.acosh(math.sqrt(2))))
print('\n(4) dilaton-like coupling needed for alpha=16.6 in the regular state: dlnD/dphi = %.4f /M ; P(no circles | N>=58.2) ~ exp(%.0f)'
      % (-(16.6-1.79)*57.93/(1.5*11963.6), -16.6*(68.47-58.2)))
print('\n(5) Z2 hilltop |eta|=0.0175: N = 57.47 [ln(phi_e/0.031) + 0.635 +- 1.111]; phi_e=10: N = %.0f +- %.0f ;'
      ' P(N<68.5) = P(|zeta| > %.0f) = 0' % (57.47*(math.log(10/0.031)+0.635), 57.47*1.1107, math.exp((57.47*(math.log(10/0.031))-68.5)/57.47)))
