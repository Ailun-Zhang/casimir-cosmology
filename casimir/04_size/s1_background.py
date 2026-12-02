# PROVENANCE: 04_calculations/code/20261201_restructure/SIZE_problem/fable/s1_background.py (copied 2026-12-01 for package version 1.3.0)
"""s1_background.py  (SIZE problem, independent attempt)
Background family of time-symmetric turning points, barrier action S_E(phi_b),
and window probabilities for several priors on N_post.
Units: reduced Planck mass M=1; time in 1/h.
"""
import math
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.special import gamma as Gam
from scipy.optimize import brentq

H = 6.1159966044e-6          # h/M (A_s-calibrated, from the paper)
D = 29.92                    # C_eff = N_C^eff * gamma_C  (f_zm = 0.30)
A = math.sqrt(2.0/3.0)
C_SE = math.sqrt(12)*Gam(0.25)**2/(6*math.sqrt(2*math.pi))   # S_E = C_SE D^(3/4) V^(-1/4)
Y_ANCHOR = 68.3913           # y = ln(L0/d_LSS) = N_post - Y_ANCHOR (paper's anchor, f_zm=0.30)


def U(p):  return 3*(1-np.exp(-A*p))**2          # V/h^2
def Up(p):
    e = np.exp(-A*p); return 6*A*e*(1-e)
def Lb(p): return (D/(H*H*U(p)))**0.25
def SE(p): return C_SE*D**0.75*(H*H*U(p))**-0.25


def traj(phib, rtol=1e-10):
    """Time-symmetric turning point at phi_b (P_b=0); returns N_post and size offset."""
    ub = U(phib)
    def rhs(t, y):
        n, hh, p, v = y
        c = ub*np.exp(-4*n)
        return [hh, -0.5*v*v + 2*c/3, v, -3*hh*v - Up(p)]
    def end(t, y):
        n, hh, p, v = y
        return 0.5*v*v - 2*ub*np.exp(-4*n)/3 - hh*hh
    end.terminal = True; end.direction = 1
    s = solve_ivp(rhs, [0, 3000], [0, 0, phib, 0], method='DOP853', rtol=rtol,
                  atol=rtol*1e-2, events=end, max_step=2.0)
    n, hh, p, v = s.y[:, -1]
    return n, n + 0.25*math.log(3*hh*hh)


if __name__ == '__main__':
    print('C_SE =', C_SE, '  h*L_b(5.5794) =', H*Lb(5.5794), ' L_b =', Lb(5.5794))
    print('X = L_b^3 H_eff =', Lb(5.5794)**3*H*math.sqrt(U(5.5794)/3), ' S_E =', SE(5.5794))
    print('\n phi_b   N_post   L_b      S_E       dN/dphi   alpha_HH=-d(2S_E)/dN   1/V dV/dphi')
    rows = []
    for pb in [4.9, 5.3, 5.5, 5.5794, 5.5836, 5.7, 5.9, 6.3, 7.0, 8.0]:
        n0, l0 = traj(pb); e = 2e-4
        dn = (traj(pb+e)[0]-traj(pb-e)[0])/(2*e)
        dS = (SE(pb+e)-SE(pb-e))/(2*e)
        rows.append((pb, n0, dn))
        print(f'{pb:7.4f} {n0:8.3f} {Lb(pb):8.2f} {SE(pb):9.2f} {dn:8.2f} {-2*dS/dn:10.4f}'
              f' {Up(pb)/U(pb):12.5f}')
    # phi_b(N) table for interpolation
    pg = np.linspace(3.0, 9.5, 131)
    Ng = np.array([traj(p)[0] for p in pg]); lg = np.array([traj(p)[1] for p in pg])
    print('\ncheck d(logsize)/dN (should be ~1):', np.polyfit(Ng[40:70], lg[40:70], 1)[0])
    phi_of_N = lambda N: np.interp(N, Ng, pg)
    Nc_cube = Y_ANCHOR + math.log(0.985)
    print('phi_b at N=68.25, 68.3913, circle bound (cube):', phi_of_N(68.25), phi_of_N(Y_ANCHOR),
          phi_of_N(Nc_cube))
    # fit K: 2 S_E(N) ~ const + K/N
    Ns = np.linspace(40, 200, 400); S2 = 2*SE(phi_of_N(Ns))
    K = np.polyfit(1/Ns, S2, 1)
    print('fit 2S_E = %.1f + %.1f/N ;  2S_E(inf) = %.1f' % (K[1], K[0], 2*C_SE*D**0.75*(3*H*H)**-0.25))

    # ---------- shape ensemble: shortest-cycle shrink s = A*sigE*sqrt(2/3)*cos(th) ----------
    def ensemble(sigE, nA=4000, nT=600):
        Ag = (np.arange(nA)+0.5)*8.0/nA; wA = Ag*np.exp(-Ag*Ag/2)*8.0/nA
        Tg = (np.arange(nT)+0.5)/nT*(2*math.pi/3)-math.pi/3
        s = (Ag[:, None]*sigE*math.sqrt(2/3)*np.cos(Tg)[None, :]).ravel()
        w = (wA[:, None]*np.ones(nT)[None, :]/nT).ravel()
        o = np.argsort(s); return s[o], np.cumsum(w[o])/w.sum()
    yc = math.log(0.985)
    for sigE, umax in [(0.104, 1.027), (0.104, 1.021), (0.104, 1.039), (0.094, 1.027)]:
        s, cdf = ensemble(sigE)
        F = lambda x: np.interp(x, s, cdf, left=0.0, right=1.0)
        Pnc = lambda y: F(y-yc)                         # no matched circles
        Pj = lambda y: F(y-yc)-F(y-math.log(umax))     # readable and no circles
        yg = np.linspace(-0.3, 1.2, 15001); dy = yg[1]-yg[0]
        pj = Pj(yg); pn = Pnc(yg)
        print(f'\nsigma_E={sigE} u_max={umax}: mean s={np.trapezoid(1-cdf, s):.4f} '
              f'int P_joint dy={pj.sum()*dy:.4f}  peak P_joint={pj.max():.3f} at L0/d={math.exp(yg[pj.argmax()]):.3f}')
        if (sigE, umax) != (0.104, 1.027):
            continue
        Dl = math.log(umax/0.985)
        # (a) exponential priors
        for al in [1.79, 1.93, 5.0, 16.6, 17.6]:
            num = (np.exp(-al*yg)*pj).sum(); den = (np.exp(-al*yg)*pn).sum()
            den += math.exp(-al*yg[-1])/al/dy               # tail beyond grid
            print(f'  exp prior alpha={al:5.2f}: P_cond={num/den:.4f}   (1-exp(-alpha*Delta)={1-math.exp(-al*Dl):.4f})')
        # (b) full HH-like weight p(N) ~ (dphi/dN) exp(2 S_E(phi(N)))
        Ngrid = yg + Y_ANCHOR
        ph = phi_of_N(Ngrid); jac = np.gradient(ph, Ngrid)
        lw = 2*SE(ph); lw -= lw.max()
        w = jac*np.exp(lw)
        # tail beyond grid: integrate to N=1e6 on a log grid
        Nt = np.exp(np.linspace(math.log(Ngrid[-1]), math.log(1e6), 20000))
        pht = np.interp(Nt, Ng, pg, right=np.nan)
        # beyond interpolation table use asymptotic 2S_E = K1 + K0/N and dphi/dN = 1/(A*N)
        lwt = K[1] + K[0]/Nt - (2*SE(ph)).max(); wt = np.exp(lwt)/(A*Nt)
        tail = np.trapezoid(wt, Nt)
        print(f'  HH-like e^(+2S_E):  P_cond = {(w*pj).sum()*dy/((w*pn).sum()*dy+tail):.4f}')
        # (c) flat measure dphi (p ~ 1/N) with cutoffs
        for Nmax in [100, 250, 1e3, 1e6]:
            w = jac.copy(); w[Ngrid > Nmax] = 0
            tail = math.log(Nmax/Ngrid[-1])/A if Nmax > Ngrid[-1] else 0.0
            print(f'  flat dphi, N<={Nmax:g}: P_cond = {(w*pj).sum()*dy/((w*pn).sum()*dy+tail):.3e}')
        # (d) Gaussian in N of width sig, best centre
        for sig in [1.909, 0.959, 0.935, 0.3, 0.1, 0.07, 0.05, 0.03, 0.02, 0.01]:
            best = (0, 0, 0)
            for mu in np.linspace(-0.2, 0.4, 601):
                g = np.exp(-0.5*((yg-mu)/sig)**2)/(sig*math.sqrt(2*math.pi))
                pr = (g*pj).sum()*dy; pc = pr/max((g*pn).sum()*dy, 1e-300)
                if pr > best[0]: best = (pr, mu, pc)
            print(f'  Gaussian sigma_N={sig:5.3f}: max P(read & no circles)={best[0]:.4f} at mu_y={best[1]:.3f}'
                  f'  (P_cond there {best[2]:.4f})')
    # ---------- unconditional weights ----------
    for Nmin in [58.2, 60.0, 62.0]:
        d = 2*SE(phi_of_N(Nc_cube+0.09)) - 2*SE(phi_of_N(Nmin))
        print(f'\nHH-like: ln[p(N_circ)/p(N_min={Nmin})] = {d:.1f};  with volume factor 3N: {d+3*(Nc_cube+0.09-Nmin):.1f}')
    Nv = np.linspace(30, 120, 9001); tot = 2*SE(phi_of_N(Nv)) + 3*Nv
    print('volume-weighted exponent 2S_E+3N has its minimum at N =', Nv[tot.argmin()])
