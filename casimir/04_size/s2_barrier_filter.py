# PROVENANCE: 04_calculations/code/20261201_restructure/SIZE_problem/fable/s2_barrier_filter.py (copied 2026-12-01 for package version 1.3.0)
"""s2_barrier_filter.py
The Casimir barrier as a low-pass filter on the inflaton momentum P.
WDW (x=ln L, M=1):  psi_xx - 6 psi_phiphi + 12[e^{6x} V(phi) - D e^{2x}] psi = 0.
(1) S_E(P) = int sqrt(12 D L^2 - 12 V L^6 - 6 P^2) dL/L ; check dS/d|P| -> -pi*sqrt(6)/2.
(2) 1D mode equation (scaled, x -> x-ln L_b):  u'' + [6P^2 + 36X^2(e^{6x}-e^{2x})]u = 0 :
    amplitude of the generic (growing) solution outside the barrier versus
    |Gamma(1+i sqrt6 P)| = sqrt(pi nu/sinh(pi nu)), nu = sqrt6 |P|.
(3) 2D check at reduced X: the outer envelope for the same inner data with a modulated V(phi)
    divided by the one for constant V equals exp[S_E(phi)-S_E0].
"""
import math
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.special import gamma as Gam

H = 6.1159966044e-6; D = 29.92; A = math.sqrt(2/3)
C_SE = math.sqrt(12)*Gam(0.25)**2/(6*math.sqrt(2*math.pi))


def SE_of_P(P, V):
    """Barrier action for inflaton momentum P (canonical, M=1)."""
    f = lambda L: 12*D*L*L - 12*V*L**6 - 6*P*P
    Lb = (D/V)**0.25
    if P == 0:
        return quad(lambda L: math.sqrt(max(12*(D - V*L**4), 0.0)), 0, Lb, limit=200)[0]
    # turning points: roots of f in (0, Lb)
    w = np.roots([12*V, 0, -12*D, 6*P*P]); w = sorted(r.real for r in w if abs(r.imag) < 1e-9*abs(r) + 1e-30 and r.real > 0)
    if len(w) < 2: return 0.0
    L1, L2 = math.sqrt(w[0]), math.sqrt(w[1])
    g = lambda th: math.sqrt(max(f(0.5*(L1+L2) - 0.5*(L2-L1)*math.cos(th)), 0.0))/(0.5*(L1+L2) - 0.5*(L2-L1)*math.cos(th))*0.5*(L2-L1)*math.sin(th)
    return quad(g, 0, math.pi, limit=400)[0]


def mode_amp(P, X, x0=-14.0, x1=0.45):
    """|outer WKB amplitude| of the solution that is e^{i sqrt6 P x} (or 1 for P=0) at x->-inf.
    Log-renormalised integration."""
    nu = math.sqrt(6)*P
    q = lambda x: 6*P*P + 36*X*X*(math.exp(6*x) - math.exp(2*x))
    y = np.array([1.0, 0.0, 0.0, 0.0]) if P == 0 else np.array([math.cos(nu*x0), -nu*math.sin(nu*x0), math.sin(nu*x0), nu*math.cos(nu*x0)])
    lognorm = 0.0; xs = np.linspace(x0, x1, 400)
    rhs = lambda x, y: [y[1], -q(x)*y[0], y[3], -q(x)*y[2]]
    for a, b in zip(xs[:-1], xs[1:]):
        s = solve_ivp(rhs, [a, b], y, method='DOP853', rtol=1e-11, atol=1e-200)
        y = s.y[:, -1]; nrm = np.abs(y).max(); y = y/nrm; lognorm += math.log(nrm)
    K = math.sqrt(q(x1))
    return 0.5*math.log(K*(y[0]**2 + y[2]**2) + (y[1]**2 + y[3]**2)/K) + lognorm


if __name__ == '__main__':
    V = 3*H*H*(1 - math.exp(-A*5.5794))**2
    S0 = SE_of_P(0, V)
    print('S_E(0) =', S0, ' closed form', C_SE*D**0.75*V**-0.25)
    Pmax = math.sqrt(2*D*(D/(3*V))**0.5*(2/3))
    print('P_max (no barrier above) =', Pmax, '  pi*sqrt(6)/2 =', math.pi*math.sqrt(6)/2)
    print('   P       S_E(P)-S_E(0)    -(pi sqrt6/2)|P|     ratio')
    for P in [0.01, 0.1, 1, 10, 51.3, 100, 300, 1000, 3000]:
        d = SE_of_P(P, V) - S0
        print(f'{P:8.2f} {d:14.4f} {-math.pi*math.sqrt(6)/2*P:16.4f} {d/(-math.pi*math.sqrt(6)/2*P):10.5f}')
    print('\n(2) mode equation, growing-solution amplitude relative to P=0')
    for X in [8.0, 20.0, 60.0]:
        a0 = mode_amp(0.0, X)
        print(f' X={X}:  ln A(0) = {a0:.3f}   (5.2441 X = {5.2441*X:.3f})')
        for P in [0.1, 0.3, 0.6, 1.0, 1.5, 2.0]:
            nu = math.sqrt(6)*P
            pred = 0.5*math.log(math.pi*nu/math.sinh(math.pi*nu))
            num = mode_amp(P, X) - a0
            print(f'    P={P:4.1f}  ln[A(P)/A(0)] = {num:9.4f}   ln|Gamma(1+i nu)| = {pred:9.4f}   diff = {num-pred:8.4f}')

    print('\n(3) 2D WDW at X=30: envelope ratio modulated/constant V versus exp[S_E(phi)-S_E0]')
    X = 30.0; nphi = 256; box = 64.0; eps = 0.04
    phi = np.arange(nphi)*box/nphi; k = 2*math.pi*np.fft.fftfreq(nphi, d=box/nphi)
    rng = np.random.default_rng(7)
    def smooth_random():
        c = np.zeros(nphi, complex)
        for j in range(0, 21):
            amp = rng.normal() + 1j*rng.normal(); c[j] = amp; c[-j] = np.conj(amp)
        return np.real(np.fft.ifft(c))*nphi/20
    a_in = smooth_random(); b_in = smooth_random()
    def run(mod):
        vf = 1 + (eps*np.cos(2*math.pi*phi/box) if mod else 0.0)
        def rhs(x, y):
            p = y[:nphi]; px = y[nphi:]
            lap = np.real(np.fft.ifft(-(k**2)*np.fft.fft(p)))
            return np.concatenate([px, 6*lap - 36*X*X*(vf*math.exp(6*x) - math.exp(2*x))*p])
        y = np.concatenate([a_in, b_in]); x = -9.0; x1 = 0.30; dx = 2.5e-4; ln = 0.0; n = 0
        while x < x1 - 1e-12:
            k1 = rhs(x, y); k2 = rhs(x+dx/2, y+dx/2*k1); k3 = rhs(x+dx/2, y+dx/2*k2); k4 = rhs(x+dx, y+dx*k3)
            y = y + dx/6*(k1+2*k2+2*k3+k4); x += dx; n += 1
            if n % 200 == 0:
                m = np.abs(y).max(); y /= m; ln += math.log(m)
        K = 6*X*np.sqrt(vf*math.exp(6*x) - math.exp(2*x))
        return 0.5*np.log(K*y[:nphi]**2 + y[nphi:]**2/K) + ln, vf
    e0, _ = run(False); e1, vf = run(True)
    S_X = 5.244115*X                         # S_E for V factor 1 (scaled): C_SE*sqrt(3) X
    pred = S_X*(vf**-0.25 - 1)
    d = (e1 - e0) - pred
    print('  S_E0 = %.2f ; predicted swing of S_E(phi) = %.3f .. %.3f' % (S_X, pred.min(), pred.max()))
    print('  ln[E_mod/E_const] - [S_E(phi)-S_E0]:  mean %.4f  rms %.4f  max|.| %.4f' % (d.mean(), d.std(), np.abs(d-d.mean()).max()))
    print('  spread of ln E_const(phi) itself (inner-data imprint): rms %.3f' % e0.std())
    # spectral content of the outer profile for constant V: compare in/out spectra
    win = np.fft.fft(a_in)/nphi
    prof = np.exp(e0 - e0.max()); wout = np.fft.fft(prof)/nphi
    for j in [1, 3, 6, 10, 15, 20]:
        print(f'   |P|={abs(k[j]):5.3f}: |a_in(P)|={abs(win[j]):9.3e}  |E_const(P)|/|E_const(0)|={abs(wout[j])/abs(wout[0]):9.3e}')
