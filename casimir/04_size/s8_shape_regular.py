# PROVENANCE: 04_calculations/code/20261201_restructure/SIZE_problem/fable/s8_shape_regular.py (copied 2026-12-01 for package version 1.3.0)
"""s8_shape_regular.py
Side check for the "regular state from L -> 0" reading: the same 2D Wheeler-DeWitt evolution as
s6, but for the volume and ONE ASPECT mode beta of the shape, whose Casimir coefficient GROWS away
from the cube:  zeta(beta) = 1 + (kappa_E/6) beta^2  (capped at |beta| = bc to keep the toy finite).
    psi_xx = 6 psi_bb - 36 X^2 [ e^{6x} - zeta(beta) e^{2x} ] psi          (x = ln L/L_b)
Question: do inner data that are regular at L -> 0 give a state centred on the cube at the turn?
"""
import math, sys
import numpy as np

X = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
kap = 19.32; bc = 0.6
nb = 1024; box = 3.0; b = (np.arange(nb) - nb//2)*box/nb
k = 2*math.pi*np.fft.fftfreq(nb, d=box/nb)
zeta = 1 + (kap/6)*bc*bc*np.tanh((b/bc)**2)            # = 1 + kappa beta^2/6 near the cube, flat beyond bc


def run(psi0, dpsi0, x0=-9.0, x1=0.0):
    y = np.concatenate([psi0, dpsi0]); x = x0; ln = 0.0; n = 0
    def rhs(x, y):
        p = y[:nb]; px = y[nb:]
        lap = np.real(np.fft.ifft(-(k**2)*np.fft.fft(p)))
        return np.concatenate([px, 6*lap - 36*X*X*(math.exp(6*x) - zeta*math.exp(2*x))*p])
    while x < x1 - 1e-12:
        dx = min(4e-4, 0.1/(6*X*math.sqrt(zeta.max())*max(math.exp(x), math.exp(3*x))), x1-x)
        k1 = rhs(x, y); k2 = rhs(x+dx/2, y+dx/2*k1); k3 = rhs(x+dx/2, y+dx/2*k2); k4 = rhs(x+dx, y+dx*k3)
        y = y + dx/6*(k1+2*k2+2*k3+k4); x += dx; n += 1
        if n % 50 == 0:
            m = np.abs(y).max(); y /= m; ln += math.log(m)
    # at x1 = 0 (the turn of the cube) use psi^2 + psi_x^2/k0^2 as a smooth measure of the amplitude
    k0 = 6*X
    return np.log(y[:nb]**2 + y[nb:]**2/k0**2 + 1e-300) + 2*ln


if __name__ == '__main__':
    S0 = 5.244115*X
    print('X = %g, kappa_E = %.2f: adiabatic exponent 2 S_E0 [zeta^(3/4) - 1] at beta = 0.1, 0.3, 0.6: %.1f %.1f %.1f'
          % (X, kap, *[2*S0*((1+kap/6*v*v)**0.75 - 1) for v in (0.1, 0.3, 0.6)]))
    rng = np.random.default_rng(3)
    c = np.zeros(nb, complex)
    for j in range(0, 5):
        a = rng.normal() + 1j*rng.normal(); c[j] = a; c[-j] = np.conj(a)
    generic = np.real(np.fft.ifft(c))*nb/5 + 3.0
    for name, p0 in [('generic smooth inner data', generic),
                     ('inner Gaussian on the cube, rms 0.05', np.exp(-b*b/(4*0.05**2))),
                     ('inner Gaussian on the cube, rms 0.01', np.exp(-b*b/(4*0.01**2)))]:
        e = run(p0, np.zeros(nb)); w = np.exp(e - e.max()); w /= w.sum()
        print(' %-40s -> at the turn: rms beta = %.3f ; weight in |beta|<0.1: %.2e ; ln[w(0.6)/w(0)] = %.1f'
              % (name, math.sqrt((w*b*b).sum()), w[np.abs(b) < 0.1].sum(), e[np.argmin(np.abs(b-0.6))]-e[np.argmin(np.abs(b))]))
