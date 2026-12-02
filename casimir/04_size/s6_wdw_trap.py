# PROVENANCE: 04_calculations/code/20261201_restructure/SIZE_problem/fable/s6_wdw_trap.py (copied 2026-12-01 for package version 1.3.0)
"""s6_wdw_trap.py
Two-dimensional Wheeler-DeWitt test (reduced X) of the claim that a regular solution with GENERIC
inner data emerges from the Casimir barrier localised at the point where the Casimir coefficient is
largest, in the ground state of the finite-volume trap.
Scaled equation (x = ln L/L_b, phi in units of M):
    psi_xx = 6 psi_phiphi - 36 X^2 [ e^{6x} - zeta(phi,x) e^{2x} ] psi ,
    zeta = 1 + delta * exp(-z^2/2),   z = Gam (phi-phi0) e^{x}     (species light for z < 1).
Predictions:
  (i)  envelope^2 at the centre / far away  ~ exp(2 Delta S_E),  Delta S_E = S_E0 [(1+delta)^{3/4}-1];
  (ii) the profile near phi0 is the ground state of H_phi = -6 d^2/dphi^2 + 36 X^2 e^{2x} delta (1-e^{-z^2/2}):
       <(phi-phi0)^2> = 1/(2 sqrt6 X Gam sqrt(delta/2) e^{2x})  (harmonic estimate);
  (iii) independent of the inner data (two different random inner data are compared).
"""
import math
import numpy as np

import sys
X = float(sys.argv[1]) if len(sys.argv) > 1 else 200.0
delta = 0.05
Gam = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
nphi = 2048; box = 6.0; phi0 = box/2
phi = np.arange(nphi)*box/nphi; k = 2*math.pi*np.fft.fftfreq(nphi, d=box/nphi)
dphi = np.minimum(np.abs(phi-phi0), box-np.abs(phi-phi0))


def run(seed, trap=True, x0=-10.0, x1=0.30):
    rng = np.random.default_rng(seed)
    def smooth():
        c = np.zeros(nphi, complex)
        for j in range(0, 7):
            a = rng.normal() + 1j*rng.normal(); c[j] = a; c[-j] = np.conj(a)
        return np.real(np.fft.ifft(c))*nphi/6
    y = np.concatenate([smooth() + 3.0, smooth()])       # generic, no node at the origin of the box
    def zeta(x):
        return 1 + (delta*np.exp(-0.5*(Gam*dphi*math.exp(x))**2) if trap else 0.0)
    def rhs(x, y):
        p = y[:nphi]; px = y[nphi:]
        lap = np.real(np.fft.ifft(-(k**2)*np.fft.fft(p)))
        return np.concatenate([px, 6*lap - 36*X*X*(math.exp(6*x) - zeta(x)*math.exp(2*x))*p])
    x = x0; ln = 0.0; n = 0
    while x < x1 - 1e-12:
        dx = min(8e-4, 0.12/(6*X*max(math.exp(x), math.exp(3*x))), x1 - x)
        k1 = rhs(x, y); k2 = rhs(x+dx/2, y+dx/2*k1); k3 = rhs(x+dx/2, y+dx/2*k2); k4 = rhs(x+dx, y+dx*k3)
        y = y + dx/6*(k1+2*k2+2*k3+k4); x += dx; n += 1
        if n % 50 == 0:
            m = np.abs(y).max(); y /= m; ln += math.log(m)
    K = 6*X*np.sqrt(np.maximum(math.exp(6*x) - zeta(x)*math.exp(2*x), 1e-12))
    return np.log(K*y[:nphi]**2 + y[nphi:]**2/K) + 2*ln, x      # ln envelope^2


if __name__ == '__main__':
    S0 = 5.244115*X
    zp = math.sqrt(6)*Gam*math.sqrt(delta/2)*1.311029      # 2 * int eps_0/(2 kappa) dx, harmonic
    print('X = %g  Gam = %g  S_E0 = %.2f  adiabatic 2*Delta S_E = %.2f ; zero-point reduction (harmonic) = %.2f ; net = %.2f'
          % (X, Gam, S0, 2*S0*((1+delta)**0.75 - 1), zp, 2*S0*((1+delta)**0.75 - 1) - zp))
    print('  zero-point energy / trap depth = %.3f (deep trap if << 1);  projection exponent = %.1f'
          % (0.2887*Gam/(X*math.sqrt(delta)), zp))
    for seed in (1, 2):
        e_tr, xf = run(seed, True); e_pl, _ = run(seed, False)
        w = np.exp(e_tr - e_tr.max())
        cen = (w*dphi*np.sign(phi-phi0)).sum()/w.sum()
        var = (w*dphi**2).sum()/w.sum()
        pred = 1/(2*math.sqrt(6)*X*Gam*math.sqrt(delta/2)*math.exp(2*xf))
        far = np.abs(dphi) > 2.0
        ratio_c = e_tr[np.argmin(dphi)] - e_pl[np.argmin(dphi)]
        print(f' seed {seed}: at x={xf:.2f}:  centre offset = {cen:+.4f}   <dphi^2> = {var:.5f}  (trap ground state, harmonic: {pred:.5f})')
        print(f'          ln[E^2_trap/E^2_plain] at phi0 = {ratio_c:.2f} ;   mean over |dphi|>2 = {np.mean(e_tr[far]-e_pl[far]):.2f}'
              f' ;  weight within 5 sigma of phi0 = {w[dphi < 5*math.sqrt(pred)].sum()/w.sum():.6f}')
        # shape of the profile: compare ln E^2 with the Gaussian of the predicted width
        for d in (0.5*math.sqrt(pred), math.sqrt(pred), 1.5*math.sqrt(pred), 2*math.sqrt(pred)):
            i = np.argmin(np.abs(phi-(phi0+d)))
            print(f'          dphi={d:.4f}: ln[E^2/E^2(phi0)] = {e_tr[i]-e_tr[np.argmin(dphi)]:.3f}   Gaussian: {-d*d/(2*pred):.3f}')
