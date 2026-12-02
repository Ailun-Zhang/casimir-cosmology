# PROVENANCE: 04_calculations/code/20261201_restructure/SIZE_problem/fable/casimir_massive.py (copied 2026-12-01 for package version 1.3.0)
"""casimir_massive.py
One-loop finite-volume (Casimir) energy of a free field of mass m on the cubic three-torus of
side L, as a function of z = m L, written as a contribution to the Casimir coefficient
    rho_C = -Dcoef/L^4 ,   Dcoef -> Dcoef + F(z).
  F_B(z): one real scalar, periodic.            F_B(0) = gamma_C/2 = 0.837537
  F_F(z): one Weyl (Majorana-mass) fermion, antiperiodic on all three cycles (AAA).
                                                F_F(0) = 0.233673*gamma_C = 0.391420
Image sums:  1/|n|^4 -> z^2 K_2(z|n|)/(2|n|^2)   (massless limit recovered as z->0).
  F_B(z)  =  (1/2pi^2) sum' z^2 K_2(z|n|)/(2 n^2)
  F_F(z)  = -(1/pi^2)  sum' (-1)^{n1+n2+n3} z^2 K_2(z|n|)/(2 n^2)
Derivatives use d/dz[z^2 K_2(z n)/(2 n^2)] = -z^2 K_1(z n)/(2 n).
"""
import math
import numpy as np
from scipy.special import kv
from scipy.interpolate import CubicSpline

_KMAX = 40000
def _r3(kmax):
    m = int(math.isqrt(kmax))
    r1 = np.zeros(kmax+1);
    for i in range(-m, m+1): r1[i*i] += 1
    r2 = np.zeros(kmax+1)
    for i in range(-m, m+1):
        s = i*i; r2[s:] += r1[:kmax+1-s]
    r3 = np.zeros(kmax+1)
    for i in range(-m, m+1):
        s = i*i; r3[s:] += r2[:kmax+1-s]
    return r3
_R3 = _r3(_KMAX); _K = np.arange(1, _KMAX+1); _SQ = np.sqrt(_K); _SGN = (-1.0)**_K
_R = _R3[1:]

def _sumB(z):   return (1/(2*math.pi**2))*np.sum(_R*z*z*kv(2, z*_SQ)/(2*_K))
def _sumBp(z):  return -(1/(2*math.pi**2))*np.sum(_R*z*z*kv(1, z*_SQ)/(2*_SQ))
def _sumF(z):   return -(1/math.pi**2)*np.sum(_SGN*_R*z*z*kv(2, z*_SQ)/(2*_K))
def _sumFp(z):  return (1/math.pi**2)*np.sum(_SGN*_R*z*z*kv(1, z*_SQ)/(2*_SQ))

GAMMA_C = 1.6750738
_B0, _B2 = GAMMA_C/2, 2.8372974/(8*math.pi)        # F_B = B0 - z/2 + B2 z^2 + O(z^4 ln z)
_ZS = 0.35                                          # below: small-z expansion for the boson
_zg = np.concatenate([np.linspace(_ZS, 3, 160)[:-1], np.linspace(3, 60, 400)])
_FBs = CubicSpline(_zg, [_sumB(z) for z in _zg]); _FFzs = None
_zf = np.concatenate([np.linspace(0.02, 3, 200)[:-1], np.linspace(3, 60, 400)])
_FFv = np.array([_sumF(z) for z in _zf]); _FF0 = 0.391420; _F2 = (_FF0-_FFv[0])/_zf[0]**2
_FFs = CubicSpline(np.concatenate([[0.0], _zf]), np.concatenate([[_FF0], _FFv]), bc_type=((1, 0.0), 'not-a-knot'))

def FB(z):
    z = abs(z)
    if z < _ZS: return _B0 - z/2 + _B2*z*z
    return float(_FBs(z)) if z < 60 else 0.0
def FBp(z):
    z = abs(z)
    if z < _ZS: return -0.5 + 2*_B2*z
    return float(_FBs(z, 1)) if z < 60 else 0.0
def FF(z):
    z = abs(z); return float(_FFs(z)) if z < 60 else 0.0
def FFp(z):
    z = abs(z); return float(_FFs(z, 1)) if z < 60 else 0.0
def FFpp(z):
    z = abs(z); return float(_FFs(z, 2)) if z < 60 else 0.0

if __name__ == '__main__':
    print('checks: F_B(0)=%.6f  F_F(z->0)=%.6f (target 0.391420)  c_F=%.5f (2.519356/4pi^2=%.5f)' %
          (_B0, _sumF(1e-3), _F2, 2.519356/(4*math.pi**2)))
    print('boson: expansion vs image sum at z=0.35: %.6f %.6f ; derivative %.6f %.6f' %
          (_B0-0.35/2+_B2*0.35**2, _sumB(0.35), -0.5+2*_B2*0.35, _sumBp(0.35)))
    print('   z     F_B      -zF_B\'    F_F      -zF_F\'')
    for z in [0.1, 0.3, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]:
        print(f'{z:5.1f} {FB(z):8.5f} {-z*FBp(z):8.5f} {FF(z):8.5f} {-z*FFp(z):8.5f}')
    zz = np.linspace(0.05, 12, 2400)
    b = np.array([-z*FBp(z) for z in zz]); f = np.array([-z*FFp(z) for z in zz])
    print('max(-z F_B\') = %.4f at z=%.2f ;  max(-z F_F\') = %.4f at z=%.2f' % (b.max(), zz[b.argmax()], f.max(), zz[f.argmax()]))
    fp = np.array([-FFp(z) for z in zz]); bp = np.array([-FBp(z) for z in zz])
    print('max(-F_F\') = %.4f at z=%.2f ; max(-F_B\') = %.4f (z->0)' % (fp.max(), zz[fp.argmax()], bp.max()))
