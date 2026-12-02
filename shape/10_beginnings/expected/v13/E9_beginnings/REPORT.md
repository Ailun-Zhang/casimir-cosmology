<!-- Saved by the main session on 2026-12-02 from the final message of the Fable subagent (task ab4a16e28940123d3), which could not write the file itself. Text unchanged except that XML escapes were decoded; the agent's summary is appended. -->

# E9: time-symmetric beginnings away from the stationary shapes, product solutions, and the Euclidean cap

Date 2026-12-01. Folder: `00_HANDOFF/20261201_Claude_Restructure/research/E9_beginnings/` (scripts and JSON outputs next to this file; no project file outside this folder was modified). All numbers are reproduced by the scripts of Sec. 8. Status labels: **proved** (analytic, within the stated model), **computed** (numerical, this work), **estimated**, **conjectured**.

## 0. 核心结论（中文速览）

1. **乘积解存在，但不是"近立方开端"的竞争者。** dS_2 x T^2（两条短边静止、一条暴胀）是领头阶模型（常数 V、自由场 Casimir 应力、长边无限长）的严格解：c_2 = 25G = 22.899（含静态引力子；Gemini 用的 73G/3 不含引力子，"0.70 c_2"没有依据），B_0 = 675.7/M，mu = sqrt6 h。它零测度、不稳定（T^2 矩形模 4.09 h，面积模 2.45 h）。dS_3 x S^1（a_0 = 755/M，nu = sqrt2 h，增长率 2.33 h）在环面切片下没有时间对称面，只作为"边界历史"的渐近态出现。
2. **时间对称开端的存活集不是驻定形状的小邻域。** 它是连通的大区域，含立方、fcc、bcc：在立方的两个长宽比方向很薄（一条边最多短 9%；沿"杆"方向可到长 2.03 倍，但那是细刺），在三个夹角方向很宽（单个夹角可偏 30 度，菱面体角 56.8–111.6 度）。存活集的边界正是乘积解的稳定流形：一般边界渐近到 dS_3 x S^1（指数 0.606，理论 0.608），杆轴端点渐近到 dS_2 x T^2（指数 -0.99，理论 -1）。
3. **Gemini 的欧氏解成立，但结论要改。** 半球 S^2 x T^2 是该拟设下唯一有 K_ij = 0 赤道的光滑实解（这里给出解析证明），作用量 -2.87e6。它接到的是长宽比 627 的开端，不是立方；立方转折点没有光滑实帽（需要的曲率比应力能提供的大 3e5 倍）。它的洛伦兹延拓在基准平台上两支都塌缩（暴胀子滚动使 r_0 > 95 的杆塌缩），量子涨落更使其存活概率约 1e-13。"再放大 23.3 倍、冻结在 1.6e4"不对。
4. **"非奇异"本身不选出驻定形状。** 它给出：态关于转折点时间对称，且平均形状落在存活集的"厚"部分（长宽比偏移不超过 0.059–0.085，杆轴 0.18；夹角几乎不受限）。偏离立方的平均形状留下经典各向异性（长宽比放大 10.55 倍，夹角乘 -0.31），所以 16–18% 是下限（地板），只有平均形状取驻定形状时才是预言。需要的额外条件：转折点处 Casimir 应力各向同性，等价于 Weyl 曲率在转折点为零；满足它的时间对称开端恰好是立方和 bcc。建议论文把它写成明确的情形假设。

## 1. Model, conventions, code

Metric ds^2 = -dt^2 + h_ij(t) dx^i dx^j on T^3 (unit coordinate periods), K^i_j = (1/2) h^ik hdot_kj, M the reduced Planck mass. Matter: constant potential V = 3 M^2 h^2 (h = H_eff = 0.98949 x 6.116e-6 M, V = 1.0987e-10 M^4) and the vacuum energy of free massless fields,

    rho_C = -F(h)/pi^2,   F(h) = sum_{n != 0} w_n (n^T h n)^-2,   w_n = 15 - 45 (-1)^(n1+n2+n3)   (SM + static graviton, AAA),

plus the shape-independent zero-mode energy Q/L of the paper, rho_zm = f0 C_free/L^4 with L^3 = sqrt(det h), C_free = Z_0/pi^2 = 42.740, f0 = 0.299897 (the paper's 0.30). The Casimir stress is traceless, p^i_j = -rho delta^i_j + (2/pi^2)(dF/dh_ik) h_kj; the zero-mode stress is that of isotropic radiation. Einstein's equations for Bianchi I:

    d/dt K^i_j + (tr K) K^i_j = (V delta^i_j + p^i_j)/M^2,        (tr K)^2 - tr K^2 = 2 (V + rho)/M^2,

where rho, p are the total radiation-like (Casimir + zero-mode) parts. Code units: h = 1, L_b = 1 with L_b^4 = (1 - f0) C_free/V (722.4/M; 789.8/M for f0 = 0).

`e9lib.py` is an independent implementation (not the production `shapelib`): Ewald sums for arbitrary positive h with analytic gradient (general 3x3 version with lattice-basis reduction; fast diagonal version; exponentially accurate rod limit when one edge exceeds nine times the others), and DOP853 integration (rtol 1e-9). Classification of a history: *inflate3d* (all three principal Hubble rates > 0.85 h and shortest cycle > 6 L_b; the Casimir stress is then < 1e-3 V and decays as a^-4), *collapse* (a cycle below 0.25–0.35 L_b; in every case followed this is a crunch), *linger* (neither within 40–60/h).

Validation (`t0_checks.py`): Z_eff(cube) = 421.82711072027 and Z_eff(bcc) = 367.83596045036 (equal to E8 to all digits); kappa = +13.5286 (x2), -6.3524 (x3); gradient against finite differences 1e-10 relative; the cubic history reproduces L = L_b sqrt(cosh 2ht) to 5e-12; linear transfer m_11 = 10.557 for f0 = 0.30 (paper 10.554 at kappa_E = 19.3237) and 6.298 for free fields; diagonal and general codes agree. The body of the region D of E2 is reproduced by time-symmetric data: boundary at m_11 x 0.07519 = 0.7936 (E2: 0.794) and m_11 x 0.0903 = 0.953 (E2: 0.939).

## 2. Product solutions (question 1)

### 2.1 Stress in the decompactified limits (proved)

*Two short cycles (square T^2 of side b, third direction infinite).* Boost invariance along the long direction and tracelessness give rho = -c_2/b^4, p_z = +c_2/b^4, p_x = p_y = -c_2/b^4. Only images within the T^2 contribute:

    c_2 = (1/pi^2)[15 Z^(2)(0) - 45 Z^(2)(1/2,1/2)],  sum' (m^2+n^2)^-2 = (2 pi^2/3) G,  sum' (-1)^(m+n)(m^2+n^2)^-2 = -(pi^2/3) G,
    c_2 = (2G/3)(B + F/2) = 25 G = 22.8991        (G = Catalan's constant; B = 15, F = 45).

A periodic boson field (two polarizations) contributes 2G/3 = 0.6106, an antiperiodic Weyl fermion G/3 = 0.3053: both statistics give negative energy on antiperiodic cycles. In the AAA spin structure the T^2 spanned by two basis vectors is (A,A). For comparison a square T^2 with (A,P) has c_2 = 12.59 and with (P,P) c_2 = -18.32 (positive energy, no solution). Without the static graviton (B = 14) c_2 = 73G/3 = 22.2885: this is the value of report c21 and of Deep Dive B; the paper's content (B = 15) gives 25 G.

*One short cycle of length a (two directions infinite).* rho = -c_1/a^4, p_long = +c_1/a^4, p_short = -3 c_1/a^4, with

    c_1 = (pi^2/45)(15 + 45 x 7/8) = 11.9258   (antiperiodic cycle);   c_1 = (pi^2/45)(15 - 45) = -6.580 (periodic: positive energy).

*Check on the three-torus* (`p1_products.py`, free fields, h = diag(b^2, b^2, a^2), r = a/b):

| r | -rho b^4 | p_x/abs(rho) | p_z/abs(rho) | (rho+p_z)/abs(rho) |
|---|---|---|---|---|
| 1 | 42.7400 | -0.3333 | -0.3333 | -1.333 |
| 2 | 26.8417 | -0.8507 | +0.7013 | -0.2987 |
| 5 | 23.5275 | -0.9733 | +0.9466 | -0.0534 |
| 30 | 22.9166 | -0.99924 | +0.99848 | -1.52e-3 |
| 628 | 22.89918 | -0.999998 | +0.999997 | -3.48e-6 |

For one short cycle (b/a = r): p_short/abs(rho) = -2.397, -2.957, -2.9998 and p_long/abs(rho) = +0.699, +0.979, +0.9999 at r = 2, 5, 30. The approach to the limits is (proved by Poisson resummation, checked to 1e-15)

    rod:   F/pi^2 = c_2/b^4 + 5 pi/(a^2 b^2) + O(exp(-sqrt2 pi a/b)),
    slab:  F/pi^2 = c_1/a^4 + (15/2 pi) Z_{3/2}/(a b^3) + ...,   Z_{3/2} = 9.0336.

The power-law terms are the Casimir energies of the boson modes that are constant on the short cycles (two massless 1+1-dimensional scalars per boson field on the long circle, -pi/(6a) each). The antiperiodic fermions have no such modes. For rods this term violates the null energy condition along the long direction: rho + p_z = -10 pi/(a^2 b^2).

### 2.2 The solutions (proved)

**dS_2 x T^2.** ds^2 = -dt^2 + P^2 cosh^2(mu t) dz^2 + B_0^2 (dx^2 + dy^2). The Einstein tensor is G^t_t = G^z_z = 0, G^x_x = G^y_y = -mu^2. With the stress above, V = c_2/B_0^4 and mu^2 = 2V/M^2:

    B_0 = (c_2/V)^(1/4) = 675.7/M = 0.9353 L_b,    mu = sqrt6 h = 2.4495 h,   1/mu = 67,460/M.

The period P of the long cycle is free (any P gives a locally identical, geodesically complete, time-symmetric solution; K_ij = 0 at t = 0). The solution is exact for the R x T^2 stress; on a three-torus with finite P it holds up to the terms of Sec. 2.1, of relative size 0.69 (B_0/P)^2/cosh^2(mu t). It is the companion paper's "frozen two-torus", here with the Standard Model coefficient. The T^2 must be the (A,A) square: a search over T^2 shapes (40 starts) finds no other stationary point of c_2 for this spin structure, and since the shape Laplacian of c_2 equals 2 c_2 > 0 every such solution is unstable in the T^2 shape. A tilt of the long cycle against the T^2 is a flat direction.

**dS_3 x S^1.** ds^2 = -dt^2 + a_0^2 dw^2 + b_i^2 exp(2 nu t)(dx^2 + dy^2):

    a_0 = (3 c_1/V)^(1/4) = 755.4/M = 1.0457 L_b,   nu^2 = 2V/(3M^2),  nu = sqrt2 h,   rho_C = -V/3.

With torus sections this has no instant of time symmetry: a surface with K_ij = 0 would require rho_C = -V, and there the short cycle accelerates inward, (d^2a/dt^2)/a = (p_short - rho)/M^2 = -2V/M^2. The flat slicing covers half of dS_3 and the two long cycles shrink to zero in the past at finite affine distance; on T^3 the product form fails when they become comparable to a_0. The solution occurs only as the late-time (and, by symmetry, early-time) asymptotic state of the boundary histories of Sec. 3.

**Zero modes.** In the paper's model the zero-mode energy is Q/L with L the cube root of the volume, so its density Q/(a b^2)^(4/3) vanishes relative to c_2/b^4 as the long cycle grows: the product solutions have the *free-field* coefficients c_2 and c_1 (not 0.70 c_2 as assumed in Deep Dive B), and are reached only asymptotically. The radiation-like zero-mode energy obeys the null energy condition, rho + p_z = (4/3) rho_zm > 0, and by the lemma below it pushes the T^2 towards collapse; this is what ends the surviving rods at c/a = 2.03 in the benchmark model (Sec. 3.1). Beyond the model (estimated): the leading-order zero-mode quantum mechanics is self-consistent while its gaps (1.2–1.5/L) lie below the lowest non-zero mode, 2 pi/l_max, that is for elongations below about 10. For longer tori the modes constant on the T^2 form a 1+1-dimensional gauge–Higgs theory whose vacuum stress is boost invariant; it renormalizes c_2 by a relative amount of order g^2 x (number of fields)/(8 pi c_2), about 1–3%, and the holonomy masses of order g/b suppress the finite-length term of all bosons except the graviton (5 pi -> pi/3). None of the conclusions below depends on this.

### 2.3 A lemma on the short cycles (proved)

For ds^2 = -dt^2 + a^2 dz^2 + b^2(dx^2 + dy^2) the constraint is 2 H_a H_b + H_b^2 = rho_tot/M^2 and the zz equation is 2 b''/b + H_b^2 = -p_z,tot/M^2. At any instant with b' = 0 therefore rho_tot = 0 and

    b''/b = -(rho + p_z)_tot/(2M^2).

The potential drops out, so the two short cycles can pass through a minimum only if the matter other than V violates the null energy condition along the long cycle. The R x T^2 vacuum saturates it; the finite-length boson term violates it; the zero-mode radiation and the kinetic energy of the inflaton satisfy it and make every stationary point of b a maximum. More generally, for K_ij = 0 data on a diagonal torus, (d^2a_i/dt^2)/a_i = (p_i - rho)/M^2, and the volume always starts to grow, sum_i (d^2a_i/dt^2)/a_i = 2V/M^2.

### 2.4 Stability (linear: proved; T^2 Hessian and nonlinear outcome: computed)

*dS_2 x T^2, area of the T^2.* b = B_0(1+u): the zz equation gives u'' = mu^2 u (rates ±mu = ±2.449 h). The linearized constraint, 2 H_a u' = 2 mu^2 u with H_a = mu tanh(mu t), allows only

    u = u_1 sinh(mu t):

a homogeneous perturbation of the area expands the T^2 on one branch and collapses it on the other. The exact equation, with y = b^(3/2), is y'' = (3/4M^2)(V y - c_2 y^(-5/3)), motion in a potential with a single maximum at B_0: below it the T^2 collapses in finite time, above it b grows as exp(ht) and the universe inflates in 3+1 dimensions.

*dS_2 x T^2, shape of the T^2.* With b_x/b_y = exp(l) (rectangular) or a shear of geodesic length l (rhombic), l'' + H_a l' = (c_2,ll/c_2) mu^2 l. Computed: c_2,ll/c_2 = +4.4509 (rectangular) and -2.4509 (rhombic), sum 2 (trace identity). The rectangular mode is unstable with late-time rate (mu/2)(sqrt(1 + 4 x 4.4509) - 1) = 1.668 mu = 4.086 h; the rhombic mode is a damped oscillation, mu(-1/2 ± 1.48 i). (Periodic bosons alone: 1.179 mu; AA fermions alone: 1.940 mu, the companion paper's 1.18 and 1.94.) A rectangular excitation raises c_2 and adds kinetic energy that obeys the null energy condition, so by the lemma it ends in collapse unless the area mode has left first.

*dS_3 x S^1, length of the short cycle.* a = a_0(1+u): u'' + 2 nu u' - 6 nu^2 u = 0, rates nu(-1 ± sqrt7) = +2.327 h and -5.156 h. The shape of the two inflating cycles and the tilts are frozen by friction. dS_3 x S^1 has one unstable direction, dS_2 x T^2 two (area and rectangular).

*After the instability* (`p1_products.py`, exact decompactified equations). Either the static cycles collapse to zero in finite time (about 2.7/h for a perturbation of 1e-3) or the universe inflates in 3+1 dimensions with a frozen ratio

    dS_2 x T^2:  (a/b)_final = 0.4082 (P/B_0)/u_1  = (P/B_0) h/(du/dt at t = 0),
    dS_3 x S^1:  (b/a)_final = 0.577 (b_i/a_0) u_0^(-nu/s_+),   nu/s_+ = 1/(sqrt7 - 1) = 0.6076,

for perturbations u_1 (coefficient of sinh mu t) or u_0 (growing eigenvector at the time when the long cycles are b_i).

*Completeness.* dS_2 x T^2 is nonsingular on both branches for every P, but only as an exact, unstable, measure-zero solution that never inflates in three dimensions. dS_3 x S^1 with torus sections is not complete by itself.

## 3. All time-symmetric beginnings (question 2)

Data: K_ij = 0 at a shape G. They exist if and only if the total vacuum energy is negative, Z_eff(G) > f0 Z_eff(cube); the size is L^4 = L_b^4 [Z_eff(G) - f0 Z_0]/[(1 - f0) Z_0] (proved). The two branches are mirror images. Numerically every history ended in one of four ways: three-dimensional inflation with a frozen shape; a crunch; one cycle frozen at a_0 with the other two inflating (dS_3 x S^1); two cycles frozen at B_0 (dS_2 x T^2). The last two occur only on the boundary of the first set. Call S the set of shapes whose history inflates in three dimensions.

### 3.1 Aspect plane (orthorhombic tori), computed (`p2_tetragonal.py`, `p3_aspect_map.py`)

beta = rho (cos th, sin th) in the plane (beta_d, beta_d2); slab axes (one edge short) at th = 90, 210, 330 deg, rod axes (one edge long) at 30, 150, 270 deg; edge ratio along an axis c/a = exp(∓ sqrt(3/2) rho). Boundary radius of S:

| th (deg) | 90 (slab) | 80 | 70 | 60 | 50 | 45 | 40 | 35 | 32.5 | 31 | 30 (rod) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| f0 = 0.30 | 0.0752 | 0.0766 | 0.0812 | 0.0903 | 0.1073 | 0.1215 | 0.1439 | 0.1868 | 0.2333 | 0.2967 | 0.5786 |
| free fields | 0.1289 | 0.1315 | 0.1396 | 0.1558 | 0.1866 | 0.2131 | 0.2560 | 0.3433 | 0.4466 | 0.6036 | none (tested to rho = 6) |

Along each ray the fate changes once. In edge ratios at the turn (benchmark): one edge at most 8.8% shorter than the other two (c/a > 0.912), or at most 2.03 times longer (c/a < 2.031). S is a three-pointed star: a body of radius 0.075–0.09 with a thin spike along each rod axis. Half-width of the spike in beta_d:

| c/a at the turn | 1.06 | 1.13 | 1.28 | 1.44 | 1.63 | 1.84 | 1.96 | 2.01 |
|---|---|---|---|---|---|---|---|---|
| f0 = 0.30 | 0.058 | 0.037 | 0.014 | 5.0e-3 | 1.5e-3 | 2.4e-4 | 3.5e-5 | 4.4e-6 |

| c/a at the turn (free fields) | 1.13 | 1.44 | 1.84 | 3.40 | 6.28 | 11.6 | 21.4 | 39.4 |
|---|---|---|---|---|---|---|---|---|
| half-width | 0.093 | 0.036 | 0.016 | 2.3e-3 | 3.1e-4 | 4.0e-5 | 5.2e-6 | 6.4e-7 |

For free fields and constant V every tetragonal rod survives (tested to c/a = 1554): the spike reaches infinite elongation, where it ends on the exact dS_2 x T^2 solution, and its half-width falls as 0.14 r_0^(-3.34). Both facts follow from Sec. 2: the area mode starts at u(0) = (5 pi/4c_2)/r_0^2 and is driven by the finite-length boson term, so its growing amplitude is eps_g = (pi/2)(5 pi/4 c_2)/r_0^2 = 0.2694/r_0^2 > 0; the T^2 leaves after mu t = ln(2/eps_g), and a rectangular offset, which grows as exp(1.668 mu t), must stay below about 0.88 eps_g^1.668. The frozen ratio of a surviving tetragonal rod is (c/a)_final = 0.4082 r_0/eps_g = 1.515 r_0^3 (computed: 1.515 r_0^3 at r_0 = 457 and 1554). In the benchmark model the zero-mode radiation reverses the sign of the push beyond c/a = 2.031, where the T^2 collapses on both branches.

### 3.2 The boundary of S consists of histories that end on the product solutions (computed)

* Slab side: approaching the boundary at distance d in beta, the frozen ratio (short/long) scales as d^0.606 (f0 = 0.30) and d^0.601 (free); dS_3 x S^1 predicts 1/(sqrt7 - 1) = 0.6076. The history at d = 1e-6 holds its short edge at 1.04573 L_b (predicted a_0 = 1.04569 L_b) with H_long = 1.4137 h (sqrt2 h = 1.4142 h) for two Hubble times (`p7_edge_checks.py`).
* Tip of the rod spike (f0 = 0.30, beta_d2 = -0.5786): frozen ratio (long/short) proportional to d^(-0.991) (dS_2 x T^2 predicts -1); the history at d = 1e-6 holds both short edges at 0.93523–0.93536 L_b (B_0 = 0.93531 L_b) with H_long = 2.4493 h (sqrt6 h = 2.4495 h).

So dS_3 x S^1, which has a single unstable direction, is the generic edge state between survival and crunch, and dS_2 x T^2 sits at the cusps. The survival set connects to the product solutions through its boundary, not through its interior. The frozen anisotropy is unbounded on S: it diverges as the boundary is approached.

### 3.3 Angle directions, bcc, and five dimensions (computed, `p4_rhombo_bcc.py`, `p7_edge_checks.py`)

*Rhombohedral family* (equal edges, common angle alpha; fcc 60 deg, cube 90 deg, bcc 109.47 deg). Along this line Z_eff has its maximum at the cube and its minimum at bcc. Benchmark model:

| alpha at the turn | 56 | 58 | 60 | 65 | 70 | 80 | 88 | 92 | 100 | 105 | 108 | 109.47 | 110 | 111 | 112 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| frozen alpha | crunch | 116.3 | 111.5 | 104.6 | 100.2 | 94.0 | 90.65 | 89.43 | 88.63 | 92.33 | 101.27 | 109.47 | 112.75 | 118.08 | crunch |

S contains the interval 56.75 < alpha < 111.61 deg (free fields: below 56 to 112.86 deg), which includes fcc, the cube and bcc. A beginning between the cube and bcc rolls to the cube, overshoots and freezes; beyond bcc the cycle along (1,1,1) collapses.

*Single edge angle at the cube* (G = exp(2 s X_12)): survival for s < 0.381, an edge angle between 60.5 and 119.5 deg. Small angle offsets are multiplied by m_11(T_2) = -0.307 on each branch.

*Neighbourhood of bcc* (strain s of the conventional cell): shear offsets are amplified by 6.21 (kappa = 13.39). The boundary lies at s = 0.106 along the trigonal shear that leads away from the cube, at 0.141 for two equal shears, beyond 0.30 for a single shear, and there is none along the trigonal shear that leads to the cube. Along the stable aspect directions (Bain path) survival extends to s = 0.59–0.61; beyond, the vacuum energy is nearly cancelled by the zero-mode energy and the volume recollapses at once (the turning point ceases to exist slightly further out).

*Five dimensions near the cube.* For 36 random shapes with five-dimensional abs(beta) = 0.11 the fate agrees in all cases with the rule "the aspect part lies inside the star of Sec. 3.1" (survivors up to 0.94 of the boundary radius, crunches from 1.05).

**Answer.** S is not a small neighbourhood of a stationary shape. It is a connected region, thin in the two aspect directions of the cube (0.075–0.09, with spikes to 0.58) and wide in the three angle directions (0.38 in s, 30 deg), which contains the cube, the fcc point of the rhombohedral family and bcc. In five dimensions this is established on the invariant families above and on one random shell; the global statement is conjectural.

### 3.4 Frozen shapes of the survivors (computed)

* Aspect offsets grow: linearly by m_11 = 10.55 (6.30 for free fields), more near the boundary. Tetragonal examples (benchmark), edge ratio c/a at the turn -> frozen: 0.976 -> 0.752; 0.941 -> 0.403; 0.929 -> 0.283; 0.918 -> 0.141 (slab side); 1.063 -> 1.73; 1.130 -> 2.72; 1.278 -> 6.17; 1.444 -> 13.9; 1.845 -> 119 (rod side). At 0.5, 0.9 and 0.97 of the boundary radius on the slab axis the frozen abs(beta) is 0.49, 1.41 and 2.02.
* Frozen edge ratios stay within a factor 2 only for -0.066 < beta_d2 < +0.040 on the tetragonal axis, that is for edges within about 5–8% of each other at the turn.
* Angle offsets shrink and change sign (factor -0.307), except near bcc.

## 4. Quantum states centred away from the cube (computed and estimated)

A time-symmetric state has a real wave function at the turn, hence zero mean momentum; its mean shape beta_c is free. For a Gaussian of optimal width (Var beta = (m_12/m_11) delta, rms 0.00695 per aspect mode) the outgoing linear amplitudes on the two branches are independent, each N(m_11 beta_c, sigma_floor^2) with sigma_floor = 0.1037 (`p5_quantum.py`).

* Body of S (fate decided by the outgoing amplitude, region D of E2): the two-branch survival S_2 = P(X in D)^2 reaches 90% (99%) for abs(beta_c) <= 0.059 (0.050) on a slab axis, 0.070 (0.058) at 60 deg and 0.085 (0.073) at 45 deg. Direct truncated-Wigner sampling with the nonlinear equations at beta_c = +0.055 on the slab axis gives 0.979 (Wilson 95%: 0.927–0.994) against 0.963 from the shortcut.
* Rod axis (direct sampling, 80 paired draws each; the shortcut fails here because the fate depends on both amplitudes): S_2 = 1.000, 0.963, 0.838, 0.450, 0.225 at beta_c = -0.10, -0.15, -0.20, -0.25, -0.30 (c/a = 1.13, 1.20, 1.28, 1.36, 1.44). The 90% level is crossed near beta_c = -0.18 (c/a = 1.25).
* Angle directions: the classical margin (0.38) is sixty times the quantum width, so survival does not confine the mean angles.

So a time-symmetric Gaussian state survives on both branches with 90% probability if and only if its mean aspect offset lies in a rounded triangle of radius 0.059–0.085 (0.18 towards the rods). Within this set the classical part of the frozen shape, m_11 beta_c and its nonlinear continuation, exceeds the quantum floor as soon as abs(beta_c) > 0.01.

*Product solutions.* For dS_2 x T^2 the rectangular mode has outgoing amplitudes X_+ and X_- on the two branches that are conjugate (the argument of Eq. (v13-XYcomm) of the paper applied to l'' + H_a l' = 4.45 mu^2 l), and in the exact solution any non-zero amplitude ends in collapse, so no state survives on both branches. With a finite long cycle (free fields, constant V) the surviving range of gamma = l/2 is 0.88 eps_g^1.668 against a natural width sigma_gamma = [4 M^2 B_0^2 P x 2.11 mu]^(-1/2) (`p6_euclid_inflaton.py`):

| r_0 | 5 | 20 | 100 | 627 |
|---|---|---|---|---|
| surviving half-width / sigma_gamma | 0.20 | 4.0e-3 | 4.1e-5 | 2.3e-7 |

The area mode is not an independent degree of freedom: u_1 is conjugate to the length P of the long cycle, [P, u_1] = -i/(2 M^2 B_0^2 mu), so Delta P Delta u_1 >= 0.037 in Planck units, while survival on both branches needs abs(u_1) < eps_g; at r_0 = 627 (eps_g = 6.8e-7) this requires Delta P > 0.13 P.

## 5. The Euclidean claim (question 3)

### 5.1 The hemisphere S^2 x T^2 (proved)

For ds^2 = d rho^2 + f(rho)^2 d theta^2 + B(rho)^2 (dy^2 + dz^2), theta, y, z of unit period, with T^rho_rho = T^theta_theta = +c_2/B^4 = -T^y_y (the continuation of Sec. 2.1), the Euclidean Einstein equations are

    (B'/B)^2 + 2 f'B'/(fB) = (c_2/B^4 - V)/M^2,   2B''/B + (B'/B)^2 = (c_2/B^4 - V)/M^2,   f''/f + B''/B + f'B'/(fB) = -(V + c_2/B^4)/M^2,

as written in Deep Dive B. B = B_0, f = (2 pi/mu) sin(mu rho) solves them: a hemisphere of radius 1/mu = M/sqrt(2V) times a T^2 of side B_0, smooth at the pole (f' = 2 pi; the capped cycle must carry antiperiodic fermions, as in AAA) and with K_ij = 0 at the equator. The two-dimensional Einstein–Hilbert term is topological, so

    I_E = B^2 [ -2 pi M^2 + 2 pi R^2 (V - c_2/B^4) ]  ->  I_E = -2 pi M^2 B_0^2 = -2 pi M^2 sqrt(c_2/V) = -2.8685e6

for c_2 = 25 G (-2.830e6 for 73G/3; the -2.37e6 of Deep Dive B rests on the unjustified factor 0.70).

**Uniqueness (proved; Deep Dive B had numerical evidence for b_0 < 1 only).** The second equation is autonomous: with y = B^(3/2) it is motion in a potential well with minimum at B_0. At any point with B' = 0 and f finite the first equation gives B = B_0, and then B is constant. Hence a surface with K_ij = 0 exists only for the hemisphere. For B(0) different from B_0, B oscillates and f returns to zero exactly where B' next vanishes, with f' different from -2 pi: a compact "football" with a conical point and no K_ij = 0 surface (`p6`: at f' = 0, B'/B = +1.07, +0.145, -0.140, -2.56 sqrt(V) for B(0)/B_0 = 0.5, 0.9, 1.1, 2).

**The equator is not cubic.** The capped cycle has length 2 pi/mu = 423,863/M at the equator, 627.3 times the side of the T^2: the hemisphere continues to the elongated beginning dS_2 x T^2 with P = 2 pi/mu.

**No smooth real cap for the cubic turning point.** (i) Within the ansatz this is the uniqueness statement. (ii) In general (proved by Sturm comparison): on a smooth cap f'(0) = 2 pi and f' = 0 at a K_ij = 0 equator, so if the sectional curvature of the (rho, theta) plane is bounded by K_max, then f_eq >= 2 pi/sqrt(K_max). The hemisphere saturates this with K_max = mu^2. Capping a cycle of length L_b = 722/M needs K_max >= 7.6e-5 M^2, which is 3.4e5 times 2V/M^2, the curvature that the stress supplies unless a cycle is of Planck size (estimated; this agrees with the B(0) of order 1/M found in Deep Dive B). The paper's statement that the Euclidean continuation of the cubic solution is singular and selects no state stands.

With a sloping potential the inflaton cannot be at rest both at the pole and at the equator, so on the plateau the solution is an approximate (slow-roll, slightly complex) saddle with the same action to relative order eps_V.

### 5.2 Lorentzian fate of the elongated beginning

* Constant V, free fields (computed): the area mode grows with amplitude eps_g = 0.2694/r_0^2 = 6.8e-7; the T^2 leaves after about 6 Hubble times and the frozen ratio is 1.515 r_0^3 = 3.7e8. The statement of Deep Dive B ("boosted by a further factor 23.3, freezing at 1.6e4") is not reproduced: the boost is 0.408/u_1, and a "quantum scale" of u is not available as an independent fluctuation, because the constraint makes a homogeneous area perturbation odd in time (one branch crunches for either sign).
* Rolling inflaton (computed, `p6`): as V falls the equilibrium size (c_2/V)^(1/4) grows and the T^2 is left on the collapsing side. On the Starobinsky plateau time-symmetric rods survive only for r_0 < r_c = 95 at phi_b = 5.58 M (eps_V = 1.5e-4), 203 at phi_b = 6.5 M and 462 at 7.5 M (linear estimate r_c = 1.374/sqrt(eps_V)). At the benchmark the Euclidean value 627 lies far beyond r_c: the T^2 collapses on both branches.
* Zero-mode radiation of the benchmark model: collapse on both branches for every r_0 > 2.03.
* Quantum spread of the rectangular mode: the surviving range is 2.3e-7 of the natural width (Sec. 4); the probability of surviving on both branches is of order 1e-13 (estimated).

### 5.3 A no-boundary weight and observations

exp(-2 I_E) = exp(+5.74e6) for the hemisphere. The cubic turning point has no real smooth section; its formal homogeneous under-barrier action is abs(I) = 5.244 M^2 L_b^3 h = 1.20e4 (2 sqrt3 M sqrt(C) L_b int_0^1 sqrt(1-x^4) dx). A no-boundary weight would therefore favour the elongated over the cubic beginning by exp(5.7e6), and, since -2 I_E is proportional to V^(-1/2), it would favour the lowest V: each e-fold of inflation costs a factor exp(-2 abs(I_E) eps_V) = exp(-863), the usual preference of this weight for the least inflation.

Observations bear on the elongated beginning as follows. A universe that left the dS_2 x T^2 phase and then inflated in 3+1 dimensions is locally isotropic (the shear decays as exp(-3ht)), and a cycle 1e8 times longer than the others is indistinguishable from an infinite direction; the absence of matched circles requires only that the two short cycles exceed 0.985 last-scattering diameters, which needs the same number of e-folds as the cube (B_0 = 0.936 L_b). Observation alone therefore does not exclude it. What excludes it is dynamics: on the benchmark plateau the classical history collapses on both branches, and the quantum spread of the T^2 shape makes survival on both branches negligible. In the paper's logic the hemisphere is a saddle whose Lorentzian section is not a nonsingular universe; its weight is not a weight for a universe like ours.

## 6. The correct statement (question 4)

**What nonsingularity gives.**

1. (proved) A time-symmetric beginning exists at every shape with negative vacuum energy; its size follows from the shape and the shape accelerates from rest unless the shape is stationary.
2. (computed) The time-symmetric beginnings that are nonsingular on both branches and inflate in three dimensions form the set S of Sec. 3: for the benchmark model a connected region containing the cube, fcc and bcc, bounded in the aspect directions of the cube by 0.075–0.09 (one edge at most 9% shorter; spikes to an edge 2.03 times longer) and extending to edge angles of 90 ± 30 deg. On its boundary one cycle stays frozen at 755/M while two inflate (dS_3 x S^1); at the tips of the spikes two cycles stay frozen at 676/M (dS_2 x T^2). These boundary histories are nonsingular but never inflate in three dimensions.
3. (computed) The frozen shape of a survivor is the amplified offset: aspect offsets times 10.55 or more (unbounded at the boundary), angle offsets times -0.31. "All cycles within a factor two" holds only for aspect offsets below about 0.04–0.07.
4. (computed; Gaussian states) With the uncertainty principle, survival on both branches with 90% probability requires a state that is time-symmetric near the turn (the paper's theorem) and whose mean aspect offset is below 0.059–0.085 (0.18 on a rod axis). The product solutions and all strongly elongated beginnings are excluded: their surviving range is narrower than the quantum width.

**What nonsingularity does not give.** It does not select the neighbourhood of a stationary shape in the angle directions, and in the aspect directions it selects a neighbourhood whose size (0.06–0.08) is six to eight times the offset (0.01) below which the quantum floor dominates the fossil. The floor sigma_floor is a lower bound on the outgoing spread for every time-symmetric state, whatever its mean; the statement "the sides typically differ by 16–18%" holds for a state whose mean shape is the cube.

**The additional condition.** A time-symmetric beginning has K_ij = 0. Its Weyl tensor is then purely electric, E_ij = -pi_ij/(2M^2), with pi_ij the trace-free Casimir stress, and it vanishes if and only if the shape is stationary. The condition "the stress is isotropic at the turn" (equivalently: the Weyl curvature vanishes at the beginning; the shape, like the volume, is at rest and unaccelerated) selects exactly the stationary shapes, the cube and bcc (two classes in 1200 starts, E8; they are also the only shapes whose symmetry forces stationarity). This is a symmetry condition on the beginning in the sense of Penrose's Weyl-curvature hypothesis, which the paper already cites for the entropy; it is not a consequence of nonsingularity and should be listed with the scenario.

**Recommended wording.**

*Table I, scenario, new row (S5).* "The mean shape at the turn is a stationary shape of the Casimir energy, at which the stress is isotropic and the Weyl curvature vanishes; we take the cube (Sec. IV)."

*Abstract.* Replace "and the uncertainty principle then freezes the torus into a nearly rectangular box whose sides typically differ by 16–18%" by "and the uncertainty principle then sets a floor under the anisotropy that the turn leaves behind: a beginning with cubic mean shape freezes into a nearly rectangular box whose sides typically differ by 16–18%".

*Sec. IV, new short subsection after "Time symmetry is forced by nonsingularity".* "Time symmetry leaves the mean shape at the turn free. The constraint at an instant with K_ij = 0 admits every shape with negative vacuum energy; the size follows from the shape, and a shape that is not stationary accelerates from rest. We evolved such beginnings with the full equations. All three cycles inflate if the shape lies in a connected region that contains the cube and the body-centered cubic lattice. Around the cube it is narrow in the aspect directions, where one edge may be at most 9% shorter than the other two, and wide in the angle directions, where an edge angle may differ from 90 degrees by 30 degrees. On its boundary one cycle stays at (3c_1/V)^(1/4) = 755 M^-1 while the other two inflate, and at isolated points two cycles stay at (c_2/V)^(1/4) = 676 M^-1: these are the products of a static circle or two-torus with de Sitter space of lower dimension, which are nonsingular and unstable and do not inflate in three dimensions. A mean offset of the aspect modes grows by m_11 = 10.6 through the turn, and one of the angle modes shrinks to 0.31 of its size. A time-symmetric Gaussian state survives on both branches with probability 90% if its mean aspect offset is below 0.06–0.08. Nonsingularity therefore confines the mean shape without fixing it, and sigma_floor is a lower bound on the outgoing spread for every such state. The floor is the whole fossil when the mean shape is stationary, that is, when the stress is isotropic and the Weyl curvature vanishes at the turn; among time-symmetric beginnings this holds for the cube and the body-centered cubic lattice only (row S5)."

*Sec. IV, Euclidean continuation, replace the last sentence.* "A smooth real cap exists for an elongated torus: with the Casimir stress of R^2 x T^2, a hemisphere of radius (2V)^(-1/2) M times a two-torus of side (c_2/V)^(1/4), with c_2 = 25 G and G Catalan's constant, solves the Euclidean equations with action -2 pi M^2 (c_2/V)^(1/2) = -2.9e6, and it is the only solution of this form with a surface of vanishing extrinsic curvature. On that surface one cycle is 627 times longer than the other two, and the Lorentzian continuation is dS_2 x T^2. Capping a cycle of length L_b smoothly would need a curvature (2 pi/L_b)^2, 3e5 times what the stress supplies, so no such cap ends on the cubic turning point. The elongated beginning does not survive: the kinetic energy of the inflaton makes its two short cycles collapse on both branches for an initial elongation above about 95, and the quantum spread of the shape of the two-torus exceeds the surviving range by more than six orders of magnitude."

*Sec. IV D, region D.* The sentence "the shape survives if and only if b lies in a region D" holds for mirror amplitudes of a few sigma_floor (E2). For classical time-symmetric data along a rod axis, where both amplitudes are large and equal, survival extends to b = m_11 x 0.579 = 6.1 instead of 2.46. This does not affect states centred on the cube; a qualifier "for histories whose amplitude on the other branch is small" would make the sentence exact.

## 7. Status and open computations

Proved (within the model): Secs. 2.1–2.3; the linear rates of the area and radius modes and the sinh restriction; the existence and size of time-symmetric data; the hemisphere, its action and its uniqueness; the bound f_eq >= 2 pi/sqrt(K_max); the Weyl criterion. Computed: T^2 Hessian and its single stationary point; all survival sets, scalings, frozen shapes, two-branch probabilities; the inflaton threshold r_c. Estimated: the two-dimensional zero-mode vacuum energy for long tori; the survival probability 1e-13 of the Euclidean beginning. Conjectured: that S is connected and bounded by the stable manifold of dS_3 x S^1 throughout the five-dimensional shape space; that no complex saddle with a cubic turning surface exists.

Not run (budget), specified:

1. Five-dimensional map of S: boundary radius by bisection along 2000 random directions about the cube and about bcc with the general code (`e9lib.FullModel`), 14 histories per direction at about 0.3 s: 2.5 core-hours, trivially parallel. Output: the boundary as a function of the five-dimensional direction; test of the rule of Sec. 3.3.
2. Two-branch survival of displaced states including the angle modes and bcc: truncated Wigner with the production code, 2048 draws x 2 branches at 50 centres (aspect and angle offsets, bcc shears), about 1 s per history: 57 core-hours, parallel. Output: the 90% and 99% contours of the mean shape in five dimensions.
3. Zero-mode sector on elongated tori: ground-state energy of the gauge–Higgs modes that are constant on the two short cycles as a function of a/b between 1 and 30 (lattice Hamiltonian in the long direction), to decide whether the rod spikes of S end at c/a = 2 (benchmark model) or continue (free fields). Not a routine computation; no estimate.
4. Complex saddles of D^2 x T^2 with a cubic turning surface (Picard–Lefschetz), as specified in Deep Dive B. Open.

## 8. Files and cost

| file | content | output |
|---|---|---|
| `e9lib.py` | Ewald sums with gradients (general, diagonal, rod limit), equations of motion, classification | |
| `t0_checks.py` | validation | `t0_checks.json` |
| `p1_products.py` | coefficients, sizes, stress check, T^2 Hessian, rates, exit from the product solutions, action | `p1_products.json` |
| `p2_tetragonal.py` | tetragonal time-symmetric family, boundaries, approach exponents | `p2_tetragonal.json` |
| `p3_aspect_map.py` | boundary of S in the aspect plane, spikes, frozen shapes | `p3_aspect_map.json` |
| `p4_rhombo_bcc.py` | rhombohedral family, cube angle, bcc neighbourhood | `p4_rhombo_bcc.json` |
| `p5_quantum.py` | two-branch survival of displaced Gaussian states (reads E2 `A_fatemap.csv`) | `p5_quantum.json` |
| `p6_euclid_inflaton.py` | Euclidean caps, rolling inflaton, quantum numbers of the rod | `p6_euclid_inflaton.json` |
| `p7_edge_checks.py` | plateau values on the boundary histories, five-dimensional shell | `p7_edge_checks.json` |

Run each with `python -I <script>` (p3–p5 take the number of processes as argument; p7 reads the outputs of p2 and p3). CPU used: about 25 minutes in total on at most 4 processes, of which 11 minutes went into two discarded runs (a first run of p2 before the rod-limit branch existed, and a first run of p4 whose general Ewald boxes grew without the lattice reduction).

Corrections to `SIZE_problem/gemini_ws/RESULT_neon.md`, Deep Dive B, in one place: c_2 = 25 G with the graviton (73G/3 without), no factor 0.70; B_0 = 675.7/M, ratio 627.3, I_E = -2.87e6; uniqueness holds for all B(0), by the constraint; the continuation does not freeze at 1.6e4 (it collapses on the benchmark plateau; with constant V and free fields it would freeze at 3.7e8); the aspect Hessian 18.0 is confirmed (17.80 with the graviton).

## Appendix: the agent's own summary

**1. Product solutions.** dS_2 x T^2 is an exact solution of the leading model (constant V, R x T^2 stress; proved). The T^2 is the (A,A) square of side B_0 = (c_2/V)^(1/4) = 675.7/M, with c_2 = 25G = 22.899 (boson 2G/3, AA Weyl fermion G/3) and mu = sqrt6 h. It is complete on both branches but measure zero. Deep Dive B's 73G/3 omits the graviton, and its factor 0.70 is unjustified because Q/L dilutes.
- Instabilities: T^2 area ±2.449h (the constraint allows only u_1 sinh mu t, so one branch crunches); rectangular mode 4.086h (computed).
- Exit: crunch, or 3+1 inflation with a/b = 0.408 (P/B_0)/u_1.
- dS_3 x S^1 (a_0 = 755.4/M, c_1 = 11.926, nu = sqrt2 h, rate +2.327h) has no time-symmetric torus slice and appears only asymptotically.
- Zero-mode radiation and inflaton kinetic energy obey the NEC and push the T^2 to collapse.

**2. Survival set S** (computed, f0 = 0.30). It is not a small neighbourhood: on the families tested it is connected and contains cube, fcc and bcc (the five-dimensional statement is conjectural).
- Aspect directions: radius 0.075–0.09 (one edge at most 9% shorter), with thin rod spikes to c/a = 2.03 (free fields: to infinity, half-width 0.14 r^-3.34).
- Angles: edge angle 90° ± 30°; rhombohedral 56.8°–111.6°.
- Boundary histories end on dS_3 x S^1 (exponent 0.606 against 0.608) and, at spike tips, on dS_2 x T^2 (-0.99 against -1).
- Frozen shape: aspect offsets ×10.55 (unbounded at the boundary), angle offsets ×(-0.31).

**3. Euclidean claim.** The S^2 x T^2 hemisphere is verified and its uniqueness is now proved; I_E = -2.87e6.
- Its equator has ratio 627, not cubic. Capping a cycle of length L_b needs 3.4e5 times the available curvature.
- "Boost 23.3, ratio 1.6e4" is wrong: constant V gives 1.515 r_0^3 = 3.7e8.
- On the benchmark plateau the T^2 collapses on both branches (rods survive only for r_0 < 95, computed). The surviving range of the T^2 shape is 2.3e-7 of its quantum width (survival about 1e-13, estimated).
- A weight exp(-2 I_E) would favour it by e^(5.7e6). Observations alone would not exclude it; dynamics does.

**4. Correct statement.** Nonsingularity gives time symmetry plus a mean shape in the thick part of S. Gaussian states survive at 90% for a mean aspect offset up to 0.059–0.085 (0.18 on rod axes; computed); mean angles are essentially free. The floor is a lower bound: "16–18%" holds only for a cubic mean shape (offset below 0.01). The extra condition needed is isotropic stress at the turn, equivalently vanishing Weyl curvature (proved), which selects exactly cube and bcc.

Recommended wording (full texts in report Sec. 6):
- Table I, new scenario row S5 stating this condition.
- Abstract: "…sets a floor under the anisotropy: a beginning with cubic mean shape freezes into…".
- A new paragraph on other time-symmetric beginnings.
- A replacement for the last Euclidean sentence.

CPU used: about 25 minutes, of which 11 went to two discarded runs.

Files are in `D:/0PhD/Perimeter/Research/2026/Directional_Null_Energy_Cosmology/00_HANDOFF/20261201_Claude_Restructure/research/E9_beginnings/`:
- e9lib.py
- t0_checks.py
- p1_products.py
- p2_tetragonal.py
- p3_aspect_map.py
- p4_rhombo_bcc.py
- p5_quantum.py
- p6_euclid_inflaton.py
- p7_edge_checks.py
- one .json output per script
