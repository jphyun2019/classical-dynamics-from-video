"""Project-wide settings decided at the end of Phase 1 (see results/phase1 and the explainer page).

Every Phase 2+ script should import these instead of hard-coding them, so all experiments agree.
"""
SPRING = "spring_mass_randphase"   # our random-phase spring set (the lab's clips all start at rest)
PENDULUM = "single_pendulum"
PENDULUM_SMALL = "single_pendulum_small"
DOUBLE = "double_pendulum"
SYSTEMS = (SPRING, PENDULUM)       # Phase 2 systems (the double pendulum is Phase 4)

MAIN_LAG = 8                       # pendulum: only lag with omega in the top-3 PCs (kNN R^2 0.88 vs
                                   # -0.02 at lag 4); spring: velocity is kNN-readable from 3 PCs
                                   # already at lag 4 (0.95) but linearly only at lag 8 (0.80 vs 0.29)
LAGS = (1, 4, 8)                   # diffusion maps are run at all three; Isomap / t-SNE at MAIN_LAG only
RES = 32                           # 64 x 64 gave the same R^2, worse dimension estimates, 2-3x slower
N_POINTS = 4000                    # random (clip, k) pairs from training clips
SEED = 0
SPLIT_SEED = 1

DM_KNN_BANDWIDTH = 10              # rule B: eps = median squared distance to the 10th-nearest neighbour

# Phase 4 double pendulum (user decision 2026-11-24, after scripts/phase4_quick_check_double.py):
# red-weighted gray (4R - B)/3 separates the two arms ~4.6x better than luma; no single frame gap serves
# both arms (the fast outer arm blurs at lag 8, the slow inner arm's velocity needs lag >= 4), so the
# full pipeline is run at BOTH lags 4 and 8. The single-arm systems stay at MAIN_LAG = 8.
DOUBLE_COLOR = "redgray"
DOUBLE_LAGS = (4, 8)

# Phase 4 robustness sweeps on the single pendulum (user approved 2026-11-24); see src/robustness.py
SWEEP_N = (500, 1000, 2000, 4000, 8000)
SWEEP_EPS_SCALE = (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0, 4.0, 8.0, 16.0)   # x rule-B epsilon
SWEEP_ISOMAP_K = (3, 4, 5, 7, 10, 15, 20, 30, 40, 60)
SWEEP_NOISE = (0.0, 0.01, 0.02, 0.05, 0.10, 0.20)   # Gaussian pixel noise sigma / rod contrast
DM_ALPHA = 1.0
LABELS = "midpoint"                # pairs are labelled with the state at time k + lag/2 (preprocess.states_mid)
