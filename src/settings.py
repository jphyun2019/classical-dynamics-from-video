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
DM_ALPHA = 1.0
LABELS = "midpoint"                # pairs are labelled with the state at time k + lag/2 (preprocess.states_mid)
