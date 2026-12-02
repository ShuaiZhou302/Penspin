# MuJoCo zero-shot comparison (record evalFB:783809, eval seeds 42/43/44 x 64 episodes) and Isaac Gym protocol, this machine, 2026-11-30
Mean over checkpoints (training seeds); each checkpoint first averaged over the 3 eval seeds.

| model | ckpts | IG reward | IG hold (s) | IG full 20 s (%) | MuJoCo reward | MuJoCo hold (s) | MuJoCo full (%) | MuJoCo rotation (rad) |
|---|---|---|---|---|---|---|---|---|
| cluster B+tactile | 3 | 43.1 | 5.55 | 1 | 29.7 | 3.81 | 0.0 | 2.24 |
| local raw B+tactile | 3 | 33.5 | 4.39 | 0 | 28.0 | 3.63 | 0.0 | 2.11 |
| tacdirect (RLFT init) | 3 | 50.5 | 6.43 | 3 | 33.0 | 4.21 | 0.2 | 2.49 |
| S4a emb | 2 | 46.0 | 5.91 | 3 | 29.2 | 3.76 | 0.0 | 2.25 |
| S4b xmod | 2 | 46.3 | 5.86 | 4 | 29.7 | 3.70 | 0.0 | 2.28 |
| H60 | 3 | 47.6 | 6.07 | 2 | 31.4 | 4.02 | 0.2 | 2.37 |
| RLFT 25M | 2 | 74.9 | 9.05 | 16 | 45.3 | 5.65 | 1.3 | 3.28 |
| RLFT 50M | 2 | 92.7 | 11.02 | 34 | 50.2 | 6.30 | 1.6 | 3.49 |
| RLFT 75M | 2 | 98.4 | 11.53 | 41 | 52.2 | 6.70 | 3.9 | 3.61 |
| RLFT 100M | 2 | 105.9 | 12.36 | 46 | 56.0 | 7.21 | 6.8 | 3.85 |

References: teacher MuJoCo on its own record evalT:777022 (different initial states) 100.70, hold 11.44 s, full 46.9 %, rotation 7.44 rad (this machine); teacher IG 123.53, hold 13.70 s, full 59 % (cluster, docs/RUN_LOG.md:187); privileged-input student MuJoCo 97.36 on evalFB and online DAgger in MuJoCo (2048 episodes) 37.00 (teammate machine, PR #1).
