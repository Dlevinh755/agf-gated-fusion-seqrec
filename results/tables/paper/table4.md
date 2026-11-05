**Sequence length, parameters, training time (RTX 5090, 2 runs per GPU) and CPU latency (score all items + top-10 for one user, 1 thread) on Scientific. Latency depends only on the architecture; rows whose checkpoint was not kept are timed with freshly initialised weights.**

| Model | L | N@10 | R@10 | #Params | Train (min) | Best epoch | CPU p50 / p95 (ms) |
|---|---|---|---|---|---|---|---|
| SASRec | 50 | 0.0195 ± 0.0002 | 0.0389 ± 0.0008 | 1.76M | 2.8 ± 0.1 | 5.0 ± 1.0 | 0.61 / 0.64 |
| SASRec | 10 | 0.0199 ± 0.0003 | 0.0395 ± 0.0011 | 1.76M | 2.2 ± 0.1 | 5.0 ± 0.0 | 0.46 / 0.49 |
| AGF-SASRec | 50 | 0.0270 ± 0.0003 | 0.0526 ± 0.0007 | 1.89M | 4.9 ± 0.3 | 6.0 ± 1.0 | 0.59 / 0.63 |
| AGF-SASRec | 10 | 0.0272 ± 0.0002 | 0.0524 ± 0.0002 | 1.89M | 2.9 ± 0.2 | 5.7 ± 0.6 | 0.49 / 0.51 |
| GRU4Rec | 50 | 0.0169 ± 0.0002 | 0.0333 ± 0.0004 | 1.68M | 2.2 ± 0.1 | 20.7 ± 1.2 | 0.64 / 0.68 |
| GRU4Rec | 10 | 0.0167 ± 0.0003 | 0.0327 ± 0.0007 | 1.68M | 2.2 ± 0.1 | 20.3 ± 0.6 | 0.32 / 0.34 |
| AGF-GRU4Rec | 50 | 0.0263 ± 0.0001 | 0.0511 ± 0.0005 | 1.82M | 5.5 ± 0.6 | 9.3 ± 1.5 | 0.64 / 0.66 |
| AGF-GRU4Rec | 10 | 0.0264 ± 0.0002 | 0.0511 ± 0.0006 | 1.82M | 2.5 ± 0.5 | 10.0 ± 1.0 | 0.30 / 0.32 |
