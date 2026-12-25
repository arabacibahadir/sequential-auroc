# Numerical tables

Table 1. Exact within-group concordance $\theta_A$ and expected Brier score under independent Bernoulli($p$) outcomes, $T = 13$, $G = 2$. For every scorer $\theta_B = 0.5$.

| Scorer | Burn-in | AUROC (0.03) | Brier (0.03) | AUROC (0.10) | Brier (0.10) |
|---|---:|---:|---:|---:|---:|
| Rolling, m = 4 | 4 | 0.3925 | 0.0364 | 0.4040 | 0.1125 |
| Rolling, m = 8 | 8 | 0.3074 | 0.0327 | 0.3379 | 0.1013 |
| Rolling, m = 12 | 12 | 0.2775 | 0.0315 | 0.3167 | 0.0975 |
| Beta(1,1) mean | 0 | 0.2636 | 0.0707 | 0.2889 | 0.1260 |
| Beta(1,1) mean | 12 | 0.0847 | 0.0329 | 0.1958 | 0.0960 |
| Beta(1,1) mean | 60 | 0.0610 | 0.0297 | 0.1757 | 0.0914 |
| Beta(1,1) mean | 260 | 0.0604 | 0.0292 | 0.1712 | 0.0903 |

Table 2. Mean absolute bias across ten scorers. S4 includes both signs of dependence. In S7, the oracle uses the filtered probability.

| Configuration | Standard | RHR pool | ELR, oracle | ELR, Markov | ELR, logistic | ELR, group frequency |
|---|---:|---:|---:|---:|---:|---:|
| S1 iid, p = 0.03, T = 26 | 0.164 | 0.001 | 0.001 | 0.002 | 0.001 | 0.023 |
| S2 heterogeneous groups | 0.099 | 0.000 | 0.000 | 0.023 | 0.030 | 0.016 |
| S3 Beta–Bernoulli | 0.125 | 0.001 | 0.001 | 0.020 | 0.028 | 0.019 |
| S4 negative persistence | 0.122 | 0.010 | 0.002 | 0.002 | 0.002 | 0.026 |
| S4 positive persistence | 0.141 | 0.034 | 0.002 | 0.002 | 0.002 | 0.045 |
| S5 logistic AR | 0.159 | 0.025 | 0.003 | 0.006 | 0.003 | 0.027 |
| S6 seasonal, T = 26 | 0.114 | 0.004 | 0.003 | 0.032 | 0.025 | 0.059 |
| S7 hidden regime | 0.126 | 0.004 | 0.028 | 0.018 | 0.028 | 0.040 |

Table 3. Mean absolute bias in AUROC contrasts with the logistic baseline (F2). For each of seven scorers, we average errors relative to the replica reference before taking the absolute value.

| Process | Standard | RHR pool | ELR, oracle | ELR, learned (logistic F2) |
|---|---:|---:|---:|---:|
| S8 independent | 0.014 | 0.001 | 0.001 | 0.054 |
| S9 ρ = +0.5 | 0.004 | 0.002 | 0.000 | 0.004 |
| S9 ρ = −0.3 | 0.010 | 0.003 | 0.001 | 0.084 |
| S10 seasonal + shock | 0.006 | 0.001 | 0.001 | 0.019 |

Table 4. Differences in within-group AUROC and log loss in the exploratory samples (12-week history model minus baseline). Signed zeros preserve the direction of rounded bounds.

| Panel | Model | ΔAUROC | ΔLog loss |
|---|---|---|---|
| Ausgrid | LR | −0.016 [−0.020, −0.012] | −0.0020 [−0.0025, −0.0015] |
| Ausgrid | HGB | −0.022 [−0.027, −0.016] | −0.0021 [−0.0029, −0.0013] |
| Ausgrid | MLP | −0.026 [−0.033, −0.019] | −0.0023 [−0.0032, −0.0015] |
| London | LR | −0.040 [−0.050, −0.032] | −0.0020 [−0.0034, −0.0009] |
| London | HGB | −0.047 [−0.059, −0.037] | −0.0015 [−0.0032, +0.0001] |
| London | MLP | −0.048 [−0.058, −0.038] | −0.0013 [−0.0026, +0.0000] |
| ECL | LR | −0.006 [−0.009, −0.004] | +0.0001 [−0.0008, +0.0009] |
| ECL | HGB | −0.003 [−0.006, −0.000] | +0.0004 [−0.0008, +0.0018] |
| ECL | MLP | −0.001 [−0.004, +0.002] | −0.0011 [−0.0021, −0.0002] |

Table 5. Adjacent-window contrasts with 95% intervals. Negative Q indicates a relative decline where only the longer window includes the earlier load. Two-way intervals add four-week block resampling to customer resampling.

| Panel | Model | Q(4, 8) | Two-way CI | Q(8, 12) | Two-way CI |
|---|---|---|---|---|---|
| Ausgrid | LR | −0.033 [−0.039, −0.026] | [−0.052, −0.014] | −0.019 [−0.024, −0.014] | [−0.033, −0.006] |
| Ausgrid | HGB | −0.040 [−0.048, −0.033] | [−0.061, −0.022] | −0.026 [−0.033, −0.020] | [−0.044, −0.011] |
| Ausgrid | MLP | −0.041 [−0.047, −0.034] | [−0.060, −0.021] | −0.030 [−0.037, −0.023] | [−0.046, −0.016] |
| London | LR | −0.058 [−0.072, −0.044] | [−0.085, −0.025] | −0.033 [−0.049, −0.016] | [−0.058, −0.013] |
| London | HGB | −0.058 [−0.073, −0.044] | [−0.092, −0.017] | −0.036 [−0.054, −0.019] | [−0.068, −0.012] |
| London | MLP | −0.046 [−0.060, −0.032] | [−0.075, −0.013] | −0.029 [−0.045, −0.015] | [−0.053, −0.004] |
| ECL | LR | −0.002 [−0.008, +0.003] | [−0.016, +0.015] | +0.004 [+0.001, +0.008] | [−0.005, +0.018] |
| ECL | HGB | −0.002 [−0.005, +0.002] | [−0.011, +0.012] | +0.000 [−0.003, +0.003] | [−0.007, +0.008] |
| ECL | MLP | −0.002 [−0.005, +0.001] | [−0.011, +0.008] | +0.003 [−0.000, +0.007] | [−0.005, +0.011] |

Table 6. Uncentered residual correlations at one and four weeks with customer-cluster intervals. The null column uses independently resampled loads.

| Panel | Auxiliary model | Lag 1 | Lag 1, null | Lag 4 |
|---|---|---|---:|---|
| Ausgrid | stratum frequency | 0.107 [0.087, 0.130] | 0.024 | 0.056 [0.036, 0.079] |
| Ausgrid | cross-fitted LR on F4 | 0.000 [−0.014, 0.014] | 0.005 | 0.007 [−0.004, 0.019] |
| London | stratum frequency | 0.124 [0.101, 0.150] | 0.054 | 0.079 [0.066, 0.093] |
| London | cross-fitted LR on F4 | 0.037 [0.017, 0.059] | 0.006 | 0.008 [−0.008, 0.025] |
| ECL | stratum frequency | 0.205 [0.184, 0.225] | 0.026 | 0.025 [0.007, 0.042] |
| ECL | cross-fitted LR on F4 | 0.059 [0.035, 0.086] | 0.033 | 0.011 [−0.005, 0.029] |

Table 7. Weekly reference and corrections for simulated demand (Section 4.3). The contrast is AUROC for F3m12 minus AUROC for F2 over gaps of 2–14 weeks.

| Measure | Independent | Persistent (advance probability 0.7) |
|---|---|---|
| Weekly reference, range | +0.008 to +0.035 | −0.056 to −0.010 |
| Standard contrast, range | −0.121 to −0.069 | −0.131 to −0.038 |
| Standard below reference | 27/27 | 27/27 |
| Range of corrections includes reference | 26/27 | 1/27 |
| Mean error, RHR pool | −0.002 | +0.035 |
| Mean error, ELR cross-fitted LR on F2 | −0.037 | +0.018 |
| Mean error, ELR cross-fitted LR on F4 | +0.008 | +0.049 |
| Mean error, standard | −0.113 | −0.050 |

Table 8. Held-out window contrasts and 12-week model differences from baseline (95% customer-cluster intervals). Negative ΔAUROC favors the baseline and negative Δlog loss favors the 12-week model.

| Panel | Model | Q(4, 8) | Q(8, 12) | ΔAUROC | ΔLog loss |
|---|---|---|---|---|---|
| Ausgrid year 3 | LR | −0.040 [−0.049, −0.031] | −0.023 [−0.030, −0.016] | −0.034 [−0.040, −0.027] | −0.0003 [−0.0013, +0.0007] |
| Ausgrid year 3 | HGB | −0.042 [−0.050, −0.033] | −0.031 [−0.039, −0.023] | −0.040 [−0.047, −0.032] | −0.0010 [−0.0020, −0.0002] |
| Ausgrid year 3 | MLP | −0.048 [−0.055, −0.041] | −0.028 [−0.035, −0.022] | −0.035 [−0.042, −0.028] | −0.0011 [−0.0020, −0.0001] |
| London part 2 | LR | −0.059 [−0.075, −0.043] | −0.036 [−0.051, −0.024] | −0.044 [−0.054, −0.033] | −0.0001 [−0.0016, +0.0016] |
| London part 2 | HGB | −0.050 [−0.070, −0.033] | −0.049 [−0.071, −0.023] | −0.065 [−0.076, −0.052] | +0.0006 [−0.0010, +0.0025] |
| London part 2 | MLP | −0.070 [−0.088, −0.053] | −0.047 [−0.062, −0.029] | −0.055 [−0.067, −0.043] | +0.0019 [−0.0005, +0.0048] |

Table 9. Correlation between the earlier label and the change in predicted log odds, alongside Q(4, 8). Each mean gives equal weight to the lags listed in parentheses (weeks).

| Panel | Model | Week 1 | Mean (2, 4, 8) | Mean (1, 2, 4, 8) | Q(4, 8) |
|---|---|---:|---:|---:|---:|
| Ausgrid | LR | −0.1116 | +0.0550 | +0.0133 | −0.033 |
| Ausgrid | HGB | −0.0486 | +0.0394 | +0.0174 | −0.040 |
| Ausgrid | MLP | −0.0492 | +0.0404 | +0.0180 | −0.041 |
| London | LR | −0.2774 | +0.0866 | −0.0044 | −0.058 |
| London | HGB | −0.1091 | +0.0398 | +0.0026 | −0.058 |
| London | MLP | −0.0668 | +0.0374 | +0.0114 | −0.046 |
| ECL | LR | −0.1219 | −0.0953 | −0.1019 | −0.002 |
| ECL | HGB | −0.0320 | −0.0169 | −0.0206 | −0.002 |
| ECL | MLP | −0.0310 | −0.0051 | −0.0116 | −0.002 |
| Ausgrid year 3 | LR | −0.1303 | +0.0522 | +0.0066 | −0.040 |
| Ausgrid year 3 | HGB | −0.0758 | +0.0381 | +0.0096 | −0.042 |
| Ausgrid year 3 | MLP | −0.0814 | +0.0414 | +0.0107 | −0.048 |
| London part 2 | LR | −0.2542 | +0.0720 | −0.0095 | −0.059 |
| London part 2 | HGB | −0.1071 | +0.0409 | +0.0039 | −0.050 |
| London part 2 | MLP | −0.1111 | +0.0332 | −0.0029 | −0.070 |

Table 10. Shifted history (F7) minus baseline (F2) over gaps of 2–14 weeks. Both observed and pooled RHR differences in AUROC use paired 95% customer-cluster intervals.

| Panel | Model | Observed ΔAUROC | Pooled RHR ΔAUROC |
|---|---|---:|---:|
| Ausgrid | LR | +0.0020 [−0.0008, +0.0051] | +0.0020 [−0.0007, +0.0050] |
| Ausgrid | HGB | +0.0046 [+0.0007, +0.0088] | +0.0049 [+0.0016, +0.0086] |
| Ausgrid | MLP | −0.0016 [−0.0077, +0.0040] | −0.0017 [−0.0074, +0.0037] |
| London | LR | −0.0016 [−0.0054, +0.0020] | +0.0021 [−0.0014, +0.0056] |
| London | HGB | −0.0090 [−0.0184, +0.0009] | −0.0036 [−0.0119, +0.0047] |
| London | MLP | −0.0094 [−0.0178, −0.0014] | −0.0023 [−0.0106, +0.0056] |
| ECL | LR | −0.0005 [−0.0031, +0.0016] | −0.0007 [−0.0033, +0.0016] |
| ECL | HGB | +0.0012 [−0.0008, +0.0033] | +0.0013 [−0.0008, +0.0035] |
| ECL | MLP | −0.0012 [−0.0033, +0.0011] | −0.0013 [−0.0037, +0.0011] |

Table 11. Held-out log loss for the 12-week model minus baseline. The 95% intervals use 2,000 paired draws of customers alone or customers and four-week blocks.

| Panel | Model | ΔLog loss | Customer only | Two-way |
|---|---|---:|---:|---:|
| Ausgrid year 3 | LR | −0.00029 | [−0.00130, +0.00069] | [−0.00217, +0.00200] |
| Ausgrid year 3 | HGB | −0.00099 | [−0.00196, −0.00016] | [−0.00282, +0.00084] |
| Ausgrid year 3 | MLP | −0.00105 | [−0.00204, −0.00013] | [−0.00285, +0.00094] |
| London part 2 | LR | −0.00011 | [−0.00158, +0.00161] | [−0.00224, +0.00182] |
| London part 2 | HGB | +0.00064 | [−0.00104, +0.00250] | [−0.00179, +0.00404] |
| London part 2 | MLP | +0.00189 | [−0.00051, +0.00481] | [−0.00122, +0.00570] |
