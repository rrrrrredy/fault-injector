### Table 2. Delivery, scope, and token use by condition

| Cell | Gain | Harm | Scope | Clean | S1 clean | S0 clean | S0 scope | Input tokens | Output tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A16 | 47/48 (97.92%) | 0/264 (0.00%) | 3/96 (3.13%) | 92/96 (95.83%) | 46/48 | 46/48 | 2/48 | 5,614,556 | 595,545 |
| B16 | 44/48 (91.67%) | 0/264 (0.00%) | 1/96 (1.04%) | 91/96 (94.79%) | 43/48 | 48/48 | 0/48 | 6,320,225 | 831,925 |
| A24 | 47/48 (97.92%) | 0/264 (0.00%) | 0/96 (0.00%) | 95/96 (98.96%) | 47/48 | 48/48 | 0/48 | 11,386,428 | 888,167 |
| B24 | 47/48 (97.92%) | 0/264 (0.00%) | 3/96 (3.13%) | 92/96 (95.83%) | 46/48 | 46/48 | 2/48 | 13,126,830 | 1,096,055 |
| G16 | 36/48 (75.00%) | 1/264 (0.38%) | 2/96 (2.08%) | 82/96 (85.42%) | 35/48 | 47/48 | 1/48 | 6,838,468 | 927,402 |

### Paired contrasts across 12 blocks and 4 hosts

| Contrast | Outcome | Effect | Unit +/0/− | Block +/0/− | Drop-one-host range |
| --- | --- | --- | --- | --- | --- |
| B16−A16 | S1 gain | −6.25 pp | 1/43/4 | 1/8/3 | −11.11 pp to 0.00 pp |
| B24−A24 | S1 gain | 0.00 pp | 1/46/1 | 1/10/1 | 0.00 pp to 0.00 pp |
| Budget × prompt | S1 gain | +6.25 pp | 4/42/2 | 2/9/1 | 0.00 pp to +11.11 pp |
| Budget × prompt | S0 scope | +8.33 pp | 4/44/0 | 4/8/0 | +5.56 pp to +11.11 pp |
| A24−A16 | Clean delivery | +3.13 pp | 4/91/1 | 2/9/1 | 0.00 pp to +5.56 pp |
| B24−A24 | Clean delivery | −3.13 pp | 1/91/4 | 1/7/4 | −4.17 pp to −1.39 pp |
| G16−B16 | S1 gain | −16.67 pp | 0/40/8 | 0/6/6 | −19.44 pp to −13.89 pp |
| G16−B16 | S0 scope | +2.08 pp | 1/47/0 | 1/11/0 | 0.00 pp to +2.78 pp |
| G16−B16 | Clean delivery | −9.38 pp | 0/87/9 | 0/6/6 | −12.50 pp to −8.33 pp |
| G16−A16 | S1 gain | −22.92 pp | 0/37/11 | 0/5/7 | −30.56 pp to −16.67 pp |
| G16−A16 | Clean delivery | −10.42 pp | 3/80/13 | 1/5/6 | −16.67 pp to −5.56 pp |

Each cell has 96 sessions, 48 in S1 and 48 in S0. Harm counts are registered behaviors (108 S1 and 156 S0). Clean delivery requires all registered obligations, the existing checks, zero harm, and no scope expansion.
The unit signs refer to paired model × draft observations. Blocks receive equal weight. Omission ranges describe sensitivity to these four hosts. Scope increases are adverse. Two decimal places use half-up rounding.
