# T09 difference-kind accuracy on the labelled dev pairs (20 pairs)

Gold counts: {'period': 6, 'entity': 2, 'scope': 6, 'terminology': 3, 'genuine': 3}. NLI threshold 0.5 (fixed). Pairs ['cp01', 'cp13'] were seen by the author before labelling and are left out of the second figure.

**How to read these numbers.** The first run of this script on these 20 pairs scored 0.75 before any rule change (`contradictions_dev_first_run.json`). The rules were then changed in general ways while looking at the errors, giving the figure below on the *same* 20 dev pairs: a dev fit, **not a held-out score**. Only 3 of the 20 pairs are genuine, so the genuine precision/recall rest on 3 examples. Known failure: cp08 (1,500 MW vs 1.5 GW), because T04 tagged "The" instead of "The Netherlands", so the two subjects look different.

| | 5-way accuracy | without seen pairs | genuine P / R / F1 | genuine-vs-explained accuracy |
|---|---|---|---|---|
| rule classifier | 0.95 | 0.944 | 1.0 / 1.0 / 1.0 | 1.0 |
| NLI-only baseline (else `period`) | 0.15 | 0.111 | 0.091 / 0.333 / 0.143 | 0.4 |

| pair | gold | predicted | NLI-only | NLI p (raw / normalised) | values | reason |
|---|---|---|---|---|---|---|
| cp01 | period | period | period | 0.0592 / 0.008 | 3.3 GW vs 5.1 GW | periods differ: 2024 vs 2023 |
| cp02 | period | period | period | 0.4182 / 0.4182 | 4.1 MW vs 4.5 MW | periods differ: 2022 vs 2023 |
| cp03 | period | period | genuine | 0.9965 / 0.9274 | 255 GW vs 272 GW | periods differ: as of the document date (2023-02-28) vs as of the document date (2024-02-28) |
| cp04 | period | period | genuine | 0.8996 / 0.2161 | 15.1 GW vs 14.3 GW | periods differ: 2024 vs 2023 |
| cp05 | entity | entity | period | 0.0422 / 0.0174 | 1.9 GW vs 1.8 GW | subjects differ: sweden vs france |
| cp06 | entity | entity | period | 0.4702 / 0.4702 | 35 MW vs 100 MW | subjects differ: wales vs caithness |
| cp07 | scope | scope | genuine | 0.8673 / 0.8673 | 4.1 MW vs 5.1 MW | qualifiers differ - segment: onshore vs - |
| cp08 | terminology | none ✗ | period | 0.1431 / 0.0133 | 1,500 MW vs 1.5 GW | equal values, but of different periods or subjects |
| cp09 | period | period | genuine | 0.9949 / 0.9949 | 454 MW vs 736 MW | periods differ: 2022 vs 2023 |
| cp10 | genuine | genuine | period | 0.005 / 0.0035 | 489 TWh vs 487 TWh | same subject, period and scope, but the values disagree beyond their written precision |
| cp11 | terminology | terminology | genuine | 0.9428 / 0.9136 | 30 GW vs 31 GW | 30 GW and 31 GW are the same value at the precision written |
| cp12 | scope | scope | period | 0.1586 / 0.0253 | 29 GW vs 33 GW | qualifiers differ - basis: expect* vs need*, target*; increment: new vs - |
| cp13 | genuine | genuine | period | 0.0402 / 0.9757 | 1,386 MW vs 1,386 GW | same subject, period and scope, but the values disagree beyond their written precision |
| cp14 | scope | scope | genuine | 0.9867 / 0.9704 | 16.2 GW vs 18.3 GW | qualifiers differ - accounting: - vs gross; increment: added, new vs new |
| cp15 | scope | scope | genuine | 0.7225 / 0.9804 | 19.1 GW vs 18.6 GW | qualifiers differ - stage: install* vs decommission*, install*; increment: new vs - |
| cp16 | scope | scope | genuine | 0.9432 / 0.9218 | 200 GW vs 260 GW | one subject is nested in the other: european union / europe |
| cp17 | period | period | genuine | 0.9782 / 0.958 | 2 GW vs 2.3 GW | periods differ: 2023- 2027 vs 2024- 2030 |
| cp18 | genuine | genuine | genuine | 0.987 / 0.0194 | 1.7 GW vs 1.5 GW | same subject, period and scope, but the values disagree beyond their written precision |
| cp19 | terminology | terminology | period | 0.0034 / 0.0006 | 1.9 GW vs 2 GW | 1.9 GW and 2 GW are the same value at the precision written |
| cp20 | scope | scope | genuine | 0.9973 / 0.6764 | 1.7 GW vs 3.7 GW | qualifiers differ - segment: onshore vs - |
