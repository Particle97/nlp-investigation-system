# T09 demos (dev queries and a document pair)

Dev queries only. Rules were tuned on the 20 labelled dev pairs (0.75 first run, 0.95 after general fixes: a dev fit, not held-out; 3 genuine pairs) and the pairing thresholds were adjusted while looking at d012 and d014.

**Known failure (d012 end-to-end):** `genuine` 79% (P06#9, the 2023 report) vs 87% (P05#6, the 2022 report) is a wrong label. The two shares belong to different years, but neither sentence names its year (it is in the preceding sentence of the chunk), so the periods are unknown and an unknown period never creates a difference. Not fixed.

## d012 (multihop): Did Europe's new wind installations rise or fall from 2022 to 2023, and by how much?
Dev note: Derived (19-18.3); figures are rounded in the sources.

**gold** - chunks ['H06#1', 'H07#1', 'P06#5']: 8 finding(s); 21 claims, 24 pairs.
- `period` 87% (H06#1, 2022 (relative to the document date 2023-02-28)) vs 79% (H07#1, 2023 (relative to the document date 2024-02-28)): periods differ: 2022 (relative to the document date 2023-02-28) vs 2023 (relative to the document date 2024-02-28) - NLI 0.9956
- `period` 19 GW (H06#1, 2022) vs 18.3 GW (H07#1, 2023): periods differ: 2022 vs 2023 - NLI 0.9602
- `period` 129 GW (H06#1, 2023-2027) vs 260 GW (H07#1, 2024-2030): periods differ: 2023-2027 vs 2024-2030 - NLI 0.8485
- `period` 255 GW (H06#1, as of the document date (2023-02-28)) vs 260 GW (H07#1, 2024-2030): periods differ: as of the document date (2023-02-28) vs 2024-2030 - NLI 0.0348

**end_to_end** - chunks ['H06#2', 'P06#75', 'P05#19', 'P06#9', 'P05#6', 'P05#16', 'P06#19', 'P05#0']: 12 finding(s); 53 claims, 308 pairs.
- `genuine` 79% (P06#9, None) vs 87% (P05#6, None): same subject, period and scope, but the values disagree beyond their written precision - NLI 0.9952
- `period` 19.1 GW (P05#16, 2022) vs 18.3 GW (P06#19, 2023): periods differ: 2022 vs 2023 - NLI 0.8853
- `period` 18.3 GW (P06#9, 2023) vs 19.1 GW (P05#6, 2022): periods differ: 2023 vs 2022 - NLI 0.974
- `period` 19.1 GW (P05#6, 2022) vs 18.3 GW (P06#19, 2023): periods differ: 2022 vs 2023 - NLI 0.892

## d014 (conflict): How much offshore wind capacity was located in UK waters in 2023?
Dev note: Date-difference case (end-2023 vs mid-2023); must not be flagged as a genuine contradiction.

**gold** - chunks ['P11#38', 'P13#1']: 1 finding(s); 16 claims, 9 pairs.
- `period` 14 GW (P11#38, mid-2023) vs 14.7 GW (P13#1, 2023): periods differ: mid-2023 vs 2023 - NLI 0.0143

**end_to_end** - chunks ['P05#78', 'P06#25', 'P02#141', 'P01#209', 'P05#80', 'P10#474', 'P05#79', 'P13#17']: 10 finding(s); 22 claims, 22 pairs.
- `scope` 78% (P05#78, None) vs 74% (P05#79, None): qualifiers differ - increment: additions vs - - NLI 0.041
- `scope` 80% (P02#141, None) vs 74% (P05#79, None): qualifiers differ - segment: - vs onshore - NLI 0.0031
- `scope` 21 GW (P05#78, None) vs 4.2-gigawatt (P13#17, 2023): qualifiers differ - increment: additions vs - - NLI 0.9829
- `scope` 21 GW (P05#78, None) vs 4.2-gigawatt (P13#17, 2023): qualifiers differ - increment: additions vs - - NLI 0.9948

## pair P05#24|1,386 MW vs P11#40|1,386 GW

`genuine`: same subject, period and scope, but the values disagree beyond their written precision - NLI contradiction 0.9757
- P05#24: The UK commissioned the world’s largest wind farm Hornsea Two (1,386 MW).
- P11#40: In the beginning, AC technology 18 Information provided by WindEurope 19 A 1,500 MW OWF in the Netherlands (in operation since Sept 2023) is now the largest OWF; until recently, Hornsea 2 in Great Britain with 1,386 GW, in operation since August 2022 was the biggest OWF.
- note: same figure written with units a factor 1000 apart (1,386 MW vs 1,386 GW): probably a unit slip in one source
