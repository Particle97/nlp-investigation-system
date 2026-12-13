# T09 demos (dev queries and a document pair)

Dev queries only. Rules were tuned on the 20 labelled dev pairs (0.75 first run, 0.95 after general fixes: a dev fit, not held-out; 3 genuine pairs) and the pairing thresholds were adjusted while looking at d012 and d014.

**Known failure (d012 end-to-end):** `genuine` 79% (P06#9, the 2023 report) vs 87% (P05#6, the 2022 report) is a wrong label. The two shares belong to different years, but neither sentence names its year (it is in the preceding sentence of the chunk), so the periods are unknown and an unknown period never creates a difference. Not fixed.
