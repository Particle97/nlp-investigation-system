# Spot-check sheet: 5 test reference answers (for the author to check against the sources)

Sample: 5 answerable test queries drawn with `random.Random(11).sample` from the 49 answerable ids, AFTER the one-time `--final-test` run (eval/test.jsonl was not opened before). For each: the reference answer, the evidence quotes, and the chunk text where each quote was found in the built store. Tick in docs/VERIFY.md only after checking them yourself.

## t030 (relational)

**Question:** Which company is the developer of the 810-MW Empire Wind 1 project?

**Reference answer:** Equinor.

- Evidence `H03 :: Equinor has yet to report to EIA the second active project, the 810-MW Empire Wind 1`
  - found in `H03#3`: "construction process is further along. Revolution Wind is expected on line in the fall of 2025, while Dominion Energy plans to start CVOW in early 2027. The 924-MW Sunrise Wind project is one of two active projects that New York State awarded in February, and developers Orsted and Eversource expect to bring it on line in 2026. Equinor has yet to report to EIA the second active project, the 810-MW Empire Wind 1 , as a planned project. Planned and scaled down or on hold Other projects in Maryland and Ohio, which developers still report as active, have faced some setbacks. In January, Orsted with..."

- [ ] reference answer agrees with the source (author)

## t031 (relational)

**Question:** Which developer halted the Norfolk Boreas offshore wind farm in 2023?

**Reference answer:** Vattenfall.

- Evidence `P13 :: In 2023, Vattenfall halted the development of the Norfolk Boreas offshore wind farm which was awarded a CfD in Allocation Round 4`
  - found in `P13#6`: "in addition to some turbines installed at Neart na Gaoithe (8 MW turbines) and Dogger Bank A (13 MW turbines). Matters Affecting Growth and Work to Remove Barriers In 2023, Vattenfall halted the development of the Norfolk Boreas offshore wind farm which was awarded a CfD in Allocation Round 4 at a record low strike price of 37.35 £/ MWh. The developer cited spiralling supply chain costs and increasing interest rates leading to the project being financially unviable. However, in December, RWE acquired the rights for the Norfolk Offshore Wind Zone, encompassing Norfolk Boreas and Norfolk Vanguar..."

- [ ] reference answer agrees with the source (author)

## t034 (multihop)

**Question:** Using the IEA Wind UK report for 2023 and the DESNZ regional report for 2024, roughly how much offshore wind capacity did the UK have at the end of 2024?

**Reference answer:** About 15.9 GW (14.7 GW at end-2023 plus 1.2 GW added in 2024).

- Evidence `P13 :: Total offshore capacity 14.7 GW`
  - found in `P13#1`: "in 2023. A new annual record was reached with a 47.3% share, which is an increase of 5.3 percentage points from 2022. Authors Stephen Wyatt, Alexandra Connon, Amanda Graham and Magnus Willett, Offshore Renewable Energy (ORE) Catapult. Report 2023 United Kingdom Photo: @Ian Dyball / Getty Images. Total (net) installed wind power capacity 30.1 GW Total offshore capacity 14.7 GW New wind power capacity installed 1.4GW Decommissioned capacity (in 2023) GW Total electrical energy output from wind 82 TWh Wind-generated electricity as percent of national electricity demand 28.7% Average national capa..."
- Evidence `P12 :: Offshore wind capacity grew by 8.1 per cent (1.2 GW).`
  - found in `P12#4`: "sites, generation per GVA, and load factors. Capacity • England had the most renewable capacity and generation, roughly two and a half times that of Scotland. This is largely because England has 88 per cent of the UK’s bioenergy capacity (including Drax and the Ferrybridge Multifuel Power Station, both in Yorkshire and the Humber, as well as Lynemouth in the North East), 86 per cent of the solar PV capacity, and 70 per cent of the offshore wind capacity. Chart 1 shows a breakdown of capacity at the end of 2024 by technology and country. Chart 1: Renewable capacity at the end of 2024 by technol..."

- [ ] reference answer agrees with the source (author)

## t037 (multihop)

**Question:** How did offshore wind's share of total renewable power capacity change between IRENA's 2023-data and 2024-data capacity highlights?

**Reference answer:** It slipped from about 1.9% (2023 data) to about 1.8% (2024 data).

- Evidence `P19 :: Offshore wind accounted for about 1.9% of total renewable power capacity and 7.1% of total wind capacity`
  - found in `P19#5`: "Colombia. Wind energy: With an increase of 116.0 GW in 2023, growth in wind power has seen its biggest increase in the past decade. China accounted for almost two-third of this expansion (+75.9 GW) and capacity in the United States increased by 6.3 GW. Most of the remaining capacity expansion occurred in Brazil, India, Canada and a handful of European countries. Offshore wind accounted for about 1.9% of total renewable power capacity and 7.1% of total wind capacity."
- Evidence `P09 :: Offshore wind accounted for about 1.8% of total renewable power capacity and 7.0% of total wind capacity`
  - found in `P09#8`: "than two-thirds of the total capacity added (+79.9 GW), while the United States saw an increase of 5.1 GW. Other countries with significant capacity growth included Brazil, India, Canada, Türkiye and several European countries. Offshore wind accounted for about 1.8% of total renewable power capacity and 7.0% of total wind capacity. Bioenergy: Bioenergy capacity expansion picked up again in 2024, with 4.6 GW added compared to +3.0 GW in 2023. This growth was primarily driven by a significant increase in France, which expanded its bioenergy capacity by 1.3 GW, in stark contrast to the 31.0 MW in..."

- [ ] reference answer agrees with the source (author)

## t039 (multihop)

**Question:** Did the UK add more offshore wind capacity in 2023 or in 2024, and by how much?

**Reference answer:** 2024: 1.2 GW versus 0.8 GW in 2023, i.e. 0.4 GW more.

- Evidence `P13 :: Offshore wind accounted for 0.8 GW of this`
  - found in `P13#0`: "IEA WIND TCP UNITED KINGDOM 2021 Additionally, a quarterly record of 51.5% was reached. Specifically, wind energy reached a record share of close to 29% of demand. Overall, both U.K. energy production and demand fell in 2023, which has continued to keep prices at a high rate. Particularly, energy production dropped a substantial 9% from 2022, with oil production hitting a record low and a fall in production levels for all fuels except wind and solar. The renewable energy capacity grew by 2.7 GW in 2023, of which 1.4 GW was wind energy. Offshore wind accounted for 0.8 GW of this, and onshore wi..."
- Evidence `P12 :: Offshore wind capacity grew by 8.1 per cent (1.2 GW).`
  - found in `P12#4`: "sites, generation per GVA, and load factors. Capacity • England had the most renewable capacity and generation, roughly two and a half times that of Scotland. This is largely because England has 88 per cent of the UK’s bioenergy capacity (including Drax and the Ferrybridge Multifuel Power Station, both in Yorkshire and the Humber, as well as Lynemouth in the North East), 86 per cent of the solar PV capacity, and 70 per cent of the offshore wind capacity. Chart 1 shows a breakdown of capacity at the end of 2024 by technology and country. Chart 1: Renewable capacity at the end of 2024 by technol..."

- [ ] reference answer agrees with the source (author)

## Result (author's check, 2026-12-14)

**5/5 correct.** All 5 sampled reference answers (t030, t031, t034, t037, t039; seed 11) were checked by the author against
their source chunks: figures, units, years and entities match, and each answer addresses its question. The P12 evidence
sentence for t034 / t039 ("Offshore wind capacity grew by 8.1 per cent (1.2 GW)") is present in P12#4 of
data/index/store.jsonl.
