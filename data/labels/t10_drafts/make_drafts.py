"""T10 drafts (AI-drafted, NOT yet author-verified): new dev queries and new dev verifier claims.
Written to data/labels/t10_drafts/*.jsonl; merged into eval/ only after the author has checked every row."""
import json
from pathlib import Path

HERE = Path(__file__).parent

Q = []
def q(i, typ, question, answer, evidence, answerable=True, notes=""):
    Q.append({"id": f"d{i:03d}", "type": typ, "question": question, "answer": answer, "evidence": evidence,
              "answerable": answerable, "notes": notes})

# ---- answerable (11) ----
q(17, "exact", "How many turbines will the Dogger Bank wind farm be fitted with?",
  "277 Haliade-X 13 MW turbines.",
  ["P13 :: The wind farm will be fitted with 277 Haliade-X 13 MW turbines"])
q(18, "exact", "How much did RWE pay Vattenfall for the Norfolk Offshore Wind Zone?",
  "Nearly GBP 1 billion.",
  ["P13 :: RWE acquired the rights for the Norfolk Offshore Wind Zone, encompassing Norfolk Boreas and Norfolk Vanguard East and West, from Vattenfall for nearly GBP 1 billion"])
q(19, "relational", "Which company co-owns the Vineyard Wind 1 project, according to the EIA?",
  "Avangrid.",
  ["H03 :: Of the 62 turbines, 10 were in place as of this past February according to the project's co-owner Avangrid"])
q(20, "temporal", "When was the Seagreen offshore wind farm commissioned?",
  "October 2023.",
  ["P13 :: Seagreen was commissioned in October 2023"])
q(21, "semantic", "Why did Orsted cancel the Ocean Wind 1 and 2 projects?",
  "Rising interest rates, high inflation and supply chain delays.",
  ["H03 :: developer Orsted canceled the 2,400-MW Ocean Wind 1 and 2 projects in New Jersey, citing rising interest rates, high inflation, and supply chain delays"])
q(22, "exact", "What was the average retail electricity price in Rhode Island in EIA's 2024 profile?",
  "24.15 cents/kWh.",
  ["H05 :: Average retail price (cents/kWh) 24.15"])
q(23, "temporal", "By how much did global renewable power capacity grow in 2024, according to IRENA?",
  "By 585 GW (+15.1%), to 4 448 GW.",
  ["P09 :: Renewable power capacity increased by 585 GW (+15.1%) in 2024.",
   "P09 :: At the end of 2024, global renewable power capacity amounted to 4 448 GW."])
q(24, "multihop", "Did Europe install more new offshore wind capacity in 2022 or in 2023, and by how much?",
  "More in 2023: 3.8 GW versus 2.5 GW in 2022, about 1.3 GW more (derived).",
  ["H06 :: In 2022 new wind installations in Europe amounted to 19.1 GW (16.7 GW onshore and 2.5 GW offshore)",
   "H07 :: The volume of new offshore installations is growing"],
  notes="Derived (3.8 - 2.5). H07 states 'last year it was a record 3.8 GW in Europe' right after the quoted phrase (the dash between them is mis-encoded in the HTML, so the quote stops before it).")
q(25, "semantic", "According to ENTSO-E's President, what does connecting offshore wind generation to the grid require?",
  "Close coordination and involvement of all European stakeholders (TSOs, generators, manufacturers, governments) acting together.",
  ["H10 :: Connecting offshore wind generation to the grid is a challenge for all TSOs in Europe, as well as for generators, manufacturers, national governments and all other interested parties",
   "H10 :: The ONDPs presented today emphasise the need for close coordination and involvement of all European stakeholders",
   "H10 :: Only by acting together will be able to successfully meet this tremendous challenge"])
q(26, "temporal", "When were the UK's CfD Allocation Round 5 results announced, and how much capacity did the round deliver?",
  "September 2023; 3.7 GW (95 contracts).",
  ["P13 :: In September 2023, CfD Allocation Round 5 results were announced which delivered 3.7 GW of capacity, awarding 95 contracts"])
q(27, "conflict", "What share of the UK's electricity came from wind in 2023?",
  "About 29%: IEA Wind gives 28.7% of electricity production (close to 29% of demand); WindEurope gives 29% for the UK. Rounding/terminology difference, not a genuine conflict.",
  ["P13 :: Wind energy, on the other hand, accounted for a record 28.7% of total electricity production",
   "H07 :: Wind met at least 20% of electricity demand in another eight countries: Germany (31%), the UK (29%)"],
  notes="Scope difference (28.7% of production vs 29% of demand), not genuine.")

# ---- unanswerable (18): absence checked over all chunks of data/index/store.jsonl incl. CSV rows ----
M = [
 (28, "How many turbines does the Seagreen offshore wind farm have?",
  "Seagreen appears with its 1.1 GW capacity, commissioning date and water depth (58.6 m) only; P13 gives the 10.1 MW average rating of new UK turbines 'with the completion of Seagreen', not a count.",
  "Absence check: 'Seagreen' within 300 chars of turbines|hub height|rotor -> P13#5 (average rating of new UK turbines), P13#2 (Dogger Bank sentence), P05/P06 (other farms). No count."),
 (29, "Which company manufactured the turbines for South Fork Wind?",
  "Not answerable: the corpus gives South Fork's capacity, turbine count (12) and 11-MW rating (P02) but no manufacturer.",
  "Absence check: 'South Fork' within 300 chars of Siemens|Gamesa|Vestas|GE|manufactur|supplier; regex 'South Fork ... (Siemens|SG|N-MW turbines)' -> only P02#162 '11-MW turbines'."),
 (30, "What was the capacity factor of Hornsea 2 in 2023?",
  "Not answerable: Hornsea 2 appears with capacity and transmission-asset figures only.",
  "Absence check: 'Hornsea (2|Two|Project Two)' within 300 chars of capacity factor|load factor -> 0 chunks."),
 (31, "How many jobs has the Dogger Bank wind farm created?",
  "Not answerable: Dogger Bank appears with capacity, turbine model and first-turbine date only.",
  "Absence check: 'Dogger Bank' within 300 chars of jobs|employ|workforce|workers -> 0 chunks."),
 (32, "What is the water depth at the Sunrise Wind project site?",
  "Not answerable: Sunrise Wind appears in capacity, lease-area and offtake tables; water depth is given only as regional averages.",
  "Absence check: 'Sunrise Wind' within 300 chars of depth|metres|meters|feet|miles|km -> only lease-area tables (km2) and a construction footnote."),
 (33, "When will the Pentland Floating Offshore Wind Farm begin commercial operation?",
  "Not answerable: P13 says the 100 MW project completed its offshore surveys and will power ~70,000 homes; no operation date.",
  "Absence check: 'Pentland' within 300 chars of operation|commission|online|2025-2028|turbines -> 0 chunks."),
 (34, "What is the rotor diameter of the Haliade-X 13 MW turbine?",
  "Not answerable: Haliade-X appears with ratings (13 MW, 15.5 MW, 17-18 MW plans) and a patent settlement; no rotor diameter.",
  "Absence check: 'Haliade' within 300 chars of rotor|diameter|blade|metres -> P01#221 (Mingyang 280 m rotor, different turbine), P01#261 (reference title). Regex 'Haliade[^.]{0,200}' reviewed by hand."),
 (35, "Who is the Secretary-General of ENTSO-E?",
  "Not answerable: H10 names ENTSO-E's President (Zbynek Boldis) and Chair of the Board (Damian Cortinas), not a Secretary-General.",
  "Absence check: 'ENTSO-E' within 300 chars of Secretary-General|CEO|chief executive|director general -> 0 chunks."),
 (36, "How many homes will the Moray West offshore wind farm power?",
  "Not answerable: Moray West appears with capacity (882 MW, 294 MW in AR4, 0.8 GW) and turbine rating only.",
  "Absence check: 'Moray' within 300 chars of homes|households|power approximately -> 0 chunks."),
 (37, "How many seabird collisions were recorded at the European Offshore Wind Deployment Centre?",
  "Not answerable: P13 says a EUR 3 million radar/AI study showed how seabirds avoid offshore wind farms; no collision count.",
  "Absence check: 'seabird|Aberdeen|EOWDC' within 300 chars of collision|fatalit|killed|N birds -> only P11#77-78 (generic vessel-collision risk)."),
 (38, "What is the budget of the Carbo4Power project?",
  "Not answerable: P13 describes Carbo4Power's aims and ORE Catapult's role; no budget.",
  "Absence check: 'Carbo4Power' within 300 chars of EUR|budget|million|funding -> 0 chunks."),
 (39, "What was the average wholesale electricity price in Rhode Island in 2024?",
  "Not answerable: H05 gives the average RETAIL price (24.15 cents/kWh), not a wholesale price.",
  "Absence check: 'Rhode Island' within 300 chars of wholesale -> 0 chunks. Near miss by design: retail price is present."),
 (40, "How large was the impairment Orsted recorded for cancelling Ocean Wind 1 and 2?",
  "Not answerable: H03 and the DOE reports give the cancellation, capacity (2,400 MW) and reasons; no financial charge.",
  "Absence check: 'Ocean Wind' within 300 chars of impairment|write-down|write-off|charge|billion|loss -> 0 chunks."),
 (41, "How many turbines will Empire Wind 1 use?",
  "Not answerable: Empire Wind 1 appears with capacity (810/816 MW), offtake and status only.",
  "Absence check: 'Empire Wind' within 300 chars of turbines|MW turbine -> P02#92 (Vineyard Wind footnote), P02#215 (reference title). No count."),
 (42, "How much revenue did the Crown Estate raise from the Celtic Sea floating wind leasing round?",
  "Not answerable: P13 says the round's capacity was raised from 4 GW to 4.5 GW and it runs in 2024; no revenue.",
  "Absence check: 'Celtic Sea' within 300 chars of GBP|option fee|billion|million|revenue -> P13#4 only (onshore CfD strike price in the preceding sentence)."),
 (43, "What is the capacity of the Thor offshore wind farm in Denmark?",
  "Not answerable: Thor is not mentioned in the corpus.",
  "Absence check: whole-word 'Thor' -> 0 chunks."),
 (44, "What is the total cost of the Coastal Virginia Offshore Wind Commercial Project?",
  "Not answerable: CVOW appears with capacity (1,265 MW) and dates; the $223 million in P01#174 is a port upgrade, not the wind project.",
  "Absence check: 'Coastal Virginia|CVOW' within 300 chars of $N|billion|cost -> P01#174 ($223 million port project), P01#235-236 (generic OpEx), P02#212 (reference title). Near miss by design."),
 (45, "What is the transmission capacity of the NeuConnect interconnector?",
  "Not answerable: NeuConnect is not mentioned in the corpus.",
  "Absence check: 'NeuConnect' -> 0 chunks."),
]
for i, qq, a, n in M:
    q(i, "missing", qq, a, [], answerable=False, notes=n)

C = []
def c(i, label, claim, ev, notes=""):
    C.append({"id": f"c{i:03d}", "claim": claim, "evidence_chunk_ids": ev, "label": label, "split": "dev", "notes": notes})

# supported (11)
c(61, "supported", "Seagreen, Scotland's largest offshore wind farm, has a capacity of 1,100 MW.",
  ["P13 :: Seagreen was commissioned in October 2023, which is now Scotland's largest offshore wind farm at 1.1 GW"],
  "Unit conversion: 1.1 GW = 1,100 MW.")
c(62, "supported", "Renewable energy capacity grew by 2,700 MW in 2023.",
  ["P13 :: The renewable energy capacity grew by 2.7 GW in 2023, of which 1.4 GW was wind energy."],
  "Unit conversion.")
c(63, "supported", "RWE bought the Norfolk Offshore Wind Zone from Vattenfall for almost £1 billion.",
  ["P13 :: RWE acquired the rights for the Norfolk Offshore Wind Zone, encompassing Norfolk Boreas and Norfolk Vanguard East and West, from Vattenfall for nearly GBP 1 billion"],
  "Currency symbol (GBP vs £) and bound word (nearly vs almost).")
c(64, "supported", "At the end of 2024, renewable power capacity worldwide totalled 4,448 GW.",
  ["P09 :: At the end of 2024, global renewable power capacity amounted to 4 448 GW."],
  "Thousands separator: space vs comma.")
c(65, "supported", "Global wind capacity additions were 113.2 GW in 2024, of which China contributed 79.9 GW.",
  ["P09 :: Wind energy saw a slight decline from the record numbers seen in 2023, with 113.2 GW added in 2024.",
   "P09 :: China led the expansion, contributing to more than two-thirds of the total capacity added (+79.9 GW)"],
  "Multi-evidence (two sentences of one document).")
c(66, "supported", "The 704-MW Revolution Wind project is located offshore of Rhode Island.",
  ["H03 :: started building the vertical cylinders known as monopiles to support wind turbines at the 704-MW Revolution Wind project located offshore of Rhode Island"])
c(67, "supported", "Wind made up 56% of Denmark's electricity mix.",
  ["H07 :: Denmark and Ireland had the highest share of wind in their electricity mix with 56% and 36% respectively."],
  "Needs 'respectively' resolved.")
c(68, "supported", "ENTSO-E's 40 member TSOs represent 36 countries.",
  ["H10 :: The 40 member TSOs, representing 36 countries, are responsible for the secure and coordinated operation of Europe's electricity system"])
c(69, "supported", "The offshore wind workforce numbered 32,257, of whom 17,394 held direct jobs.",
  ["P13 :: The current offshore wind energy workforce is 32,257, up 4% from 2022.",
   "P13 :: This is made up of 17,394 direct jobs and 14,863 indirect jobs."],
  "Bare counts.")
c(70, "supported", "Europe's new offshore wind installations grew from 2.5 GW in 2022 to 3.8 GW in 2023.",
  ["H06 :: In 2022 new wind installations in Europe amounted to 19.1 GW (16.7 GW onshore and 2.5 GW offshore)",
   "P06 :: New offshore wind installations in Europe were a record 3.8 GW"],
  "Multi-document support. P06 is already a dev-claim document.")
c(71, "supported", "The Coastal Virginia Offshore Wind Commercial Project has a capacity of about 1.3 GW.",
  ["H03 :: Dominion Energy built the first monopile at the 1,265-MW Coastal Virginia Offshore Wind (CVOW) Commercial Project"],
  "Rounding: 1,265 MW is about 1.3 GW (within the written precision of '1.3 GW' plus 'about').")

# unsupported (10)
c(72, "unsupported", "Seagreen uses turbines rated at 10.1 MW.",
  ["P13 :: The average rating of new offshore turbines installed was 10.1 MW with the completion of Seagreen"],
  "Hard negative: 10.1 MW is the average over all new UK offshore turbines in 2023 (incl. Neart na Gaoithe, Dogger Bank A), not Seagreen's rating.")
c(73, "unsupported", "RWE plans to complete the Norfolk Offshore Wind Zone projects by 2027.",
  ["P13 :: All three projects have been awarded consent and, at 4.2 GW, once complete, will form one of the largest developments worldwide"])
c(74, "unsupported", "The turbines of the South Fork Wind project were supplied by Siemens Gamesa.",
  ["H03 :: It consists of 12 turbines located off the coast of Long Island, New York."])
c(75, "unsupported", "Global wind capacity additions in 2024 were the second highest on record.",
  ["P09 :: Wind energy saw a slight decline from the record numbers seen in 2023, with 113.2 GW added in 2024."],
  "2023 was the record; the evidence does not rank 2024 against years before 2023 (author review: keep unsupported).")
c(76, "unsupported", "ENTSO-E's first Offshore Network Development Plans estimate grid investment needs of EUR 400 billion.",
  ["H10 :: Offshore Network Development Plans highlight the financial and technical needs for grids to be developed and upgraded"])
c(77, "unsupported", "Vineyard Wind 1 uses turbines rated at 13 MW.",
  ["H03 :: The project under construction is the 800-MW Vineyard Wind 1 project located offshore of Martha's Vineyard, Massachusetts"],
  "True elsewhere (P02 first power of 13-MW turbines), but not in the given evidence.")
c(78, "unsupported", "Sweden installed 1.9 GW of new wind capacity in 2023, mostly in its northern regions.",
  ["H07 :: Sweden was third with 1.9 GW of new capacity installed, all onshore."],
  "Only part supported (the region is not stated).")
c(79, "unsupported", "The Pentland Floating Offshore Wind Farm will use seven floating turbines.",
  ["P13 :: This marks a significant milestone in the development of this 100 MW project, which will be located off the coast of Caithness in Scotland."])
c(80, "unsupported", "The Rhode Island electricity profile shows that natural gas plants made up 2,322 MW of the state's net summer capacity.",
  ["H05 :: Net summer capacity (megawatts) 2,322"],
  "Hard negative: 2,322 MW is total net summer capacity; the gas share is not given (natural gas is only named as the primary energy source elsewhere in the table).")
c(81, "unsupported", "The UK's first offshore wind champion recommended building 10 new ports.",
  ["P13 :: Tim Pick, the U.K.'s first offshore wind champion, published the",
   "P13 :: This report outlined six key areas of opportunity for the U.K. offshore wind industry"])

# contradicted (10)
c(82, "contradicted", "Seagreen was commissioned in October 2022.",
  ["P13 :: Seagreen was commissioned in October 2023"], "Date swap.")
c(83, "contradicted", "Renewable energy capacity grew by 3.7 GW in 2023.",
  ["P13 :: The renewable energy capacity grew by 2.7 GW in 2023, of which 1.4 GW was wind energy."],
  "Number swap (3.7 GW is the AR5 figure elsewhere in the document).")
c(84, "contradicted", "Average load factors for offshore wind rose in 2023, to 39.7%.",
  ["P13 :: Average load factors for offshore wind were 39.7% and 24.5% for onshore wind, both down from 2022 due to lower wind speeds"],
  "Direction swap; the number is right.")
c(85, "contradicted", "Global renewable power capacity reached 4,448 MW at the end of 2024.",
  ["P09 :: At the end of 2024, global renewable power capacity amounted to 4 448 GW."],
  "Unit slip (MW vs GW, 1000x).")
c(86, "contradicted", "The 924-MW Sunrise Wind project is expected to come on line in 2025.",
  ["H03 :: The 924-MW Sunrise Wind project is one of two active projects that New York State awarded in February, and developers Orsted and Eversource expect to bring it on line in 2026."],
  "Year swap.")
c(87, "contradicted", "ENTSO-E's 40 member TSOs represent 40 countries.",
  ["H10 :: The 40 member TSOs, representing 36 countries, are responsible for the secure and coordinated operation of Europe's electricity system"])
c(88, "contradicted", "Denmark had the lowest share of wind in its electricity mix among European countries.",
  ["H07 :: Denmark and Ireland had the highest share of wind in their electricity mix with 56% and 36% respectively."])
c(89, "contradicted", "The UK offshore wind workforce fell by 4% from 2022.",
  ["P13 :: The current offshore wind energy workforce is 32,257, up 4% from 2022."], "Direction swap.")
c(90, "contradicted", "Of the 18.3 GW of new wind capacity Europe installed in 2023, 79% was offshore.",
  ["H07 :: Europe installed 18.3 GW of new wind capacity in 2023 (gross installations). Onshore wind made up 79% of new installations for a total of 14.5 GW."],
  "Entity/segment swap (onshore -> offshore).")
c(91, "contradicted", "Rhode Island's net summer capacity of 2,322 MW in 2024 ranked first among US states.",
  ["H05 :: Net summer capacity (megawatts) 2,322 49"],
  "Rank 49 in the table.")


# ---- round 2 (after the overlap check): drop failures, add replacements ----
# Dropped: overlap with eval/test.jsonl (T07 lexical/cosine): d019, d024, d036, d044;
#          overlap with data/train/intent.jsonl (Jaccard >= 0.5): d028, d029, d030.
DROPPED = {"d019": "test overlap", "d024": "test overlap", "d036": "test overlap", "d044": "test overlap",
           "d028": "train overlap", "d029": "train overlap", "d030": "train overlap"}
Q[:] = [r for r in Q if r["id"] not in DROPPED]
q(46, "exact", "What share of all new power capacity added worldwide in 2024 was renewable, according to IRENA?",
  "92.5% (up from 85.8% in 2023).",
  ["P09 :: The share of renewables in total capacity expansion has increased significantly in 2024 and reached 92.5%, compared to 85.8% in 2023."])
for i, qq, a, n in [
 (47, "Which port is being used to assemble the turbines for the Dogger Bank wind farm?",
  "Not answerable: Dogger Bank appears with capacity, turbine model and installation dates only.",
  "Absence check: 'Dogger Bank' within 300 chars of port|harbour|harbor|quay|marshal -> 0 chunks."),
 (48, "Who owns the Neart na Gaoithe offshore wind farm?",
  "Not answerable: Neart na Gaoithe appears with its 0.4 GW capacity, 8 MW turbines and expected 2024 commissioning; no owner.",
  "Absence check: 'Neart na Gaoithe' within 300 chars of owned|operat|develop|EDF|ESB|owner -> P13#6 only (the Norfolk Boreas/Vattenfall sentence that follows)."),
 (49, "What strike price did the Seagreen offshore wind farm receive?",
  "Not answerable: Seagreen appears with capacity, commissioning date and water depth; no strike price.",
  "Absence check: 'Seagreen' within 300 chars of strike price|GBP|/MWh|CfD -> 0 chunks."),
 (50, "How deep is the water at the Pentland Floating Offshore Wind Farm site?",
  "Not answerable: P13 gives the 100 MW size, the Caithness location and the survey milestone only.",
  "Absence check: 'Pentland' within 300 chars of depth|metres|meters|km|miles -> P13#10 only (survey sentence, no depth)."),
 (51, "How many staff does ENTSO-E employ?",
  "Not answerable: H10 gives ENTSO-E's 40 member TSOs and 36 countries, not its staff.",
  "Absence check: 'ENTSO-E' within 300 chars of staff|employees|employs|headcount -> 0 chunks. Near miss by design: member counts are present."),
]:
    q(i, "missing", qq, a, [], answerable=False, notes=n)
# round 3: two replacements failed the overlap check too (d048 vs a test question, d049 vs a training query)
DROPPED.update({"d048": "test overlap (round 2)", "d049": "train overlap (round 2)"})
Q[:] = [r for r in Q if r["id"] not in DROPPED]
# renumber the kept and new queries d017.. in order (answerable first, then missing)
Q.sort(key=lambda r: (not r["answerable"], int(r["id"][1:])))
for k, r in enumerate(Q, 17):
    r["draft_id"] = r["id"]; r["id"] = f"d{k:03d}"

def write(rows, name):
    with open(HERE / name, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

write(Q, "dev_queries_draft.jsonl")
(HERE / "dropped.json").write_text(json.dumps(DROPPED, indent=1), encoding="utf-8")
write(C, "verifier_claims_dev_draft.jsonl")
print(len(Q), "queries;", len(C), "claims")
