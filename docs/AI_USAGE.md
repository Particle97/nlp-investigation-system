# AI usage declaration

Required deliverable (§6). One row per significant AI-assisted piece. Keep it current as you go.

| Date | Tool | What was generated / assisted | Prompt gist | How verified | Corrections made |
|---|---|---|---|---|---|
| 2026-12-11 | Gemini | Requirement breakdown, phased plan, domain suggestion | "What must be done / submitted; plan for Monday" | Cross-checked against exam PDF | Added dev/test split, earlier AI log, ticket structure |
| 2026-12-11 | Claude Code | Repo scaffold, CLAUDE.md, schema.py, config, tickets T01–T12, VERIFY.md | "Verify plan vs exam, set up repo + issues" | Read by author | — |
| 2026-12-11 | Claude Code | T01: candidate source search, fetch script/manifest, sources.csv, check script + test, DATASET.md | "Find and download >=3-format corpus on offshore wind/grid, log provenance" | Opened every URL; extracted PDF text and grepped licences and figures; check_sources.py + pytest; disagreements confirmed in files | Replaced unreachable NREL/MIT/IRENA-PR URLs with OSTI copies; dropped EIA API; fixed stale Ember URL; downgraded 2nd near-dup to excerpt pair; licences checked on source pages, IRENA highlights set restrictive; fresh-clone fetch tested |
