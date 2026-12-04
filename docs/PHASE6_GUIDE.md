# Phase 6 Guide — Impact Assessment & Recommendations

## Goal
Turn classified changes into prioritised, actionable guidance.
Exit criterion (FRD §9): **rule tests pass.**

## What Phase 6 delivers
- `src/impact/impact_analyzer.py` — value parsing (dates, INR, years,
  days, %) + 7 category rule sets with rule IDs and rationales.
- `src/impact/recommendation_engine.py` — category actions, urgency
  wording, `SupplierProfile`, `analyze_changes` end-to-end.
- `scripts/demo_impact.py` — full pipeline demo with sample profile.
- `tests/test_phase6_impact.py` — 12 tests.

> Note: modules live in `src/impact/` (Phase 1 architecture).

## Rule summary (direction + magnitude, FR-15)
| Category | Critical | High | Medium | Low |
|----------|----------|------|--------|-----|
| Deadline | shortened | unparseable | extended | unchanged |
| Eligibility | — | exp/turnover ↑ | generic | exp/turnover ↓ |
| Documents | — | new/mandatory cert | generic | relaxed |
| Financial | — | amount ↑ | days ↑ / generic | amount ↓ |
| Technical | — | threshold ↓ | generic | — |
| Contract | — | duration ↓, penalty ↑ | duration ↑ | — |
| Other | — | — | — | default |

## Run
```powershell
cd TenderGuard_AI
.\.venv\Scripts\Activate.ps1
python scripts/demo_impact.py
pytest tests/ -v
```

## Expected output
- Fixture pipeline: deadline extension → Medium (DL-EXTEND),
  EMD increase → High (FIN-UP), experience increase → High (EL-EXP-UP).
- Sample profile (4 yrs, Rs. 15L) vs amended 5 yrs → "BELOW" warning
  with review flag. Wording never claims guaranteed eligibility.

## Compatibility
- Consumes Phase 4 `ChangeRecord`s + Phase 5 `predict_batch`.
- Produces `ImpactRecord`s consumed by Phase 8 (frontend) and
  Phase 9 (reports). No changes to earlier phases.
