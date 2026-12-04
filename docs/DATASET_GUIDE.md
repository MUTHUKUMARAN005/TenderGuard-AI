# Dataset Guide — Collecting Genuine Tender Amendments

## 1. Where to collect original tenders + corrigenda (India)

| Portal | URL | Notes |
|--------|-----|-------|
| Central Public Procurement Portal (CPPP) | https://eprocure.gov.in | Central ministries/departments; search by keyword, department, date. Download tender + corrigendum PDFs. |
| Tamil Nadu e-Procurement | https://tntenders.gov.in | State departments (PWD, TWAD, TANGEDCO, Health, Education…). |
| Government e-Marketplace (GeM) | https://gem.gov.in | Goods/services bids; corrigenda appear as bid amendments. |
| State portals (other states) | e.g. https://etenders.karnataka.gov.in | Same pattern: tender notice + corrigendum PDFs. |

**Collection workflow per tender:**
1. Download the **original tender PDF** and every **corrigendum/amendment PDF**.
2. Record the portal URL of the tender page in `source_url`.
3. Extract the changed clause pair (original sentence → amended sentence).
4. Assign one `change_category` from the 7-category taxonomy.
5. Set `data_origin = real`, `annotation_status = pending_review` until a
   second reviewer confirms the label, then `verified`.

> ⚠️ Respect portal terms of use and copyright. Collect only publicly
> available documents; do not bypass access controls. Keep a local copy
> of the source PDFs in `data/raw/` with the tender ID in the filename.

## 2. Annotation template

`data/training/annotation_template.csv` shows three worked examples.
Copy it to start a new annotation file. Rules:

- One row = one amendment (one clause pair).
- `tender_id` groups all amendments of the same tender — **never split a
  tender across train/test** (Phase 5 uses grouped splitting).
- `amendment_id` must be unique across the whole dataset.
- Copy clause text **verbatim** (including dates, amounts, negations).
- If a corrigendum changes two things in one sentence, split into two rows
  where reliable; otherwise label `Other Change` and flag for review.

## 3. Synthetic vs real data — honesty rules

| | Synthetic (this phase) | Real (collected) |
|---|---|---|
| `data_origin` | `synthetic` | `real` |
| `annotation_status` | `synthetic_unverified` | `pending_review` → `verified` |
| `source_url` | `N/A — synthetic demonstration data` | Actual portal URL |
| Use | Development, pipeline tests | Training + held-out evaluation |
| Reporting | Always labelled "synthetic" | Reported separately from synthetic |

**Never** present synthetic metrics as real-world performance. Phase 5
reports synthetic and real evaluation separately (FRD §8.2).

## 4. Quality checklist before training

- [ ] `python scripts/validate_dataset.py` passes with no issues.
- [ ] Every category has enough samples (aim ≥ 50 real per category).
- [ ] No tender ID appears in both train and test (grouped split).
- [ ] Spot-check 10 random rows against the source PDFs.
- [ ] Record dataset version + collection date in the project report.
