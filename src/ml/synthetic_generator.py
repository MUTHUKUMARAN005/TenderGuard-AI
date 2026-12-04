"""Synthetic demonstration dataset generator (Phase 2).

Generates 700 diverse synthetic tender-amendment records — 100 per each
of the 7 change categories — using template banks filled with realistic
Indian procurement terminology, dates, INR amounts, eligibility
thresholds and technical specifications.

⚠️ DATA HONESTY: every generated record is labelled
``data_origin="synthetic"``, ``annotation_status="synthetic_unverified"``
and ``source_url="N/A — synthetic demonstration data"``. These records
are for development and pipeline testing ONLY. They do NOT represent
real government procurement documents and must never be presented as
real-world validation (FRD §6.3, §8.2).

Grouping: records are distributed across 70 synthetic tenders
(10 amendments each) so Phase 5 can use grouped train/test splitting
with no tender leakage.

Reproducibility: a fixed seed (default 42) makes generation fully
deterministic — re-running produces byte-identical output.
"""

from __future__ import annotations

import random
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.ml.dataset_schema import SYNTHETIC_SOURCE_URL  # noqa: E402

DEFAULT_SEED = 42
SAMPLES_PER_CATEGORY = 100
N_TENDERS = 70  # 700 amendments / 10 per tender

# ---------------------------------------------------------------------------
# Value pools — realistic Indian procurement vocabulary.
# ---------------------------------------------------------------------------
DEPARTMENTS = [
    "Tamil Nadu Public Works Department",
    "Tamil Nadu Water Supply and Drainage Board (TWAD)",
    "TANGEDCO",
    "Tamil Nadu Health and Family Welfare Department",
    "Tamil Nadu School Education Department",
    "Tamil Nadu Rural Development and Panchayat Raj Department",
    "Chennai Metropolitan Water Supply and Sewerage Board",
    "Tamil Nadu Housing Board",
    "Tamil Nadu Agricultural University",
    "Tamil Nadu Police Housing Corporation",
]

EQUIPMENT = [
    "diesel generator set", "submersible pump", "centrifugal pump",
    "distribution transformer", "LED street light fixture",
    "solar water heating system", "water treatment plant unit",
    "fire fighting pump", "air conditioning unit", "CCTV surveillance system",
    "UPS system", "sewage treatment plant unit", "borewell submersible motor",
    "hand pump", "water purifier unit",
]

IS_STANDARDS = [
    "IS 732", "IS 3043", "IS 12360", "IS 13947", "IS 7098",
    "IS 10224", "IS 4759", "IS 6175", "IS 9968", "IS 12469",
]

CERTIFICATES = [
    "GST registration certificate", "MSME/Udyam registration certificate",
    "ISO 9001:2015 quality management certificate",
    "ISO 14001 environmental certificate",
    "NSIC registration certificate", "factory licence",
    "pollution consent certificate", "fire safety certificate",
    "test certificate from an NABL-accredited laboratory",
    "manufacturer authorisation letter",
]

# ---------------------------------------------------------------------------
# Template banks: (original_template, amended_template) per category.
# Placeholders are filled by _fill() from the value pools below.
# ---------------------------------------------------------------------------
TEMPLATES: dict[str, list[tuple[str, str]]] = {
    "Deadline Change": [
        ("The last date for submission of bids is {d1} up to {t1} hours.",
         "The last date for submission of bids is extended to {d2} up to {t2} hours."),
        ("Bids will be opened on {d1} at {t1} hours in the office of the {dept}.",
         "Bids will now be opened on {d2} at {t2} hours in the office of the {dept}."),
        ("The pre-bid meeting is scheduled on {d1} at {t1} hours.",
         "The pre-bid meeting is rescheduled to {d2} at {t2} hours."),
        ("The last date for seeking clarifications is {d1}.",
         "The last date for seeking clarifications is extended to {d2}."),
        ("The tender validity period is {n1} days from the date of opening of bids.",
         "The tender validity period is revised to {n2} days from the date of opening of bids."),
        ("Bidders may submit their bids online up to {d1}, {t1} hours.",
         "Bidders may submit their bids online up to {d2}, {t2} hours. No bids will be accepted after this time."),
        ("The date of technical bid evaluation is {d1}.",
         "The date of technical bid evaluation is postponed to {d2}."),
        ("The last date for submission of the physical tender documents is {d1} by {t1} hours.",
         "The last date for submission of the physical tender documents is extended to {d2} by {t2} hours."),
        ("Corrigendum: the submission deadline notified earlier stands withdrawn and the revised last date is {d2}.",
         "Corrigendum: the submission deadline is further revised to {d3} up to {t2} hours."),
        ("The site visit is scheduled on {d1} at {t1} hours.",
         "The site visit is rescheduled to {d2} at {t2} hours."),
        ("The last date for submission of bids is {d1} up to {t1} hours. Late bids will not be accepted.",
         "The last date for submission of bids is {d2} up to {t2} hours. Late bids will not be accepted."),
        ("The financial bid opening date is {d1} at {t1} hours.",
         "The financial bid opening date is revised to {d2} at {t2} hours."),
        ("The deadline for uploading the corrigendum acknowledgement is {d1}.",
         "The deadline for uploading the corrigendum acknowledgement is extended to {d2}."),
        ("Bids must be submitted before {d1}, {t1} hours.",
         "Bids must now be submitted before {d2}, {t2} hours."),
        ("The last date for submission of bids is {d1} up to {t1} hours.",
         "The last date for submission of bids is preponed to {d2} up to {t2} hours."),
    ],
    "Document Requirement Change": [
        ("Bidders shall submit a copy of the {cert1} along with the bid.",
         "Bidders shall additionally submit a copy of the {cert2} along with the bid."),
        ("The following documents are mandatory: {cert1}, PAN card and address proof.",
         "The following documents are mandatory: {cert1}, {cert2}, PAN card and address proof."),
        ("Submission of the {cert1} is optional.",
         "Submission of the {cert1} is mandatory and bids without it will be rejected."),
        ("Bidders must submit the {cert1} in original.",
         "Bidders may submit a self-attested photocopy of the {cert1}; the original shall be produced at the time of evaluation."),
        ("A declaration in the prescribed format regarding {cert1} is required.",
         "A declaration in the prescribed format regarding {cert1} and {cert2} is required."),
        ("The {cert1} need not be submitted with the bid.",
         "The {cert1} must be submitted with the bid in a sealed envelope."),
        ("Bidders shall upload the {cert1} on the portal before the deadline.",
         "Bidders shall upload the {cert1} and the {cert2} on the portal before the deadline."),
        ("No certificate is required for this tender.",
         "Bidders must submit the {cert1} along with the bid."),
        ("The {cert1} submitted with the bid should be valid as on the date of bid submission.",
         "The {cert1} submitted with the bid should be valid as on the date of bid opening and should not expire within {n1} days thereafter."),
        ("Bidders are required to submit the {cert1} only.",
         "Bidders are required to submit the {cert1} and the {cert2}."),
        ("The format for the {cert1} is given in Annexure {n1}.",
         "The format for the {cert1} is revised and given in Annexure {n2}."),
        ("Bidders shall submit a notarised affidavit regarding {cert1}.",
         "Bidders shall submit a notarised affidavit regarding {cert1} and an undertaking regarding {cert2}."),
        ("Submission of the {cert1} is not required for MSME bidders.",
         "Submission of the {cert1} is not required for MSME bidders, but the {cert2} is mandatory for all bidders."),
        ("The {cert1} must be submitted in hard copy only.",
         "The {cert1} may be submitted either in hard copy or uploaded on the portal."),
        ("Bidders must furnish the {cert1} at the time of contract signing.",
         "Bidders must furnish the {cert1} at the time of bid submission itself."),
    ],
    "Eligibility Change": [
        ("The bidder should have {n1} years of experience in supply of {equip}.",
         "The bidder should have {n2} years of experience in supply of {equip}."),
        ("The average annual turnover of the bidder for the last {n1} years should be not less than {amt1}.",
         "The average annual turnover of the bidder for the last {n1} years should be not less than {amt2}."),
        ("The bidder should have completed at least {n1} similar works each costing not less than {amt1}.",
         "The bidder should have completed at least {n2} similar works each costing not less than {amt2}."),
        ("The net worth of the bidder as on the last financial year should be at least {amt1}.",
         "The net worth of the bidder as on the last financial year should be at least {amt2}."),
        ("Bidders with {n1} years of experience are eligible to participate.",
         "Bidders with {n2} years of experience are eligible to participate."),
        ("The bidder must be an OEM or an authorised dealer of the {equip}.",
         "The bidder must be an OEM or an authorised dealer of the {equip} and should have {n1} years of dealership experience."),
        ("The bidder should have executed a similar work of value not less than {amt1} during the last {n1} years.",
         "The bidder should have executed a similar work of value not less than {amt2} during the last {n2} years."),
        ("No minimum experience is required for this tender.",
         "Bidders should have a minimum of {n1} years of experience in the relevant field."),
        ("The bidder should have an average annual turnover of {amt1} or above.",
         "The bidder should have an average annual turnover of {amt2} or above."),
        ("The bidder should have supplied at least {n1} units of {equip} in the past.",
         "The bidder should have supplied at least {n2} units of {equip} in the past."),
        ("The bidder must have a valid {cert1} to be eligible.",
         "The bidder must have a valid {cert1} and {cert2} to be eligible."),
        ("The bidder should have {n1} years of experience in installation and commissioning of {equip}.",
         "The bidder should have {n2} years of experience in installation and commissioning of {equip}."),
        ("The bidder's turnover in the previous financial year should be at least {amt1}.",
         "The bidder's turnover in the previous financial year should be at least {amt2}."),
        ("Bidders registered with {dept} as Class {n1} contractors are eligible.",
         "Bidders registered with {dept} as Class {n2} contractors are eligible."),
        ("The bidder should have completed {n1} works of similar nature.",
         "The bidder should have completed {n2} works of similar nature."),
    ],
    "Financial Change": [
        ("The Earnest Money Deposit (EMD) is {amt1}.",
         "The Earnest Money Deposit (EMD) is revised to {amt2}."),
        ("The tender fee is {amt1} and is payable through the portal.",
         "The tender fee is revised to {amt2} and is payable through the portal."),
        ("The performance security should be {pct1}% of the contract value.",
         "The performance security should be {pct2}% of the contract value."),
        ("Payment will be released within {n1} days of submission of the bill.",
         "Payment will be released within {n2} days of submission of the bill."),
        ("The EMD should be paid by demand draft drawn in favour of {dept}.",
         "The EMD should be paid by demand draft or online transfer in favour of {dept}."),
        ("The estimated cost of the work is {amt1}.",
         "The estimated cost of the work is revised to {amt2}."),
        ("Liquidated damages will be levied at {pct1}% per week of delay.",
         "Liquidated damages will be levied at {pct2}% per week of delay."),
        ("The bidder should quote prices inclusive of all taxes and duties.",
         "The bidder should quote prices inclusive of all taxes and duties except GST, which will be paid extra as applicable."),
        ("The EMD exemption for MSME bidders is as per the prevailing policy.",
         "The EMD exemption for MSME bidders is withdrawn for this tender and all bidders shall pay the EMD."),
        ("The security deposit will be {pct1}% of the bill amount.",
         "The security deposit will be {pct2}% of the bill amount."),
        ("The tender fee is {amt1} for general bidders and {amt2} for MSME bidders.",
         "The tender fee is revised to {amt2} for general bidders and {amt1} for MSME bidders."),
        ("The payment terms are 100% payment after delivery and acceptance.",
         "The payment terms are 90% payment after delivery and acceptance and 10% after installation and commissioning."),
        ("The EMD is {amt1} and should be submitted along with the bid.",
         "The EMD is {amt2} and should be submitted along with the bid. Bids without EMD will be rejected."),
        ("The bidder should provide a bank guarantee of {amt1} towards performance security.",
         "The bidder should provide a bank guarantee of {amt2} towards performance security."),
        ("The price quoted should be valid for {n1} days.",
         "The price quoted should be valid for {n2} days."),
    ],
    "Technical Specification Change": [
        ("The {equip} should have a capacity of {cap1}.",
         "The {equip} should have a capacity of {cap2}."),
        ("The {equip} should conform to {std1}.",
         "The {equip} should conform to {std2}."),
        ("The {equip} should have a minimum warranty of {n1} years.",
         "The {equip} should have a minimum warranty of {n2} years."),
        ("The {equip} should be of {make1} make or equivalent.",
         "The {equip} should be of {make2} make or equivalent."),
        ("The {equip} should have dimensions not exceeding {dim1}.",
         "The {equip} should have dimensions not exceeding {dim2}."),
        ("The {equip} should operate at {n1} volts with a frequency of 50 Hz.",
         "The {equip} should operate at {n2} volts with a frequency of 50 Hz."),
        ("The {equip} should have an efficiency of at least {pct1}%.",
         "The {equip} should have an efficiency of at least {pct2}%."),
        ("The {equip} should be supplied with {n1} years of free maintenance.",
         "The {equip} should be supplied with {n2} years of free maintenance."),
        ("The {equip} should meet {std1} and {std2} standards.",
         "The {equip} should meet {std2} and {std1} standards."),
        ("The {equip} should have a minimum life of {n1} years.",
         "The {equip} should have a minimum life of {n2} years."),
        ("The {equip} should be tested as per {std1} before supply.",
         "The {equip} should be tested as per {std2} before supply."),
        ("The {equip} should have a flow rate of {cap1}.",
         "The {equip} should have a flow rate of {cap2}."),
        ("The {equip} should be provided with a {n1}-year annual maintenance contract.",
         "The {equip} should be provided with a {n2}-year annual maintenance contract."),
        ("The {equip} should have a noise level not exceeding {n1} dB.",
         "The {equip} should have a noise level not exceeding {n2} dB."),
        ("The {equip} should be of {cap1} capacity with {n1} phases.",
         "The {equip} should be of {cap2} capacity with {n2} phases."),
    ],
    "Contract Condition Change": [
        ("The contract period is {n1} months from the date of issue of the work order.",
         "The contract period is revised to {n2} months from the date of issue of the work order."),
        ("The delivery period is {n1} days from the date of the purchase order.",
         "The delivery period is revised to {n2} days from the date of the purchase order."),
        ("The warranty period for the supplied {equip} is {n1} years.",
         "The warranty period for the supplied {equip} is revised to {n2} years."),
        ("The penalty for delay in delivery will be {pct1}% of the order value per week.",
         "The penalty for delay in delivery will be {pct2}% of the order value per week."),
        ("The contract may be terminated by either party with {n1} days notice.",
         "The contract may be terminated by either party with {n2} days notice."),
        ("The contractor shall complete the work within {n1} days.",
         "The contractor shall complete the work within {n2} days."),
        ("The defect liability period is {n1} months from the date of handing over.",
         "The defect liability period is revised to {n2} months from the date of handing over."),
        ("The contractor shall provide insurance cover for the work for {n1} months.",
         "The contractor shall provide insurance cover for the work for {n2} months."),
        ("The contract is extendable by {n1} months at the discretion of the {dept}.",
         "The contract is extendable by {n2} months at the discretion of the {dept}."),
        ("The contractor shall not sublet the work without prior written permission.",
         "The contractor shall not sublet more than {pct1}% of the work without prior written permission."),
        ("The work should be completed during working hours only.",
         "The work may be carried out during working hours and, with prior permission, on holidays."),
        ("The contractor shall bear the cost of testing of materials.",
         "The contractor shall bear the cost of testing of materials up to {pct1}% of the contract value; excess cost will be borne by the {dept}."),
        ("The contract value is inclusive of all taxes and duties.",
         "The contract value is exclusive of GST, which will be paid extra at the prevailing rate."),
        ("The contractor shall maintain the {equip} for {n1} years after installation.",
         "The contractor shall maintain the {equip} for {n2} years after installation."),
        ("The agreement should be executed within {n1} days of issue of the work order.",
         "The agreement should be executed within {n2} days of issue of the work order."),
    ],
    "Other Change": [
        ("The contact person for this tender is the Executive Engineer, {dept}.",
         "The contact person for this tender is revised to the Superintending Engineer, {dept}."),
        ("The site address for delivery is the {dept} warehouse, Chennai.",
         "The site address for delivery is revised to the {dept} warehouse, Madurai."),
        ("The tender reference number is TN/{n1}/2025.",
         "The tender reference number is corrected to TN/{n2}/2025."),
        ("All correspondence should be addressed to the {dept}.",
         "All correspondence should now be addressed to the {dept} through the portal only."),
        ("The tender document is available for download from the portal.",
         "The tender document is available for download from the portal and the corrigendum is uploaded as a separate file."),
        ("The pre-bid queries should be sent to the email address mentioned in the tender.",
         "The pre-bid queries should be sent to the email address mentioned in the tender and the replies will be published on the portal."),
        ("The tender is floated under the {dept} e-procurement portal.",
         "The tender is floated under the {dept} e-procurement portal and the tender ID has been changed accordingly."),
        ("The language of the tender is English.",
         "The tender document is available in English and Tamil; in case of any discrepancy the English version shall prevail."),
        ("The tender document consists of {n1} pages.",
         "The tender document consists of {n2} pages including the corrigendum."),
        ("The tender is open to all eligible bidders.",
         "The tender is open to all eligible bidders; joint ventures are not permitted."),
        ("The bid should be submitted in two parts: technical and financial.",
         "The bid should be submitted in three parts: technical, financial and commercial."),
        ("The tender document should be read along with the general conditions of contract.",
         "The tender document should be read along with the general conditions of contract and the special conditions issued vide corrigendum."),
        ("The {dept} reserves the right to reject any bid without assigning reasons.",
         "The {dept} reserves the right to reject any bid without assigning reasons and to cancel the tender at any stage."),
        ("The tender document is issued by the {dept}.",
         "The tender document is issued by the {dept} and the corrigendum forms part of the tender document."),
        ("The bidders should visit the site before submitting the bid.",
         "The bidders should visit the site before submitting the bid and submit a site-visit acknowledgement."),
    ],
}

MAKES = ["Kirloskar", "Crompton", "Havells", "Finolex", "Polycab",
         "Tata", "Bajaj", "Philips", "Wipro", "Syscom"]


def _format_inr(amount: int) -> str:
    """Format an integer as Indian-style grouped INR, e.g. 2,50,000."""
    s = str(amount)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts + [tail])


def _fill(template: str, rng: random.Random) -> str:
    """Fill template placeholders with realistic random values."""
    base = date(2025, 1, 1)
    d1 = base + timedelta(days=rng.randint(30, 300))
    d2 = d1 + timedelta(days=rng.randint(3, 45))
    d3 = d2 + timedelta(days=rng.randint(3, 30))

    def fmt(d: date) -> str:
        return d.strftime("%d-%m-%Y")

    amt1 = rng.choice([50000, 100000, 150000, 200000, 250000, 300000,
                       500000, 750000, 1000000, 1500000, 2000000, 2500000])
    amt2 = amt1 + rng.choice([25000, 50000, 100000, 250000, 500000])

    values = {
        "d1": fmt(d1), "d2": fmt(d2), "d3": fmt(d3),
        "t1": rng.choice(["10:00", "11:00", "15:00", "17:00"]),
        "t2": rng.choice(["10:00", "11:00", "15:00", "17:00", "18:00"]),
        "n1": str(rng.choice([1, 2, 3, 5, 7, 10, 15, 30, 45, 60, 90])),
        "n2": str(rng.choice([2, 3, 5, 7, 10, 15, 30, 45, 60, 90, 120])),
        "amt1": f"Rs. {_format_inr(amt1)}/-",
        "amt2": f"Rs. {_format_inr(amt2)}/-",
        "pct1": str(rng.choice([2, 5, 10, 15])),
        "pct2": str(rng.choice([5, 10, 15, 20])),
        "dept": rng.choice(DEPARTMENTS),
        "equip": rng.choice(EQUIPMENT),
        "cert1": rng.choice(CERTIFICATES),
        "cert2": rng.choice(CERTIFICATES),
        "std1": rng.choice(IS_STANDARDS),
        "std2": rng.choice(IS_STANDARDS),
        "make1": rng.choice(MAKES),
        "make2": rng.choice(MAKES),
        "cap1": rng.choice(["10 kVA", "25 kVA", "50 kVA", "100 kVA",
                            "5 HP", "10 HP", "15 HP", "500 LPH",
                            "1000 LPH", "2 MLD", "5 MLD"]),
        "cap2": rng.choice(["15 kVA", "30 kVA", "62.5 kVA", "125 kVA",
                            "7.5 HP", "12.5 HP", "20 HP", "750 LPH",
                            "1500 LPH", "3 MLD", "7.5 MLD"]),
        "dim1": rng.choice(["1200 x 600 x 1800 mm", "1500 x 750 x 2000 mm",
                            "1000 x 500 x 1500 mm"]),
        "dim2": rng.choice(["1400 x 700 x 1900 mm", "1800 x 900 x 2200 mm",
                            "1200 x 600 x 1700 mm"]),
    }
    # Replace placeholders; unknown placeholders are left untouched so a
    # template typo surfaces in tests instead of failing silently.
    out = template
    for key, val in values.items():
        out = out.replace("{" + key + "}", val)
    return out


def generate_synthetic_dataset(
    seed: int = DEFAULT_SEED,
    samples_per_category: int = SAMPLES_PER_CATEGORY,
) -> pd.DataFrame:
    """Generate the synthetic demonstration dataset.

    Returns a DataFrame with the canonical schema columns. Deterministic
    for a given ``seed``. All rows are labelled synthetic.
    """
    rng = random.Random(seed)
    categories = list(config.CHANGE_CATEGORIES)
    total = samples_per_category * len(categories)

    # Distribute amendments across tenders: 10 per tender.
    per_tender = max(1, total // N_TENDERS)
    tender_ids = []
    for i in range(N_TENDERS):
        tender_ids.extend([f"SYN-TND-{i + 1:04d}"] * per_tender)
    # Trim/pad to exact total (700 with defaults).
    tender_ids = (tender_ids + [f"SYN-TND-{N_TENDERS:04d}"] * total)[:total]

    rows: list[dict] = []
    counter = 0
    for category in categories:
        bank = TEMPLATES[category]
        for _ in range(samples_per_category):
            counter += 1
            orig_t, amend_t = bank[rng.randrange(len(bank))]
            original = _fill(orig_t, rng)
            amended = _fill(amend_t, rng)
            # Overlapping value pools can occasionally produce identical
            # pairs; re-fill until the amendment genuinely differs.
            attempts = 0
            while amended == original and attempts < 25:
                amended = _fill(amend_t, rng)
                attempts += 1
            rows.append(
                {
                    "tender_id": tender_ids[counter - 1],
                    "amendment_id": f"SYN-AMD-{counter:04d}",
                    "original_text": original,
                    "amended_text": amended,
                    "change_category": category,
                    "source_url": SYNTHETIC_SOURCE_URL,
                    "data_origin": "synthetic",
                    "annotation_status": "synthetic_unverified",
                }
            )

    df = pd.DataFrame(rows, columns=list(config.DATASET_COLUMNS))
    # Shuffle so categories are interleaved (avoids order artefacts).
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def main() -> None:
    df = generate_synthetic_dataset()
    out = config.SYNTHETIC_RAW_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} synthetic rows -> {out}")
    print(df["change_category"].value_counts().to_string())
    print(f"Distinct synthetic tenders: {df['tender_id'].nunique()}")


if __name__ == "__main__":
    main()
