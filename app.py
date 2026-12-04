"""TenderGuard AI — Streamlit application (Phases 1 + 8).

Run from the project root::

    streamlit run app.py

Pages: Home Dashboard, Upload Tender Documents, Amendment Comparison,
AI Classification Results, Business Impact Analysis, Supplier Profile,
Model Performance, Analysis History, User Feedback, About Project,
plus System Status and Help.

All dashboard values come from the real backend pipeline
(Phases 3–7) — nothing is hardcoded. Uploaded files are processed
in memory and never persisted by default (privacy).
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.utils.ui_helpers import (  # noqa: E402
    compute_kpis,
    filter_records,
    highlight_diff,
    priority_badge,
    records_to_dataframe,
)
from src.reporting.explainability import explain_batch
from src.reporting.report_generator import (
    DISCLAIMER,
    generate_pdf_report,
    generate_reports,
)

settings = config.get_settings()

st.set_page_config(
    page_title=f"{settings.app_name} — {settings.version}",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .kpi-card { background:#f8f9fa; border:1px solid #dee2e6; border-radius:10px;
                padding:16px; text-align:center; }
    .kpi-value { font-size:2em; font-weight:700; color:#1a3a5c; }
    .kpi-label { font-size:0.9em; color:#6c757d; }
    mark.diff-del { background:#f5c6cb; padding:0 2px; border-radius:3px; }
    mark.diff-add { background:#c3e6cb; padding:0 2px; border-radius:3px; }
    .evidence-box { background:#fff; border:1px solid #dee2e6; border-radius:8px;
                    padding:12px; min-height:80px; }
    .stApp { background:#ffffff; }
    </style>
    """,
    unsafe_allow_html=True,
)

PAGES: dict[str, str] = {
    "🏠 Home Dashboard": "home",
    "📤 Upload Tender Documents": "upload",
    "🔍 Amendment Comparison": "comparison",
    "🤖 AI Classification Results": "results",
    "📊 Business Impact Analysis": "impact",
    "🏢 Supplier Profile": "profile",
    "📈 Model Performance": "performance",
    "🗂️ Analysis History": "history",
    "💬 User Feedback": "feedback",
    "ℹ️ About Project": "about",
    "⚙️ System Status": "status",
    "❓ Help & Setup": "help",
}


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _get_db():
    from src.database.db_manager import DatabaseManager
    return DatabaseManager()


def _empty_state(message: str) -> None:
    st.info(message)
    st.markdown(
        "Go to **📤 Upload Tender Documents** to run your first analysis, "
        "or load the demonstration fixtures."
    )


def _store_result(result, original_name: str, amended_name: str) -> None:
    """Persist an AnalysisResult into session_state for the pages to read."""
    st.session_state["last_analysis"] = {
        "comparison": result.comparison,
        "records": result.records,
        "mode": result.mode,
        "original_name": original_name,
        "amended_name": amended_name,
        "supplier_profile": result.supplier_profile,
        "explanations": result.explanations,
    }


def _load_fixtures() -> None:
    """Run the pipeline on the bundled demonstration fixtures."""
    from src.integration.pipeline import run_pipeline_on_paths

    result = run_pipeline_on_paths(
        config.DATA_RAW_DIR / "fixture_tender_original.pdf",
        config.DATA_RAW_DIR / "fixture_tender_revised.pdf",
        mode="Revised Tender",
        supplier_profile=st.session_state.get("supplier_profile"),
    )
    _store_result(
        result,
        "fixture_tender_original.pdf (DEMONSTRATION)",
        "fixture_tender_revised.pdf (DEMONSTRATION)",
    )


def _run_analysis(original_bytes, amended_bytes, mode: str) -> None:
    """Full pipeline on uploaded bytes (in-memory, never persisted)."""
    from src.document_processing.pdf_extractor import PdfProcessingError
    from src.integration.pipeline import run_pipeline

    profile = st.session_state.get("supplier_profile")
    try:
        with st.spinner("Extracting, comparing and classifying…"):
            result = run_pipeline(
                original_bytes, amended_bytes, mode=mode,
                original_filename="original.pdf", amended_filename="amended.pdf",
                supplier_profile=profile,
            )
    except PdfProcessingError as exc:
        st.error(f"Could not process the uploaded PDF: {exc}")
        return
    for w in result.warnings:
        st.warning(w)
    _store_result(result, "original.pdf (uploaded)", "amended.pdf (uploaded)")
    st.success(
        f"Analysis complete: {len(result.records)} change(s) detected "
        f"({result.comparison.summary})."
    )


def _filters(records):
    """Render filter widgets; return filtered records."""
    col1, col2, col3 = st.columns(3)
    with col1:
        cats = st.multiselect(
            "Filter by category", list(config.CHANGE_CATEGORIES),
            default=list(config.CHANGE_CATEGORIES),
        )
    with col2:
        pris = st.multiselect(
            "Filter by priority", list(config.IMPACT_PRIORITIES),
            default=list(config.IMPACT_PRIORITIES),
        )
    with col3:
        review_only = st.checkbox("Review-required only")
    return filter_records(records, cats, pris, review_only)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def render_home() -> None:
    st.title(f"🛡️ {settings.app_name}")
    st.subheader(settings.app_subtitle)
    st.caption(
        f"Version {settings.version} · Software-only system · "
        "No hardware, IoT or paid AI APIs required"
    )
    st.divider()

    analysis = st.session_state.get("last_analysis")
    if not analysis:
        st.markdown(
            """
            **TenderGuard AI** helps suppliers spot what actually changed
            between an original tender and its amendment — and what to do
            about it. It compares tender PDFs, classifies changes with a
            trained ML model, and recommends actions backed by traceable
            evidence.

            > ⚠️ Decision-support tool: official tender documents remain
            > authoritative. Always verify deadlines and eligibility.
            """
        )
        col1, col2 = st.columns(2)
        with col1:
            if st.button("▶ Run demonstration analysis", use_container_width=True):
                _load_fixtures()
                st.rerun()
        with col2:
            st.markdown(
                "**Pipeline:** Ingest → Compare → Classify (TF-IDF + "
                "Scikit-learn) → Impact rules → Report"
            )
        st.divider()
        st.markdown("### Change categories")
        for i, cat in enumerate(settings.categories, start=1):
            st.markdown(f"{i}. **{cat}**")
        return

    records = analysis["records"]
    kpis = compute_kpis(records)
    st.markdown(
        f"**Last analysis:** {analysis['original_name']} → "
        f"{analysis['amended_name']} · Mode: {analysis['mode']}"
    )
    cols = st.columns(5)
    cards = [
        (kpis["total"], "Total amendments"),
        (kpis["critical"], "Critical"),
        (kpis["high"], "High"),
        (kpis["critical_high"], "Critical + High"),
        (kpis["review_required"], "Need review"),
    ]
    for col, (value, label) in zip(cols, cards):
        col.markdown(
            f'<div class="kpi-card"><div class="kpi-value">{value}</div>'
            f'<div class="kpi-label">{label}</div></div>',
            unsafe_allow_html=True,
        )
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        if kpis["by_category"]:
            fig = px.bar(
                x=list(kpis["by_category"].keys()),
                y=list(kpis["by_category"].values()),
                title="Changes by category",
                labels={"x": "Category", "y": "Count"},
            )
            fig.update_layout(xaxis_tickangle=-20, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
    with col2:
        if kpis["by_priority"]:
            fig2 = px.pie(
                values=list(kpis["by_priority"].values()),
                names=list(kpis["by_priority"].keys()),
                title="Changes by business priority",
            )
            st.plotly_chart(fig2, use_container_width=True)
    st.caption(
        "All values are computed live from the latest analysis — "
        "run a new analysis from the Upload page to refresh."
    )


def render_upload() -> None:
    st.title("📤 Upload Tender Documents")
    st.markdown(
        "Upload the **original tender PDF** and either a **complete "
        "revised tender** or a **standalone corrigendum**. Files are "
        "processed locally in memory and are never stored by default."
    )
    st.divider()

    mode = st.radio("Analysis mode", list(config.ANALYSIS_MODES))
    col1, col2 = st.columns(2)
    with col1:
        original_file = st.file_uploader(
            "Original tender PDF", type=["pdf"], key="orig"
        )
    with col2:
        amended_label = (
            "Revised tender PDF" if mode == "Revised Tender"
            else "Standalone corrigendum PDF"
        )
        amended_file = st.file_uploader(amended_label, type=["pdf"], key="amend")

    save_history = st.checkbox(
        "Save this analysis to history (SQLite)", value=False,
        help="Only metadata and results are stored — never the PDF files.",
    )

    if st.button("🚀 Run analysis", use_container_width=True, type="primary"):
        if not original_file or not amended_file:
            st.error("Please upload both PDFs before running the analysis.")
        else:
            try:
                _run_analysis(
                    original_file.getvalue(), amended_file.getvalue(), mode
                )
                if save_history:
                    analysis = st.session_state["last_analysis"]
                    db = _get_db()
                    aid = db.save_pipeline_result(
                        analysis["comparison"], analysis["records"],
                        original_filename=original_file.name,
                        amended_filename=amended_file.name,
                    )
                    db.close()
                    st.success(f"Saved to history as analysis #{aid}.")
            except Exception as exc:  # noqa: BLE001 — user-facing errors
                st.error(f"Analysis failed: {exc}")

    st.divider()
    st.markdown("### No PDFs handy?")
    if st.button("Load demonstration fixtures instead"):
        _load_fixtures()
        st.success("Demonstration analysis loaded — see the other pages.")
        st.rerun()


def render_comparison() -> None:
    st.title("🔍 Amendment Comparison")
    analysis = st.session_state.get("last_analysis")
    if not analysis:
        _empty_state("No analysis yet.")
        return
    records = _filters(analysis["records"])
    st.markdown(f"Showing **{len(records)}** of "
                f"{len(analysis['records'])} changes.")
    for r in records:
        st.markdown(
            f"#### [{r.change_id}] {r.category} "
            f"{priority_badge(r.priority)} "
            f"· pages {r.original_page or '—'} → {r.amended_page or '—'}"
            + (" · ⚠️ review" if r.review_required else ""),
            unsafe_allow_html=True,
        )
        orig_html, amend_html = highlight_diff(r.original_text, r.amended_text)
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Original**")
            st.markdown(
                f'<div class="evidence-box">{orig_html or "<i>(new clause)</i>"}</div>',
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown("**Amended**")
            st.markdown(
                f'<div class="evidence-box">{amend_html or "<i>(removed clause)</i>"}</div>',
                unsafe_allow_html=True,
            )
        st.divider()


def render_results() -> None:
    st.title("🤖 AI Classification Results")
    analysis = st.session_state.get("last_analysis")
    if not analysis:
        _empty_state("No analysis yet.")
        return
    records = analysis["records"]
    st.markdown(
        f"Model version: **{records[0].confidence and 'tgai-clf-v1' or 'n/a'}** "
        "(see Model Performance page for full metrics). "
        "Confidence is shown only when the model supports it; "
        "low-confidence predictions are flagged for review."
    )
    rows = []
    for r in records:
        rows.append(
            {
                "Change": r.change_id,
                "Category": r.category,
                "Confidence": (
                    f"{r.confidence:.2%}" if r.confidence is not None else "n/a"
                ),
                "Review": "⚠️ Yes" if r.review_required else "No",
                "Pages": f"{r.original_page or '—'} → {r.amended_page or '—'}",
            }
        )
    st.dataframe(rows, use_container_width=True)
    conf = [r.confidence for r in records if r.confidence is not None]
    if conf:
        fig = px.bar(
            x=[r.change_id for r in records if r.confidence is not None],
            y=conf,
            title="Prediction confidence per change",
            labels={"x": "Change", "y": "Confidence"},
            range_y=[0, 1],
        )
        st.plotly_chart(fig, use_container_width=True)

    # --- Explainability -------------------------------------------------
    st.markdown("### Why this prediction?")
    try:
        pairs = [(r.original_text, r.amended_text) for r in records]
        exps = explain_batch(pairs)
        expl_map = {r.change_id: e for r, e in zip(records, exps)}
        for r in records:
            e = expl_map[r.change_id]
            if not e.top_terms:
                continue
            label = ("contributing terms" if e.explanation_type == "per_prediction"
                     else "top model features (global importance)")
            with st.expander(f"{r.change_id} — top {label}"):
                st.caption(e.note)
                for t in e.top_terms:
                    st.markdown(f"- `{t.term}`  _(weight {t.contribution})_")
    except Exception as exc:  # model may be absent; degrade gracefully
        st.caption(f"Explainability unavailable ({exc}).")


def render_impact() -> None:
    st.title("📊 Business Impact Analysis")
    analysis = st.session_state.get("last_analysis")
    if not analysis:
        _empty_state("No analysis yet.")
        return
    records = _filters(analysis["records"])
    for r in records:
        st.markdown(
            f"#### [{r.change_id}] {r.category} {priority_badge(r.priority)}",
            unsafe_allow_html=True,
        )
        st.markdown(f"**Why:** {r.rationale} *(rule {r.rule_id})*")
        st.markdown(f"**Action:** {r.action}")
        st.markdown(f"**Urgency:** {r.urgency}")
        if r.supplier_warning:
            st.warning(r.supplier_warning)
        if r.review_required:
            st.caption("⚠️ Flagged for manual review.")
        st.divider()

    st.markdown("### Download results")
    df = records_to_dataframe(analysis["records"])
    st.download_button(
        "⬇ CSV", df.to_csv(index=False), "tender_guard_results.csv",
        "text/csv",
    )
    st.download_button(
        "⬇ JSON",
        json.dumps([r.to_dict() for r in analysis["records"]], indent=2),
        "tender_guard_results.json", "application/json",
    )

    st.markdown("### Download full report (PDF)")
    st.caption(f"_{DISCLAIMER}_")
    if st.button("📄 Generate PDF report", use_container_width=True):
        import tempfile
        try:
            pairs = [(r.original_text, r.amended_text) for r in analysis["records"]]
            exps = explain_batch(pairs)
            explanations = {r.change_id: e for r, e in zip(analysis["records"], exps)}
            with tempfile.TemporaryDirectory() as td:
                pdf_path = generate_pdf_report(
                    analysis, Path(td) / "report.pdf", explanations)
                st.download_button(
                    "⬇ Save PDF report",
                    pdf_path.read_bytes(),
                    "TenderGuard_AI_report.pdf", "application/pdf",
                    use_container_width=True,
                )
            st.success("PDF ready — click Save PDF report above.")
        except Exception as exc:  # pragma: no cover - defensive
            st.error(f"Could not generate PDF report: {exc}")


def render_profile() -> None:
    st.title("🏢 Supplier Profile")
    st.markdown(
        "Optional: enter your company details to get personalised "
        "impact warnings. Warnings are decision support only — they "
        "never guarantee eligibility."
    )
    profile = st.session_state.get("supplier_profile")
    with st.form("profile_form"):
        exp = st.number_input(
            "Years of experience (leave 0 if unknown)",
            min_value=0.0, step=0.5,
            value=float(profile.experience_years) if profile and profile.experience_years else 0.0,
        )
        turnover = st.number_input(
            "Annual turnover in Rs. (leave 0 if unknown)",
            min_value=0.0, step=100000.0,
            value=float(profile.annual_turnover) if profile and profile.annual_turnover else 0.0,
        )
        certs_text = st.text_area(
            "Certificates held (one per line)",
            value="\n".join(profile.certificates) if profile else "",
        )
        submitted = st.form_submit_button("Save profile")
    if submitted:
        from src.impact.recommendation_engine import SupplierProfile
        st.session_state["supplier_profile"] = SupplierProfile(
            experience_years=exp or None,
            annual_turnover=turnover or None,
            certificates=[c.strip() for c in certs_text.splitlines() if c.strip()],
        )
        st.success(
            "Profile saved. Re-run an analysis (or reload fixtures) to "
            "see personalised warnings."
        )
    if profile:
        st.json(profile.to_dict())


def render_performance() -> None:
    st.title("📈 Model Performance")
    st.warning(
        "⚠️ The bundled model was trained on **synthetic demonstration "
        "data**. Metrics below describe synthetic-data performance only "
        "and must not be presented as real-world procurement performance."
    )
    if not config.METRICS_PATH.exists():
        st.info("No trained model yet. Run `python scripts/train_model.py`.")
        return
    metrics = json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))
    st.markdown(f"**Model version:** `{metrics['model_version']}` · "
                f"**Selected:** `{metrics['selected_model']}` · "
                f"**Trained:** {metrics['trained_at']}")
    ds = metrics["dataset"]
    st.markdown(
        f"Split (grouped by tender): train {ds['train_rows']} rows / "
        f"{ds['train_tenders']} tenders · val {ds['val_rows']} / "
        f"{ds['val_tenders']} · test {ds['test_rows']} / {ds['test_tenders']}"
    )

    tm = metrics["test_metrics"]
    col1, col2, col3 = st.columns(3)
    col1.metric("Test accuracy", f"{tm['accuracy']:.2%}")
    col2.metric("Test macro F1", f"{tm['macro_f1']:.4f}")
    col3.metric("Baseline macro F1", f"{metrics['baseline']['test']['macro_f1']:.4f}")

    st.markdown("### Per-category F1 (test set)")
    st.dataframe(
        [
            {
                "Category": k,
                "Precision": v["precision"],
                "Recall": v["recall"],
                "F1": v["f1"],
                "Support": v["support"],
            }
            for k, v in tm["per_class"].items()
        ],
        use_container_width=True,
    )
    st.markdown("### Confusion matrix (test set)")
    fig = px.imshow(
        tm["confusion_matrix"],
        x=tm["labels"], y=tm["labels"],
        labels={"x": "Predicted", "y": "Actual"},
        text_auto=True, color_continuous_scale="Blues",
    )
    st.plotly_chart(fig, use_container_width=True)


def render_history() -> None:
    st.title("🗂️ Analysis History")
    try:
        db = _get_db()
        history = db.list_analyses()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load history: {exc}")
        return
    if not history:
        st.info("No saved analyses yet. Tick 'Save to history' on the "
                "Upload page.")
        db.close()
        return
    for entry in history:
        col1, col2, col3 = st.columns([3, 2, 1])
        col1.markdown(
            f"**#{entry['analysis_id']}** · {entry['mode']} · "
            f"{entry['created_at']}"
        )
        col2.markdown(f"Model: `{entry['model_version'] or 'n/a'}`")
        if col3.button("🗑️ Delete", key=f"del-{entry['analysis_id']}"):
            db.delete_analysis(entry["analysis_id"])
            st.rerun()
        if st.button("View", key=f"view-{entry['analysis_id']}"):
            detail = db.get_analysis(entry["analysis_id"])
            st.markdown(f"#### Analysis #{entry['analysis_id']}")
            st.dataframe(
                [
                    {
                        "Change": c["change_id"],
                        "Type": c["change_type"],
                        "Category": c["category"],
                        "Priority": c["priority"],
                        "Pages": f"{c['old_page'] or '—'} → {c['new_page'] or '—'}",
                    }
                    for c in detail["changes"]
                ],
                use_container_width=True,
            )
    db.close()


def render_feedback() -> None:
    st.title("💬 User Feedback")
    st.markdown(
        "Correct a predicted category. Corrections are stored with the "
        "original prediction for future retraining — they never "
        "retrain the model automatically."
    )
    analysis = st.session_state.get("last_analysis")
    if not analysis:
        _empty_state("Run an analysis first.")
        return
    records = analysis["records"]
    options = [f"{r.change_id} — {r.category}" for r in records]
    selected = st.selectbox("Select a change", options)
    idx = options.index(selected)
    record = records[idx]
    st.markdown(f"**Original:** {record.original_text[:200]}")
    st.markdown(f"**Amended:** {record.amended_text[:200]}")
    corrected = st.selectbox(
        "Correct category", list(config.CHANGE_CATEGORIES)
    )
    comment = st.text_input("Comment (optional)")
    if st.button("Submit correction"):
        try:
            db = _get_db()
            # Feedback needs a saved analysis; save current one first.
            aid = db.save_pipeline_result(
                analysis["comparison"], records,
                original_filename=analysis["original_name"],
                amended_filename=analysis["amended_name"],
            )
            detail = db.get_analysis(aid)
            db_change_id = detail["changes"][idx]["change_id"]
            db.add_feedback(
                db_change_id, corrected_label=corrected,
                predicted_label=record.category, comment=comment or None,
            )
            db.close()
            st.success(
                f"Correction saved (analysis #{aid}). Thank you!"
            )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not save feedback: {exc}")


def render_about() -> None:
    st.title("ℹ️ About Project")
    st.markdown(
        f"""
        **{settings.app_name}** — {settings.app_subtitle}

        ### What it does
        Compares original and amended tender PDFs, classifies changes
        into 7 categories with a supervised TF-IDF + Scikit-learn model,
        assesses business impact with transparent rules, and recommends
        supplier actions with traceable evidence.

        ### Change categories
        """
    )
    for i, cat in enumerate(settings.categories, start=1):
        st.markdown(f"{i}. **{cat}**")
    st.markdown(
        """
        ### Tech stack
        Python · Streamlit · Scikit-learn · TF-IDF · pypdf · Difflib ·
        Pandas · NumPy · SQLite · Plotly

        ### Limitations (read before relying on output)
        - Decision-support only; official documents are authoritative.
        - Bundled model trained on **synthetic demonstration data** —
          real-world performance requires genuine annotated tenders.
        - Scanned PDFs may need OCR/manual review.
        - Uncertain outputs are flagged for human review.

        ### Roadmap
        Phases 1–7 complete (shell → dataset → PDF → comparison → ML →
        impact → database). Phase 8 (this UI) complete. Next: Phase 9
        reports, Phase 10 integration, Phase 11 deployment, Phase 12
        documentation.
        """
    )


def render_status() -> None:
    st.title("⚙️ System Status")
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Runtime")
        st.markdown(f"- **Python:** `{platform.python_version()}`")
        st.markdown(f"- **Platform:** `{platform.system()} {platform.release()}`")
        st.markdown(f"- **Project root:** `{config.BASE_DIR}`")
        st.markdown(f"- **Version:** `{settings.version}`")
    with col2:
        st.markdown("### Dependencies")
        import importlib
        for module in ["streamlit", "sklearn", "pypdf", "pandas", "numpy", "plotly"]:
            try:
                mod = importlib.import_module(module)
                st.markdown(f"- ✅ `{module}` — {getattr(mod, '__version__', 'installed')}")
            except ImportError:
                st.markdown(f"- ❌ `{module}` — not installed")
    st.markdown("### Model & database")
    st.markdown(f"- Model artifact: {'✅' if config.BEST_MODEL_PATH.exists() else '❌'} "
                f"`{config.BEST_MODEL_PATH.name}`")
    st.markdown(f"- Database: {'✅' if config.DATABASE_PATH.exists() else '○'} "
                f"`{config.DATABASE_PATH.name}` (created on first save)")
    status = config.directory_status()
    st.markdown("### Project directories")
    for rel, exists in status.items():
        st.markdown(f"- {'✅' if exists else '❌'} `{rel}/`")


def render_help() -> None:
    st.title("❓ Help & Setup")
    st.markdown(
        """
        ### Run locally (Windows + VS Code)
        ```powershell
        cd TenderGuard_AI
        py -m venv .venv
        .\\.venv\\Scripts\\Activate.ps1
        python -m pip install --upgrade pip
        pip install -r requirements.txt
        streamlit run app.py
        ```
        Open `http://localhost:8501`.

        ### Typical workflow
        1. **Upload** original + amended PDFs (or load fixtures).
        2. Review **Comparison** (side-by-side evidence).
        3. Check **AI Results** (category + confidence).
        4. Act on **Impact** recommendations.
        5. Optionally save to **History** and give **Feedback**.

        ### Tests
        ```powershell
        pytest tests/ -v
        ```
        """
    )


def main() -> None:
    st.sidebar.title("🛡️ TenderGuard AI")
    st.sidebar.caption(settings.version)
    st.sidebar.divider()
    selection = st.sidebar.radio("Navigate", list(PAGES.keys()))
    st.sidebar.divider()
    st.sidebar.caption(
        "Decision-support tool — always verify against the official "
        "tender documents."
    )
    page = PAGES[selection]
    renderers = {
        "home": render_home, "upload": render_upload,
        "comparison": render_comparison, "results": render_results,
        "impact": render_impact, "profile": render_profile,
        "performance": render_performance, "history": render_history,
        "feedback": render_feedback, "about": render_about,
        "status": render_status, "help": render_help,
    }
    renderers[page]()


if __name__ == "__main__":
    main()
