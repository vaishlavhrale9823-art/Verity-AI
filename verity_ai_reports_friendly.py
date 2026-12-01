"""Streamlit demo for evidence-grounded analysis of uploaded PDF documents."""

from collections import Counter
from html import escape as html_escape
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from src.claim_extractor import Claim, ClaimExtractionError, extract_claims_from_page
from src.config import SIMILARITY_THRESHOLD
from src.contradiction_detector import (
    EVALUATION_LOG,
    Classification,
    ContradictionDetectionError,
    deduplicate_candidate_pairs,
    detect_contradiction,
    verify_and_analyze,
)
from src.embeddings import EmbeddingError
from src.evaluation import (
    check_ollama_available,
    evaluate_manifest,
    write_evaluation_outputs,
)
from src.pdf_processor import extract_pages_from_pdf
from src.report_generator import (
    generate_json_report,
    generate_markdown_report,
    generate_report,
)
from src.retriever import (
    MAX_FALLBACK_CANDIDATES_PER_QUERY,
    MAX_FALLBACK_CANDIDATES_PER_RUN,
    ClaimRetriever,
    RetrievalError,
)
from src.severity import Severity


st.set_page_config(page_title="Verity AI | AI Contradiction and Inconsistency Detector", page_icon="✦", layout="wide")
st.session_state["ui_theme"] = "Light"  # Use one consistent, accessible workspace theme
st.markdown(
    """
    <style>
    :root { --ink:#101f3c; --muted:#475569; --accent:#1769ff; --line:#dbe4f0; --paper:#f4f7fc; }
    html, body, [class*="css"] { font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    [data-testid="stAppViewContainer"] { background:linear-gradient(180deg,#f8faff 0%,#f2f6fc 100%); }
    [data-testid="stHeader"] { background:rgba(248,250,255,.92); }
    .block-container { max-width:1440px; padding-top:1.65rem; padding-bottom:3rem; }
    h1,h2,h3,h4 { color:var(--ink)!important; letter-spacing:-.025em; }
    h1 { font-size:2.25rem!important; font-weight:800!important; }
    h2 { font-weight:760!important; }
    [data-testid="stMarkdownContainer"] p { color:#334155; line-height:1.65; }
    [data-testid="stCaptionContainer"] p { color:#52627a!important; }

    /* High-contrast premium sidebar */
    [data-testid="stSidebar"] { background:linear-gradient(180deg,#071a33 0%,#0b2144 100%); border-right:1px solid #19365e; }
    [data-testid="stSidebar"] > div { background:transparent; }
    [data-testid="stSidebar"] * { color:#f8fbff; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#d3e1f5!important; }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color:#c0d2eb!important; }
    [data-testid="stSidebar"] hr { border-color:#29466c!important; }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] label p,
    [data-testid="stSidebar"] label span { color:#f1f6ff!important; opacity:1!important; font-weight:650!important; }
    [data-testid="stSidebar"] div[role="radiogroup"] { gap:.35rem; }
    [data-testid="stSidebar"] div[role="radiogroup"] label { padding:.58rem .72rem!important; border-radius:11px!important; border:1px solid transparent!important; background:transparent!important; transition:background .15s ease,border-color .15s ease; }
    [data-testid="stSidebar"] div[role="radiogroup"] label:hover { background:#18375f!important; border-color:#315784!important; }
    [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) { background:linear-gradient(100deg,#1769ff,#2c7cff)!important; border-color:#68a2ff!important; box-shadow:0 5px 16px #00112d70; }
    [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) * { color:#ffffff!important; }
    [data-testid="stSidebar"] input[type="radio"] { accent-color:#ffffff; }
    .brand-mark { width:46px;height:46px;border-radius:14px;background:linear-gradient(135deg,#63a5ff,#1769ff);display:flex;align-items:center;justify-content:center;color:#fff;font-size:22px;font-weight:800;box-shadow:0 8px 22px #0005; }
    .brand-name { color:#fff;font-size:1.06rem;font-weight:800;letter-spacing:-.02em; }
    .brand-sub { color:#c0d2eb;font-size:.8rem;margin-top:3px;line-height:1.5; }
    .page-eyebrow { color:#145de0;font-size:.74rem;font-weight:850;letter-spacing:.12em;text-transform:uppercase;margin-bottom:.4rem; }
    .dashboard-hero { background:linear-gradient(115deg,#081b36 0%,#163c77 58%,#1769ff 100%); border:1px solid #3569b0; border-radius:24px; padding:2.1rem 2.2rem; color:#fff; margin-bottom:1.4rem; box-shadow:0 18px 44px #12346b24; }
    .dashboard-hero h1 { color:#fff!important;font-size:2.45rem!important;margin:.15rem 0 .6rem;font-weight:850!important; }
    .dashboard-hero p { color:#edf5ff!important;max-width:760px;margin-bottom:0; }
    .hero-label { display:inline-block;background:#ffffff20;border:1px solid #ffffff55;border-radius:999px;padding:.32rem .75rem;color:#fff;font-size:.76rem;font-weight:750; }
    .section-kicker { font-size:.75rem;font-weight:850;letter-spacing:.1em;text-transform:uppercase;color:#526581;margin-bottom:.4rem; }
    [data-testid="stMetric"] { background:#fff;border:1px solid #d9e4f2;border-radius:17px;padding:1rem 1.1rem;box-shadow:0 7px 22px #17365d0b; }
    [data-testid="stMetricLabel"] p { color:#52627a!important;font-size:.84rem;font-weight:700; }
    [data-testid="stMetricValue"] { color:#10264a!important;font-weight:800; }
    [data-testid="stFileUploaderDropzone"] { background:#fff;border:1.5px dashed #7ea5e8;border-radius:16px;padding:1.1rem; }
    [data-testid="stFileUploaderDropzone"] * { color:#203654!important; }
    [data-testid="stFileUploaderDropzone"] button { background:#eaf2ff!important;color:#174db5!important;border:1px solid #bfd4ff!important;border-radius:9px!important;font-weight:750!important; }
    [data-testid="stButton"] button,[data-testid="stDownloadButton"] button { border-radius:11px;min-height:2.8rem;font-weight:750;border:1px solid #cbd8eb;transition:all .15s ease; }
    [data-testid="stBaseButton-primary"] { background:linear-gradient(100deg,#1769ff,#2b7bff)!important;border-color:#1769ff!important;color:white!important; }
    [data-testid="stBaseButton-primary"] * { color:white!important; }
    [data-testid="stButton"] button:hover,[data-testid="stDownloadButton"] button:hover { border-color:#1769ff;transform:translateY(-1px);box-shadow:0 6px 16px #1769ff24; }
    [data-testid="stExpander"] { background:#fff;border:1px solid #dbe4f0;border-radius:13px;overflow:hidden; }
    [data-testid="stDataFrame"] { border:1px solid #dbe4f0;border-radius:12px;overflow:hidden; }
    [data-testid="stAlert"] { border-radius:12px; }
    .severity-pill { display:inline-block; padding:.24rem .62rem; border-radius:999px; font-size:.74rem; font-weight:850; letter-spacing:.035em; margin:.15rem 0 .45rem; }
    .severity-high { color:#9f1239; background:#ffe4e8; border:1px solid #fda4af; }
    .severity-medium { color:#854d0e; background:#fff4cc; border:1px solid #facc15; }
    .severity-low { color:#166534; background:#dcfce7; border:1px solid #86efac; }
    .severity-unknown { color:#334155; background:#edf2f7; border:1px solid #cbd5e1; }
    .insight-card { background:#fff; border:1px solid #dbe4f0; border-radius:16px; padding:1.05rem 1.15rem; min-height:100px; box-shadow:0 5px 18px #172b4d08; }
    .finding-card { background:linear-gradient(120deg,#ffffff 0%,#f5f8ff 100%); border:1px solid #d5e2f4; border-radius:16px; padding:1rem 1.15rem; margin-top:1.2rem; margin-bottom:.65rem; box-shadow:0 7px 22px #17365d0b; }
    .finding-topline { display:flex; align-items:center; justify-content:space-between; gap:.75rem; flex-wrap:wrap; }
    .finding-number { color:#526581; font-size:.72rem; font-weight:850; letter-spacing:.12em; }
    .finding-title { color:#10264a; font-size:1.08rem; font-weight:850; margin-top:.4rem; }
    .finding-meta { color:#52627a; font-size:.82rem; margin-top:.22rem; }
    .claim-card { border-radius:13px; padding:.8rem .9rem; margin-top:.3rem; margin-bottom:.45rem; min-height:78px; }
    .claim-a { background:#eff6ff; border:1px solid #bfdbfe; }
    .claim-b { background:#f5f3ff; border:1px solid #ddd6fe; }
    .claim-card-label { font-size:.68rem; letter-spacing:.08em; font-weight:850; color:#3157a5; margin-bottom:.35rem; }
    .claim-document { font-size:.9rem; color:#15294a; font-weight:750; overflow-wrap:anywhere; }
    hr { border-color:var(--line); }
    @media (max-width: 760px) { .block-container { padding-left:1rem; padding-right:1rem; } .dashboard-hero { padding:1.4rem; } .dashboard-hero h1 { font-size:1.8rem!important; } }
    </style>
    """,
    unsafe_allow_html=True,
)


def _build_premium_pdf_report(report, results):
    """Build a polished PDF export from the already-generated analysis results."""
    from io import BytesIO
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
        topMargin=18*mm, bottomMargin=18*mm,
        title="Verity AI - Contradiction Analysis Report",
        author="Verity AI - AI Contradiction and Inconsistency Detector",
    )
    navy = colors.HexColor("#10264A")
    blue = colors.HexColor("#1769FF")
    muted = colors.HexColor("#52627A")
    pale = colors.HexColor("#EEF4FF")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=23, leading=28, textColor=navy, alignment=TA_LEFT, spaceAfter=5))
    styles.add(ParagraphStyle(name="ReportSubtitle", parent=styles["Normal"], fontSize=9, leading=13, textColor=muted, spaceAfter=16))
    styles.add(ParagraphStyle(name="SectionBlue", parent=styles["Heading2"], fontSize=13, leading=17, textColor=blue, spaceBefore=13, spaceAfter=7))
    styles.add(ParagraphStyle(name="BodySmall", parent=styles["BodyText"], fontSize=8.5, leading=12, textColor=navy, spaceAfter=4))
    styles.add(ParagraphStyle(name="CardHeading", parent=styles["Heading3"], fontSize=9.5, leading=12, textColor=navy, spaceAfter=4))

    def para(value, style="BodySmall"):
        if value is None:
            value = ""
        elif isinstance(value, dict):
            value = "\n".join(f"{str(key).replace('_', ' ').title()}: {item}" for key, item in value.items())
        elif isinstance(value, (list, tuple)):
            value = "\n".join(str(item) for item in value)
        else:
            value = str(value)
        return Paragraph(html_escape(value).replace("\n", "<br/>"), styles[style])

    story = [para("VERITY AI  |  DOCUMENT INTELLIGENCE", "ReportSubtitle"),
             para("Contradiction Analysis Report", "ReportTitle"),
             para("Evidence-grounded review of statements across uploaded PDF documents.", "ReportSubtitle")]

    summary = report.get("executive_summary", {}) if isinstance(report, dict) else {}
    if isinstance(summary, dict):
        story.append(para("Executive summary", "SectionBlue"))
        rows = [[para(str(k).replace("_", " ").title()), para(v)] for k, v in summary.items()]
        if rows:
            table = Table(rows, colWidths=[48*mm, 116*mm], hAlign="LEFT")
            table.setStyle(TableStyle([
                ("BACKGROUND", (0,0), (0,-1), pale), ("TEXTCOLOR", (0,0), (-1,-1), navy),
                ("BOX", (0,0), (-1,-1), .5, colors.HexColor("#D6E2F2")),
                ("INNERGRID", (0,0), (-1,-1), .35, colors.HexColor("#D6E2F2")),
                ("VALIGN", (0,0), (-1,-1), "TOP"), ("LEFTPADDING", (0,0), (-1,-1), 8),
                ("RIGHTPADDING", (0,0), (-1,-1), 8), ("TOPPADDING", (0,0), (-1,-1), 7),
                ("BOTTOMPADDING", (0,0), (-1,-1), 7),
            ]))
            story.extend([table, Spacer(1, 8)])

    story.append(para("Verified findings", "SectionBlue"))
    if not results:
        story.append(para("No verified findings were available when this report was generated."))
    for idx, result in enumerate(results, 1):
        severity = getattr(getattr(result, "severity", None), "value", getattr(result, "severity", "Unknown"))
        classification = getattr(getattr(result, "final_classification", None), "value", getattr(result, "final_classification", "Unknown"))
        confidence = getattr(result, "final_confidence", None)
        confidence_text = f"{float(confidence):.0%}" if isinstance(confidence, (float, int)) else "Not available"
        finding_heading = para(
            f"Finding {idx}: {classification}  |  Severity: {severity}  |  Confidence: {confidence_text}",
            "CardHeading",
        )
        a, b = result.evidence_a, result.evidence_b
        card_data = [[para(f"DOCUMENT A — {a.document}, page {a.page}", "CardHeading"), para(f"DOCUMENT B — {b.document}, page {b.page}", "CardHeading")],
                     [para(result.claim_a), para(result.claim_b)],
                     [para("Source evidence: " + str(a.source_text)), para("Source evidence: " + str(b.source_text))]]
        card = Table(card_data, colWidths=[82*mm, 82*mm], hAlign="LEFT")
        card.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (0,-1), colors.HexColor("#EEF5FF")),
            ("BACKGROUND", (1,0), (1,-1), colors.HexColor("#F5F0FF")),
            ("BOX", (0,0), (0,-1), .6, colors.HexColor("#BDD4FF")),
            ("BOX", (1,0), (1,-1), .6, colors.HexColor("#D8C8FF")),
            ("VALIGN", (0,0), (-1,-1), "TOP"), ("LEFTPADDING", (0,0), (-1,-1), 8),
            ("RIGHTPADDING", (0,0), (-1,-1), 8), ("TOPPADDING", (0,0), (-1,-1), 7),
            ("BOTTOMPADDING", (0,0), (-1,-1), 7),
        ]))
        # Keep each finding heading with its evidence card and explanation so a
        # page break does not leave a heading stranded at the bottom of a page.
        story.append(KeepTogether([
            finding_heading,
            card,
            Spacer(1, 5),
            para("AI reasoning: " + str(result.reflection_reasoning)),
            para("Severity rationale: " + str(result.severity_reason)),
            Spacer(1, 10),
        ]))

    story.append(para("Report notes", "SectionBlue"))
    story.append(para("This report summarizes the output of the application's existing analysis pipeline. Findings should be reviewed in context before being used for consequential decisions."))

    def add_page_number(canvas, document):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#D6E2F2"))
        canvas.line(18*mm, 13*mm, A4[0]-18*mm, 13*mm)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(muted)
        canvas.drawString(18*mm, 8*mm, "Verity AI  |  Confidential review copy")
        canvas.drawRightString(A4[0]-18*mm, 8*mm, f"Page {document.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    return buffer.getvalue()


def _initialize_state() -> None:
    defaults = {
        "extracted_pages": [], "extracted_claims": [], "candidate_pairs": [],
        "candidate_pair_scores": {}, "candidate_pair_methods": {},
        "detection_results": [], "detection_errors": [],
        "analysis_results": [], "analysis_errors": [], "report": None,
        "evaluation_run": None, "evaluation_error": None, "upload_signature": None,
    }
    for name, value in defaults.items():
        if name not in st.session_state:
            st.session_state[name] = value


def read_uploaded_pages(files):
    """Extract pages while keeping the original uploaded filename as provenance."""
    pages = []
    with TemporaryDirectory() as temporary_directory:
        for index, uploaded_file in enumerate(files):
            safe_name = Path(uploaded_file.name).name
            pdf_path = Path(temporary_directory) / f"{index}_{safe_name}"
            pdf_path.write_bytes(uploaded_file.getvalue())
            try:
                document_pages = extract_pages_from_pdf(pdf_path)
            except ValueError as error:
                st.error(f"Could not process {uploaded_file.name}: {error}")
                continue
            for page in document_pages:
                page["document"] = uploaded_file.name
            pages.extend(document_pages)
    return pages


def reset_after_claims() -> None:
    st.session_state.candidate_pairs = []
    st.session_state.candidate_pair_scores = {}
    st.session_state.candidate_pair_methods = {}
    st.session_state.detection_results = []
    st.session_state.detection_errors = []
    st.session_state.analysis_results = []
    st.session_state.analysis_errors = []
    st.session_state.report = None




def _fallback_claims_from_page(page):
    """Recover factual claims while filtering obvious headings and test boilerplate."""
    text = page.get("text", "")
    if not isinstance(text, str) or not text.strip():
        return []

    # Split at sentence boundaries and numbered policy sections.
    sentences = re.split(
        r"(?<=[.!?])\s+(?=[A-Z0-9])|\s+(?=\d+\.\s+)",
        text,
    )

    heading_prefixes = (
        "Operating Schedule",
        "Midday Access",
        "Staff Coverage",
    )
    boilerplate_patterns = (
        re.compile(
            r"this is fictional sample content created only to test document comparison software",
            re.IGNORECASE,
        ),
        re.compile(
            r"the two sample documents intentionally contain conflicting statements",
            re.IGNORECASE,
        ),
    )
    factual_cues = re.compile(
        r"\b(is|are|was|were|has|have|must|may|will|open|closed|available|"
        r"remain|remains|requires?|between|from|until|before|after|at least|"
        r"no daily closure|not available|restricted|visitors|public|staff)\b",
        re.IGNORECASE,
    )

    claims = []
    seen_claims = set()

    for sentence in sentences:
        sentence = re.sub(r"^\s*\d+\.\s*", "", sentence).strip()

        # Strip known section labels only at the start of a sentence.
        for heading in heading_prefixes:
            sentence = re.sub(
                rf"^{re.escape(heading)}\s*[:\-–—]?\s*",
                "",
                sentence,
                count=1,
                flags=re.IGNORECASE,
            )

        sentence = " ".join(sentence.split()).strip()
        if len(sentence) < 20:
            continue
        if any(pattern.search(sentence) for pattern in boilerplate_patterns):
            continue
        if not factual_cues.search(sentence):
            continue

        # Deduplicate only within this page. Keep the same claim from another
        # document because cross-document comparison is the purpose of the app.
        key = re.sub(r"\W+", " ", sentence.casefold()).strip()
        if not key or key in seen_claims:
            continue
        seen_claims.add(key)

        claims.append(
            Claim(
                document=str(page.get("document", "Unknown document")),
                page=int(page.get("page", 1)),
                claim=sentence,
                # Preserve the original sentence as auditable fallback evidence.
                source_text=sentence,
            )
        )

    return claims


def analyze_uploaded_documents(files, document_names, threshold: float, top_k: int) -> None:
    """Run the existing document-analysis stages in one user action."""
    st.session_state.extracted_pages = []
    st.session_state.extracted_claims = []
    reset_after_claims()

    with st.status("Analyzing your PDFs…", expanded=True) as progress:
        progress.write("Reading page text and preserving document/page references…")
        pages = read_uploaded_pages(files)
        st.session_state.extracted_pages = pages
        if not pages:
            progress.update(label="No readable PDF pages found", state="error")
            return

        # Extract each page separately. This makes the workflow match the
        # single-page extractor that can be tested independently, and lets us
        # report which page failed instead of silently returning an empty list.
        progress.write("Finding factual statements page by page…")
        claims = []
        extraction_failures = []

        for page in pages:
            page_label = f"{page.get('document', 'Unknown document')} — page {page.get('page', '?')}"
            try:
                page_claims = extract_claims_from_page(page)
                if not page_claims:
                    page_claims = _fallback_claims_from_page(page)
                    if page_claims:
                        progress.write(
                            f"{page_label}: the model returned no claims; "
                            f"the built-in fallback recovered {len(page_claims)} factual sentence(s)."
                        )
                claims.extend(page_claims)
                progress.write(f"{page_label}: {len(page_claims)} statements extracted.")
            except ClaimExtractionError as error:
                extraction_failures.append((page_label, str(error)))
                progress.write(f"{page_label}: extraction failed.")

        st.session_state.extracted_claims = claims

        for page_label, error_message in extraction_failures:
            st.warning(f"Could not extract statements from {page_label}: {error_message}")

        if not claims:
            st.error(
                f"No factual statements were extracted from {len(pages)} readable page(s). "
                "Review the per-page messages above. If every page failed, check that "
                "Ollama is running and the configured model is available."
            )
            progress.update(label="No statements found", state="error")
            return

        if extraction_failures:
            st.info(
                f"Extracted {len(claims)} statement(s), but {len(extraction_failures)} "
                "page(s) could not be processed. Continuing with the statements found."
            )

        try:
            progress.write("Matching related statements across documents…")
            retriever = ClaimRetriever(claims, similarity_threshold=threshold)
            claim_by_id = {claim.claim_id: claim for claim in claims}
            pairs, scores, methods = [], {}, {}
            fallback_pair_keys = set()
            for claim in claims:
                for candidate in retriever.search_claims(
                    claim, top_k=top_k, include_same_document=False,
                    similarity_threshold=threshold, include_fallback=True,
                    max_fallback_candidates=min(
                        MAX_FALLBACK_CANDIDATES_PER_QUERY,
                        MAX_FALLBACK_CANDIDATES_PER_RUN - len(fallback_pair_keys),
                    ),
                ):
                    other = claim_by_id.get(candidate["claim_id"])
                    if other is None:
                        continue
                    pairs.append((claim, other))
                    key = tuple(sorted((claim.claim_id, other.claim_id)))
                    scores[key] = max(candidate["similarity"], scores.get(key, 0.0))
                    if methods.get(key) != "threshold" or candidate["retrieval_method"] == "threshold":
                        methods[key] = candidate["retrieval_method"]
                    if candidate["retrieval_method"] == "fallback":
                        fallback_pair_keys.add(key)
                    elif key in fallback_pair_keys:
                        fallback_pair_keys.remove(key)
            pairs = deduplicate_candidate_pairs(pairs)
            st.session_state.candidate_pairs = pairs
            st.session_state.candidate_pair_scores = scores
            st.session_state.candidate_pair_methods = methods
        except (EmbeddingError, RetrievalError) as error:
            st.error(f"Candidate retrieval could not be completed: {error}")
            progress.update(label="Statement matching failed", state="error")
            return

        progress.write("Checking each matched pair for conflicting details…")
        for claim_a, claim_b in pairs:
            try:
                st.session_state.detection_results.append(detect_contradiction(claim_a, claim_b))
            except ContradictionDetectionError as error:
                st.session_state.detection_errors.append((claim_a, claim_b, str(error)))

        progress.write("Verifying findings and assigning severity…")
        for initial in st.session_state.detection_results:
            try:
                st.session_state.analysis_results.append(verify_and_analyze(initial))
            except ContradictionDetectionError as error:
                st.session_state.analysis_errors.append((initial.claim_a_id, initial.claim_b_id, str(error)))

        if st.session_state.analysis_results:
            try:
                st.session_state.report = generate_report(
                    st.session_state.analysis_results, claims, document_names,
                    candidate_relationship_count=len(pairs),
                )
            except (TypeError, ValueError, KeyError) as error:
                st.error(f"The report could not be generated: {error}")
        progress.update(label="PDF analysis complete", state="complete")


_initialize_state()

# Keep uploaded files available when the user navigates between sidebar pages.
def _save_uploaded_files() -> None:
    st.session_state.saved_uploaded_files = st.session_state.get("pdf_uploader", [])


def _navigate_to(page_name: str) -> None:
    st.session_state.main_navigation = page_name

if "saved_uploaded_files" not in st.session_state:
    st.session_state.saved_uploaded_files = []

with st.sidebar:
    st.markdown(
        '<div style="display:flex;align-items:center;gap:12px;margin:.4rem 0 1.1rem;">'
        '<div class="brand-mark">↔</div><div><div class="brand-name">Verity AI</div>'
        '<div class="brand-sub">AI Contradiction and Inconsistency Detector</div></div></div>',
        unsafe_allow_html=True,
    )
    st.divider()
    st.caption("WORKSPACE")
    page = st.radio(
        "Navigation",
        ["Dashboard", "Analyze Documents", "Results", "Reports", "Evaluation"],
        key="main_navigation",
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**Your review workflow**")
    st.caption("01  Upload PDFs")
    st.caption("02  Compare claims")
    st.caption("03  Verify evidence")
    st.caption("04  Export report")
    st.markdown("<div style='height:1rem'></div><div class='privacy-note'>LOCAL WORKSPACE<br><span>Your documents stay in this app session.</span></div>", unsafe_allow_html=True)

# The appearance selector only changes presentation; analysis state and pipeline are untouched.
if st.session_state.ui_theme == "Dark":
    theme_css = """
    <style>
    :root { color-scheme: dark; --v-bg:#10131b; --v-panel:#181d28; --v-panel-2:#202737; --v-text:#edf1f8; --v-muted:#a7b1c3; --v-line:#30394b; --v-accent:#a9b8ff; --v-soft:#252d42; --v-shadow:0 8px 24px #00000025; }
    [data-testid="stAppViewContainer"], [data-testid="stMain"], .main { background:var(--v-bg)!important; color:var(--v-text)!important; }
    [data-testid="stHeader"] { background:rgba(16,19,27,.92)!important; }
    .block-container { max-width:1360px!important; padding-top:2rem!important; padding-bottom:4rem!important; }
    h1,h2,h3,h4,h5,h6,[data-testid="stMarkdownContainer"] p, label, .stMarkdown, [data-testid="stCaptionContainer"] p { color:var(--v-text)!important; }
    [data-testid="stCaptionContainer"] p, .page-eyebrow, .section-kicker { color:var(--v-muted)!important; }
    [data-testid="stSidebar"], [data-testid="stSidebar"] > div { background:#151a25!important; border-right:1px solid var(--v-line)!important; }
    [data-testid="stSidebar"] * { color:var(--v-text)!important; }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color:var(--v-muted)!important; }
    [data-testid="stSidebar"] div[role="radiogroup"] label { background:transparent!important; border:1px solid transparent!important; }
    [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) { background:#29334b!important; border-color:#53658e!important; }
    .brand-mark { background:#303b59!important; color:#e8ecff!important; box-shadow:none!important; }
    .brand-name { color:var(--v-text)!important; }
    .brand-sub { color:var(--v-muted)!important; }
    .privacy-note { border:1px solid var(--v-line); border-radius:14px; padding:13px; background:var(--v-panel); color:var(--v-muted); font-size:.75rem; line-height:1.7; }
    .privacy-note span { color:var(--v-text); font-weight:650; }
    .dashboard-hero { background:linear-gradient(135deg,#222b40,#303d5a)!important; border:1px solid #414f70!important; box-shadow:none!important; }
    .dashboard-hero h1,.dashboard-hero p,.hero-label { color:#f5f6ff!important; }
    .hero-label { background:#ffffff12!important; border-color:#ffffff30!important; }
    [data-testid="stMetric"], .insight-card, .finding-card, [data-testid="stExpander"], [data-testid="stDataFrame"], [data-testid="stFileUploaderDropzone"] { background:var(--v-panel)!important; border-color:var(--v-line)!important; box-shadow:var(--v-shadow)!important; color:var(--v-text)!important; }
    [data-testid="stMetricLabel"] p, [data-testid="stMetricValue"], .finding-title, .finding-number, .finding-meta, .claim-document, .claim-card-label { color:var(--v-text)!important; }
    .finding-card { background:var(--v-panel)!important; }
    .claim-a { background:#1d2a40!important; border-color:#354b70!important; }
    .claim-b { background:#29253d!important; border-color:#51466e!important; }
    .claim-card-label { color:#c6d2ff!important; }
    [data-testid="stFileUploaderDropzone"] *, [data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea, [data-testid="stNumberInput"] input { color:var(--v-text)!important; }
    [data-testid="stFileUploaderDropzone"] button { background:#29334b!important; border-color:#46577b!important; color:var(--v-text)!important; }
    [data-testid="stButton"] button,[data-testid="stDownloadButton"] button { background:var(--v-panel-2); color:var(--v-text); border-color:var(--v-line); }
    [data-testid="stBaseButton-primary"] { background:#5367a5!important; border-color:#7185c5!important; color:#fff!important; }
    [data-testid="stBaseButton-primary"] * { color:#fff!important; }
    [data-testid="stExpander"] summary, [data-testid="stExpander"] details { color:var(--v-text)!important; }
    [data-testid="stDataFrame"] iframe { color-scheme:dark; }
    hr { border-color:var(--v-line)!important; }
    .severity-unknown { color:#d5dbea!important; background:#30394b!important; border-color:#4a566d!important; }
    .severity-high { color:#ffb9c5!important; background:#482633!important; border-color:#814355!important; }
    .severity-medium { color:#f5d58c!important; background:#44391f!important; border-color:#79632c!important; }
    .severity-low { color:#a7e2c0!important; background:#1d3a30!important; border-color:#32634e!important; }
    [data-testid="stAlert"] { background:var(--v-panel)!important; color:var(--v-text)!important; border-color:var(--v-line)!important; }
    </style>
    """
else:
    theme_css = """
    <style>
    :root { color-scheme: light; --v-bg:#f8f9fc; --v-panel:#ffffff; --v-panel-2:#f5f6fa; --v-text:#202536; --v-muted:#737d90; --v-line:#e6e8ef; --v-accent:#5967a8; --v-soft:#f0f2f8; --v-shadow:0 8px 24px #27304a0a; }
    [data-testid="stAppViewContainer"], [data-testid="stMain"], .main { background:var(--v-bg)!important; color:var(--v-text)!important; }
    [data-testid="stHeader"] { background:rgba(248,249,252,.94)!important; }
    .block-container { max-width:1360px!important; padding-top:2rem!important; padding-bottom:4rem!important; }
    h1,h2,h3,h4,h5,h6,[data-testid="stMarkdownContainer"] p, label, .stMarkdown { color:var(--v-text)!important; }
    [data-testid="stCaptionContainer"] p, .page-eyebrow, .section-kicker { color:var(--v-muted)!important; }
    [data-testid="stSidebar"], [data-testid="stSidebar"] > div { background:#fff!important; border-right:1px solid var(--v-line)!important; }
    [data-testid="stSidebar"] * { color:var(--v-text)!important; }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color:var(--v-muted)!important; }
    [data-testid="stSidebar"] div[role="radiogroup"] label { background:transparent!important; border:1px solid transparent!important; }
    [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) { background:#f0f1f8!important; border-color:#e1e4f0!important; }
    .brand-mark { background:#edf0fb!important; color:#5867a7!important; box-shadow:none!important; }
    .brand-name { color:#252b3c!important; }
    .brand-sub { color:#737d90!important; }
    .privacy-note { border:1px solid var(--v-line); border-radius:14px; padding:13px; background:#f8f9fc; color:var(--v-muted); font-size:.75rem; line-height:1.7; }
    .privacy-note span { color:var(--v-text); font-weight:650; }
    .dashboard-hero { background:linear-gradient(135deg,#f1f3fb,#e9edf8)!important; border:1px solid #e2e6f2!important; box-shadow:none!important; }
    .dashboard-hero h1 { color:#252b3c!important; }
    .dashboard-hero p { color:#606b82!important; }
    .hero-label { background:#ffffffa8!important; border-color:#dfe3f0!important; color:#59658a!important; }
    [data-testid="stMetric"], .insight-card, .finding-card, [data-testid="stExpander"], [data-testid="stDataFrame"] { background:var(--v-panel)!important; border-color:var(--v-line)!important; box-shadow:var(--v-shadow)!important; color:var(--v-text)!important; }
    [data-testid="stMetricLabel"] p { color:var(--v-muted)!important; }
    [data-testid="stMetricValue"], .finding-title, .finding-number, .finding-meta, .claim-document { color:var(--v-text)!important; }
    .finding-card { background:#fff!important; }
    .claim-a { background:#f1f5fc!important; border-color:#e0e7f2!important; }
    .claim-b { background:#f5f3fa!important; border-color:#e9e3f3!important; }
    .claim-card-label { color:#69749a!important; }
    [data-testid="stFileUploaderDropzone"] { background:#fff!important; border:1px dashed #cbd2e2!important; }
    [data-testid="stFileUploaderDropzone"] * { color:var(--v-text)!important; }
    [data-testid="stFileUploaderDropzone"] button { background:#f2f3f9!important; color:#46527b!important; border:1px solid #e0e3ee!important; }
    [data-testid="stButton"] button,[data-testid="stDownloadButton"] button { background:#fff; color:var(--v-text); border-color:var(--v-line); }
    [data-testid="stBaseButton-primary"] { background:#5967a8!important; border-color:#5967a8!important; color:#fff!important; }
    [data-testid="stBaseButton-primary"] * { color:#fff!important; }
    [data-testid="stExpander"] summary { color:var(--v-text)!important; }
    hr { border-color:var(--v-line)!important; }
    </style>
    """
st.markdown(theme_css, unsafe_allow_html=True)

# Readability pass: larger type and high-contrast controls in both appearances.
# This is presentation-only CSS; it does not alter analysis state or pipeline logic.
sidebar_text_color = "#30384a" if st.session_state.ui_theme == "Light" else "#edf1f8"
readability_css = """
<style>
:root { --verity-body-size: 1.02rem; }
html, body, [data-testid="stAppViewContainer"] { font-size: 16px !important; }
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stText"],
[data-testid="stCaptionContainer"] p { font-size: .98rem !important; line-height: 1.7 !important; }
[data-testid="stCaptionContainer"] p { font-size: .90rem !important; }
[data-testid="stMetricLabel"] p { font-size: .94rem !important; line-height: 1.45 !important; }
[data-testid="stMetricValue"] { font-size: 2.15rem !important; }
.section-kicker, .page-eyebrow { font-size: .84rem !important; }
.hero-label { font-size: .86rem !important; padding: .42rem .82rem !important; }
.brand-name { font-size: 1.18rem !important; }
.brand-sub { font-size: .92rem !important; }
.finding-number { font-size: .82rem !important; }
.finding-title { font-size: 1.18rem !important; }
.finding-meta { font-size: .94rem !important; }
.claim-card-label { font-size: .78rem !important; }
.claim-document { font-size: 1rem !important; line-height: 1.5 !important; }
.severity-pill { font-size: .82rem !important; }
.insight-card { font-size: .98rem !important; line-height: 1.65 !important; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { font-size: .91rem !important; line-height: 1.6 !important; }
[data-testid="stSidebar"] div[role="radiogroup"] { gap: .42rem !important; }
[data-testid="stSidebar"] div[role="radiogroup"] label,
[data-testid="stSidebar"] div[role="radiogroup"] label *,
[data-testid="stSidebar"] div[role="radiogroup"] label p,
[data-testid="stSidebar"] div[role="radiogroup"] label span,
[data-testid="stSidebar"] div[role="radiogroup"] label div { 
    color: __SIDEBAR_TEXT_COLOR__ !important; opacity: 1 !important;
    -webkit-text-fill-color: __SIDEBAR_TEXT_COLOR__ !important;
    font-size: .96rem !important; font-weight: 650 !important;
}
[data-testid="stSidebar"] input[type="radio"] { accent-color: #5967a8 !important; }
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] label[data-testid="stWidgetLabel"] { opacity: 1 !important; }
[data-testid="stSidebar"] .brand-name { font-size: 1.2rem !important; font-weight: 800 !important; }
[data-testid="stSidebar"] .brand-sub { font-size: .92rem !important; }
[data-testid="stButton"] button, [data-testid="stDownloadButton"] button { font-size: .96rem !important; }
[data-testid="stExpander"] summary { font-size: .96rem !important; }
@media (max-width: 760px) {
  html, body, [data-testid="stAppViewContainer"] { font-size: 15px !important; }
  .dashboard-hero h1 { font-size: 2rem !important; }
}
</style>
""".replace("__SIDEBAR_TEXT_COLOR__", sidebar_text_color)
st.markdown(readability_css, unsafe_allow_html=True)

claims = st.session_state.extracted_claims
final_results = st.session_state.analysis_results

if page == "Dashboard":
    # Derive dashboard summaries only from the current Streamlit session.
    reviewed_documents = sorted({
        page_item.get("document") for page_item in st.session_state.extracted_pages
        if page_item.get("document")
    })
    document_count = len(reviewed_documents)
    claim_count = len(claims)
    candidate_count = len(st.session_state.candidate_pairs)
    finding_count = len(final_results)
    contradiction_count = sum(
        1 for result in final_results
        if result.final_classification == Classification.CONTRADICTION
    )
    unresolved_count = sum(
        1 for result in final_results
        if result.final_classification == Classification.INSUFFICIENT_EVIDENCE
    )
    review_progress = 100 if finding_count else (65 if candidate_count else (35 if claim_count else (15 if document_count else 0)))

    st.markdown(
        '<div class="dashboard-hero"><span class="hero-label">AI CONTRADICTION AND INCONSISTENCY DETECTOR</span>'
        '<h1>AI Contradiction and<br>Inconsistency Detector</h1>'
        '<p>Analyze multiple PDF documents, identify conflicting statements, verify evidence, and generate clear reports.</p>'
        '<div style="display:flex;gap:10px;flex-wrap:wrap;margin-top:1.15rem">'
        '<span class="hero-label">Evidence-grounded review</span>'
        '<span class="hero-label">Cross-document comparison</span>'
        '<span class="hero-label">PDF report export</span></div></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-kicker">YOUR WORKSPACE AT A GLANCE</div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4, gap="medium")
    m1.metric("Documents loaded", document_count, help="Unique PDF filenames processed in this session")
    m2.metric("Claims extracted", claim_count)
    m3.metric("Pairs to review", candidate_count)
    m4.metric("Contradictions verified", contradiction_count)

    left, right = st.columns([1.25, 1], gap="large")
    with left:
        st.markdown("### Review progress")
        st.caption("Progress reflects the furthest stage completed in this session.")
        st.progress(review_progress, text=f"{review_progress}% · " + (
            "Verification complete" if finding_count else
            "Ready to verify findings" if candidate_count else
            "Claims extracted — ready to match" if claim_count else
            "PDFs processed — ready to extract claims" if document_count else
            "Ready to start"
        ))
        stage_cols = st.columns(4)
        stages = [
            ("01", "Upload", document_count > 0),
            ("02", "Extract", claim_count > 0),
            ("03", "Compare", candidate_count > 0),
            ("04", "Verify", finding_count > 0),
        ]
        for col, (number, label, complete) in zip(stage_cols, stages):
            with col:
                color = "#167647" if complete else "#8291a8"
                bg = "#e4f7ec" if complete else "#f0f4f9"
                icon = "✓" if complete else number
                st.markdown(
                    f'<div style="text-align:center;background:{bg};border:1px solid #dbe4f0;border-radius:13px;padding:.8rem .35rem">'
                    f'<div style="color:{color};font-weight:850;font-size:1.05rem">{icon}</div>'
                    f'<div style="color:#334155;font-size:.78rem;font-weight:750;margin-top:.25rem">{label}</div></div>',
                    unsafe_allow_html=True,
                )
    with right:
        st.markdown("### Finding snapshot")
        if final_results:
            final_counts = Counter(result.final_classification for result in final_results)
            chart_data = {
                "Classification": ["Contradiction", "Consistent", "Related only", "Insufficient evidence"],
                "Findings": [
                    final_counts[Classification.CONTRADICTION],
                    final_counts[Classification.CONSISTENT],
                    final_counts[Classification.RELATED_BUT_NOT_CONTRADICTORY],
                    final_counts[Classification.INSUFFICIENT_EVIDENCE],
                ],
            }
            st.bar_chart(chart_data, x="Classification", y="Findings", height=225)
            detail_cols = st.columns(2)
            detail_cols[0].metric("Insufficient evidence", unresolved_count)
            detail_cols[1].metric("Other verified findings", finding_count - contradiction_count)
        else:
            st.markdown(
                '<div class="insight-card"><div style="font-size:1.5rem">📊</div>'
                '<div style="font-weight:800;color:#10264a;margin:.35rem 0">Your findings will appear here</div>'
                '<div style="font-size:.86rem;color:#52627a">Once you analyze PDFs, this panel summarizes the final classifications.</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("### Continue your review")
    st.caption("Jump directly to the next useful action. Your existing analysis remains available as you move between pages.")
    action1, action2, action3 = st.columns(3, gap="medium")
    with action1:
        st.markdown('<div class="insight-card"><div style="font-size:1.4rem">📄</div><div style="font-weight:800;color:#10264a;margin:.4rem 0">Analyze documents</div><div style="font-size:.84rem;color:#52627a">Upload related PDFs and run the claim extraction and matching pipeline.</div></div>', unsafe_allow_html=True)
        st.button("Open document analysis →", key="dashboard_go_analysis", type="primary", use_container_width=True, on_click=_navigate_to, args=("Analyze Documents",))
    with action2:
        st.markdown('<div class="insight-card"><div style="font-size:1.4rem">🔎</div><div style="font-weight:800;color:#10264a;margin:.4rem 0">Review findings</div><div style="font-size:.84rem;color:#52627a">Compare claim pairs, evidence excerpts, confidence, and severity rationale.</div></div>', unsafe_allow_html=True)
        st.button("Open results →", key="dashboard_go_results", use_container_width=True, on_click=_navigate_to, args=("Results",))
    with action3:
        st.markdown('<div class="insight-card"><div style="font-size:1.4rem">📑</div><div style="font-weight:800;color:#10264a;margin:.4rem 0">Export report</div><div style="font-size:.84rem;color:#52627a">Download your analysis as a formatted PDF, JSON, or Markdown report.</div></div>', unsafe_allow_html=True)
        st.button("Open reports →", key="dashboard_go_reports", use_container_width=True, on_click=_navigate_to, args=("Reports",))

    if reviewed_documents:
        st.markdown("### Documents in this session")
        st.caption("These are the PDF sources currently represented in the extracted pages.")
        doc_rows = []
        for name in reviewed_documents:
            pages_for_doc = [item for item in st.session_state.extracted_pages if item.get("document") == name]
            claims_for_doc = [claim for claim in claims if claim.document == name]
            doc_rows.append({"Document": name, "Pages processed": len(pages_for_doc), "Claims extracted": len(claims_for_doc)})
        st.dataframe(doc_rows, use_container_width=True, hide_index=True)
    else:
        st.info("No PDFs analyzed yet. Start with **Analyze documents** to populate your dashboard.")

    st.markdown("### How Verity AI works")
    w1, w2, w3, w4 = st.columns(4, gap="medium")
    for col, number, title, detail in [
        (w1, "01", "Upload", "Add related PDF files"),
        (w2, "02", "Extract", "Identify factual claims"),
        (w3, "03", "Verify", "Compare source evidence"),
        (w4, "04", "Export", "Share a review report"),
    ]:
        with col:
            st.markdown(
                f'<div style="background:#fff;border:1px solid #e4e9f2;border-radius:14px;padding:1rem;min-height:112px">'
                f'<div style="color:#3157d5;font-size:.76rem;font-weight:800;letter-spacing:.1em">{number}</div>'
                f'<div style="color:#17213d;font-weight:750;margin:.4rem 0">{title}</div>'
                f'<div style="color:#71809a;font-size:.82rem">{detail}</div></div>',
                unsafe_allow_html=True,
            )

if page == "Analyze Documents":
        st.markdown("<div class='page-eyebrow'>WORKSPACE / ANALYSIS</div><h1>Analyze documents</h1><p>Upload related PDFs to extract claims, compare statements, and verify potential conflicts.</p>", unsafe_allow_html=True)
        st.subheader("1. Add your documents")
        st.caption("Choose two or more PDFs that discuss the same subject. You can inspect the extracted text before continuing.")
        st.file_uploader(
            "Choose PDF files", type=["pdf"], accept_multiple_files=True,
            help="Select multiple PDFs at once. Text-based PDFs work best; scanned image-only PDFs may not contain readable text.",
            key="pdf_uploader", on_change=_save_uploaded_files,
        )
        uploaded_files = st.session_state.get("pdf_uploader") or st.session_state.saved_uploaded_files
        if uploaded_files:
            st.session_state.saved_uploaded_files = uploaded_files
        document_names = [file.name for file in (uploaded_files or [])]
        current_upload_signature = tuple(
            (file.name, file.size, getattr(file, "file_id", None))
            for file in (uploaded_files or [])
        )
        previous_upload_signature = st.session_state.upload_signature
        selection_changed = (
            previous_upload_signature is not None
            and previous_upload_signature != current_upload_signature
        )
        if selection_changed:
            st.session_state.extracted_pages = []
            st.session_state.extracted_claims = []
            reset_after_claims()
        st.session_state.upload_signature = current_upload_signature
        if document_names:
            st.success(f"{len(document_names)} PDF{'s' if len(document_names) != 1 else ''} ready: " + " · ".join(document_names))
        else:
            st.info("Add your PDFs above to get started.")

        if selection_changed:
            st.info("Your PDF selection changed, so previous results were cleared. Select **Analyze PDFs** when you are ready.")
        elif st.session_state.extracted_claims:
            st.success(f"{len(st.session_state.extracted_claims)} statements ready. Next, open **Review matches** above.")
        elif uploaded_files:
            st.info("Select **Analyze PDFs** to run the full review.")

        st.subheader("2. Analyze your PDFs")
        st.caption("One click reads the pages, finds factual statements, matches related claims, checks them, verifies findings, and prepares your report.")
        with st.expander("Advanced matching options", expanded=False):
            st.caption("The default settings work for most documents.")
            threshold = st.slider("Minimum similarity", 0.0, 1.0, SIMILARITY_THRESHOLD, 0.01,
                                  help="The normal matching threshold stays at the configured default. A separate bounded metadata fallback is also used.")
            top_k = st.number_input("Maximum matches per statement", 1, 20, 5)
        if st.button("Analyze PDFs", key="analyze_pdfs", type="primary", disabled=not uploaded_files):
            if len(uploaded_files) < 2:
                st.warning("Choose at least two PDFs so the app can compare their statements.")
            else:
                analyze_uploaded_documents(uploaded_files, document_names, threshold, int(top_k))

        claims = st.session_state.extracted_claims
        pages_processed = st.session_state.extracted_pages
        if st.session_state.extracted_pages:
            with st.expander(f"Review extracted text · {len(st.session_state.extracted_pages)} pages"):
                for page in st.session_state.extracted_pages:
                    st.markdown(f"**{page['document']} — page {page['page']}**")
                    st.text(page["text"] or "(No text on this page.)")
        if claims:
            c1, c2, c3 = st.columns(3)
            c1.metric("Claims extracted", len(claims))
            c2.metric("Documents with claims", len({claim.document for claim in claims}))
            c3.metric("Pages processed", len(pages_processed))
            with st.expander("View extracted claims and source evidence", expanded=False):
                st.dataframe(
                    [{"Claim ID": c.claim_id, "Document": c.document, "Page": c.page,
                      "Claim": c.claim, "Topic": c.topic, "Evidence": c.source_text}
                     for c in claims],
                    use_container_width=True, hide_index=True,
                )

if page == "Results":
        st.markdown("<div class='page-eyebrow'>WORKSPACE / REVIEW</div><h1>Analysis results</h1><p>Review evidence-backed findings and filter by classification, severity, or source document.</p>", unsafe_allow_html=True)
        st.subheader("4. Match statements across documents")
        st.caption("This step finds statements that may be about the same subject. A match is only a lead for review; it does not mean the statements conflict.")
        if not claims:
            st.info("First add PDFs and find statements in the **Documents** tab.")
        candidate_pairs = st.session_state.candidate_pairs
        if candidate_pairs:
            st.success(f"Found {len(candidate_pairs)} statement pair{'s' if len(candidate_pairs) != 1 else ''} worth reviewing.")
            for claim_a, claim_b in candidate_pairs:
                key = tuple(sorted((claim_a.claim_id, claim_b.claim_id)))
                score = st.session_state.candidate_pair_scores.get(key)
                method = st.session_state.candidate_pair_methods.get(key, "threshold")
                st.markdown(
                    f"- **{claim_a.claim_id}** ({claim_a.document}, p. {claim_a.page}) ↔ "
                    f"**{claim_b.claim_id}** ({claim_b.document}, p. {claim_b.page})"
                    + (f" — similarity {score:.3f}" if score is not None else "")
                    + f" — retrieval {method}"
                )
                st.caption(f"A: {claim_a.claim} | B: {claim_b.claim}")
        else:
            st.caption("No candidate relationships are available yet.")

        if candidate_pairs:
            st.info("Next, check the matched statements for conflicting details, then review the verification results below.")

        st.subheader("5. Initial AI assessment")
        st.caption("These are preliminary model labels. The verification stage below checks schedule context and can revise them; use the reviewed findings as the final result.")
        class_labels = {
            Classification.CONTRADICTION: "CONTRADICTION",
            Classification.CONSISTENT: "CONSISTENT",
            Classification.RELATED_BUT_NOT_CONTRADICTORY: "RELATED_BUT_NOT_CONTRADICTORY",
            Classification.INSUFFICIENT_EVIDENCE: "INSUFFICIENT_EVIDENCE",
        }
        initial_results = st.session_state.detection_results
        if initial_results:
            counts = Counter(result.classification for result in initial_results)
            metric_cols = st.columns(4)
            for column, label in zip(metric_cols, Classification):
                column.metric(class_labels[label], counts[label])
            for label in Classification:
                matching = [r for r in initial_results if r.classification == label]
                if matching:
                    with st.expander(f"{class_labels[label]} ({len(matching)})"):
                        for result in matching:
                            st.markdown(f"**{result.evidence_a.document}, page {result.evidence_a.page}:** {result.evidence_a.claim}")
                            st.caption(f"Evidence: {result.evidence_a.source_text}")
                            st.markdown(f"**{result.evidence_b.document}, page {result.evidence_b.page}:** {result.evidence_b.claim}")
                            st.caption(f"Evidence: {result.evidence_b.source_text}")
                            st.write(f"Reason: {result.reason} · Confidence: {result.confidence:.2f}")
        for claim_a, claim_b, error in st.session_state.detection_errors:
            st.error(f"Could not classify {claim_a.claim_id} ↔ {claim_b.claim_id}: {error}")

        st.subheader("6. Review and verify findings")
        st.caption("A second review checks the first classification against the evidence before severity is assigned.")
        final_results = st.session_state.analysis_results
        if final_results:
            final_counts = Counter(result.final_classification for result in final_results)
            severity_counts = Counter(result.severity for result in final_results)
            metric_data = [
                ("Total analyzed", len(final_results)),
                ("Contradictions", final_counts[Classification.CONTRADICTION]),
                ("Consistent", final_counts[Classification.CONSISTENT]),
                ("Related, not contradictory", final_counts[Classification.RELATED_BUT_NOT_CONTRADICTORY]),
                ("Insufficient evidence", final_counts[Classification.INSUFFICIENT_EVIDENCE]),
                ("High severity", severity_counts[Severity.HIGH]),
                ("Medium severity", severity_counts[Severity.MEDIUM]),
                ("Low severity", severity_counts[Severity.LOW]),
            ]
            for start in range(0, len(metric_data), 4):
                columns = st.columns(4)
                for column, (label, value) in zip(columns, metric_data[start:start + 4]):
                    column.metric(label, value)

            st.markdown("### Visual findings summary")
            summary_left, summary_right = st.columns([1.2, 1], gap="large")
            with summary_left:
                st.markdown("**Final classification distribution**")
                classification_chart = {
                    "Findings": {
                        "Contradiction": final_counts[Classification.CONTRADICTION],
                        "Consistent": final_counts[Classification.CONSISTENT],
                        "Related only": final_counts[Classification.RELATED_BUT_NOT_CONTRADICTORY],
                        "Insufficient evidence": final_counts[Classification.INSUFFICIENT_EVIDENCE],
                    }
                }
                st.bar_chart(classification_chart, y="Findings", height=260)
            with summary_right:
                st.markdown("**Severity breakdown**")
                total_severity = max(len(final_results), 1)
                for severity_level, display_name in [
                    (Severity.HIGH, "High"),
                    (Severity.MEDIUM, "Medium"),
                    (Severity.LOW, "Low"),
                ]:
                    amount = severity_counts[severity_level]
                    st.markdown(f"<div style='display:flex;justify-content:space-between;gap:1rem;margin:.75rem 0 .25rem;font-weight:650;color:#334155'><span>{display_name} severity</span><span>{amount} · {amount / total_severity:.0%}</span></div>", unsafe_allow_html=True)
                    st.progress(amount / total_severity)
                st.caption("Severity is shown as assigned by the existing analysis pipeline.")
        else:
            st.caption("Final verified results will appear here after analysis.")
        for a_id, b_id, error in st.session_state.analysis_errors:
            st.error(f"Could not verify {a_id} ↔ {b_id}: {error}")

        st.subheader("7. Your reviewed findings")
        if final_results:
            class_options = [label.value for label in Classification]
            severity_options = [item.value for item in Severity]
            result_documents = sorted({
                doc for result in final_results
                for doc in (result.evidence_a.document, result.evidence_b.document)
            })
            f1, f2, f3 = st.columns(3)
            chosen_classes = f1.multiselect("Filter by classification", class_options, default=class_options)
            chosen_severities = f2.multiselect("Filter by severity", severity_options, default=severity_options)
            chosen_documents = f3.multiselect("Filter by document", result_documents, default=result_documents)
            shown_results = [
                result for result in final_results
                if result.final_classification.value in chosen_classes
                and result.severity.value in chosen_severities
                and (
                    not chosen_documents
                    or result.evidence_a.document in chosen_documents
                    or result.evidence_b.document in chosen_documents
                )
            ]
            verification_names = {
                "same_entity": "Same entity", "same_event_or_topic": "Same topic/event",
                "same_context": "Same context", "dates_compatible": "Dates compatible",
                "times_compatible": "Times compatible", "numerical_values_compatible": "Numerical values compatible",
                "conditions_compatible": "Conditions compatible", "scope_compatible": "Scope compatible",
                "could_both_be_true": "Both statements can be true", "no_unsupported_inference": "No unsupported assumptions",
                "sufficient_evidence": "Evidence sufficient",
            }
            if not shown_results:
                st.info("No final results match these filters.")
            for index, result in enumerate(shown_results, 1):
                severity_name = str(result.severity.value).upper()
                severity_css = {
                    "HIGH": "severity-high",
                    "MEDIUM": "severity-medium",
                    "LOW": "severity-low",
                }.get(severity_name, "severity-unknown")
                classification_name = class_labels[result.final_classification]
                classification_css = (
                    "finding-contradiction"
                    if result.final_classification == Classification.CONTRADICTION
                    else "finding-consistent"
                    if result.final_classification == Classification.CONSISTENT
                    else "finding-neutral"
                )

                st.markdown(
                    f"""
                    <div class="finding-card">
                      <div class="finding-topline">
                        <span class="finding-number">FINDING {index:02d}</span>
                        <span class="severity-pill {severity_css}">{html_escape(severity_name)} SEVERITY</span>
                      </div>
                      <div class="finding-title">{html_escape(classification_name.replace('_', ' ').title())}</div>
                      <div class="finding-meta">Final confidence: {result.final_confidence:.0%}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                claim_col_a, claim_col_b = st.columns(2, gap="medium")
                with claim_col_a:
                    st.markdown(
                        f"""
                        <div class="claim-card claim-a">
                          <div class="claim-card-label">DOCUMENT 1 · PAGE {int(result.evidence_a.page)}</div>
                          <div class="claim-document">{html_escape(str(result.evidence_a.document))}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.write(result.claim_a)
                    st.caption(f"Source evidence: {result.evidence_a.source_text}")
                with claim_col_b:
                    st.markdown(
                        f"""
                        <div class="claim-card claim-b">
                          <div class="claim-card-label">DOCUMENT 2 · PAGE {int(result.evidence_b.page)}</div>
                          <div class="claim-document">{html_escape(str(result.evidence_b.document))}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.write(result.claim_b)
                    st.caption(f"Source evidence: {result.evidence_b.source_text}")

                with st.expander("Evidence review, reasoning & verification checks", expanded=False):
                    st.markdown("**Why this finding was classified this way**")
                    st.write(result.reflection_reasoning)
                    st.markdown("**Severity rationale**")
                    st.write(result.severity_reason)
                    st.markdown("**Reflection history**")
                    st.write(
                        f"Initial: {result.initial_classification.value} · "
                        f"Final: {result.final_classification.value} · "
                        f"Changed: {'Yes' if result.reflection_changed else 'No'}"
                    )
                    checks = result.verification_checks.model_dump()
                    st.markdown("**Verification checks**")
                    st.write(
                        " · ".join(
                            ("✓ " if value else "✗ ") + verification_names[name]
                            for name, value in checks.items()
                        )
                    )
                    if result.missing_evidence:
                        st.warning("Missing evidence: " + "; ".join(result.missing_evidence))

        else:
            st.caption("No verified results yet. Pairs with detection or reflection errors are listed above.")


if page == "Reports":
    st.markdown(
        "<div class='page-eyebrow'>WORKSPACE / EXPORT</div>"
        "<h1>Reports & exports</h1>"
        "<p>Understand your analysis results and download a shareable report.</p>",
        unsafe_allow_html=True,
    )

    report = st.session_state.report
    if not final_results or not report:
        st.info(
            "Your report will appear here after you analyze at least two PDF documents. "
            "Open **Analyze Documents**, upload your PDFs, and select **Analyze PDFs**."
        )
    else:
        summary = report.get("executive_summary", {})
        summary = summary if isinstance(summary, dict) else {}
        classification_counts = Counter(
            getattr(result.final_classification, "value", str(result.final_classification))
            for result in final_results
        )
        severity_counts = Counter(
            getattr(result.severity, "value", str(result.severity))
            for result in final_results
        )

        # Use the report's totals where available, and the verified results for
        # classification counts so the visible summary matches the findings.
        documents_count = summary.get(
            "total_documents_analyzed",
            len({claim.document for claim in claims}),
        )
        claims_count = summary.get("total_claims_extracted", len(claims))
        pairs_count = summary.get("total_candidate_relationships_analyzed", len(st.session_state.candidate_pairs))
        contradiction_count = classification_counts.get(Classification.CONTRADICTION.value, 0)
        consistent_count = classification_counts.get(Classification.CONSISTENT.value, 0)
        related_count = classification_counts.get(Classification.RELATED_BUT_NOT_CONTRADICTORY.value, 0)
        insufficient_count = classification_counts.get(Classification.INSUFFICIENT_EVIDENCE.value, 0)

        st.markdown("### Your analysis at a glance")
        st.success(
            f"Analysis complete. Verity AI reviewed **{documents_count} document(s)** "
            f"and checked **{len(final_results)} matched statement pair(s)**. "
            "Here is a plain-language summary of what it found."
        )

        metric_columns = st.columns(4)
        metric_columns[0].metric("Documents reviewed", documents_count)
        metric_columns[1].metric("Statements extracted", claims_count)
        metric_columns[2].metric("Contradictions found", contradiction_count)
        metric_columns[3].metric("Pairs reviewed", len(final_results))

        st.markdown("### What do these results mean?")
        explanation_columns = st.columns(2)
        with explanation_columns[0]:
            st.markdown(
                f"""
                <div class="insight-card">
                    <div style="font-weight:800;color:#9f1239;margin-bottom:.35rem">Contradictions · {contradiction_count}</div>
                    <div style="color:#334155">Statements that appear to disagree on an important detail. Review these findings first.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
                <div class="insight-card" style="margin-top:.8rem">
                    <div style="font-weight:800;color:#166534;margin-bottom:.35rem">Consistent statements · {consistent_count}</div>
                    <div style="color:#334155">The compared statements do not show a conflict based on the available evidence.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with explanation_columns[1]:
            st.markdown(
                f"""
                <div class="insight-card">
                    <div style="font-weight:800;color:#854d0e;margin-bottom:.35rem">Related, but not contradictory · {related_count}</div>
                    <div style="color:#334155">The statements discuss a related subject, but do not directly conflict.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
                <div class="insight-card" style="margin-top:.8rem">
                    <div style="font-weight:800;color:#475569;margin-bottom:.35rem">More evidence needed · {insufficient_count}</div>
                    <div style="color:#334155">The available documents do not provide enough information to make a reliable decision.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("### Findings that need attention")
        contradictions = [
            result for result in final_results
            if result.final_classification == Classification.CONTRADICTION
        ]
        if not contradictions:
            st.success("No verified contradictions were found in the analyzed statement pairs.")
        else:
            st.warning(
                f"Verity AI identified **{len(contradictions)} verified contradiction(s)**. "
                "Review the source statements and evidence below before drawing a conclusion."
            )
            for index, result in enumerate(contradictions, 1):
                severity = getattr(result.severity, "value", str(result.severity))
                severity_label = severity.replace("_", " ").title()
                evidence_a = result.evidence_a
                evidence_b = result.evidence_b
                with st.container(border=True):
                    st.markdown(f"**Finding {index}** · {severity_label} severity")
                    left, right = st.columns(2)
                    with left:
                        st.caption(f"DOCUMENT A · {evidence_a.document} · PAGE {evidence_a.page}")
                        st.markdown(f"> {result.claim_a}")
                        st.caption(f"Source: {evidence_a.source_text}")
                    with right:
                        st.caption(f"DOCUMENT B · {evidence_b.document} · PAGE {evidence_b.page}")
                        st.markdown(f"> {result.claim_b}")
                        st.caption(f"Source: {evidence_b.source_text}")
                    if result.reflection_reasoning:
                        st.markdown("**Why this was flagged**")
                        st.write(result.reflection_reasoning)
                    if result.severity_reason:
                        st.caption(f"Severity assessment: {result.severity_reason}")

        document_summary = report.get("document_summary", [])
        if document_summary:
            with st.expander("Documents included in this review", expanded=False):
                friendly_rows = []
                for item in document_summary:
                    if isinstance(item, dict):
                        friendly_rows.append({
                            str(key).replace("_", " ").strip().title(): value
                            for key, value in item.items()
                        })
                if friendly_rows:
                    st.dataframe(friendly_rows, use_container_width=True, hide_index=True)
                else:
                    st.write(document_summary)

        verification_summary = report.get("verification_summary", {})
        if verification_summary:
            with st.expander("How the findings were verified", expanded=False):
                if isinstance(verification_summary, dict):
                    st.markdown(
                        "Each matched pair was checked against evidence and context. "
                        "These checks help reduce incorrect contradiction labels."
                    )
                    friendly_verification = {
                        str(key).replace("_", " ").strip().title(): value
                        for key, value in verification_summary.items()
                    }
                    st.dataframe(
                        [{"Verification check": key, "Number of checks": value}
                         for key, value in friendly_verification.items()],
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.write(verification_summary)

        with st.expander("View technical details (JSON)", expanded=False):
            st.caption(
                "This structured data is intended for developers or users who want to inspect "
                "the report fields directly."
            )
            st.json(report)

        st.markdown("---")
        st.markdown("### Download your report")
        st.write(
            "Choose a format depending on how you want to use the results. "
            "PDF is suitable for sharing, JSON is useful for technical workflows, "
            "and Markdown is easy to edit."
        )
        json_text = generate_json_report(report)
        markdown_text = generate_markdown_report(report)
        try:
            pdf_bytes = _build_premium_pdf_report(report, final_results)
            st.download_button(
                "Download PDF report",
                pdf_bytes,
                "verity_ai_contradiction_report.pdf",
                "application/pdf",
                type="primary",
                use_container_width=True,
            )
        except ImportError:
            st.warning(
                "PDF export needs ReportLab. Install it in your active environment with: "
                "python -m pip install reportlab"
            )
        download_columns = st.columns(2)
        download_columns[0].download_button(
            "Download JSON report",
            json_text,
            "contradiction_report.json",
            "application/json",
            use_container_width=True,
        )
        download_columns[1].download_button(
            "Download Markdown report",
            markdown_text,
            "contradiction_report.md",
            "text/markdown",
            use_container_width=True,
        )

if page == "Evaluation":
    st.markdown("<div class='page-eyebrow'>WORKSPACE / QUALITY</div><h1>Evaluation & diagnostics</h1><p>Inspect recorded decisions and optionally run the project evaluation dataset.</p>", unsafe_allow_html=True)
    with st.expander("Developer tools · evaluation and diagnostics", expanded=False):
        st.subheader("Analysis log")
        if EVALUATION_LOG:
            initial_distribution = Counter(entry["initial_classification"] for entry in EVALUATION_LOG)
            final_distribution = Counter(entry["final_classification"] for entry in EVALUATION_LOG)
            change_count = sum(bool(entry["reflection_changed"]) for entry in EVALUATION_LOG)
            severity_distribution = Counter(entry["severity"] for entry in EVALUATION_LOG)
            log_cols = st.columns(3)
            log_cols[0].metric("Total analyses", len(EVALUATION_LOG))
            log_cols[1].metric("Reflection changes", change_count)
            log_cols[2].metric("Unchanged decisions", len(EVALUATION_LOG) - change_count)
            st.markdown("**Classification and severity distributions**")
            st.write("Initial classifications")
            st.json(dict(initial_distribution))
            st.write("Final classifications")
            st.json(dict(final_distribution))
            st.write("Severity")
            st.json(dict(severity_distribution))
        else:
            st.caption("No analyses have been recorded in this app session yet.")

        st.subheader("Run the project evaluation")
        st.caption(
            "This optional developer check runs the saved evaluation cases through Ollama and the existing embedding/retrieval pipeline. It can take several minutes and does not run unless you select the button."
        )
        if st.button("Run evaluation dataset"):
            st.session_state.evaluation_run = None
            st.session_state.evaluation_error = None
            try:
                check_ollama_available()
                with st.spinner("Running the evaluation cases through the real pipeline. This may take several minutes..."):
                    evaluation = evaluate_manifest()
                    paths = write_evaluation_outputs(evaluation)
                st.session_state.evaluation_run = evaluation
                st.session_state.evaluation_paths = {key: str(value) for key, value in paths.items()}
            except Exception as error:
                st.session_state.evaluation_error = str(error)

        if st.session_state.evaluation_error:
            st.error(f"Evaluation could not run: {st.session_state.evaluation_error}")
        elif st.session_state.evaluation_run:
            evaluation = st.session_state.evaluation_run
            metrics = evaluation["metrics"]
            st.caption(f"Measured dataset: {evaluation['dataset_size']} cases · Ollama model: {evaluation['model']}")
            evaluation_metrics = [
                ("Cases", metrics["dataset_size"]),
                ("Accuracy", f"{metrics['accuracy']:.3f}"),
                ("Macro precision", f"{metrics['macro_precision']:.3f}"),
                ("Macro recall", f"{metrics['macro_recall']:.3f}"),
                ("Macro F1", f"{metrics['macro_f1']:.3f}"),
                ("Severity accuracy", f"{metrics['severity_accuracy']:.3f}"),
                ("Reflection change rate", f"{metrics['reflection_change_rate']:.3f}"),
            ]
            for start in range(0, len(evaluation_metrics), 4):
                columns = st.columns(4)
                for column, (label, value) in zip(columns, evaluation_metrics[start:start + 4]):
                    column.metric(label, value)
            st.dataframe(
                [{
                    "Case": item["case_id"],
                    "Expected": item["expected_classification"],
                    "Predicted": item["predicted_classification"] or "NO RESULT",
                    "Accepted": item["classification_correct"],
                    "Severity expected": item["expected_severity"],
                    "Severity predicted": item["predicted_severity"] or "NO RESULT",
                } for item in evaluation["results"]],
                use_container_width=True,
                hide_index=True,
            )
            st.caption("Detailed results are saved under outputs/ as JSON and Markdown files.")








# Verity AI visual refresh: consistent product-style interface (presentation only).
# This layer intentionally leaves the extraction, retrieval, detection and reporting logic unchanged.
st.markdown(r"""
<style>
:root {
  --va-ink:#17243b; --va-muted:#66758c; --va-line:#e5eaf2;
  --va-bg:#f5f7fb; --va-card:#ffffff; --va-primary:#2563eb;
  --va-primary-soft:#edf4ff; --va-shadow:0 8px 28px rgba(24,45,80,.06);
}
[data-testid="stAppViewContainer"], [data-testid="stMain"], .main {
  background:var(--va-bg)!important;
}
.block-container { max-width:1320px!important; padding-top:1.55rem!important; padding-bottom:3rem!important; }
[data-testid="stHeader"] { background:rgba(245,247,251,.88)!important; }
[data-testid="stMain"] h1 { color:var(--va-ink)!important; font-size:2.15rem!important; font-weight:800!important; letter-spacing:-.045em!important; line-height:1.18!important; }
[data-testid="stMain"] h2 { color:var(--va-ink)!important; font-size:1.48rem!important; font-weight:760!important; letter-spacing:-.025em!important; }
[data-testid="stMain"] h3 { color:var(--va-ink)!important; font-size:1.12rem!important; font-weight:740!important; }
[data-testid="stMain"] p, [data-testid="stMain"] li { color:#46556c!important; font-size:.96rem!important; line-height:1.62!important; }
[data-testid="stCaptionContainer"] p { color:var(--va-muted)!important; font-size:.84rem!important; }
.page-eyebrow,.section-kicker { color:#2563eb!important; font-size:.7rem!important; letter-spacing:.14em!important; font-weight:850!important; }
hr { border-color:var(--va-line)!important; }

/* Sidebar / product navigation */
[data-testid="stSidebar"] { background:#101d33!important; border-right:1px solid #24334d!important; }
[data-testid="stSidebar"] > div { background:#101d33!important; }
[data-testid="stSidebar"] * { color:#edf3ff!important; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color:#9eacc2!important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#d8e2f2!important; }
[data-testid="stSidebar"] hr { border-color:#2a3b57!important; }
.brand-mark { width:42px!important;height:42px!important;border-radius:13px!important;background:linear-gradient(140deg,#60a5fa,#2563eb)!important;box-shadow:0 8px 20px #0003!important; }
.brand-name { color:#fff!important;font-size:1.08rem!important;font-weight:850!important; }
.brand-sub { color:#aab9d0!important;font-size:.72rem!important; }
[data-testid="stSidebar"] div[role="radiogroup"] { gap:.32rem!important; }
[data-testid="stSidebar"] div[role="radiogroup"] label { padding:.62rem .72rem!important;border-radius:10px!important;border:1px solid transparent!important;transition:all .15s ease; }
[data-testid="stSidebar"] div[role="radiogroup"] label:hover { background:#1b2c49!important;border-color:#30496d!important; }
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) { background:#2458b8!important;border-color:#4e83e8!important;box-shadow:0 5px 16px #07152c66!important; }
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) * { color:#fff!important;-webkit-text-fill-color:#fff!important; }
[data-testid="stSidebar"] label,[data-testid="stSidebar"] label * { font-size:.9rem!important;font-weight:650!important; }
.privacy-note { background:#172640!important;border:1px solid #2a3e5d!important;border-radius:12px!important;color:#aebdd2!important;padding:12px!important; }
.privacy-note span { color:#f1f6ff!important; }

/* Hero and information cards */
.dashboard-hero { background:linear-gradient(112deg,#102746 0%,#174a83 62%,#2563eb 100%)!important;border:1px solid #3569a8!important;border-radius:20px!important;padding:2rem 2.1rem!important;box-shadow:0 14px 35px rgba(21,62,115,.15)!important; }
.dashboard-hero h1 { color:#fff!important;font-size:2.45rem!important; }
.dashboard-hero p { color:#e2edff!important;max-width:720px!important;font-size:1.02rem!important; }
.hero-label { background:#ffffff1c!important;border:1px solid #ffffff45!important;color:#fff!important; }
.insight-card,.finding-card { background:var(--va-card)!important;border:1px solid var(--va-line)!important;border-radius:15px!important;box-shadow:var(--va-shadow)!important; }
.insight-card { padding:1.05rem 1.1rem!important; }
.finding-card { padding:1rem 1.1rem!important; }
.finding-title,.finding-meta,.finding-number { color:var(--va-ink)!important; }
.claim-a { background:#eff6ff!important;border:1px solid #cfe0ff!important; }
.claim-b { background:#f5f3ff!important;border:1px solid #ded7ff!important; }
.claim-document { color:#1d2b45!important; }

/* Metrics, inputs, tables and actions */
[data-testid="stMetric"] { background:#fff!important;border:1px solid var(--va-line)!important;border-radius:14px!important;padding:.9rem 1rem!important;box-shadow:var(--va-shadow)!important; }
[data-testid="stMetricLabel"] p { color:#6b7890!important;font-size:.78rem!important;font-weight:700!important; }
[data-testid="stMetricValue"] { color:var(--va-ink)!important;font-size:1.9rem!important;font-weight:820!important; }
[data-testid="stFileUploaderDropzone"] { background:#fff!important;border:1.5px dashed #9bb8e8!important;border-radius:15px!important;padding:1rem!important; }
[data-testid="stFileUploaderDropzone"] * { color:#30415c!important; }
[data-testid="stFileUploaderDropzone"] button { background:#edf4ff!important;border:1px solid #d1e1ff!important;color:#1d4ed8!important;border-radius:9px!important; }
[data-testid="stButton"] button,[data-testid="stDownloadButton"] button { border-radius:10px!important;min-height:2.65rem!important;font-size:.9rem!important;font-weight:720!important;border:1px solid #d7dfeb!important;transition:all .16s ease!important; }
[data-testid="stBaseButton-primary"] { background:#2563eb!important;border-color:#2563eb!important;color:#fff!important; }
[data-testid="stBaseButton-primary"] * { color:#fff!important; }
[data-testid="stButton"] button:hover,[data-testid="stDownloadButton"] button:hover { border-color:#2563eb!important;transform:translateY(-1px);box-shadow:0 5px 14px #2563eb20!important; }
[data-testid="stExpander"] { background:#fff!important;border:1px solid var(--va-line)!important;border-radius:12px!important;overflow:hidden; }
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary * { color:var(--va-ink)!important;font-size:.91rem!important;font-weight:700!important; }
[data-testid="stDataFrame"] { border:1px solid var(--va-line)!important;border-radius:12px!important;overflow:hidden; }
[data-testid="stAlert"] { border-radius:11px!important; }
[data-testid="stTextInput"] input,[data-testid="stTextArea"] textarea,[data-testid="stNumberInput"] input { border-radius:9px!important; }
.severity-pill { border-radius:999px!important;padding:.25rem .65rem!important; }
@media(max-width:760px) {
  .block-container { padding-left:1rem!important;padding-right:1rem!important; }
  [data-testid="stMain"] h1 { font-size:1.8rem!important; }
  .dashboard-hero { padding:1.35rem!important; }
  .dashboard-hero h1 { font-size:2rem!important; }
}
</style>
""", unsafe_allow_html=True)


# Final Verity AI product styling: a single coherent light workspace with navy navigation.
st.markdown(r"""
<style>
:root {
  --verity-bg:#f4f7fb; --verity-card:#ffffff; --verity-ink:#17243b;
  --verity-muted:#607089; --verity-line:#e1e8f2; --verity-blue:#2563eb;
}
[data-testid="stAppViewContainer"], [data-testid="stMain"], .main {
  background:var(--verity-bg)!important; color:var(--verity-ink)!important;
}
[data-testid="stHeader"] { background:rgba(244,247,251,.96)!important; }
.block-container { max-width:1280px!important; padding-top:1.35rem!important; padding-bottom:2.5rem!important; }
[data-testid="stMain"] h1,[data-testid="stMain"] h2,[data-testid="stMain"] h3,
[data-testid="stMain"] h4 { color:var(--verity-ink)!important; }
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] li,
[data-testid="stMain"] [data-testid="stCaptionContainer"] p,
[data-testid="stMain"] [data-testid="stText"] {
  color:#46556c!important; -webkit-text-fill-color:#46556c!important;
}
[data-testid="stMain"] [data-testid="stCaptionContainer"] p { color:#65748b!important; }
[data-testid="stSidebar"],[data-testid="stSidebar"] > div {
  background:#111f35!important; border-right:1px solid #263750!important;
}
[data-testid="stSidebar"] * { color:#edf3ff!important; -webkit-text-fill-color:#edf3ff!important; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color:#aebdd2!important; }
[data-testid="stSidebar"] div[role="radiogroup"] label { border-radius:10px!important; }
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
  background:#2458b8!important; border:1px solid #4e83e8!important;
}
.brand-name { color:#fff!important; }
.brand-sub { color:#b8c7dc!important; }

/* Compact, purposeful dashboard header */
.dashboard-hero {
  padding:1.55rem 1.8rem!important; margin-bottom:1.25rem!important;
  border-radius:18px!important; min-height:0!important;
  background:linear-gradient(112deg,#102746 0%,#174a83 62%,#2563eb 100%)!important;
  box-shadow:0 12px 28px rgba(21,62,115,.13)!important;
}
.dashboard-hero h1 { color:#fff!important; font-size:2.15rem!important; line-height:1.18!important; margin:.55rem 0!important; }
.dashboard-hero p { color:#e7efff!important; font-size:.98rem!important; max-width:760px!important; line-height:1.6!important; }
.hero-label { color:#fff!important; }

/* Visible metrics and cards — never white text on white surfaces */
[data-testid="stMetric"] {
  background:#fff!important; border:1px solid var(--verity-line)!important;
  border-radius:14px!important; padding:.85rem 1rem!important;
  box-shadow:0 5px 18px rgba(23,36,59,.045)!important;
}
[data-testid="stMetricLabel"],[data-testid="stMetricLabel"] *,
[data-testid="stMetricValue"],[data-testid="stMetricValue"] *,
[data-testid="stMetricDelta"],[data-testid="stMetricDelta"] * {
  color:var(--verity-ink)!important; -webkit-text-fill-color:var(--verity-ink)!important;
}
[data-testid="stMetricLabel"] p { color:#65748b!important; font-size:.82rem!important; font-weight:700!important; }
[data-testid="stMetricValue"] { font-size:1.9rem!important; font-weight:820!important; }
.insight-card,.finding-card {
  background:#fff!important; color:var(--verity-ink)!important;
  border:1px solid var(--verity-line)!important; border-radius:14px!important;
  box-shadow:0 5px 18px rgba(23,36,59,.045)!important;
}
.insight-card * { color:var(--verity-ink)!important; -webkit-text-fill-color:var(--verity-ink)!important; }
.finding-card * { color:var(--verity-ink)!important; -webkit-text-fill-color:var(--verity-ink)!important; }
.claim-a { background:#eff6ff!important; border-color:#cfe0ff!important; }
.claim-b { background:#f5f3ff!important; border-color:#ded7ff!important; }
.claim-document,.claim-card-label { color:#263b5b!important; -webkit-text-fill-color:#263b5b!important; }
[data-testid="stFileUploaderDropzone"] { background:#fff!important; border:1.5px dashed #9bb8e8!important; border-radius:14px!important; }
[data-testid="stFileUploaderDropzone"] * { color:#30415c!important; -webkit-text-fill-color:#30415c!important; }
[data-testid="stButton"] button,[data-testid="stDownloadButton"] button {
  border-radius:10px!important; min-height:2.65rem!important; font-weight:700!important;
}
[data-testid="stBaseButton-primary"] { background:#2563eb!important; border-color:#2563eb!important; color:#fff!important; }
[data-testid="stBaseButton-primary"] * { color:#fff!important; -webkit-text-fill-color:#fff!important; }
[data-testid="stExpander"],[data-testid="stDataFrame"] {
  background:#fff!important; border:1px solid var(--verity-line)!important; border-radius:12px!important;
}
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary * {
  color:var(--verity-ink)!important; -webkit-text-fill-color:var(--verity-ink)!important;
}
.severity-high { color:#9f1239!important; background:#ffe4e8!important; }
.severity-medium { color:#854d0e!important; background:#fff4cc!important; }
.severity-low { color:#166534!important; background:#dcfce7!important; }
@media(max-width:760px) {
  .block-container { padding-left:1rem!important; padding-right:1rem!important; }
  .dashboard-hero { padding:1.2rem!important; }
  .dashboard-hero h1 { font-size:1.8rem!important; }
}
</style>
""", unsafe_allow_html=True)


# Final contrast and title correction: intentionally last so earlier theme rules cannot override it.
st.markdown(r"""
<style>
/* Sidebar: readable inactive and active navigation labels */
[data-testid="stSidebar"] { background:#111f35!important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] label *,
[data-testid="stSidebar"] [role="radiogroup"] label,
[data-testid="stSidebar"] [role="radiogroup"] label * {
  color:#eaf1fb!important; -webkit-text-fill-color:#eaf1fb!important; opacity:1!important;
}
[data-testid="stSidebar"] [role="radiogroup"] label:not(:has(input:checked)) {
  background:transparent!important; border:1px solid transparent!important;
}
[data-testid="stSidebar"] [role="radiogroup"] label:not(:has(input:checked)):hover {
  background:#1b2c49!important; border-color:#30496d!important;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked),
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * {
  background:#2458b8!important; color:#fff!important; -webkit-text-fill-color:#fff!important;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { border:1px solid #4e83e8!important; }
.brand-name { color:#fff!important; -webkit-text-fill-color:#fff!important; }
.brand-sub { color:#c4d2e5!important; -webkit-text-fill-color:#c4d2e5!important; }

/* Hero: white, high-contrast copy on the blue gradient */
.dashboard-hero {
  background:linear-gradient(112deg,#102746 0%,#174a83 62%,#2563eb 100%)!important;
  border:1px solid #3569a8!important; border-radius:20px!important;
  padding:1.8rem 2rem!important; box-shadow:0 14px 35px rgba(21,62,115,.15)!important;
}
.dashboard-hero h1, .dashboard-hero h1 *,
.dashboard-hero p, .dashboard-hero p *,
.dashboard-hero .hero-label {
  color:#fff!important; -webkit-text-fill-color:#fff!important;
}
.dashboard-hero h1 { font-size:2.25rem!important; line-height:1.2!important; font-weight:800!important; }
.dashboard-hero p { color:#e7efff!important; -webkit-text-fill-color:#e7efff!important; max-width:800px!important; line-height:1.65!important; }
.dashboard-hero .hero-label { background:#ffffff20!important; border:1px solid #ffffff55!important; }

/* Keep all dashboard cards legible */
.insight-card, .finding-card { background:#fff!important; color:#17243b!important; }
.insight-card *, .finding-card * { color:#17243b!important; -webkit-text-fill-color:#17243b!important; }
.insight-card div:last-child { color:#52627a!important; -webkit-text-fill-color:#52627a!important; }
[data-testid="stMetricLabel"] p { color:#65748b!important; -webkit-text-fill-color:#65748b!important; }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * { color:#17243b!important; -webkit-text-fill-color:#17243b!important; }
</style>
""", unsafe_allow_html=True)


# FINAL ACCESSIBILITY OVERRIDE — keep this block at the very end of the file.
# It intentionally overrides earlier theme rules that were reducing contrast.
st.markdown(r"""
<style>
/* Hero copy: enforce strong white contrast on the blue gradient. */
.stApp [data-testid="stMain"] .dashboard-hero,
.stApp [data-testid="stMain"] .dashboard-hero * {
    color: #ffffff !important;
}
.stApp [data-testid="stMain"] .dashboard-hero p,
.stApp [data-testid="stMain"] .dashboard-hero p *,
.stApp [data-testid="stMain"] .dashboard-hero .hero-description {
    color: #f1f6ff !important;
    -webkit-text-fill-color: #f1f6ff !important;
    opacity: 1 !important;
    font-weight: 500 !important;
}
.stApp [data-testid="stMain"] .dashboard-hero h1,
.stApp [data-testid="stMain"] .dashboard-hero h1 *,
.stApp [data-testid="stMain"] .dashboard-hero .hero-label {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    opacity: 1 !important;
}

/* Sidebar navigation: force inactive and active labels to remain readable. */
.stApp section[data-testid="stSidebar"] [data-testid="stRadio"] label,
.stApp section[data-testid="stSidebar"] [data-testid="stRadio"] label *,
.stApp section[data-testid="stSidebar"] [role="radiogroup"] label,
.stApp section[data-testid="stSidebar"] [role="radiogroup"] label *,
.stApp section[data-testid="stSidebar"] label[data-baseweb="radio"],
.stApp section[data-testid="stSidebar"] label[data-baseweb="radio"] * {
    color: #f4f7ff !important;
    -webkit-text-fill-color: #f4f7ff !important;
    opacity: 1 !important;
    font-weight: 600 !important;
}
.stApp section[data-testid="stSidebar"] [role="radiogroup"] label:not(:has(input:checked)) {
    background: transparent !important;
}
.stApp section[data-testid="stSidebar"] [role="radiogroup"] label:not(:has(input:checked)):hover {
    background: #1b3456 !important;
}
.stApp section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: #2458b8 !important;
    border: 1px solid #6b9df0 !important;
}
.stApp section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) *,
.stApp section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}
.stApp section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
.stApp section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #c5d3e8 !important;
    -webkit-text-fill-color: #c5d3e8 !important;
    opacity: 1 !important;
}
</style>
""", unsafe_allow_html=True)
