"""Recreate the six controlled, synthetic text-PDF evaluation cases."""

import json
import os
from pathlib import Path

import fitz


ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "evaluation"
FONT_CANDIDATES = [
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "arial.ttf",
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
    Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
]
CASES = [
    {
        "case_id": "time_contradiction", "category": "contradiction",
        "documents": [
            ("time_contradiction_a.pdf", "According to the examination notice, the examination will begin at 10:00 AM on 15 October 2026."),
            ("time_contradiction_b.pdf", "The examination scheduled for 15 October 2026 will begin at 11:00 AM."),
        ],
        "expected_classification": "CONTRADICTION", "acceptable_classifications": ["CONTRADICTION"],
        "expected_severity": "HIGH", "acceptable_severities": ["HIGH"],
    },
    {
        "case_id": "consistent_time", "category": "consistent",
        "documents": [
            ("consistent_time_a.pdf", "The examination will begin at 10:00 AM on 15 October 2026."),
            ("consistent_time_b.pdf", "The examination starts at 10:00 AM on 15 October 2026."),
        ],
        "expected_classification": "CONSISTENT", "acceptable_classifications": ["CONSISTENT"],
        "expected_severity": "NONE", "acceptable_severities": ["NONE"],
    },
    {
        "case_id": "related_arrival_time", "category": "related",
        "documents": [
            ("related_arrival_a.pdf", "The examination will begin at 10:00 AM."),
            ("related_arrival_b.pdf", "Students should arrive at the examination center by 9:30 AM."),
        ],
        "expected_classification": "RELATED_BUT_NOT_CONTRADICTORY", "acceptable_classifications": ["RELATED_BUT_NOT_CONTRADICTORY"],
        "expected_severity": "NONE", "acceptable_severities": ["NONE"],
    },
    {
        "case_id": "fee_contradiction", "category": "contradiction",
        "documents": [
            ("fee_contradiction_a.pdf", "The examination fee is ₹500."),
            ("fee_contradiction_b.pdf", "The examination fee is ₹750."),
        ],
        "expected_classification": "CONTRADICTION", "acceptable_classifications": ["CONTRADICTION"],
        "expected_severity": "HIGH", "acceptable_severities": ["HIGH", "MEDIUM"],
    },
    {
        "case_id": "different_application_conditions", "category": "insufficient_evidence",
        "documents": [
            ("different_conditions_a.pdf", "Applications close on 15 October 2026."),
            ("different_conditions_b.pdf", "Late applications may be accepted until 20 October 2026 with department approval."),
        ],
        "expected_classification": "INSUFFICIENT_EVIDENCE",
        "acceptable_classifications": ["RELATED_BUT_NOT_CONTRADICTORY", "INSUFFICIENT_EVIDENCE"],
        "expected_severity": "NONE", "acceptable_severities": ["NONE"],
    },
    {
        "case_id": "insufficient_changed_deadline", "category": "insufficient_evidence",
        "documents": [
            ("insufficient_deadline_a.pdf", "The application deadline has been changed."),
            ("insufficient_deadline_b.pdf", "The updated schedule will be announced later."),
        ],
        "expected_classification": "INSUFFICIENT_EVIDENCE",
        "acceptable_classifications": ["INSUFFICIENT_EVIDENCE", "CONSISTENT", "RELATED_BUT_NOT_CONTRADICTORY"],
        "expected_severity": "NONE", "acceptable_severities": ["NONE"],
    },
]


def main() -> None:
    for category in ("contradiction", "consistent", "related", "insufficient_evidence"):
        (DATASET / category).mkdir(parents=True, exist_ok=True)
    manifest_cases = []
    for source in CASES:
        case = {key: value for key, value in source.items() if key != "documents"}
        case_documents = []
        for filename, text in source["documents"]:
            relative_path = Path(source["category"]) / filename
            destination = DATASET / relative_path
            pdf = fitz.open()
            page = pdf.new_page()
            if "₹" in text:
                font_file = next((font for font in FONT_CANDIDATES if font.is_file()), None)
                if font_file is None:
                    raise RuntimeError("A Unicode TrueType font is required to generate the rupee-sign PDF.")
                page.insert_text(
                    (72, 90), text, fontname="Arial",
                    fontfile=str(font_file), fontsize=12,
                )
                pdf.subset_fonts()
            else:
                page.insert_text((72, 90), text, fontname="helv", fontsize=12)
            pdf.save(destination)
            pdf.close()
            case_documents.append({"filename": filename, "path": relative_path.as_posix()})
        case["documents"] = case_documents
        manifest_cases.append(case)
    manifest = {
        "dataset_name": "Synthetic contradiction evaluation set",
        "cases": manifest_cases,
    }
    (DATASET / "evaluation_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Created {len(manifest_cases)} cases and {sum(len(c['documents']) for c in manifest_cases)} PDFs.")


if __name__ == "__main__":
    main()
