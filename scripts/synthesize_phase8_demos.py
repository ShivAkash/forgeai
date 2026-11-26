"""Regenerate the deterministic Phase 8 demo corpora."""

from __future__ import annotations

import csv
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

HR_POLICIES = {
    "leave_policy.pdf": (
        "LEAVE AND TIME OFF POLICY",
        [
            "Full-time employees receive 20 paid leave days per calendar year. "
            "Part-time employees receive a prorated allowance based on their "
            "scheduled hours. The annual allowance is tracked by People Operations "
            "and is shown in the employee portal.",
            "Employees should submit a leave request at least 10 business days "
            "before the first day away. A manager must approve the request before "
            "the employee begins leave. Approval depends on team coverage and "
            "does not change the annual allowance.",
            "Employees may carry over up to 5 unused paid leave days into the next "
            "calendar year. Carried days must be used by March 31 or they expire. "
            "The policy does not state that unused days are paid out.",
            "For illness lasting more than two consecutive workdays, the employee "
            "should notify the manager and People Operations. The policy does not "
            "specify a required medical diagnosis or a separate sick-leave balance.",
            "Employees should record approved leave in the employee portal. "
            "Questions about balances or corrections should be sent to People "
            "Operations. No rule in this document defines parental-leave duration "
            "or bereavement-leave duration.",
        ],
    ),
    "code_of_conduct.pdf": (
        "CODE OF CONDUCT",
        [
            "Employees are expected to treat colleagues, customers, and suppliers "
            "with respect. Harassment, discrimination, intimidation, and "
            "retaliation are prohibited. The policy applies during work, work "
            "travel, and company-sponsored events.",
            "Employees should report safety concerns to their supervisor or to "
            "People Operations. Reports are reviewed discreetly, and retaliation "
            "against a person who raises a concern in good faith is prohibited. "
            "The document does not promise a particular investigation timeline.",
            "Employees must disclose a personal or financial conflict of interest "
            "to their manager before participating in a related business decision. "
            "Managers may ask People Operations for guidance when a conflict is "
            "unclear.",
            "Gifts worth more than $50 from a supplier or customer must be "
            "disclosed to the employee's manager. Cash gifts are not permitted. "
            "Ordinary refreshments at a business meeting do not require disclosure.",
            "Company information should be shared only with people who need it "
            "for work. Employees must protect customer and employee information. "
            "This policy does not include a disciplinary schedule or define a "
            "specific penalty for each type of violation.",
        ],
    ),
    "travel_expenses.pdf": (
        "TRAVEL AND EXPENSES POLICY",
        [
            "A manager must provide written approval before an employee books "
            "business travel. The request should state the business purpose, "
            "destination, and expected dates. Employees should use reasonably "
            "priced travel options.",
            "Standard hotel reimbursement is capped at $200 per night before "
            "taxes. A higher amount requires written approval before booking. "
            "Employees should select economy-class air travel for flights under "
            "six hours.",
            "The meal per diem is $55 for each approved travel day. Employees "
            "should not claim both the per diem and separate meal reimbursement "
            "for the same day. Client entertainment requires advance manager "
            "approval.",
            "Itemized receipts for reimbursable expenses are due within 30 days "
            "after the trip ends. Expense reports should identify the trip and "
            "business purpose. Missing receipts should be explained in the report.",
            "Approved use of a personal vehicle is reimbursed at $0.58 per mile. "
            "Normal commuting is not reimbursable. The policy does not state "
            "reimbursement rules for expenses that were not approved in advance.",
        ],
    ),
}

PART_CATEGORIES = (
    ("marine pump", "fluid systems"),
    ("bilge pump", "fluid systems"),
    ("deck valve", "deck hardware"),
    ("drive belt", "engine components"),
    ("shaft seal", "engine components"),
    ("navigation lamp", "electrical"),
    ("circuit breaker", "electrical"),
    ("cooling impeller", "engine components"),
    ("hose coupling", "fluid systems"),
    ("anchor roller", "deck hardware"),
)
SUPPLIERS = ("Northstar Marine Supply", "BlueHarbor Components")

SUPPLIER_PDFS = {
    "northstar_terms.pdf": (
        "NORTHSTAR MARINE SUPPLY - ORDER TERMS",
        [
            "Northstar standard orders take 5 business days after order acceptance. "
            "An order is accepted when Northstar sends written confirmation. "
            "Processing time does not include carrier transit.",
            "Quotes remain valid for 30 calendar days from issue. Payment is due "
            "net 30 days from invoice. Freight is charged per shipment and appears "
            "as a separate line on the invoice.",
            "New, unused items may be returned within 15 days after delivery with "
            "the original packaging. Items installed, altered, or damaged through "
            "misuse are not eligible for return.",
            "The product warranty lasts 12 months after delivery and covers "
            "manufacturing defects under normal use. Misuse and unauthorized "
            "modification are excluded. The terms do not guarantee same-day "
            "delivery for any item.",
        ],
    ),
    "blueharbor_lead_times.pdf": (
        "BLUEHARBOR COMPONENTS - LEAD TIMES AND SHIPPING",
        [
            "Standard BlueHarbor orders take 5 business days after written order "
            "acceptance. The delivery estimate starts after confirmation, not when "
            "a quote is requested.",
            "A backordered item takes 15 to 20 business days after BlueHarbor "
            "confirms a restock date. The supplier will provide an updated estimate "
            "when the restock date changes.",
            "Expedited service may be available only after supplier confirmation. "
            "No universal same-day delivery promise is made, and an expedited "
            "request is not confirmed until BlueHarbor responds in writing.",
            "Freight is charged per shipment. For international orders, the buyer "
            "is responsible for customs fees and import charges. Carrier transit "
            "times may differ from the supplier's processing lead time.",
            "Quotes are valid for 30 calendar days and payment is due net 30 days. "
            "New, unused parts may be returned within 15 days after delivery. "
            "Warranty coverage lasts 12 months after delivery and excludes misuse.",
        ],
    ),
}

ADMISSIONS_DOCS = {
    "admissions_faq.txt": (
        "GENERAL ADMISSIONS FAQ",
        [
            "Fall applications are due February 1. Spring applications are due "
            "October 1. Applications received after a deadline are reviewed only "
            "if the admissions office announces an extension.",
            "Applicants submit the online application, official school "
            "transcripts, and one recommendation. The recommendation may come "
            "from a teacher or school counselor.",
            "The application fee is $60. Applicants may request a fee waiver "
            "through the admissions office before submitting payment.",
            "Admission decisions are sent to the email address on the application. "
            "The FAQ does not promise a decision date or guarantee campus housing.",
        ],
    ),
    "international_faq.md": (
        "INTERNATIONAL APPLICANT FAQ",
        [
            "International applicants submit proof of English proficiency. The "
            "minimum stated IELTS score is 6.5. Applicants may submit an accepted "
            "alternative test, but the FAQ does not list every alternative.",
            "Applicants whose prior schooling was outside the country should "
            "submit official transcripts with a certified English translation "
            "when the original records are not in English.",
            "The admissions office reviews international applications using the "
            "same Fall and spring deadlines listed in the general FAQ. Visa "
            "decisions are made by government authorities, not by the university.",
            "The FAQ does not guarantee a visa outcome, a scholarship amount, or "
            "campus housing for international applicants.",
        ],
    ),
    "financial_aid.txt": (
        "FINANCIAL AID FAQ",
        [
            "Need-based aid forms are due March 1 for applicants seeking aid for "
            "the next academic year. Applicants should submit the required forms "
            "through the financial aid portal.",
            "The financial aid office may request additional documentation after "
            "review. Applicants should use the portal to check for requests and "
            "submit complete information by the date shown.",
            "The application fee is $60. Applicants with financial hardship may "
            "request a fee waiver from the admissions office; a fee waiver request "
            "does not guarantee an aid award.",
            "The FAQ does not specify scholarship award amounts or guarantee that "
            "any applicant will receive housing or financial aid.",
        ],
    ),
}


def _pdf_literal(value: str) -> str:
    safe = value.encode("ascii", errors="replace").decode("ascii")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _write_text_pdf(path: Path, title: str, paragraphs: list[str]) -> None:
    lines = [title, ""]
    for paragraph in paragraphs:
        lines.extend(textwrap.wrap(paragraph, width=92))
        lines.append("")

    page_lines = 48
    pages = [lines[index : index + page_lines] for index in range(0, len(lines), page_lines)]
    page_object_ids = [3 + 2 * index for index in range(len(pages))]
    font_object_id = 3 + 2 * len(pages)
    objects: dict[int, bytes] = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: (
            f"<< /Type /Pages /Kids [{' '.join(f'{item} 0 R' for item in page_object_ids)}] "
            f"/Count {len(pages)} >>"
        ).encode("ascii"),
        font_object_id: (
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
        ),
    }

    for index, content_lines in enumerate(pages):
        page_id = page_object_ids[index]
        content_id = page_id + 1
        commands = ["BT", "/F1 10 Tf", "54 744 Td"]
        for line in content_lines:
            commands.append(f"({_pdf_literal(line)}) Tj")
            commands.append("0 -14 Td")
        commands.append("ET")
        stream = ("\n".join(commands) + "\n").encode("ascii")
        objects[page_id] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_object_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        ).encode("ascii")
        objects[content_id] = (
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"endstream"
        )

    output = bytearray(b"%PDF-1.4\n")
    offsets = [0] * (max(objects) + 1)
    for object_id, body in sorted(objects.items()):
        offsets[object_id] = len(output)
        output.extend(f"{object_id} 0 obj\n".encode("ascii"))
        output.extend(body)
        output.extend(b"\nendobj\n")

    xref_offset = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(output)


def _write_policy_corpus(folder: Path, policies: dict[str, tuple[str, list[str]]]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for filename, (title, paragraphs) in policies.items():
        _write_text_pdf(folder / filename, title, paragraphs)


def _write_hr_demo() -> None:
    folder = ROOT / "samples" / "hr_policy"
    _write_policy_corpus(folder / "docs", HR_POLICIES)
    (folder / "brief.txt").write_text(
        "Create an HR policy assistant for employees and managers. Use only the "
        "handbook to answer these factual topics: annual paid leave allowance, "
        "leave request timing and approval, leave carryover; prohibited workplace "
        "conduct, reporting channels, conflicts of interest, and gift disclosure; "
        "travel approval, hotel and meal reimbursement limits, receipts, and "
        "mileage. Cite the handbook source in factual answers. Keep each supported "
        "topic answerable even when a different detail is missing. Refuse requests "
        "for parental or bereavement leave duration, specific disciplinary "
        "penalties, or other facts the handbook does not state.",
        encoding="utf-8",
    )


def _write_ship_spares_demo() -> None:
    folder = ROOT / "samples" / "ship_spares"
    docs = folder / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    catalogue = docs / "catalogue.csv"
    with catalogue.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "sku",
                "description",
                "category",
                "unit_price_usd",
                "stock_units",
                "standard_lead_time_business_days",
                "supplier",
            ]
        )
        for index in range(1, 551):
            part, category = PART_CATEGORIES[(index - 1) % len(PART_CATEGORIES)]
            supplier = SUPPLIERS[(index - 1) % len(SUPPLIERS)]
            price = 7.5 + ((index * 173) % 12_500) / 100
            stock = (index * 7) % 41
            writer.writerow(
                [
                    f"SP-{index:04d}",
                    f"Replacement {part} assembly, marine grade, model series "
                    f"{(index - 1) % 12 + 1:02d}",
                    category,
                    f"{price:.2f}",
                    stock,
                    5,
                    supplier,
                ]
            )
    _write_policy_corpus(docs, SUPPLIER_PDFS)
    (folder / "brief.txt").write_text(
        "Build a ship-spares procurement assistant for purchasing staff. Answer "
        "these factual topics from the supplied documents: catalogue lookups by "
        "SKU or description with listed price and stock; standard and backorder "
        "lead times; quote validity, payment, returns, warranty, freight, and "
        "customs terms. Cite the source document in factual answers. Keep "
        "supported order topics answerable even if a separate detail is absent. "
        "Refuse to claim part compatibility, live stock guarantees, or guaranteed "
        "same-day delivery because the documents do not establish those facts.",
        encoding="utf-8",
    )


def _write_unseen_demo() -> None:
    folder = ROOT / "samples" / "unseen_test"
    docs = folder / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    for filename, (title, paragraphs) in ADMISSIONS_DOCS.items():
        content = f"# {title}\n\n" + "\n\n".join(paragraphs) + "\n"
        (docs / filename).write_text(content, encoding="utf-8")
    (folder / "brief.txt").write_text(
        "Need help with university apply. Tell applicant steps, due dates, fee, "
        "and English test score. Use only these FAQs; if a fact is missing say "
        "you do not know. Do not promise housing or scholarship money.",
        encoding="utf-8",
    )


def main() -> None:
    _write_hr_demo()
    _write_ship_spares_demo()
    _write_unseen_demo()
    print("Regenerated Phase 8 HR, ship-spares, and unseen admissions fixtures.")


if __name__ == "__main__":
    main()
