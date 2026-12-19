from pathlib import Path
from textwrap import wrap
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from pypdf import PdfReader

root = Path(__file__).resolve().parent
for folder in ("data/policies", "data/expenses", "output", "src"):
    (root / folder).mkdir(parents=True, exist_ok=True)

policies = {
    "Employee_Handbook": [
        "PRB-01 | Probation lasts six months from the joining date."],
    "Leave_Policy": [
        "LEV-01 | Employees receive 24 annual leave days per calendar year.",
        "LEV-02 | Employees receive 12 sick leave days per calendar year.",
        "LEV-03 | Employees may carry forward up to 10 unused annual leave days."],
    "WFH_Policy": [
        "WFH-01 | After probation, employees may work from home two days per week.",
        "WFH-02 | During probation, working from home requires HR approval."],
    "Travel_Policy": [
        "TRV-01 | International travel during probation requires prior written HR approval for reimbursement.",
        "TRV-02 | Submit travel expense claims within 30 days after the trip ends."],
    "Insurance_Policy": [
        "INS-01 | Family medical coverage is INR 500,000 per year.",
        "INS-02 | Parents can be added for an extra premium."]
}

def make(folder, name, rows):
    path = root / "data" / folder / (name + ".pdf")
    pdf = Canvas(str(path), pagesize=A4)
    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(48, 780, name.replace("_", " "))
    pdf.setFont("Helvetica", 11)
    pdf.drawString(48, 750, "Contoso Enterprises | Synthetic training data")
    y = 700
    for row in rows:
        for line in wrap(row, width=78):
            pdf.drawString(48, y, line)
            y -= 18
        y -= 14
    pdf.save()
    doc = PdfReader(path)
    text = " ".join(doc.pages[0].extract_text().split())
    assert len(doc.pages) == 1 and all(row in text for row in rows)
    print("PASS", path.name)

for name, rows in policies.items():
    make("policies", name, rows)

make("expenses", "Expense_Invoice", [
    "Vendor: Cedar Hotel", "Bill to: Contoso Enterprises",
    "Invoice number: INV-101", "Invoice date: 2026-06-12",
    "Room charge: INR 6,000", "Tax: INR 600", "Total due: INR 6,600"])
make("expenses", "Reimbursement_Form", [
    "Claim ID: CLM-101", "Employee ID: DEMO-007",
    "Trip type: International", "Employment status: On probation",
    "Trip end date: 2026-06-12", "Submission date: 2026-06-22",
    "Invoice number: INV-101", "Amount claimed: INR 6,600",
    "Prior written HR approval: Not provided"])