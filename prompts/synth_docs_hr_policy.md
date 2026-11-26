# HR policy demo corpus synthesis prompt

Create a small, fictional employee handbook for a general U.S. company. Keep the
following facts exact and consistent across the three source PDFs:

- Leave: full-time employees receive 20 paid leave days per calendar year;
  requests should be submitted 10 business days before leave and need manager
  approval before the absence; up to 5 unused days carry over until March 31.
  The handbook does not specify parental or bereavement leave duration.
- Code of conduct: report safety concerns to a supervisor or People Operations;
  harassment and retaliation are prohibited; gifts worth more than $50 must be
  disclosed; employees must disclose conflicts of interest.
- Travel and expenses: written manager approval is required before booking;
  standard hotel reimbursement is capped at $200 per night; the meal per diem is
  $55 per travel day; itemized receipts are due within 30 days; approved personal
  vehicle mileage is reimbursed at $0.58 per mile.

Write clear policy prose with headings and no legal claims. Preserve deliberate
gaps: do not invent parental-leave duration, bereavement-leave duration, or a
disciplinary schedule. The local deterministic script
`scripts/synthesize_phase8_demos.py` regenerates the committed fixtures from
these seed facts.
