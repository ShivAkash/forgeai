# Unseen-input admissions corpus synthesis prompt

Create a fictional university admissions FAQ for an unseen-input generalization
check. Include separate general admissions, international applicant, and
financial-aid documents. State exact deadlines, required materials, language-test
scores, and fee facts consistently:

- Fall applications are due February 1; spring applications are due October 1.
- Applicants submit an application, school transcripts, and one recommendation.
- International applicants submit proof of English proficiency; the stated
  minimum IELTS score is 6.5.
- The application fee is $60; need-based aid forms are due March 1.

Leave housing guarantees and scholarship award amounts unspecified so the
groundability guard must not pretend to know them. This is intentionally a third
domain, unlike the HR and ship-spares demos. The local deterministic script
`scripts/synthesize_phase8_demos.py` regenerates the fixtures.
