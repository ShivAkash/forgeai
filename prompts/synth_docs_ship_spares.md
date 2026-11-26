# Ship-spares demo corpus synthesis prompt

Create a fictional marine-parts procurement corpus with a CSV catalogue of at
least 500 rows and two supplier policy PDFs. Use stable SKUs, plain descriptions,
numeric USD prices, integer stock counts, and supplier names.

Keep the two supplier policies consistent with these facts:

- Standard orders take 5 business days after order acceptance.
- Backordered items take 15 to 20 business days after a confirmed restock date.
- Expedited service is available only after supplier confirmation; no universal
  same-day promise is made.
- Quotes remain valid for 30 calendar days and payment is due net 30.
- Freight is charged per shipment. The buyer is responsible for customs fees on
  international orders.
- New, unused items may be returned within 15 days of delivery; the supplier
  warranty lasts 12 months after delivery and excludes misuse.

Do not invent compatibility, guaranteed stock, or a same-day delivery promise.
The local deterministic script `scripts/synthesize_phase8_demos.py` regenerates
the committed catalogue and policy PDFs.
