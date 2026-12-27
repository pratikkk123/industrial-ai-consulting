import unittest

from main import extract_fields, run_self_test, validate


class InvoiceExtractionTests(unittest.TestCase):
    def setUp(self):
        self.invoice = """SAMPLE INDUSTRIES PRIVATE LIMITED
GSTIN: 27ABCDE1234F1Z5
TAX INVOICE
Invoice No: TEST-2026-001
Invoice Date: 27-12-2026
PO Number: PO-7788
Subtotal: 10000.00
CGST @ 9%: 900.00
SGST @ 9%: 900.00
Grand Total: 11800.00
Currency: INR
"""

    def test_extracts_expected_invoice_fields_and_combines_gst(self):
        fields = extract_fields(self.invoice)
        self.assertEqual(fields["supplier_name"], "SAMPLE INDUSTRIES PRIVATE LIMITED")
        self.assertEqual(fields["supplier_gstin"], "27ABCDE1234F1Z5")
        self.assertEqual(fields["invoice_number"], "TEST-2026-001")
        self.assertEqual(fields["invoice_date"], "27-12-2026")
        self.assertEqual(fields["po_number"], "PO-7788")
        self.assertEqual(fields["subtotal"], "10000.00")
        self.assertEqual(fields["tax_amount"], "1800.00")
        self.assertEqual(fields["total_amount"], "11800.00")
        self.assertEqual(fields["currency"], "INR")
        self.assertTrue(validate(fields)["is_valid"])

    def test_explicit_total_tax_takes_precedence(self):
        text = self.invoice + "Total Tax: 1800.00\n"
        fields = extract_fields(text)
        self.assertEqual(fields["tax_amount"], "1800.00")

    def test_missing_required_fields_are_reported(self):
        fields = extract_fields("SAMPLE INDUSTRIES PRIVATE LIMITED\nSubtotal: 100.00")
        result = validate(fields)
        self.assertFalse(result["is_valid"])
        self.assertIn("invoice_number", result["missing_fields"])


if __name__ == "__main__":
    unittest.main()
