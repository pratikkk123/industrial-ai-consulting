import unittest

from main import extract_fields, run_self_test, select_primary_invoice, validate

# Regression coverage: multi-page PDFs must not mix invoice metadata. Updated after parser regex correction.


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

    def test_selects_product_invoice_page_in_multi_document_pdf(self):
        text = """--- PAGE 1 ---
Tax Invoice
Sold By: Flipkart Internet Private Limited
GSTIN - 29AACCF0683K1ZD
Invoice Number MXAAL27003366602
Invoice Date:
08-07-2026
Grand Total
₹ 424.00
Offer Handling Fee
--- PAGE 4 ---
Tax Invoice
Sold By: INTERNATIONAL VALUE RETAIL PRIVATE LIMITED
GSTIN - 19AADCI0964K2Z9
Invoice Number # LBAAANB270008741
Invoice Date:
08-07-2026
Grand Total
₹ 220.00
Protect Promise Fee
--- PAGE 5 ---
Tax Invoice
Sold By: INTERNATIONAL VALUE RETAIL PRIVATE LIMITED
GSTIN - 19AADCI0964K2Z9
Invoice Number # LIAGZSD270000120
Invoice Date:
08-07-2026
Total items: 1
Product
HSN/SAC: 85171300
Apple iPhone 17 (Black,
256 GB)
Warranty: Apple One Year
IGST
1
82325.00
-8000.00
62987.29
11337.71
74325.00
Grand Total
₹ 74325.00
"""
        selected, page, scores = select_primary_invoice(text)
        fields = extract_fields(selected)
        self.assertEqual(page, 3)
        self.assertEqual(fields["supplier_name"], "INTERNATIONAL VALUE RETAIL PRIVATE LIMITED")
        self.assertEqual(fields["supplier_gstin"], "19AADCI0964K2Z9")
        self.assertEqual(fields["invoice_number"], "LIAGZSD270000120")
        self.assertEqual(fields["invoice_date"], "08-07-2026")
        self.assertEqual(fields["subtotal"], "62987.29")
        self.assertEqual(fields["tax_amount"], "11337.71")
        self.assertEqual(fields["total_amount"], "74325.00")
        self.assertEqual(fields["gross_amount"], "82325.00")
        self.assertEqual(fields["discount_amount"], "-8000.00")
        self.assertEqual(fields["product_description"], "Apple iPhone 17 (Black, 256 GB)")
        self.assertEqual(fields["quantity"], "1")

    def test_missing_required_fields_are_reported(self):
        fields = extract_fields("SAMPLE INDUSTRIES PRIVATE LIMITED\nSubtotal: 100.00")
        result = validate(fields)
        self.assertFalse(result["is_valid"])
        self.assertIn("invoice_number", result["missing_fields"])


if __name__ == "__main__":
    unittest.main()
