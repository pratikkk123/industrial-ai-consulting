import unittest
from io import BytesIO

from PIL import Image, ImageDraw, ImageFont

from main import extract_fields, run_self_test, select_primary_invoice, validate, classify_page, extract_key_value_pairs, protect_identifier_semantics, read_image_text, extract_image_document_content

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


    def test_supports_different_supplier_label_conventions(self):
        examples = [
            ("ACME COMPONENTS PRIVATE LIMITED\nVendor Name: ACME COMPONENTS PRIVATE LIMITED\nVAT No: 27ABCDE1234F1Z5\nCommercial Invoice No: AC-7781\nInvoice Date: 12/11/2026\nNet Amount: 2500.00\nVAT Amount: 450.00\nAmount Due: 2950.00",
             "ACME COMPONENTS PRIVATE LIMITED", "AC-7781", "2950.00"),
            ("NORTHSTAR INDUSTRIALS LTD\nSeller: NORTHSTAR INDUSTRIALS LTD\nGSTIN: 29AACCF0683K1ZD\nBill No: NS/2026/91\nBill Date: 2026-11-12\nSub Total: 5000.00\nIGST: 900.00\nTotal Payable: 5900.00",
             "NORTHSTAR INDUSTRIALS LTD", "NS/2026/91", "5900.00"),
        ]
        for text, supplier, invoice_no, total in examples:
            with self.subTest(supplier=supplier):
                fields = extract_fields(text)
                self.assertEqual(fields["supplier_name"], supplier)
                self.assertEqual(fields["invoice_number"], invoice_no)
                self.assertEqual(fields["total_amount"], total)
                self.assertTrue(fields["supplier_gstin"])
                self.assertTrue(fields["tax_amount"])


    def test_separates_booking_reference_from_purchase_order(self):
        text = """BIGTREE ENTERTAINMENT PVT LTD
Invoice Number : TIN262777167254
Date of issue : Thu, 12 Nov, 2026
Booking ID : 0059C5-041CD2
Customer GSTIN : -
Customer Name : customer@example.com
Customer Email : customer@example.com
"""
        fields = extract_fields(text)
        self.assertEqual(fields["invoice_number"], "TIN262777167254")
        self.assertEqual(fields["invoice_date"], "Thu, 12 Nov, 2026")
        self.assertEqual(fields["booking_reference"], "0059C5-041CD2")
        self.assertIsNone(fields["po_number"])
        self.assertIsNone(fields["customer_gstin"])
        self.assertEqual(fields["customer_email"], "customer@example.com")

    def test_ai_identifier_safeguards_prevent_booking_id_and_buyer_gstin_misassignment(self):
        source = """Invoice Number :
TIN262777167254
Booking ID :
0059C5-041CD2
Customer GSTIN :
-
"""
        ai = {
            "invoice_number": "TIN262777167254",
            "po_number": "0059C5-041CD2",
            "booking_reference": "0059C5-041CD2",
            "supplier_gstin": "WRONGCUSTOMERGST",
            "customer_gstin": "-",
        }
        rules = {"invoice_number": "TIN262777167254", "po_number": None,
                 "booking_reference": None, "customer_gstin": None,
                 "supplier_gstin": "27AABCB3428P1ZF"}
        result = protect_identifier_semantics(ai, source, rules)
        self.assertIsNone(result["po_number"])
        self.assertEqual(result["booking_reference"], "0059C5-041CD2")
        self.assertEqual(result["supplier_gstin"], "27AABCB3428P1ZF")
        self.assertIsNone(result["customer_gstin"])


    def test_page_classifier_penalizes_transport_and_fee_documents(self):
        goods = classify_page("Tax Invoice\nSold By: ACME\nGSTIN: 27ABCDE1234F1Z5\nItem Description Qty HSN\nTaxable Value\nGrand Total")
        fee = classify_page("Tax Invoice\nCredit Card Fee\nGrand Total")
        transport = classify_page("Bill of Supply\nTransportation Bill\nConsignment Note")
        self.assertGreater(goods["score"], fee["score"])
        self.assertGreater(goods["score"], transport["score"])

    def test_key_value_extraction_deduplicates_repeated_labels_and_values(self):
        pairs = extract_key_value_pairs(["SAC: 998599", "SAC: 998599", "Phone: xxxxxxxxxx", "Phone: xxxxxxxxxx"], 5)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[0]["label"], "SAC")

    def test_reads_photo_upload_and_extracts_page_details(self):
        image = Image.new("RGB", (1800, 800), "white")
        draw = ImageDraw.Draw(image)
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 42)
        except OSError:
            font = ImageFont.load_default()
        lines = [
            "NORTHSTAR INDUSTRIALS LTD",
            "TAX INVOICE",
            "Invoice Number: PHOTO-2026-01",
            "Invoice Date: 27-12-2026",
            "Grand Total: 2950.00",
        ]
        for index, line in enumerate(lines):
            draw.text((70, 70 + index * 120), line, fill="black", font=font)
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        text, png_bytes = read_image_text(buffer.getvalue())
        self.assertTrue(png_bytes.startswith(bytes([137, 80, 78, 71])))
        self.assertIn("NORTHSTAR", text.upper())
        self.assertIn("PHOTO-2026-01", text)
        content = extract_image_document_content(text)
        self.assertEqual(content["pages"][0]["page_number"], 1)
        self.assertTrue(content["key_value_pairs"])

    def test_missing_required_fields_are_reported(self):
        fields = extract_fields("SAMPLE INDUSTRIES PRIVATE LIMITED\nSubtotal: 100.00")
        result = validate(fields)
        self.assertFalse(result["is_valid"])
        self.assertIn("invoice_number", result["missing_fields"])


if __name__ == "__main__":
    unittest.main()
