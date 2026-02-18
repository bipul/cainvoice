import pytesseract
from PIL import Image
import re
import json
from typing import List, Dict, Optional
from decimal import Decimal, InvalidOperation

from dateutil import parser as dateparser
from pydantic import BaseModel, Field, ValidationError

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from dotenv import load_dotenv
import os


load_dotenv()

openai_api_key = os.getenv("OPENAI_API_KEY");




# ----------------------------
# 1) SCHEMA (extend as needed)
# ----------------------------
class LineItem(BaseModel):
    name: str
    hsn: Optional[str] = None
    quantity: Optional[str] = None   # keep as string to preserve units like "6.82 UNITS"
    rate: Optional[Decimal] = None
    taxable_amount: Optional[Decimal] = None
    gst_rate: Optional[Decimal] = None
    gst_amount: Optional[Decimal] = None


class Invoice(BaseModel):
    invoice_number: Optional[str] = None
    invoice_date: Optional[str] = None  # normalize later
    buyer_name: Optional[str] = None
    buyer_gstin: Optional[str] = None
    place_of_supply: Optional[str] = None

    line_items: List[LineItem] = Field(default_factory=list)

    shipping_charges: Optional[Decimal] = None
    total_tax: Optional[Decimal] = None
    round_off: Optional[Decimal] = None
    final_total: Optional[Decimal] = None


# ----------------------------
# 2) NORMALIZATION HELPERS
# ----------------------------
def to_decimal(v) -> Optional[Decimal]:
    if v is None:
        return None
    if isinstance(v, (int, float, Decimal)):
        return Decimal(str(v))
    s = str(v).strip()
    if not s:
        return None
    # remove currency symbols, commas
    s = re.sub(r"[₹$,]", "", s)
    # keep leading sign and digits/dot only
    s = re.sub(r"[^0-9.\-+]", "", s)
    try:
        return Decimal(s)
    except InvalidOperation:
        return None

def extract_text_from_file(file_path: str):
    """Extract text from image file path"""
    try:
        image = Image.open(file_path)
        gray_image = image.convert("L")


        extracted_text = pytesseract.image_to_string(gray_image).strip()

        print("Extracted Text:")
        print(extracted_text)

        return extracted_text
    except Exception as e:
        print(f"Error extracting text: {str(e)}")
        raise e

def normalize_date(date_str: Optional[str]) -> Optional[str]:
    if not date_str:
        return None
    try:
        # returns ISO date
        dt = dateparser.parse(date_str, dayfirst=True, fuzzy=True)
        return dt.date().isoformat()
    except Exception:
        return date_str  # leave as-is if parsing fails


def post_process(inv: Invoice) -> Invoice:
    inv.invoice_date = normalize_date(inv.invoice_date)

    inv.shipping_charges = to_decimal(inv.shipping_charges)
    inv.total_tax = to_decimal(inv.total_tax)
    inv.round_off = to_decimal(inv.round_off)
    inv.final_total = to_decimal(inv.final_total)

    for li in inv.line_items:
        li.rate = to_decimal(li.rate)
        li.taxable_amount = to_decimal(li.taxable_amount)
        li.gst_rate = to_decimal(li.gst_rate)
        li.gst_amount = to_decimal(li.gst_amount)

    # Optional: sanity recompute total_tax if missing but gst_amount present
    if inv.total_tax is None and inv.line_items:
        s = sum((li.gst_amount or Decimal("0")) for li in inv.line_items)
        inv.total_tax = s if s != 0 else None

    return inv


# ----------------------------
# 3) SPLIT MULTI-INVOICE TEXT (heuristic + optional)
# ----------------------------
def split_invoices(text: str) -> List[str]:
    """
    Heuristic: split on occurrences of 'Invoice No' / 'Tax Invoice' / 'Invoice Number'
    Works for many OCR dumps; for tougher cases use an LLM splitter.
    """
    t = re.sub(r"\s+", " ", text).strip()
    # markers commonly found in invoices
    markers = r"(?=(Tax\s+Invoice|Invoice\s+No\.?|Invoice\s+Number))"
    parts = re.split(markers, t, flags=re.IGNORECASE)
    # re.split keeps delimiters; rebuild chunks
    chunks = []
    buf = ""
    for p in parts:
        if not p:
            continue
        if re.match(r"^(Tax\s+Invoice|Invoice\s+No\.?|Invoice\s+Number)$", p, flags=re.IGNORECASE):
            if buf.strip():
                chunks.append(buf.strip())
            buf = p
        else:
            buf += " " + p
    if buf.strip():
        chunks.append(buf.strip())
    # if splitter failed and produced 1 chunk, just return original
    return chunks if chunks else [t]


# ----------------------------
# 4) LLM EXTRACTOR (robust JSON)
# ----------------------------
SYSTEM = """You are an expert invoice data extractor.
Extract ONLY the fields in the given JSON schema. If a field is not present, use null.
Rules:
- Return valid JSON only (no markdown, no commentary).
- Numbers must be plain (no commas, no currency symbols).
- gst_rate is TOTAL GST percent for the line (e.g., 5 for 2.5+2.5).
- gst_amount is TOTAL GST amount for the line (CGST+SGST or IGST).
- shipping_charges: include only if clearly present.
- round_off can be negative.
Schema:
{
  "invoice_number": string|null,
  "invoice_date": string|null,
  "buyer_name": string|null,
  "buyer_gstin": string|null,
  "place_of_supply": string|null,
  "line_items": [
    {
      "name": string,
      "hsn": string|null,
      "quantity": string|null,
      "rate": number|null,
      "taxable_amount": number|null,
      "gst_rate": number|null,
      "gst_amount": number|null
    }
  ],
  "shipping_charges": number|null,
  "total_tax": number|null,
  "round_off": number|null,
  "final_total": number|null
}
"""

def extract_one_invoice(llm: ChatOpenAI, invoice_text: str, max_attempts: int = 3) -> Invoice:
    last_err = None

    for attempt in range(1, max_attempts + 1):
        # Add a repair hint on retries
        repair_hint = ""
        if attempt > 1 and last_err:
            repair_hint = f"\n\nPrevious error: {last_err}\nFix the JSON to match the schema exactly."

        msgs = [
            SystemMessage(content=SYSTEM),
            HumanMessage(content=f"INVOICE TEXT:\n{invoice_text}{repair_hint}")
        ]

        content = llm.invoke(msgs).content

        # Strict JSON parse
        try:
            # Handle different possible formats safely
            if isinstance(content, list):
                # Extract text parts if returned as list
                content = "".join(
                    part["text"] if isinstance(part, dict) and "text" in part else str(part)
                    for part in content
                )

            if not isinstance(content, (str, bytes, bytearray)):
                raise ValueError(f"Unexpected response type: {type(content)}")
            data = json.loads(content)

        except json.JSONDecodeError as e:
            last_err = f"Invalid JSON: {e}"
            continue

        # Schema validate
        try:
            inv = Invoice.model_validate(data)
            return post_process(inv)
        except ValidationError as e:
            last_err = f"Schema validation error: {e}"
            continue

    raise RuntimeError(f"Failed to extract invoice after {max_attempts} attempts. Last error: {last_err}")


def extract_invoices(text: str, model: str = "gpt-4o") -> List[Invoice]:
    """
    Use an OpenAI model ID (e.g. gpt-4o, gpt-4o-mini, gpt-4-turbo).
    """
    llm = ChatOpenAI(
        model=model,
        temperature=0,
        openai_api_key=openai_api_key,
        max_tokens=2048,
    )

    chunks = split_invoices(text)
    results = []
    for chunk in chunks:
        results.append(extract_one_invoice(llm, chunk))
    return results


# ----------------------------
# 5) EXAMPLE USAGE
# ----------------------------
if __name__ == "__main__":
    
    image_path = './grnmaster_new_28346_0_page-0001.jpg'
    image_path = './pk.jpeg'
    raw_text = extract_text_from_file(image_path)
    print(raw_text);

    invoices = extract_invoices(raw_text, model="gpt-4o")
    # For lower cost, use gpt-4o-mini
    # invoices = extract_invoices(raw_text, model="gpt-4o-mini")

    print(json.dumps([inv.model_dump() for inv in invoices], indent=2, default=str))
