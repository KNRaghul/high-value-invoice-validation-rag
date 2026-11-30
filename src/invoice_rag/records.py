"""One structured record per receipt, its text serialisation and its content hash."""

import hashlib
from typing import Any, Self

from pydantic import BaseModel, ConfigDict

from invoice_rag.parsing import clean_ocr, parse_date, parse_total


class Record(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    vendor: str
    date: str | None  # ISO YYYY-MM-DD, None if unparseable
    raw_date: str
    address: str | None
    total: float | None
    raw_total: str
    currency: str = "MYR"
    line_items: list[str] = []  # SROIE has no line-item labels
    ocr_text: str
    source_file: str
    split: str

    @classmethod
    def from_raw(cls, row: dict[str, Any], currency: str = "MYR") -> Self:
        """Build from one line of data/raw/sroie.jsonl: {key, split, entities, words}."""
        ent = row["entities"]
        raw_date = (ent.get("date") or "").strip()
        raw_total = (ent.get("total") or "").strip()
        return cls(
            id=row["key"],
            vendor=ent["company"].strip(),
            date=parse_date(raw_date),
            raw_date=raw_date,
            address=(ent.get("address") or "").strip() or None,
            total=parse_total(raw_total),
            raw_total=raw_total,
            currency=currency,
            ocr_text=clean_ocr(row["words"]),
            source_file=f"{row['key']}.jpg",
            split=row["split"],
        )

    def serialise(self) -> str:
        """Header of normalised fields, then the cleaned OCR body. This is what gets embedded."""
        total = f"{self.currency} {self.total:.2f}" if self.total is not None else "unknown"
        header = " | ".join(
            [
                f"Vendor: {self.vendor}",
                f"Date: {self.date or 'unknown'}",
                f"Total: {total}",
                f"Address: {self.address or 'unknown'}",
            ]
        )
        return f"{header}\n{self.ocr_text}"

    def content_hash(self) -> str:
        return hashlib.sha256(self.serialise().encode()).hexdigest()
