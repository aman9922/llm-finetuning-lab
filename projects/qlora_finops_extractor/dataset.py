"""Synthetic FinOps email -> structured-JSON dataset for QLoRA instruction tuning.

Each example is an Alpaca-style record with ``instruction`` / ``input`` /
``output`` keys, where ``output`` is a JSON string with the schema:

    {issue_type, entity, amount_discrepancy, currency, department}

Kept dependency-free so it loads and is testable without the ML stack.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Mapping

REQUIRED_OUTPUT_KEYS = (
    "issue_type",
    "entity",
    "amount_discrepancy",
    "currency",
    "department",
)

INSTRUCTION = (
    "Extract the following fields from the FinOps email as JSON: issue_type, "
    "entity, amount_discrepancy, currency, department."
)


def _ex(email: str, out: Mapping[str, object]) -> dict:
    return {
        "instruction": INSTRUCTION,
        "input": email.strip(),
        "output": json.dumps(out),
    }


_RAW: List[dict] = [
    _ex(
        "Hi team, the intercompany reconciliation between Acme US and Acme UK shows "
        "a variance of 12,500 USD that hasn't cleared this month. Please investigate.",
        {"issue_type": "intercompany_variance", "entity": "Acme US / Acme UK",
         "amount_discrepancy": 12500, "currency": "USD", "department": "Accounting"},
    ),
    _ex(
        "We under-accrued the Q3 marketing expense for Northwind GmbH by about 8,200 EUR. "
        "Treasury needs the adjusting entry before close.",
        {"issue_type": "accrual_error", "entity": "Northwind GmbH",
         "amount_discrepancy": 8200, "currency": "EUR", "department": "Treasury"},
    ),
    _ex(
        "The engineering cloud budget for Globex was overrun by 45,000 USD last quarter. "
        "FinOps flagged it for review.",
        {"issue_type": "budget_overrun", "entity": "Globex",
         "amount_discrepancy": 45000, "currency": "USD", "department": "Engineering"},
    ),
    _ex(
        "Vendor Initech appears to have been paid twice for invoice INV-8841, a duplicate "
        "payment of 3,400 GBP. AP should claw it back.",
        {"issue_type": "duplicate_payment", "entity": "Initech",
         "amount_discrepancy": 3400, "currency": "GBP", "department": "Accounts Payable"},
    ),
    _ex(
        "Please write off the uncollectible receivable from Soylent Corp totaling "
        "9,750 USD; it has aged past 360 days.",
        {"issue_type": "write_off", "entity": "Soylent Corp",
         "amount_discrepancy": 9750, "currency": "USD", "department": "Accounting"},
    ),
    _ex(
        "FX revaluation on the JPY-denominated payable to Hooli Japan produced a 6,300 USD "
        "variance this period.",
        {"issue_type": "fx_variance", "entity": "Hooli Japan",
         "amount_discrepancy": 6300, "currency": "USD", "department": "Treasury"},
    ),
    _ex(
        "There is a tax discrepancy: VAT filed for Stark Industries EU was short by "
        "4,100 EUR versus the ledger.",
        {"issue_type": "tax_discrepancy", "entity": "Stark Industries EU",
         "amount_discrepancy": 4100, "currency": "EUR", "department": "Tax"},
    ),
    _ex(
        "Intercompany loan interest between Wayne US and Wayne Canada is off by 2,250 CAD. "
        "Need reconciliation.",
        {"issue_type": "intercompany_variance", "entity": "Wayne US / Wayne Canada",
         "amount_discrepancy": 2250, "currency": "CAD", "department": "Accounting"},
    ),
    _ex(
        "We over-accrued bonus expense for Umbrella Corp by 15,000 USD; reverse the excess.",
        {"issue_type": "accrual_error", "entity": "Umbrella Corp",
         "amount_discrepancy": 15000, "currency": "USD", "department": "Accounting"},
    ),
    _ex(
        "The SaaS tooling budget for Cyberdyne sales team was exceeded by 7,800 USD in May.",
        {"issue_type": "budget_overrun", "entity": "Cyberdyne",
         "amount_discrepancy": 7800, "currency": "USD", "department": "Sales"},
    ),
    _ex(
        "Duplicate payment detected: Pied Piper was paid 5,600 EUR twice on PO-2231.",
        {"issue_type": "duplicate_payment", "entity": "Pied Piper",
         "amount_discrepancy": 5600, "currency": "EUR", "department": "Accounts Payable"},
    ),
    _ex(
        "Recommend writing off 1,200 GBP of unrecoverable deposits from Vandelay Industries.",
        {"issue_type": "write_off", "entity": "Vandelay Industries",
         "amount_discrepancy": 1200, "currency": "GBP", "department": "Accounting"},
    ),
    _ex(
        "EUR/USD movement created a 3,950 USD unrealized FX variance on Aperture Labs receivables.",
        {"issue_type": "fx_variance", "entity": "Aperture Labs",
         "amount_discrepancy": 3950, "currency": "USD", "department": "Treasury"},
    ),
    _ex(
        "Withholding tax on the contractor payment to Tyrell Corp was over-withheld by 980 USD.",
        {"issue_type": "tax_discrepancy", "entity": "Tyrell Corp",
         "amount_discrepancy": 980, "currency": "USD", "department": "Tax"},
    ),
    _ex(
        "Intercompany service fee from Oscorp HQ to Oscorp India shows a 5,400 USD mismatch.",
        {"issue_type": "intercompany_variance", "entity": "Oscorp HQ / Oscorp India",
         "amount_discrepancy": 5400, "currency": "USD", "department": "Accounting"},
    ),
    _ex(
        "Accrual for legal fees at Massive Dynamic was understated by 6,750 USD this quarter.",
        {"issue_type": "accrual_error", "entity": "Massive Dynamic",
         "amount_discrepancy": 6750, "currency": "USD", "department": "Legal"},
    ),
    _ex(
        "The data infrastructure budget for Gringotts exceeded plan by 22,300 GBP in H1.",
        {"issue_type": "budget_overrun", "entity": "Gringotts",
         "amount_discrepancy": 22300, "currency": "GBP", "department": "Engineering"},
    ),
    _ex(
        "AP flagged a duplicate wire of 11,000 USD to Wonka Industries on invoice WK-559.",
        {"issue_type": "duplicate_payment", "entity": "Wonka Industries",
         "amount_discrepancy": 11000, "currency": "USD", "department": "Accounts Payable"},
    ),
    _ex(
        "Please write off 2,600 EUR of obsolete prepaid software licenses for Black Mesa.",
        {"issue_type": "write_off", "entity": "Black Mesa",
         "amount_discrepancy": 2600, "currency": "EUR", "department": "Accounting"},
    ),
    _ex(
        "GBP/USD revaluation drove a 4,820 USD FX variance on the Monsters Inc payable.",
        {"issue_type": "fx_variance", "entity": "Monsters Inc",
         "amount_discrepancy": 4820, "currency": "USD", "department": "Treasury"},
    ),
    _ex(
        "Sales tax under-remitted to the state for Dunder Mifflin by 1,540 USD; correct the filing.",
        {"issue_type": "tax_discrepancy", "entity": "Dunder Mifflin",
         "amount_discrepancy": 1540, "currency": "USD", "department": "Tax"},
    ),
]

_JSON_PATH = Path(__file__).resolve().parent / "finops_dataset.json"


def load_finops_dataset() -> List[dict]:
    """Return the FinOps examples.

    Prefers the on-disk ``finops_dataset.json`` if present, else the embedded
    Python list (single source of truth).
    """
    if _JSON_PATH.exists():
        with _JSON_PATH.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    return list(_RAW)


def write_json(path: str | Path = _JSON_PATH) -> Path:
    """Materialize the embedded examples to a JSON file."""
    p = Path(path)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(_RAW, fh, indent=2)
    return p


if __name__ == "__main__":
    out = write_json()
    print(f"Wrote {len(_RAW)} examples to {out}")
