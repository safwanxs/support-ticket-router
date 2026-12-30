"""Synthetic multi-class support ticket generator."""

import numpy as np
import pandas as pd

TEMPLATES = {
    "Billing": [
        "Charged twice for my {plan} subscription invoice #{num}.",
        "Need a VAT receipt and refund for duplicate card charge on {plan}.",
        "Upgrade billing cycle failed and my card was declined twice.",
        "How do I update my billing address and cancel auto-renewal?",
    ],
    "Technical": [
        "API returns HTTP 502 gateway timeout when uploading CSV larger than {num}MB.",
        "Dashboard crashes with JavaScript TypeError after latest v{num} release.",
        "Webhook retries are failing with SSL handshake error on endpoint.",
        "Export job hangs at 90 percent and never generates download link.",
    ],
    "Account": [
        "Locked out of my account after changing phone number for MFA.",
        "Need to transfer workspace ownership to another team admin.",
        "Cannot invite new team member; email verification link expired.",
        "Please update my primary login email and reset session tokens.",
    ],
    "Security": [
        "Received suspicious login alert from unknown IP in {place}.",
        "Need to revoke compromised API key and audit recent access logs.",
        "Requesting SOC2 report and SSO SAML configuration review.",
        "Detected unusual password reset requests on admin account.",
    ],
    "Feature Request": [
        "Would love dark mode and custom keyboard shortcuts in the editor.",
        "Please add Slack notifications for weekly usage summary reports.",
        "Can we support bulk CSV export and scheduled PDF reports?",
        "Feature suggestion: allow role-based permissions per folder.",
    ],
}

PLANS = ["Pro", "Team", "Enterprise"]
PLACES = ["Frankfurt", "Tokyo", "Sao Paulo", "New York"]


def generate_ticket_dataset(n_samples: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Generate a balanced 5-class customer support ticket dataset."""
    rng = np.random.default_rng(seed)
    categories = list(TEMPLATES.keys())
    rows = []
    for _ in range(n_samples):
        cat = rng.choice(categories)
        tmpl = rng.choice(TEMPLATES[cat])
        text = tmpl.format(
            plan=rng.choice(PLANS),
            num=int(rng.integers(2, 999)),
            place=rng.choice(PLACES),
        )
        rows.append({"text": text, "category": cat})
    return pd.DataFrame(rows)


def infer_priority(text: str, category: str) -> str:
    """Assign ticket priority based on category and urgency keywords."""
    lowered = text.lower()
    if category == "Security" or any(k in lowered for k in ("compromised", "502", "crashes", "locked out", "twice")):
        return "High"
    if category in {"Billing", "Technical", "Account"}:
        return "Medium"
    return "Low"
