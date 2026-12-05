"""Live demo against a running server.

    uvicorn app.main:app            (in one terminal)
    python -m scripts.demo          (in another)
"""
from __future__ import annotations

import sys

import httpx

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"

COMPLAINTS = [
    # the five examples from the assignment brief
    "Product is not working properly.",
    "मेरा प्रोडक्ट अभी तक डिलीवर नहीं हुआ।",
    "माझं डिव्हाइस चालू होत नाहीये.",
    "Payment deducted but order not confirmed.",
    "Installation अजून झालेलं नाही.",
    # beyond the brief
    "bhai paise kat gaye lekin order confirm nahi hua, refund kab milega? 10 din ho gaye",
    "phne not chargng and the battry drains realy fast",
    "Order came 6 days late and the TV screen was cracked. Customer care is also not responding!",
    "The heater caught fire and there was smoke everywhere, I will go to consumer court. Order OD98234512",
    "আমার অর্ডার এখনও ডেলিভারি হয়নি।",
    "Thank you, the technician was very polite and finished quickly.",
    "hello?? anyone there",
]


def main() -> None:
    r = httpx.post(f"{URL}/api/v1/classify/batch", json={"complaints": [{"text": t} for t in COMPLAINTS]}, timeout=120)
    r.raise_for_status()
    body = r.json()
    print(f"\n{body['count']} complaints · {body['auto_classified']} auto-classified · {body['needs_review']} sent to review\n")
    for x in body["results"]:
        cats = x["predicted_category"] + "".join(f" + {s['name']}" for s in x["secondary_categories"])
        print(f"• {x['original_text']}")
        print(f"    language : {x['detected_language']['name']}")
        print(f"    category : {cats}   (confidence {x['confidence']:.2f}, {x['status']})")
        print(f"    summary  : {x['issue_summary']}")
        print(f"    sentiment: {x['sentiment']['label']}   priority: {x['priority']['level']}"
              + (f"   route → {x['routing']['team']}" if x["routing"] else ""))
        print()


if __name__ == "__main__":
    main()
