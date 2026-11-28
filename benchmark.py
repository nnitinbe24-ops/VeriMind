"""Evaluate local verification against a restricted slice of labeled FEVER data."""
import argparse
import json
from urllib.parse import quote

from sklearn.metrics import classification_report

from verimind import Deberta, LABELS, LinearModel, Retriever, Verifier, load

FEVER_LABELS = {"SUPPORTS": "Supported", "REFUTES": "Contradicted", "NOT ENOUGH INFO": "Unknown"}

def read_records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)

def select_claims(path, limit):
    selected = []
    for row in read_records(path):
        if row.get("label") in FEVER_LABELS:
            selected.append(row)
        if len(selected) == limit:
            break
    return selected

def gold_groups(case):
    result = []
    for group in case.get("evidence", []):
        required = {(page, number) for _, _, page, number in group if page is not None and number is not None}
        if required:
            result.append(required)
    return result

def load_wiki_cards(directory, wanted):
    cards = []
    remaining = set(wanted)
    for shard in sorted(directory.glob("*.jsonl")):
        for record in read_records(shard):
            page = record["id"]
            if page not in remaining:
                continue
            remaining.remove(page)
            for row in record.get("lines", "").splitlines():
                parts = row.split("\t", 2)
                if len(parts) < 2 or not parts[0].isdigit() or not parts[1].strip():
                    continue
                cards.append({
                    "id": f"wiki-{len(cards)}", "group": page, "line": int(parts[0]),
                    "anchors": [page.replace("_", " ")], "relation": [], "values": [],
                    "refutes": [], "source": page, "topic": "FEVER",
                    "quality": 0.85, "url": "https://en.wikipedia.org/wiki/" + quote(page, safe=""),
                    "passage": parts[1],
                })
            if not remaining:
                return cards
    return cards

def main():
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claims", type=Path, required=True)
    parser.add_argument("--wiki-pages", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--nli", choices=["local", "deberta"], default="deberta")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive.")
    if not args.claims.is_file() or not args.wiki_pages.is_dir():
        parser.error("Supply the labeled JSONL file and the extracted wiki-pages directory.")
    cases = select_claims(args.claims, args.limit)
    groups = [gold_groups(case) for case in cases]
    page_ids = {page for collection in groups for group in collection for page, _ in group}
    cards = load_wiki_cards(args.wiki_pages, page_ids)
    if not cases or not cards:
        parser.error("No labeled cases or matching Wikipedia snippets were found.")
    model = load("artifacts/model.json")
    transformer = Deberta() if args.nli == "deberta" else None
    verifier = Verifier(Retriever(cards), LinearModel(model["nli"]), transformer=transformer)
    location = {card["id"]: (card["group"], card["line"]) for card in cards}
    actual, predicted, evidence_hit = [], [], []
    for case, gold in zip(cases, groups):
        answer = verifier.verify(case["claim"])
        actual.append(FEVER_LABELS[case["label"]])
        predicted.append(answer["verdict"])
        if gold:
            surfaced = {location[row["id"]] for row in answer["evidence"]}
            evidence_hit.append(any(group <= surfaced for group in gold))
    print(f"Restricted candidate pool: {len(cases)} claims and {len(cards)} Wikipedia passages.")
    print(classification_report(actual, predicted, labels=LABELS, zero_division=0))
    if evidence_hit:
        print(f"Complete evidence set in first 3 passages: {sum(evidence_hit) / len(evidence_hit):.1%}")

if __name__ == "__main__":
    main()
