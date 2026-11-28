"""Rebuild the two logistic models and score the disjoint topic holdout."""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

from verimind import LABELS, ROOT, SIGNALS, LinearModel, Retriever, Verifier, load

def fit(features, labels, regularization=1.0):
    scale = StandardScaler().fit(features)
    model = LogisticRegression(C=regularization, max_iter=1500, random_state=42)
    model.fit(scale.transform(features), labels)
    return {"classes": model.classes_.tolist(), "coefficients": model.coef_.tolist(),
            "intercept": model.intercept_.tolist(), "mean": scale.mean_.tolist(),
            "scale": scale.scale_.tolist()}

def examples(cards, split):
    for card in cards:
        if card["split"] != split:
            continue
        for label, field in zip(LABELS, ("supports", "conflicts", "unknowns")):
            for claim in card[field]:
                yield claim, label, card

def train_pairs(cards, retriever):
    rows, labels = [], []
    for claim, label, gold in examples(cards, "train"):
        alternatives = [(card, row) for _, card, row in retriever.search(claim, limit=len(cards))
                        if card["split"] == "train"]
        unrelated = 0
        for card, row in alternatives:
            if card["group"] == gold["group"]:
                verdict = label
            else:
                if unrelated >= 2:
                    continue
                unrelated += 1
                verdict = "Unknown"
            rows.append(row)
            labels.append(verdict)
    return fit(rows, labels, 2.0), len(rows)

def expected_calibration_error(scored, labels):
    bins = np.minimum((scored * 10).astype(int), 9)
    error = 0.0
    for index in range(10):
        mask = bins == index
        if mask.any():
            error += mask.mean() * abs(labels[mask].mean() - scored[mask].mean())
    return float(error)

def evaluate(verifier, items):
    actual, predicted, scores = [], [], []
    evidence_hits, evidence_cases = 0, 0
    failures = []
    retrieval_predictions = []
    for claim, label, gold in items:
        result = verifier.verify(claim)
        retrieved = verifier.retriever.search(claim, limit=1)
        retrieval_predictions.append("Supported" if retrieved and retrieved[0][2][0] >= 0.40 else "Unknown")
        actual.append(label)
        predicted.append(result["verdict"])
        scores.append(result["score"])
        if label != "Unknown":
            evidence_cases += 1
            evidence_hits += any(row["id"] == gold["id"] and row["verdict"] == label for row in result["evidence"])
        if label != result["verdict"]:
            failures.append({"claim": claim, "expected": label, "predicted": result["verdict"],
                             "evidence": [row["id"] for row in result["evidence"]]})
    report = classification_report(actual, predicted, labels=LABELS, output_dict=True, zero_division=0)
    truth = np.asarray([label == "Supported" for label in actual])
    calibrated = np.asarray(scores)
    return {"claims": len(items), "accuracy": accuracy_score(actual, predicted),
            "macro_f1": report["macro avg"]["f1-score"], "per_class": {k: report[k] for k in LABELS},
            "hallucination_detection_rate": report["Contradicted"]["recall"],
            "evidence_hit_at_3": evidence_hits / max(1, evidence_cases),
            "brier_score": float(np.mean((calibrated - truth) ** 2)),
            "ece": expected_calibration_error(calibrated, truth),
            "plain_answer_baseline_accuracy": accuracy_score(actual, ["Supported"] * len(actual)),
            "confusion_matrix": confusion_matrix(actual, predicted, labels=LABELS).tolist(),
            "retrieval_only_baseline_accuracy": accuracy_score(actual, retrieval_predictions),
            "coverage": sum(value != "Unknown" for value in predicted) / len(items),
            "failures": failures}

def main():
    cards = load("data/corpus.json")
    split_groups = {split: {card["group"] for card in cards if card["split"] == split}
                    for split in ("train", "calibration", "test")}
    for split, groups in split_groups.items():
        assert all(groups.isdisjoint(other) for name, other in split_groups.items() if name != split)
    retriever = Retriever(cards)
    nli, pair_count = train_pairs(cards, retriever)
    preliminary = Verifier(retriever, LinearModel(nli))
    calibration = list(examples(cards, "calibration"))
    scored = [preliminary.verify(claim) for claim, _, _ in calibration]
    features = [[row["signals"][key] for key in SIGNALS] for row in scored]
    reliability = fit(features, [int(label == "Supported") for _, label, _ in calibration], 1.2)
    verifier = Verifier(retriever, LinearModel(nli), LinearModel(reliability))
    metrics = evaluate(verifier, list(examples(cards, "test")))
    metrics["split"] = {name: {"groups": sorted(groups), "claims": len(list(examples(cards, name)))}
                        for name, groups in split_groups.items()}
    metrics["train_pairs"] = pair_count
    challenge_rows = []
    for row in load("data/challenge.json"):
        result = verifier.analyze(row["claim"], "")
        verdicts = [claim["verdict"] for claim in result["claims"]]
        verdict = next((label for label in ("Contradicted", "Unknown", "Supported") if label in verdicts))
        challenge_rows.append({**row, "predicted": verdict})
    metrics["challenge"] = {"claims": len(challenge_rows), "rows": challenge_rows,
                            "correct": sum(row["expected"] == row["predicted"] for row in challenge_rows)}
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    for filename, result in {"model.json": {"nli": nli, "reliability": reliability},
                             "metrics.json": metrics}.items():
        (artifacts / filename).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Trained on {pair_count} claim–evidence pairs and evaluated {metrics['claims']} held-out claims.")
    print(f"Accuracy {metrics['accuracy']:.1%} | Macro F1 {metrics['macro_f1']:.1%} | Evidence hit@3 {metrics['evidence_hit_at_3']:.1%}")
    print(f"See {Path('artifacts/metrics.json')} for the confusion matrix and errors.")

if __name__ == "__main__":
    main()
