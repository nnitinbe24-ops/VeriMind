"""Evidence retrieval, claim verification, and local answer generation."""
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

ROOT = Path(__file__).resolve().parent
LABELS = ("Supported", "Contradicted", "Unknown")
SIGNALS = ("Evidence similarity", "Contradiction probability", "Source quality",
           "Claim confidence", "Retrieval consistency")
URL = re.compile(r"https?://[^\s<>\[\])]+")
VERBS = r"(?:is|are|was|were|has|have|had|won|awarded|received|landed|recognized|contains?|orbits?|discovered|founded|weighs?|became|shared|takes|made)"

def load(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))

def normalize(text):
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(char for char in text if not unicodedata.combining(char))
    return " ".join(re.findall(r"[a-z0-9]+", text))

def contains(text, phrase):
    return f" {normalize(phrase)} " in f" {text} "

def tokens(text):
    return set(normalize(text).split()) - ENGLISH_STOP_WORDS

def extract_claims(answer):
    cleaned = URL.sub(lambda match: "." if match.group().endswith(".") else "", answer)
    cleaned = re.sub(r"(?m)^\s*(?:[-•*]|\d+[.)])\s+", "", cleaned)
    units = re.split(r"(?<=[.!?])\s+|[;\n]+", cleaned)
    claims = []
    seen = set()
    for unit in units:
        if unit.endswith("?"):
            continue
        parts = []
        start = 0
        connectors = re.finditer(rf",?\s+(?:and|but|while)\s+(?=[A-Za-z][\w' -]{{0,46}}?\s+{VERBS}\b)",
                                 unit, flags=re.I)
        for connector in connectors:
            left = unit[start:connector.start()]
            if re.search(rf"\b{VERBS}\b", left, flags=re.I):
                parts.append(left)
                start = connector.end()
        parts.append(unit[start:])
        for part in parts:
            part = part.strip(" \t-•*")
            key = normalize(part)
            if len(key.split()) >= 3 and key not in seen:
                claims.append(part)
                seen.add(key)
    return claims

def anchor_match(claim, context, card):
    # Allow the question to resolve phrases such as "the prize", without
    # replacing an explicitly named year in the answer.
    explicit = set(re.findall(r"\b(?:18|19|20)\d{2}\b", claim))
    matches = [contains(claim, item) or
               (contains(context, item) and not (item.isdigit() and explicit))
               for item in card["anchors"]]
    if "nobel" in card["anchors"]:
        explicit_subjects = {s for s in ("physics", "chemistry") if contains(claim, s)}
        if explicit_subjects and not explicit_subjects.intersection(card["anchors"]):
            return 0.0
    return sum(matches) / len(matches)

def pair_features(claim, question, card, similarity):
    plain = normalize(claim)
    context = normalize(question)
    anchor = anchor_match(plain, context, card)
    relation = any(contains(plain, value) or contains(plain, value + "s") for value in card["relation"])
    if not relation:
        relation = ((contains(plain, "natural satellite") or contains(plain, "orbital period"))
                    and bool(set(card["relation"]) & {"moon", "orbit"}))
    negated = bool(re.search(r"\b(?:not|never|didn t|wasn t|doesn t|weren t)\b", plain))
    refuted = any(contains(plain, value) for value in card["refutes"])
    verified = any(contains(plain, value) for value in card["values"])
    scoped = anchor == 1 and relation
    conflict = scoped and ((refuted and not negated) or (verified and negated and not
        any(contains(plain, value) for value in card["values"] if value.startswith("never "))))
    supported = scoped and verified and not conflict
    if not supported and not conflict and scoped:
        if card["group"] == "apollo-11":
            years = set(re.findall(r"\b(?:19|20)\d{2}\b", plain))
            conflict = not negated and bool(years and "1969" not in years)
        elif card["values"] and card["values"][0].isdigit() and re.search(r"\b(?:days|degrees)\b", plain):
            numbers = set(re.findall(r"\b\d+\b", plain))
            conflict = not negated and bool(numbers and card["values"][0] not in numbers)
    overlap = len(tokens(claim) & tokens(card["passage"])) / max(1, len(tokens(claim)))
    # Exact passage inclusion is meaningful for added corpus cards without slots.
    exact = len(plain.split()) >= 4 and contains(normalize(card["passage"]), plain)
    return [float(similarity), overlap, anchor, float(relation), float(supported or exact),
            float(conflict), float(bool(negated))]

class Retriever:
    def __init__(self, cards):
        self.cards = cards
        self.documents = [card["passage"] + " " + " ".join(card["anchors"]) for card in cards]
        self.word = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self.word_index = self.word.fit_transform(self.documents)
        self.char_index = self.char.fit_transform(self.documents)

    def search(self, claim, question="", limit=5):
        word = (self.word_index @ self.word.transform([claim]).T).toarray().ravel()
        char = (self.char_index @ self.char.transform([claim]).T).toarray().ravel()
        similarity = 0.65 * word + 0.35 * char
        ranked = []
        for card, score in zip(self.cards, similarity):
            features = pair_features(claim, question, card, score)
            if features[0] < 0.07 and not (features[2] == 1 and features[3]):
                continue
            relevance = score + 0.24 * features[2] + 0.13 * features[3]
            ranked.append((relevance, card, features))
        ranked.sort(key=lambda item: (-item[0], item[1]["id"]))
        return ranked[:limit]

class LinearModel:
    """Run the coefficients exported by scikit-learn without pickle loading."""
    def __init__(self, state):
        self.classes = list(state["classes"])
        self.coefficients = np.asarray(state["coefficients"])
        self.intercept = np.asarray(state["intercept"])
        self.mean = np.asarray(state["mean"])
        self.scale = np.asarray(state["scale"])

    def predict_proba(self, rows):
        logits = ((np.asarray(rows) - self.mean) / self.scale) @ self.coefficients.T + self.intercept
        if len(self.classes) == 2:
            probability = 1 / (1 + np.exp(-np.clip(logits[:, 0], -60, 60)))
            return np.column_stack((1 - probability, probability))
        weights = np.exp(logits - logits.max(axis=1, keepdims=True))
        return weights / weights.sum(axis=1, keepdims=True)

class Deberta:
    name = "DeBERTa-v3-small"
    checkpoint = "cross-encoder/nli-deberta-v3-small"

    def __init__(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.checkpoint).eval()

    def probabilities(self, claim, passages):
        batch = self.tokenizer(passages, [claim] * len(passages), return_tensors="pt",
                               truncation=True, padding=True, max_length=384)
        with self.torch.inference_mode():
            raw = self.model(**batch).logits.softmax(dim=1).cpu().numpy()
        return raw[:, [1, 0, 2]]  # entailment, contradiction, neutral

def issuer(card):
    return urlparse(card["url"]).hostname.lower().removeprefix("www.").split(".")[-2]

class Verifier:
    def __init__(self, retriever, model, score_model=None, transformer=None):
        self.retriever = retriever
        self.model = model
        self.score_model = score_model
        self.transformer = transformer

    def verify(self, claim, question=""):
        ranked = self.retriever.search(claim, question)
        if not ranked:
            return self.result(claim, "Unknown", [], [0, 0, 0, 0, 0.5], 0.0,
                               "No relevant passage was found in the indexed sources.")
        if self.transformer:
            nli_claim = claim
            context = normalize(question)
            if re.search(r"\bthe prize\b", claim, re.I) and "nobel" in context:
                prize = re.search(r"\b(\d{4}) nobel prize in (physics|chemistry)\b", context)
                if prize:
                    title = f"the {prize[1]} Nobel Prize in {prize[2].title()}"
                    nli_claim = re.sub(r"\bthe prize\b", title, claim, flags=re.I)
            distributions = self.transformer.probabilities(
                nli_claim, [card["passage"] for _, card, _ in ranked])
        else:
            probabilities = self.model.predict_proba([features for _, _, features in ranked])
            distributions = probabilities[:, [self.model.classes.index(label) for label in LABELS]]
        candidates = []
        for (relevance, card, features), distribution in zip(ranked, distributions):
            similar, overlap, anchor, relation, matches, conflicts, _ = features
            best = int(np.argmax(distribution))
            label = LABELS[best]
            if self.transformer:
                usable = (similar >= 0.14 or anchor == 1) and (relation or overlap >= 0.22)
            else:
                usable = bool(matches or conflicts)
            if not usable or distribution[best] < 0.48:
                label = "Unknown"
            candidates.append((label, relevance, card, features, distribution))
        decisive = [item for item in candidates if item[0] != "Unknown"]
        winner = max(decisive, key=lambda x: (x[4][LABELS.index(x[0])] + 0.16*x[1])) if decisive else candidates[0]
        label, _, card, features, distribution = winner
        agreeing = {issuer(item[2]) for item in decisive if item[0] == label}
        opposing = {issuer(item[2]) for item in decisive if item[0] != label}
        if opposing:
            label = "Unknown"
            reason = "Retrieved passages point in different directions. Review the evidence before drawing a conclusion."
        else:
            reason = {
                "Supported": "The retrieved passage supports the specific detail stated in this claim.",
                "Contradicted": "The retrieved passage gives a conflicting detail for the same subject.",
                "Unknown": "The retrieved passages do not establish or refute this specific claim."
            }[label]
        agreement = len(agreeing) / (len(agreeing) + len(opposing)) if opposing else float(len(agreeing) > 1)
        if len(agreeing) <= 1 and not opposing:
            agreement = 0.5
        signals = [features[0], float(distribution[1]), card["quality"],
                   float(distribution[0]) if label == "Supported" else 0.0, agreement]
        model_score = 0.0
        if self.score_model:
            model_score = float(self.score_model.predict_proba([signals])[0, 1])
            model_score = float(np.clip(model_score + 0.06 * (agreement - 0.5), 0, 1))
            # A weak/absent verdict cannot earn supported-claim credit.
            if label == "Unknown":
                model_score = min(model_score, 0.49)
            elif label == "Contradicted":
                model_score = min(model_score, 0.25)
        evidence = []
        seen = set()
        for item in [winner, *decisive, *candidates]:
            verdict, _, document, pair, probs = item
            if document["id"] in seen:
                continue
            seen.add(document["id"])
            evidence.append({key: document[key] for key in ("id", "source", "url", "passage", "topic")} |
                            {"verdict": verdict, "similarity": round(pair[0], 3),
                             "nli": {name: round(float(value), 3) for name, value in zip(LABELS, probs)}})
            if len(evidence) == 3:
                break
        return self.result(claim, label, evidence, signals, model_score, reason)

    @staticmethod
    def result(claim, label, evidence, signals, score, reason):
        return {"claim": claim, "verdict": label, "evidence": evidence, "explanation": reason,
                "score": round(score, 3), "signals": dict(zip(SIGNALS, (round(x, 3) for x in signals)))}

    def analyze(self, answer, question):
        claims = extract_claims(answer)
        if not claims:
            raise ValueError("Enter at least one factual statement with three or more words.")
        if len(claims) > 24:
            raise ValueError("Check up to 24 claims at a time. Split longer answers into sections.")
        results = [self.verify(claim, question) for claim in claims]
        count = Counter(row["verdict"] for row in results)
        known_urls = {urlparse(card["url"])._replace(fragment="").geturl().rstrip("/")
                      for card in self.retriever.cards}
        links = list(dict.fromkeys(match.rstrip(".,;:!?") for match in URL.findall(answer)))
        citations = [{"url": link,
                      "status": "Indexed source" if urlparse(link)._replace(fragment="").geturl().rstrip("/")
                      in known_urls else "Outside the evidence index"}
                     for link in links]
        return {"answer": answer, "claims": results, "counts": {key: count[key] for key in LABELS},
                "reliability": round(100 * sum(row["score"] for row in results) / len(results)),
                "verified_fraction": count["Supported"] / len(results), "citations": citations}

def generate_answer(question, retriever, ollama_model):
    if not ollama_model:
        ranked = retriever.search(question, limit=3)
        best = ranked[0][0] if ranked else 0
        passages = [card["passage"] for relevance, card, features in ranked
                    if features[2] == 1 and features[0] >= 0.10 and relevance >= best - 0.20]
        if not passages:
            raise ValueError("The local evidence pack does not cover this question. Paste an answer to verify or start the app with Ollama.")
        return " ".join(passages[:2]), "Local evidence draft"
    passages = "\n".join(card["passage"] for _, card, _ in retriever.search(question, limit=4))
    payload = {
        "model": ollama_model, "stream": False, "options": {"temperature": 0.2, "num_predict": 450},
        "messages": [
            {"role": "system", "content": "Answer in short factual sentences, repeating the subject when practical. Use the reference when relevant. State uncertainty where needed."},
            {"role": "user", "content": f"Question: {question}\n\nReference passages:\n{passages}"}]}
    request = Request("http://127.0.0.1:11434/api/chat", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=120) as response:
            answer = json.load(response)["message"]["content"].strip()
    except (OSError, KeyError, ValueError) as error:
        raise ValueError("Ollama could not answer. Start Ollama and check that the configured model is installed.") from error
    if not answer:
        raise ValueError("Ollama returned an empty answer. Try a shorter question.")
    return answer, f"Ollama · {ollama_model}"
