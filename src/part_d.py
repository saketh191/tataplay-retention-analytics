"""Offline ticket NLP, policy retrieval evaluation, and retention briefs."""

import json
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd

import llm_client


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
POLICY_DIR = ROOT / "data" / "policies"
OUTPUT_DIR = ROOT / "outputs"
MODEL = "mock/offline"
HEADERS = {"Authorization": "Bearer offline-test-token", "Content-Type": "application/json"}
LABELS = {"billing", "signal", "plan_change", "cancellation"}
SYNONYMS = {
    "top-up": "recharge",
    "topped up": "recharge",
    "top up": "recharge",
    "deducted": "debited",
    "money": "amount",
    "cheaper": "downgrade",
    "extra channel packs": "add-on packs",
    "at once": "at a time",
    "keep": "hold",
    "back to back": "another",
    "long-term": "tenure",
    "likely to leave": "high risk",
    "breaking up": "pixelation",
    "freezing": "pixelation",
    "picture": "signal",
}
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "can", "does", "for", "from",
    "get", "how", "i", "in", "is", "it", "my", "of", "on", "or", "the", "to",
    "what", "when", "who", "will", "with",
}


def _chat(
    system: str, user: str, max_tokens: int = 300, followup: str | None = None
) -> str:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if followup is not None:
        messages.append({"role": "user", "content": followup})
    for attempt in range(3):
        response = llm_client.post(
            llm_client.URL,
            headers=HEADERS,
            json={"model": MODEL, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens},
            timeout=10,
        )
        if response.status_code == 429:
            continue
        if response.status_code != 200:
            raise RuntimeError(f"Mock LLM request failed ({response.status_code}): {response.text}")
        body = response.json()
        try:
            return body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError("Mock LLM returned a malformed completion response.") from error
    raise RuntimeError("Mock LLM rate limit persisted after 3 attempts.")


def _tokens(text: str) -> set[str]:
    normalized = text.lower()
    for source, target in SYNONYMS.items():
        normalized = normalized.replace(source, target)
    tokens = {word for word in re.findall(r"[a-z0-9]+", normalized) if word not in STOP_WORDS}
    return {
        word[:-1] if word.endswith("s") and not word.endswith("ss") else word
        for word in tokens
    }


def _retrieve(question: str, documents: dict[str, str]) -> tuple[str | None, str]:
    query = _tokens(question)
    tokenized_documents = {
        name: _tokens(name.replace("_", " ") + " " + text)
        for name, text in documents.items()
    }
    document_frequency = {
        token: sum(token in tokens for tokens in tokenized_documents.values())
        for token in query
    }
    scored = []
    for name, text in documents.items():
        overlap = query & tokenized_documents[name]
        score = sum(
            math.log((len(documents) + 1) / (document_frequency[token] + 1)) + 1
            for token in overlap
        )
        scored.append((score, name, text))
    score, name, text = max(scored, default=(0, "", ""), key=lambda item: (item[0], item[1]))
    if score < 2:
        return None, ""
    return name, f"[{name}]\n{text}"


def _classify_tickets() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tickets = pd.read_csv(RAW_DIR / "tickets.csv").fillna("")
    examples = pd.read_csv(RAW_DIR / "few_shot_examples.csv").fillna("")
    example_text = "\n".join(
        f"Ticket: {row.text}\nLabel: {row.label}" for row in examples.itertuples(index=False)
    )
    system = (
        "TICKET CLASSIFIER. Use the examples, choose exactly one label from billing, signal, "
        "plan_change, cancellation. Return only the label.\n" + example_text
    )
    classifications: list[dict[str, Any]] = []
    extractions: list[dict[str, Any]] = []
    for row in tickets.itertuples(index=False):
        text = str(row.text)
        label = _chat(system, text, max_tokens=20).strip().lower().replace(" ", "_")
        if label not in LABELS:
            raise ValueError(f"Unexpected ticket category for {row.ticket_id}: {label!r}")

        classification = {
            "ticket_id": row.ticket_id,
            "subscriber_id": row.subscriber_id,
            "category": label,
            "true_category": row.true_category,
            "urgency": "High" if re.search(r"urgent|immediately|third time|cancel|close", text, re.I) else "Medium",
        }
        classifications.append(classification)

        if text.strip() in {"", "..."}:
            extractions.append(
                {
                    "ticket_id": row.ticket_id,
                    "subscriber_id": row.subscriber_id,
                    "extraction_status": "unreadable",
                    "category": None,
                    "urgency": None,
                    "wants_refund": None,
                }
            )
            continue

        extractor_system = (
            "TICKET EXTRACTOR. Return one valid JSON object with subscriber_id (string or null), "
            "category (billing, signal, plan_change, cancellation), urgency (integer 1-5), "
            "and wants_refund (boolean). Do not include prose."
        )
        raw = _chat(extractor_system, text, max_tokens=100)
        errors = []
        record = None
        for retry in range(2):
            try:
                candidate = json.loads(raw)
                if (
                    isinstance(candidate, dict)
                    and candidate.get("category") in LABELS
                    and isinstance(candidate.get("urgency"), int)
                    and 1 <= candidate["urgency"] <= 5
                    and isinstance(candidate.get("wants_refund"), bool)
                    and (candidate.get("subscriber_id") is None or isinstance(candidate["subscriber_id"], str))
                ):
                    record = candidate
                    break
                errors = ["Return the required fields with valid category, urgency, and JSON types."]
            except json.JSONDecodeError:
                errors = ["The response was not valid JSON."]
            raw = _chat(
                extractor_system,
                text,
                max_tokens=100,
                followup="VALIDATION ERROR: " + " ".join(errors),
            )
        if record is None:
            raise ValueError(f"Could not validate ticket extraction for {row.ticket_id}: {raw}")
        extractions.append(
            {
                "ticket_id": row.ticket_id,
                "subscriber_id": row.subscriber_id,
                "extraction_status": "ok",
                **record,
            }
        )
    return classifications, extractions


def _evaluate_rag(documents: dict[str, str]) -> list[dict[str, Any]]:
    evaluations = pd.read_csv(RAW_DIR / "policy_eval.csv").fillna("")
    results = []
    system = (
        "POLICY ASSISTANT. Answer only from the provided context. If the context does not support "
        "an answer, say that you do not have enough information."
    )
    for index, row in enumerate(evaluations.itertuples(index=False), start=1):
        question = str(row.question)
        retrieved, context = _retrieve(question, documents)
        answer = _chat(system, f"CONTEXT:\n{context}\nQUESTION: {question}") if retrieved else "I don't have enough information to answer that."
        expected_file = str(row.expected_file)
        expected_fact = str(row.expected_fact)
        hit = bool(expected_file and retrieved == expected_file)
        faithfulness = (
            float(expected_fact.lower() in answer.lower())
            if expected_fact
            else float("don't have enough information" in answer.lower())
        )
        results.append(
            {
                "question_id": index,
                "question": question,
                "expected_file": expected_file,
                "retrieved_doc_id": retrieved or "",
                "retrieval_hit": int(hit),
                "answer": answer,
                "faithfulness_score": faithfulness,
                "abstained": int("don't have enough information" in answer.lower()),
            }
        )
    return results


def _build_briefs(priority: pd.DataFrame, documents: dict[str, str]) -> list[dict[str, Any]]:
    policy = documents.get("retention_offers_policy.txt")
    if policy is None:
        raise FileNotFoundError(f"Retention policy is missing from {POLICY_DIR}")
    briefs = []
    for row in priority.head(25).itertuples(index=False):
        prompt = (
            "RETENTION BRIEF\n"
            f"subscriber_id: {row.subscriber_id}\n"
            f"risk_band: {row.risk_band}\n"
            f"tenure_months: {int(row.tenure_months)}\n"
            f"failed_recharges_6m: {int(row.failed_recharges_6m)}\n"
            f"churn_probability: {float(row.churn_probability):.4f}\n"
            f"expected_loss_inr: {float(row.expected_loss_inr):.2f}\n"
            "POLICY CONTEXT:\n[retention_offers_policy.txt]\n"
            f"{policy}"
        )
        response = _chat(
            "RETENTION BRIEF. Recommend only an action explicitly permitted by the supplied policy.",
            prompt,
            max_tokens=120,
        )
        try:
            generated = json.loads(response)
        except json.JSONDecodeError as error:
            raise ValueError(f"Mock LLM returned invalid retention brief JSON for {row.subscriber_id}.") from error
        briefs.append(
            {
                **generated,
                "churn_probability": round(float(row.churn_probability), 4),
                "expected_loss_inr": round(float(row.expected_loss_inr), 2),
                "eligibility_note": (
                    "Confirm no offer was accepted in the last 180 days and obtain retention-desk approval."
                ),
            }
        )
    return briefs


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_support_copilot() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    documents = {
        path.name: path.read_text(encoding="utf-8").strip()
        for path in sorted(POLICY_DIR.glob("*.txt"))
    }
    if not documents:
        raise FileNotFoundError(f"No policy documents found in {POLICY_DIR}. Run generate_data.py first.")
    llm_client.reset()

    classifications, extractions = _classify_tickets()
    rag_evaluations = _evaluate_rag(documents)
    priority = pd.read_csv(OUTPUT_DIR / "retention_priority.csv")
    briefs = _build_briefs(priority, documents)

    pd.DataFrame(classifications).to_csv(OUTPUT_DIR / "ticket_classification.csv", index=False)
    pd.DataFrame(rag_evaluations).to_csv(OUTPUT_DIR / "rag_eval.csv", index=False)
    _write_jsonl(OUTPUT_DIR / "ticket_extractions.jsonl", extractions)
    _write_jsonl(OUTPUT_DIR / "retention_briefs.jsonl", briefs)
    hit_rate = sum(row["retrieval_hit"] for row in rag_evaluations) / max(1, sum(bool(row["expected_file"]) for row in rag_evaluations))
    mean_faithfulness = sum(row["faithfulness_score"] for row in rag_evaluations) / max(1, len(rag_evaluations))
    print(
        f"Part D complete: {len(classifications)} tickets, {len(briefs)} briefs; "
        f"retrieval hit rate={hit_rate:.1%}, mean faithfulness={mean_faithfulness:.3f}."
    )


if __name__ == "__main__":
    run_support_copilot()
