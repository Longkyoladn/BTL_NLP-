"""Greedy Silver labels from reference prose and traceable gold facts."""

from collections.abc import Callable

from schemas.contracts import REQUIRED_SUMMARY_SECTIONS

from .records import JsonObject, validate_document


def _fact_requirements(
    document: JsonObject, facts: list[JsonObject]
) -> dict[str, tuple[set[str], set[int]]]:
    sentence_ids = {s["sentence_id"] for s in document["sentences"]}
    cell_pages = {
        cell["cell_id"]: cell.get("page", table["page"])
        for table in document.get("tables", [])
        for cell in table["cells"]
    }
    requirements = {}
    for fact in facts:
        fid = fact["fact_id"]
        if not isinstance(fid, str) or not fid.strip() or fid in requirements:
            raise ValueError("Gold fact IDs must be non-empty and unique")
        if fact.get("document_id") not in (None, document["document_id"]):
            raise ValueError(f"Fact {fid} belongs to another document")
        refs = fact["evidence_ids"]
        if not isinstance(refs, list) or not refs:
            raise ValueError(f"Missing evidence_ids for {fid}")
        required_sentences: set[str] = set()
        required_pages: set[int] = set()
        for ref in refs:
            if ref in sentence_ids:
                required_sentences.add(ref)
            elif ref in cell_pages:
                required_pages.add(cell_pages[ref])
            else:
                raise ValueError(f"Unknown evidence ID {ref} for {fid}")
        requirements[fid] = required_sentences, required_pages
    return requirements


def _rouge_l(words: list[str], reference_positions: dict[str, int], reference_size: int) -> float:
    # Bit-parallel LCS: a set bit marks a column where this DP row increases.
    # The final number of set bits is the length of the longest common subsequence.
    row = 0
    for word in words:
        matches = row | reference_positions.get(word, 0)
        row = matches & ~(matches - ((row << 1) | 1))
    return 2 * row.bit_count() / (len(words) + reference_size)


def greedy_oracle(
    document: JsonObject,
    gold_summary: dict[str, str],
    facts: list[JsonObject],
    *,
    count_tokens: Callable[[str], int],
    token_budget: int = 1024,
) -> JsonObject:
    """Select whole sentences by gain in equal-weight ROUGE-L F1 and gold fact recall.

    Count the complete source-ordered sentence text, including tokenizer special tokens.
    A fact needs every cited sentence and a selected page for every cited table cell.
    """
    validate_document(document)
    if type(token_budget) is not int or token_budget < 0:
        raise ValueError("token_budget must be a non-negative integer")
    reference = " ".join(gold_summary[key] for key in REQUIRED_SUMMARY_SECTIONS).lower().split()
    if not reference:
        raise ValueError("gold_summary must contain reference text")
    positions: dict[str, int] = {}
    for offset, word in enumerate(reference):
        positions[word] = positions.get(word, 0) | (1 << offset)

    requirements = _fact_requirements(document, facts)
    sentences = sorted(
        (s for s in document["sentences"] if s["text"].strip()), key=lambda s: s["source_order"]
    )
    words = [s["text"].lower().split() for s in sentences]
    selected: list[int] = []
    selected_ids: set[str] = set()
    selected_pages: set[int] = set()
    score = rouge = coverage = 0.0
    used = 0
    covered: set[str] = set()
    while True:
        winner = None
        best_score = score
        for index, sentence in enumerate(sentences):
            sid = sentence["sentence_id"]
            if sid in selected_ids:
                continue
            trial = sorted([*selected, index])
            trial_ids = selected_ids | {sid}
            trial_pages = selected_pages | {sentence["page"]}
            trial_facts = {
                fid
                for fid, (ids, pages) in requirements.items()
                if ids <= trial_ids and pages <= trial_pages
            }
            trial_coverage = len(trial_facts) / len(facts) if facts else 0.0
            trial_rouge = _rouge_l([w for i in trial for w in words[i]], positions, len(reference))
            trial_score = 0.5 * (trial_rouge + trial_coverage)
            if trial_score <= best_score:
                continue
            cost = count_tokens("\n".join(sentences[i]["text"] for i in trial))
            if cost <= token_budget:
                best_score = trial_score
                winner = index, trial_rouge, trial_coverage, trial_facts, cost
        if winner is None:
            break
        index, rouge, coverage, covered, used = winner
        selected = sorted([*selected, index])
        selected_ids.add(sentences[index]["sentence_id"])
        selected_pages.add(sentences[index]["page"])
        score = best_score

    return {
        "document_id": document["document_id"],
        "status": "OK" if selected else "NO_EVIDENCE",
        "gold_extractive_ids": [sentences[i]["sentence_id"] for i in selected],
        "tokens_used": used,
        "token_budget": token_budget,
        "rouge_l_f1": rouge,
        "fact_coverage": coverage,
        "total_facts": len(facts),
        "covered_fact_evidence": {
            f["fact_id"]: f["evidence_ids"] for f in facts if f["fact_id"] in covered
        },
    }
