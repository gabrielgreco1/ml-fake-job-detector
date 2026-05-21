"""Build the manual label-audit candidate set.

Reads the LLM error examples JSONL produced by `error_report_for_llm.py` and
emits two artifacts under `artifacts/audit/`:

- `audit_candidates.csv`: candidates selected for manual review. Each row carries
  a heuristic-driven suggested label (`suggested_label`), suggested category and
  justification, plus an empty `user_confirmed_label` column for the human
  reviewer to fill in.
- `audit_summary.md`: aggregate counts per suggested category and notes on the
  hypotheses that drove the heuristic.

The selection priorities, in order:
    1. False positives with `fraud_probability > 0.75`.
    2. False negatives with `fraud_probability < 0.20`.
    3. All examples from the Cartwright Property Management cluster
       (`group_id == d6d5d05fffc9c2d25e88d9ab2f0229a8e4a09de8`) and its sister
       Administrative Assistant template (`e284ac8a...`).
    4. The Sydney Casual/Part-Time twin clusters
       (`51e35ede32c0e70b4185346fec81394d9f339d4f` and
       `d66baa99f0eb67e9621b2f1a860af09bc27cfd07`).
    5. Single placeholder record `Boys & Girls Club` (`507e1bb0...`).
    6. A small contrast sample of near-miss FNs (top-k by ascending probability
       outside the buckets above) to anchor borderline judgments.

The CSV is intentionally narrow: only the fields needed to make a label call
quickly. Full record context is in the original JSONL.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
JSONL_PATH = PROJECT_ROOT / "artifacts" / "reports" / "llm_error_examples.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "audit"
CSV_PATH = OUTPUT_DIR / "audit_candidates.csv"
SUMMARY_PATH = OUTPUT_DIR / "audit_summary.md"

CARTWRIGHT_GROUP_IDS = {
    "d6d5d05fffc9c2d25e88d9ab2f0229a8e4a09de8",
    "e284ac8a65eeeb10ab4d86996228b7cc5d9b63fa",
}
SYDNEY_CASUAL_GROUP_IDS = {
    "51e35ede32c0e70b4185346fec81394d9f339d4f",
    "d66baa99f0eb67e9621b2f1a860af09bc27cfd07",
}
PLACEHOLDER_GROUP_IDS = {
    "507e1bb0cbba794070b589c9899ae988356c1ef7",  # "Boys & Girls Club"
}

NEAR_MISS_FN_SAMPLE = 8  # take the lowest-prob near-miss FNs as a contrast set

# Pattern dictionaries used by the heuristic suggester.
SCAMMY_TEXT_PATTERNS = [
    r"no skills required",
    r"no experience necessary",
    r"easy money",
    r"make money",
    r"cash in on",
    r"extra cash",
    r"guarantee plus commission",
    r"work from home",
    r"yahoo messenger",
    r"add me on",
    r"skype",
    r"\$\d+\s?per\s?(week|day)",
    r"\$\d+\s?/\s?(week|day)",
    r"internet base business",
    r"1500\+ job openings",
    r"redirect to our main website",
    r"dealer/applicator",
    r"part-time\s?\$\d+\s?per\s?a?\s?week",
]

PRO_JARGON_PATTERNS = [
    r"\bgaap\b",
    r"\bautocad\b|\bautodesk\b|\binventor\b",
    r"\bsdlc\b|\bagile scrum\b",
    r"\bhydrogeology\b|\benvironmental consulting\b|\bgroundwater\b",
    r"\bphd\b|\bdoctorate\b|\bms degree\b|\bmaster'?s degree\b",
    r"\bsap\b|\bcrm\b|\bbi tester\b|\betl\b",
    r"\bperioperative\b|\bcgmp\b|\bsop\b",
    r"\bbachelor'?s degree\b",
]

PLACEHOLDER_MARKERS = [
    r"^rohan will",
    r"lorem ipsum",
    r"tbd",
    r"\bplaceholder\b",
]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    records = _read_jsonl(JSONL_PATH)

    selected: dict[int, dict] = {}
    selection_reasons: dict[int, list[str]] = {}

    def add(record: dict, reason: str) -> None:
        row_index = record["row_index"]
        if row_index not in selected:
            selected[row_index] = record
            selection_reasons[row_index] = [reason]
        elif reason not in selection_reasons[row_index]:
            selection_reasons[row_index].append(reason)

    for record in records:
        prob = record["fraud_probability"]
        et = record["error_type"]
        gid = record["group_id"]

        if et == "false_positive" and prob > 0.75:
            add(record, "fp_high_confidence")
        if et == "false_negative" and prob < 0.20:
            add(record, "fn_low_confidence")
        if gid in CARTWRIGHT_GROUP_IDS:
            add(record, "cartwright_cluster")
        if gid in SYDNEY_CASUAL_GROUP_IDS:
            add(record, "sydney_casual_cluster")
        if gid in PLACEHOLDER_GROUP_IDS:
            add(record, "placeholder_suspect")

    near_miss_fn = sorted(
        (
            r for r in records
            if r["error_type"] == "false_negative"
            and 0.20 <= r["fraud_probability"] <= 0.45
            and r["row_index"] not in selected
        ),
        key=lambda r: r["fraud_probability"],
    )[:NEAR_MISS_FN_SAMPLE]
    for record in near_miss_fn:
        add(record, "near_miss_fn_contrast")

    rows = [
        _build_csv_row(record, selection_reasons[row_index])
        for row_index, record in selected.items()
    ]
    rows.sort(key=lambda r: (r["error_type"], -r["fraud_probability"]))

    _write_csv(CSV_PATH, rows)
    _write_summary(SUMMARY_PATH, rows)
    print(f"Wrote {len(rows)} audit candidates to {CSV_PATH}")
    print(f"Wrote audit summary to {SUMMARY_PATH}")


def _read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fp:
        return [json.loads(line) for line in fp]


def _build_csv_row(record: dict, reasons: list[str]) -> dict:
    suggestion = _suggest_label(record)
    text_concat = _concat_text(record)
    return {
        "row_index": record["row_index"],
        "group_id": record["group_id"],
        "error_type": record["error_type"],
        "original_label": record["true_label"],
        "fraud_probability": round(record["fraud_probability"], 4),
        "title": record.get("title") or "",
        "location": record.get("location") or "",
        "company_profile_present": int(bool(record.get("company_profile"))),
        "has_company_logo": record.get("has_company_logo"),
        "telecommuting": record.get("telecommuting"),
        "combined_length": record.get("combined_length"),
        "selection_reason": ",".join(reasons),
        "suggested_label": suggestion["label"],
        "suggested_category": suggestion["category"],
        "suggested_confidence": suggestion["confidence"],
        "suggested_justification": suggestion["justification"],
        "description_first_240": (record.get("description") or "")[:240],
        "company_profile_first_120": (record.get("company_profile") or "")[:120],
        "text_signal_summary": _summarize_signals(text_concat),
        "user_confirmed_label": "",
        "user_notes": "",
    }


def _suggest_label(record: dict) -> dict:
    """Heuristic-driven initial opinion.

    Returns a dict with `label`, `category`, `confidence` (low/med/high) and a
    short `justification` string. The reviewer is expected to override these.
    """
    gid = record["group_id"]
    et = record["error_type"]
    original = record["true_label"]
    text = _concat_text(record).lower()

    if gid in PLACEHOLDER_GROUP_IDS or _matches_any(text, PLACEHOLDER_MARKERS):
        return _suggestion(
            label=0,
            category="placeholder_record",
            confidence="high",
            justification="Texto e/ou marcadores indicam registro placeholder, "
            "não anúncio real.",
        )

    if gid in CARTWRIGHT_GROUP_IDS:
        return _suggestion(
            label=1,
            category="repeated_template_fraud",
            confidence="high",
            justification="Template Cartwright Property Mgmt repetido em "
            "múltiplas cidades; padrão clássico de fraude WFH polida.",
        )

    if gid in SYDNEY_CASUAL_GROUP_IDS:
        return _suggestion(
            label=1,
            category="probable_label_noise_pro_fraud",
            confidence="high",
            justification="Sydney casual/part-time com texto canônico de fake "
            "casual job (no skills, energy/enthusiasm, $430/week).",
        )

    scammy_hits = _count_matches(text, SCAMMY_TEXT_PATTERNS)
    jargon_hits = _count_matches(text, PRO_JARGON_PATTERNS)

    if et == "false_positive":
        if scammy_hits >= 2:
            return _suggestion(
                label=1,
                category="probable_label_noise_pro_fraud",
                confidence="med",
                justification=f"Texto com {scammy_hits} padrões scammy; rótulo "
                "0 parece incorreto.",
            )
        if jargon_hits >= 1 and record.get("combined_length", 0) > 600:
            return _suggestion(
                label=0,
                category="legitimate_low_information",
                confidence="high",
                justification=f"Jargão profissional ({jargon_hits} matches) e "
                "texto técnico detalhado; FP por falta de metadata.",
            )
        if record.get("combined_length", 0) > 1500:
            return _suggestion(
                label=0,
                category="legitimate_well_formed",
                confidence="med",
                justification="Texto longo e estruturado sem sinais scammy.",
            )
        return _suggestion(
            label=0,
            category="ambiguous_review_required",
            confidence="low",
            justification="Sem sinais fortes em nenhuma direção; revisão "
            "humana necessária.",
        )

    # error_type == "false_negative"
    if scammy_hits >= 2:
        return _suggestion(
            label=1,
            category="missed_fraud_low_signal_model",
            confidence="high",
            justification=f"Texto com {scammy_hits} padrões scammy explícitos; "
            "rótulo 1 confirmado, modelo errou.",
        )
    if jargon_hits >= 2 and record.get("company_profile_len", 0) > 400:
        return _suggestion(
            label=0,
            category="probable_label_noise_pro_legit",
            confidence="med",
            justification=f"Jargão técnico ({jargon_hits} matches) e perfil de "
            "empresa substancial; texto parece legítimo, possível ruído.",
        )
    if "consulting" in text and "send your resume" in text:
        return _suggestion(
            label=1,
            category="possible_resume_harvesting",
            confidence="med",
            justification="Padrão de staffing/consulting com pedido direto de "
            "currículo via email; provável coleta de PII.",
        )
    return _suggestion(
        label=original,
        category="ambiguous_review_required",
        confidence="low",
        justification="Sem padrão claro; manter rótulo original até revisão.",
    )


def _suggestion(*, label: int, category: str, confidence: str, justification: str) -> dict:
    return {
        "label": label,
        "category": category,
        "confidence": confidence,
        "justification": justification,
    }


def _concat_text(record: dict) -> str:
    parts = [
        record.get("title") or "",
        record.get("company_profile") or "",
        record.get("description") or "",
        record.get("requirements") or "",
        record.get("benefits") or "",
    ]
    return " ".join(parts)


def _count_matches(text: str, patterns: list[str]) -> int:
    return sum(1 for p in patterns if re.search(p, text, flags=re.IGNORECASE))


def _matches_any(text: str, patterns: list[str]) -> bool:
    return any(re.search(p, text, flags=re.IGNORECASE) for p in patterns)


def _summarize_signals(text: str) -> str:
    parts = []
    scammy = _count_matches(text, SCAMMY_TEXT_PATTERNS)
    jargon = _count_matches(text, PRO_JARGON_PATTERNS)
    if scammy:
        parts.append(f"scammy:{scammy}")
    if jargon:
        parts.append(f"jargon:{jargon}")
    parts.append(f"urls:{text.count('#URL_')}")
    parts.append(f"emails:{text.count('#EMAIL_')}")
    parts.append(f"phones:{text.count('#PHONE_')}")
    return " ".join(parts)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_summary(path: Path, rows: list[dict]) -> None:
    cat_counts = Counter(r["suggested_category"] for r in rows)
    err_counts = Counter(r["error_type"] for r in rows)
    flip_counts = Counter(
        (r["error_type"], int(r["original_label"]) != int(r["suggested_label"]))
        for r in rows
    )

    flip_fp = flip_counts[("false_positive", True)]
    keep_fp = flip_counts[("false_positive", False)]
    flip_fn = flip_counts[("false_negative", True)]
    keep_fn = flip_counts[("false_negative", False)]

    lines = [
        "# Audit summary (heuristic-driven initial opinion)",
        "",
        "Generated by `experiments/build_audit_set.py`. Counts reflect this "
        "script's _suggestion_, not a confirmed audit.",
        "",
        "## Totals",
        "",
        f"- Total candidates: **{len(rows)}**",
        f"- False positives in set: **{err_counts['false_positive']}** "
        f"(suggested flip → fraud: {flip_fp}, keep legit: {keep_fp})",
        f"- False negatives in set: **{err_counts['false_negative']}** "
        f"(suggested flip → legit: {flip_fn}, keep fraud: {keep_fn})",
        "",
        "## Suggested categories",
        "",
        "| Category | Count |",
        "|---|---:|",
    ]
    for cat, count in cat_counts.most_common():
        lines.append(f"| `{cat}` | {count} |")

    lines += [
        "",
        "## Categories: meaning",
        "",
        "- `repeated_template_fraud` — fraude rotulada 1; modelo errou (FN). "
        "Manter como fraude; serve de base para reweighting.",
        "- `probable_label_noise_pro_fraud` — exemplo rotulado 0 mas texto "
        "indica fraude (Sydney casual, MLM dealer, aggregator). Hipótese de "
        "label noise: se confirmado, FLIP para 1.",
        "- `probable_label_noise_pro_legit` — exemplo rotulado 1 mas texto "
        "indica legitimidade (hospital regional, ofertas corporativas). "
        "Hipótese de label noise: se confirmado, FLIP para 0.",
        "- `legitimate_low_information` — FP legítimo: vocabulário técnico "
        "específico, empresa pequena sem metadata. Manter 0.",
        "- `legitimate_well_formed` — FP legítimo bem estruturado. Manter 0.",
        "- `placeholder_record` — registro sem conteúdo real (\"Rohan will "
        "fill in\"). Remover do dataset ou flagar.",
        "- `missed_fraud_low_signal_model` — fraude real que o modelo perde "
        "por confiar em metadata. Manter 1.",
        "- `possible_resume_harvesting` — staffing/consulting com pedido de "
        "currículo via Skype/email. Provável fraude.",
        "- `ambiguous_review_required` — sem sinal forte; humano decide.",
        "",
        "## How to use this CSV",
        "",
        "1. Open `audit_candidates.csv` em uma planilha.",
        "2. Para cada linha, ler `description_first_240`, "
        "`company_profile_first_120` e `text_signal_summary`.",
        "3. Preencher `user_confirmed_label` (0 ou 1) e `user_notes`.",
        "4. Re-rodar o sumário com `python experiments/audit_summary_report.py` "
        "(a ser criado no próximo passo) para ver taxa de noise real.",
        "",
        "## Selection rules used",
        "",
        "- FPs com `fraud_probability > 0.75`",
        "- FNs com `fraud_probability < 0.20`",
        "- Cluster Cartwright (`d6d5d05f…`, `e284ac8a…`) completo",
        "- Sydney Casual/Part-Time (`51e35ede…`, `d66baa99…`)",
        "- Placeholder `Boys & Girls Club` (`507e1bb0…`)",
        f"- Top {NEAR_MISS_FN_SAMPLE} near-miss FNs por probabilidade ascendente",
    ]

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
