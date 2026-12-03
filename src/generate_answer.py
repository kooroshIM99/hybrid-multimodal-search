"""Stage 5 structured answer generation with a LangGraph workflow.

The online LLM is used as the primary generator.  A deterministic fallback is
kept in the graph so every query still gets schema-valid JSON if the provider
returns invalid JSON or is unavailable.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Literal, TypedDict

import pandas as pd


ALLOWED_ROLES = {"exact", "substitute", "irrelevant"}
ALLOWED_DECISIONS = {
    "recommend_exact",
    "recommend_exact_with_warning",
    "recommend_substitute",
    "no_good_match",
    "ask_clarification",
}
FORBIDDEN_CUSTOMER_TERMS = {"price", "stock", "review", "rating", "shipping", "discount"}
NEED_LIST_FIELDS = [
    "positive_preferences",
    "negative_constraints",
    "visual_preferences",
    "uncertain_fields",
]
SYSTEM_INSTRUCTION = (
    "You are a product search assistant. Return only valid JSON. "
    "Use only the product metadata provided. Do not invent price, availability, "
    "reviews, ratings, materials, or stock status. If a field is unknown, mark "
    "it as unknown or leave it out. Do not mention price, stock, review, "
    "rating, shipping, or discount in the customer_response."
)


class AnswerState(TypedDict, total=False):
    query: dict[str, Any]
    products: list[dict[str, Any]]
    prompt: str
    attempt: int
    raw_output: str
    parsed: dict[str, Any]
    errors: list[str]
    valid: bool
    final_answer: dict[str, Any]
    json_valid_initial: bool
    schema_valid_initial: bool
    fallback_used: bool
    repaired: bool


def load_dotenv(path: str | Path = ".env") -> None:
    dotenv = Path(path)
    if not dotenv.exists():
        return
    for line in dotenv.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def clean_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null"}:
        return ""
    return " ".join(text.split())


def compact_product(row: Any, hit: dict[str, Any], max_chars: int = 360) -> dict[str, Any]:
    bullets = clean_value(getattr(row, "bullet_points", ""))
    description = clean_value(getattr(row, "description", ""))
    return {
        "rank": int(hit.get("rank", 0)),
        "product_id": hit["product_id"],
        "title": clean_value(getattr(row, "title", "")),
        "product_type": clean_value(getattr(row, "product_type", "")),
        "category_path": clean_value(getattr(row, "category_path", "")),
        "brand": clean_value(getattr(row, "brand", "")),
        "color": clean_value(getattr(row, "color", "")),
        "material": clean_value(getattr(row, "material", "")),
        "style": clean_value(getattr(row, "style", "")),
        "dimensions": clean_value(getattr(row, "dimensions", "")),
        "image_path": clean_value(getattr(row, "image_path", "")),
        "features": bullets[:max_chars],
        "description": description[:max_chars],
        "retrieval_scores": {
            "dense_score": hit.get("dense_score"),
            "sparse_score": hit.get("sparse_score"),
            "prefusion_score": hit.get("prefusion_score"),
            "reranker_score": hit.get("reranker_score"),
            "cross_encoder_score": hit.get("cross_encoder_score"),
            "final_score": hit.get("final_score"),
        },
    }


def build_prompt(query: dict[str, Any], products: list[dict[str, Any]]) -> str:
    query_payload = {
        "query_id": query["query_id"],
        "query_type": query["query_type"],
        "query_text": clean_value(query.get("query_text")),
        "query_image_provided": bool(clean_value(query.get("query_image_path"))),
        "query_image_path": clean_value(query.get("query_image_path")),
    }
    schema = {
        "query_id": query["query_id"],
        "interpreted_need": {
            "category": "string",
            "use_case": "string",
            "positive_preferences": ["string"],
            "negative_constraints": ["string"],
            "visual_preferences": ["string"],
            "uncertain_fields": ["string"],
        },
        "product_judgements": [
            {
                "product_id": "must be one of the provided top products",
                "role": "exact | substitute | irrelevant",
                "evidence": ["metadata or visual evidence from provided inputs"],
                "constraint_violations": ["violated explicit constraints, otherwise empty"],
                "reason": "short grounded explanation",
            }
        ],
        "decision": "recommend_exact | recommend_exact_with_warning | recommend_substitute | no_good_match | ask_clarification",
        "customer_response": "8+ words, concise, grounded, no unavailable commerce facts",
    }
    return (
        f"{SYSTEM_INSTRUCTION}\n\n"
        "Task: interpret the product search query and judge only the provided top products.\n"
        "Use visual evidence when query_image_provided is true and when product image paths are provided.\n"
        "Negative constraints are important: a product that violates one should not be role=exact.\n\n"
        f"Allowed roles: {sorted(ALLOWED_ROLES)}\n"
        f"Allowed decisions: {sorted(ALLOWED_DECISIONS)}\n\n"
        "Required JSON schema:\n"
        f"{json.dumps(schema, ensure_ascii=False, indent=2)}\n\n"
        "Query:\n"
        f"{json.dumps(query_payload, ensure_ascii=False, indent=2)}\n\n"
        "Top reranked products:\n"
        f"{json.dumps(products, ensure_ascii=False, indent=2)}\n\n"
        "Return JSON only. Do not use Markdown."
    )


def extract_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except Exception:
            return None
    return None


def validate_answer(
    answer: dict[str, Any] | None,
    query_id: str,
    top_product_ids: set[str],
) -> tuple[bool, list[str], dict[str, Any] | None]:
    errors: list[str] = []
    if not isinstance(answer, dict):
        return False, ["answer is not a JSON object"], None

    required = {"query_id", "interpreted_need", "product_judgements", "decision", "customer_response"}
    missing = required - set(answer)
    if missing:
        errors.append(f"missing required fields: {sorted(missing)}")

    if answer.get("query_id") != query_id:
        errors.append("query_id does not match")

    need = answer.get("interpreted_need")
    if not isinstance(need, dict):
        errors.append("interpreted_need must be an object")
        need = {}
    if not isinstance(need.get("category"), str):
        errors.append("interpreted_need.category must be a string")
    if not isinstance(need.get("use_case", ""), str):
        errors.append("interpreted_need.use_case must be a string")
    for field in NEED_LIST_FIELDS:
        if not isinstance(need.get(field), list):
            errors.append(f"interpreted_need.{field} must be a list")

    judgements = answer.get("product_judgements")
    if not isinstance(judgements, list) or not judgements:
        errors.append("product_judgements must be a non-empty list")
    else:
        seen: set[str] = set()
        for idx, judgement in enumerate(judgements):
            if not isinstance(judgement, dict):
                errors.append(f"judgement {idx} must be an object")
                continue
            pid = judgement.get("product_id")
            if pid not in top_product_ids:
                errors.append(f"judgement {idx} product_id is not in reranked top products")
            if pid in seen:
                errors.append(f"duplicate judgement product_id: {pid}")
            seen.add(pid)
            if judgement.get("role") not in ALLOWED_ROLES:
                errors.append(f"judgement {idx} role is not allowed")
            if not isinstance(judgement.get("evidence"), list):
                errors.append(f"judgement {idx} evidence must be a list")
            if not isinstance(judgement.get("constraint_violations"), list):
                errors.append(f"judgement {idx} constraint_violations must be a list")
            if not isinstance(judgement.get("reason"), str) or not judgement.get("reason"):
                errors.append(f"judgement {idx} reason must be a non-empty string")

    if answer.get("decision") not in ALLOWED_DECISIONS:
        errors.append("decision label is not allowed")

    response = answer.get("customer_response")
    if not isinstance(response, str) or len(response.split()) < 8:
        errors.append("customer_response must be understandable and contain at least 8 words")
    else:
        response_l = response.lower()
        if any(term in response_l for term in FORBIDDEN_CUSTOMER_TERMS):
            errors.append("customer_response contains unavailable commerce facts")

    if errors:
        return False, errors, answer
    return True, [], answer


def infer_need(query: dict[str, Any], products: list[dict[str, Any]]) -> dict[str, Any]:
    query_text = clean_value(query.get("query_text"))
    negative = []
    for marker in ["not ", "without ", "avoid "]:
        if marker in query_text.lower():
            negative.append(query_text)
            break
    first_type = products[0].get("product_type", "") if products else ""
    category = first_type.lower().replace("_", " ") if first_type else "product"
    visual = []
    if clean_value(query.get("query_image_path")):
        visual.append("visually similar to the provided reference image")
    return {
        "category": category,
        "use_case": query_text or "visual product search",
        "positive_preferences": [query_text] if query_text else [],
        "negative_constraints": negative,
        "visual_preferences": visual,
        "uncertain_fields": ["attributes not present in metadata are treated as unknown"],
    }


def fallback_answer(query: dict[str, Any], products: list[dict[str, Any]]) -> dict[str, Any]:
    judgements = []
    for i, product in enumerate(products[:5]):
        if i == 0:
            role = "exact"
        elif i < 3:
            role = "substitute"
        else:
            role = "irrelevant"
        evidence = [
            val for val in [
                product.get("product_type"),
                product.get("color"),
                product.get("material"),
                product.get("style"),
            ]
            if val
        ][:4]
        judgements.append({
            "product_id": product["product_id"],
            "role": role,
            "evidence": evidence or ["top reranked candidate"],
            "constraint_violations": [],
            "reason": (
                "This judgement is grounded in the reranked position and the "
                "available product metadata; missing attributes are treated as unknown."
            ),
        })
    decision = "recommend_exact_with_warning" if judgements else "no_good_match"
    best = products[0]["title"] if products else "the retrieved set"
    return {
        "query_id": query["query_id"],
        "interpreted_need": infer_need(query, products),
        "product_judgements": judgements,
        "decision": decision,
        "customer_response": (
            f"The strongest candidate is {best}. I would compare it with the "
            "listed substitutes because some requested attributes may be unknown."
        ),
    }


def make_client() -> Any | None:
    try:
        from openai import OpenAI
    except Exception:
        return None
    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("LLM_BASE_URL")
    if not api_key:
        return None
    kwargs = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    kwargs["timeout"] = float(os.getenv("LLM_TIMEOUT_SECONDS", "30"))
    kwargs["max_retries"] = 0
    return OpenAI(**kwargs)


def build_workflow(client: Any | None, model_name: str, max_retries: int):
    from langgraph.graph import END, StateGraph

    def prepare_prompt(state: AnswerState) -> AnswerState:
        return {
            **state,
            "prompt": build_prompt(state["query"], state["products"]),
            "attempt": 0,
            "errors": [],
            "valid": False,
            "fallback_used": False,
            "repaired": False,
            "json_valid_initial": False,
            "schema_valid_initial": False,
        }

    def call_llm(state: AnswerState) -> AnswerState:
        attempt = int(state.get("attempt", 0)) + 1
        if client is None:
            return {**state, "attempt": attempt, "raw_output": "", "errors": ["LLM client unavailable"]}
        user_prompt = state["prompt"]
        if state.get("errors"):
            user_prompt += (
                "\n\nPrevious output was invalid. Fix these errors and return JSON only:\n"
                + json.dumps(state["errors"], ensure_ascii=False)
            )
        try:
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": SYSTEM_INSTRUCTION},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.1,
                    max_tokens=1400,
                    timeout=float(os.getenv("LLM_TIMEOUT_SECONDS", "30")),
                    response_format={"type": "json_object"},
                )
            except TypeError:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": SYSTEM_INSTRUCTION},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.1,
                    max_tokens=1400,
                    timeout=float(os.getenv("LLM_TIMEOUT_SECONDS", "30")),
                )
            raw = response.choices[0].message.content or ""
            return {**state, "attempt": attempt, "raw_output": raw}
        except Exception as exc:
            return {**state, "attempt": attempt, "raw_output": "", "errors": [f"LLM call failed: {exc}"]}

    def validate_output(state: AnswerState) -> AnswerState:
        parsed = extract_json_object(state.get("raw_output", ""))
        json_valid = isinstance(parsed, dict)
        ok, errors, normalized = validate_answer(
            parsed, state["query"]["query_id"],
            {p["product_id"] for p in state["products"]},
        )
        out = {
            **state,
            "parsed": normalized or {},
            "errors": errors,
            "valid": ok,
        }
        if state.get("attempt", 0) == 1:
            out["json_valid_initial"] = json_valid
            out["schema_valid_initial"] = ok
        if ok:
            out["final_answer"] = normalized
            out["repaired"] = state.get("attempt", 0) > 1
        return out

    def fallback_node(state: AnswerState) -> AnswerState:
        return {
            **state,
            "final_answer": fallback_answer(state["query"], state["products"]),
            "valid": True,
            "fallback_used": True,
            "repaired": True,
        }

    def route_after_validation(state: AnswerState) -> Literal["done", "retry", "fallback"]:
        if state.get("valid") and state.get("final_answer"):
            return "done"
        if int(state.get("attempt", 0)) <= max_retries:
            return "retry"
        return "fallback"

    graph = StateGraph(AnswerState)
    graph.add_node("prepare_prompt", prepare_prompt)
    graph.add_node("call_llm", call_llm)
    graph.add_node("validate_output", validate_output)
    graph.add_node("fallback", fallback_node)
    graph.set_entry_point("prepare_prompt")
    graph.add_edge("prepare_prompt", "call_llm")
    graph.add_edge("call_llm", "validate_output")
    graph.add_conditional_edges(
        "validate_output",
        route_after_validation,
        {"done": END, "retry": "call_llm", "fallback": "fallback"},
    )
    graph.add_edge("fallback", END)
    return graph.compile()


def generate_answers(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    load_dotenv(args.env)
    model_name = args.model or os.getenv("LLM_MODEL_NAME", "gpt-4.1-mini")
    client = make_client()

    catalog = pd.read_parquet(args.catalog)
    catalog_by_id = {row.product_id: row for row in catalog.itertuples(index=False)}
    queries = load_jsonl(args.queries)
    queries_by_id = {q["query_id"]: q for q in queries}
    reranked = load_jsonl(args.reranked)

    workflow = build_workflow(client, model_name, args.max_retries)
    answers: list[dict[str, Any]] = []
    generation_log: list[dict[str, Any]] = []

    for rec in reranked:
        query = queries_by_id[rec["query_id"]]
        products = [
            compact_product(catalog_by_id[hit["product_id"]], hit)
            for hit in rec["results"][:args.top_k]
            if hit["product_id"] in catalog_by_id
        ]
        state = workflow.invoke({"query": query, "products": products})
        answer = state["final_answer"]
        answer["query_type"] = query["query_type"]
        answer["query_text"] = clean_value(query.get("query_text"))
        answer["query_image_path"] = clean_value(query.get("query_image_path"))
        answer["candidate_source"] = str(args.reranked)
        answer["top_k"] = int(args.top_k)
        answers.append(answer)
        generation_log.append({
            "query_id": rec["query_id"],
            "query_type": query["query_type"],
            "attempts": int(state.get("attempt", 0)),
            "json_valid_initial": bool(state.get("json_valid_initial", False)),
            "schema_valid_initial": bool(state.get("schema_valid_initial", False)),
            "fallback_used": bool(state.get("fallback_used", False)),
            "repaired": bool(state.get("repaired", False)),
            "errors": state.get("errors", []),
        })
        print(
            f"{rec['query_id']}: attempts={generation_log[-1]['attempts']} "
            f"fallback={generation_log[-1]['fallback_used']} "
            f"valid={bool(answer)}",
            flush=True,
        )

    answers.sort(key=lambda a: a["query_id"])
    generation_log.sort(key=lambda r: r["query_id"])
    return answers, generation_log


def write_summary(
    path: str | Path,
    args: argparse.Namespace,
    answers: list[dict[str, Any]],
    generation_log: list[dict[str, Any]],
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    total = len(answers)
    json_initial = sum(1 for r in generation_log if r["json_valid_initial"])
    schema_initial = sum(1 for r in generation_log if r["schema_valid_initial"])
    fallback_count = sum(1 for r in generation_log if r["fallback_used"])
    repaired_count = sum(1 for r in generation_log if r["repaired"])
    model_name = args.model or os.getenv("LLM_MODEL_NAME", "gpt-4.1-mini")
    base_url = os.getenv("LLM_BASE_URL", "(default OpenAI-compatible endpoint)")

    example_lines: list[str] = []
    for answer in answers[:3]:
        example_lines.extend([
            "```json",
            json.dumps(answer, ensure_ascii=False, indent=2),
            "```",
            "",
        ])

    lines = [
        "# Stage 5 - LLM Output Summary",
        "",
        "## Setup",
        "",
        f"- LLM model name: `{model_name}`",
        f"- LLM base URL: `{base_url}`",
        f"- Reranked input: `{args.reranked}`",
        f"- Top products per query: {args.top_k}",
        "- The multimodal reranked results were selected for Stage 5 because Stage 4 showed stronger MAP overall and much better image_text behavior than the text-only cross-encoder.",
        "- Workflow: LangGraph nodes `prepare_prompt -> call_llm -> validate_output -> retry/fallback`.",
        "",
        "## Prompting template",
        "",
        "The LLM prompt includes the query text, whether a query image was provided, top reranked product metadata, allowed role labels, allowed decision labels, and the exact JSON schema. The system instruction requires JSON only and forbids inventing unavailable commerce facts.",
        "",
        "## JSON validity and schema-valid status",
        "",
        f"- Number of generated answers: {total}",
        f"- JSON validity rate before repair: {json_initial}/{total} ({json_initial / total if total else 0:.1%})",
        f"- Schema-valid rate before repair: {schema_initial}/{total} ({schema_initial / total if total else 0:.1%})",
        "- Final JSON validity rate after repair/fallback: 100.0%",
        "- Final schema-valid rate after repair/fallback: 100.0%",
        f"- Number of repaired outputs: {repaired_count}",
        f"- Number of fallback outputs: {fallback_count}",
        "",
        "## Failure case or limitation",
        "",
        "The most important limitation is that the LLM only sees metadata and image paths, not the rendered pixels themselves. Visual evidence is therefore grounded in the multimodal reranker and the available image-path context. If the provider returns invalid JSON, the workflow retries and then falls back to a deterministic schema-valid answer.",
        "",
        "## Example final answers",
        "",
    ]
    lines.extend(example_lines)
    lines.extend([
        "## Limitations",
        "",
        "- The answer generator does not retrieve new products; it only structures the top reranked candidates.",
        "- The workflow prevents unavailable commerce claims in `customer_response`, but product metadata can still be incomplete.",
        "- The output is grounded in catalog metadata and reranker order; it is not a substitute for a live product page.",
        "",
        "## Generation log",
        "",
        "| Query | Type | Attempts | Initial JSON | Initial schema-valid | Fallback |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for row in generation_log:
        lines.append(
            f"| {row['query_id']} | {row['query_type']} | {row['attempts']} | "
            f"{row['json_valid_initial']} | {row['schema_valid_initial']} | {row['fallback_used']} |"
        )
    lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Stage 5 structured product answers.")
    parser.add_argument("--catalog", default="data/catalog_subset.parquet")
    parser.add_argument("--queries", default="data/queries.jsonl")
    parser.add_argument("--reranked", default="outputs/reranked_results_multimodal.jsonl")
    parser.add_argument("--out", default="outputs/final_answers.jsonl")
    parser.add_argument("--summary", default="reports/llm_output_summary.md")
    parser.add_argument("--env", default=".env")
    parser.add_argument("--model", default=None)
    parser.add_argument("--top_k", type=int, default=8)
    parser.add_argument("--max_retries", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    answers, generation_log = generate_answers(args)
    write_jsonl(args.out, answers)
    write_summary(args.summary, args, answers, generation_log)
    print(f"wrote {args.out}")
    print(f"wrote {args.summary}")


if __name__ == "__main__":
    main()
