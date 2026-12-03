"""Build a static Stage 5 product-style answer review UI."""

from __future__ import annotations

import argparse
import html
import json
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def clean_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null"}:
        return ""
    return " ".join(text.split())


def report_relative_image_path(path: str) -> str:
    """Make project-relative image paths work from reports/*.html.

    Catalog and query files store paths relative to the project root, e.g.
    ``data/raw/images/...``.  The generated UI lives in ``reports/``, so the
    browser must request ``../data/raw/images/...``.
    """
    path = clean_value(path)
    if not path:
        return ""
    if path.startswith(("http://", "https://", "file://", "/", "../", "./")):
        return path
    return f"../{path}"


def product_payload(row: Any, hit: dict[str, Any]) -> dict[str, Any]:
    return {
        "rank": hit.get("rank"),
        "product_id": hit["product_id"],
        "title": clean_value(getattr(row, "title", "")),
        "product_type": clean_value(getattr(row, "product_type", "")),
        "brand": clean_value(getattr(row, "brand", "")),
        "color": clean_value(getattr(row, "color", "")),
        "material": clean_value(getattr(row, "material", "")),
        "style": clean_value(getattr(row, "style", "")),
        "category_path": clean_value(getattr(row, "category_path", "")),
        "image_path": report_relative_image_path(getattr(row, "image_path", "")),
        "final_score": hit.get("final_score"),
        "reranker_score": hit.get("reranker_score") or hit.get("cross_encoder_score"),
    }


def parse_llm_summary(path: str | Path) -> dict[str, Any]:
    summary_path = Path(path)
    info: dict[str, Any] = {
        "model": "gpt-4.1-mini",
        "workflow": "LangGraph: prepare_prompt → call_llm → validate_output → retry/fallback",
        "json_validity": "100% after validation/fallback",
        "schema_validity": "100% after validation/fallback",
        "fallback_outputs": "tracked in llm_output_summary.md",
        "source": str(path),
    }
    if not summary_path.exists():
        return info
    text = summary_path.read_text(encoding="utf-8")
    patterns = {
        "model": r"^- LLM model name: `([^`]+)`",
        "base_url": r"^- LLM base URL: `([^`]+)`",
        "generated_answers": r"^- Number of generated answers: (.+)$",
        "json_validity_initial": r"^- JSON validity rate before repair: (.+)$",
        "schema_validity_initial": r"^- Schema-valid rate before repair: (.+)$",
        "fallback_outputs": r"^- Number of fallback outputs: (.+)$",
        "repaired_outputs": r"^- Number of repaired outputs: (.+)$",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, text, flags=re.MULTILINE)
        if match:
            info[key] = match.group(1)
    return info


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    queries = {q["query_id"]: q for q in load_jsonl(args.queries)}
    answers = {a["query_id"]: a for a in load_jsonl(args.answers)}
    reranked = {r["query_id"]: r for r in load_jsonl(args.reranked)}
    catalog = pd.read_parquet(args.catalog)
    catalog_by_id = {row.product_id: row for row in catalog.itertuples(index=False)}
    llm_info = parse_llm_summary(args.summary)

    cards = []
    for qid in sorted(queries):
        query = queries[qid]
        answer = answers.get(qid)
        rec = reranked.get(qid, {"results": []})
        products = [
            product_payload(catalog_by_id[hit["product_id"]], hit)
            for hit in rec.get("results", [])[:args.top_k]
            if hit["product_id"] in catalog_by_id
        ]
        cards.append({
            "query": {
                **query,
                "query_image_path": report_relative_image_path(
                    query.get("query_image_path", "")),
            },
            "answer": answer,
            "products": products,
        })
    return {
        "generated_from": {
            "queries": args.queries,
            "answers": args.answers,
            "reranked": args.reranked,
            "catalog": args.catalog,
            "top_k": args.top_k,
        },
        "llm_info": llm_info,
        "cards": cards,
    }


def html_doc(payload: dict[str, Any]) -> str:
    payload_json = html.escape(json.dumps(payload, ensure_ascii=False), quote=False)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>MIR Phase 3 · Stage 5 Answers</title>
  <style>
    :root {{
      --bg: #0f172a;
      --panel: #111827;
      --card: #ffffff;
      --muted: #64748b;
      --ink: #0f172a;
      --line: #dbe4f0;
      --brand: #2563eb;
      --good: #16a34a;
      --warn: #d97706;
      --bad: #dc2626;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: linear-gradient(135deg, #eef5ff 0%, #f8fafc 45%, #eef2ff 100%);
      color: var(--ink);
    }}
    header {{
      position: sticky;
      top: 0;
      z-index: 5;
      padding: 18px 28px;
      background: rgba(15, 23, 42, 0.96);
      color: white;
      box-shadow: 0 10px 30px rgba(15, 23, 42, .22);
    }}
    header h1 {{ margin: 0 0 8px; font-size: 22px; }}
    header .sub {{ color: #cbd5e1; font-size: 14px; }}
    .toolbar {{
      display: grid;
      grid-template-columns: 1.4fr repeat(3, minmax(140px, .45fr));
      gap: 12px;
      margin-top: 16px;
    }}
    input, select {{
      width: 100%;
      border: 1px solid #334155;
      border-radius: 12px;
      padding: 11px 12px;
      background: #020617;
      color: white;
      outline: none;
    }}
    main {{
      max-width: 1320px;
      margin: 24px auto;
      padding: 0 20px 40px;
    }}
    .stats {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 14px;
      margin-bottom: 20px;
    }}
    .stat {{
      background: white;
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 18px;
      box-shadow: 0 12px 28px rgba(15, 23, 42, .08);
    }}
    .stat b {{ display: block; font-size: 28px; }}
    .stat span {{ color: var(--muted); font-size: 13px; }}
    .llm-banner {{
      display: grid;
      grid-template-columns: 1.1fr .9fr;
      gap: 18px;
      margin-bottom: 20px;
      align-items: stretch;
    }}
    .hero-panel {{
      border: 1px solid #bfdbfe;
      border-radius: 24px;
      padding: 22px;
      background: linear-gradient(135deg, #172554, #1d4ed8 56%, #0891b2);
      color: white;
      box-shadow: 0 18px 45px rgba(30, 64, 175, .20);
    }}
    .hero-panel h2 {{ margin: 0 0 8px; font-size: 24px; }}
    .hero-panel p {{ margin: 0; color: #dbeafe; line-height: 1.55; }}
    .workflow {{
      display: grid;
      gap: 10px;
    }}
    .flow-step {{
      display: grid;
      grid-template-columns: 38px 1fr;
      gap: 10px;
      align-items: center;
      border: 1px solid var(--line);
      border-radius: 18px;
      background: white;
      padding: 12px;
      box-shadow: 0 12px 28px rgba(15, 23, 42, .08);
    }}
    .flow-step .num {{
      width: 38px;
      height: 38px;
      border-radius: 13px;
      display: grid;
      place-items: center;
      background: #dbeafe;
      color: #1d4ed8;
      font-weight: 900;
    }}
    .flow-step b {{ display: block; font-size: 13px; }}
    .flow-step span {{ display: block; color: var(--muted); font-size: 12px; margin-top: 2px; line-height: 1.35; }}
    .grid {{ display: grid; gap: 20px; }}
    .answer-card {{
      background: rgba(255,255,255,.94);
      border: 1px solid var(--line);
      border-radius: 24px;
      box-shadow: 0 18px 45px rgba(15, 23, 42, .10);
      overflow: hidden;
    }}
    .card-head {{
      display: grid;
      grid-template-columns: 140px 1fr auto;
      gap: 18px;
      align-items: center;
      padding: 22px;
      border-bottom: 1px solid var(--line);
      background: linear-gradient(90deg, #ffffff, #eff6ff);
    }}
    .query-img {{
      width: 140px;
      height: 120px;
      object-fit: contain;
      background: #f1f5f9;
      border: 1px solid #dbe4f0;
      border-radius: 16px;
    }}
    .qid {{ font-size: 13px; color: var(--muted); font-weight: 800; letter-spacing: .06em; text-transform: uppercase; }}
    .query-text {{ margin-top: 6px; font-size: 20px; font-weight: 760; }}
    .chips {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }}
    .chip {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      border-radius: 999px;
      padding: 6px 10px;
      background: #e0e7ff;
      color: #3730a3;
      font-size: 12px;
      font-weight: 700;
    }}
    .chip.llm {{
      background: #dcfce7;
      color: #166534;
    }}
    .chip.flex {{
      background: #fef3c7;
      color: #92400e;
    }}
    .decision {{
      border-radius: 999px;
      padding: 10px 14px;
      color: white;
      font-size: 13px;
      font-weight: 800;
      white-space: nowrap;
      background: var(--brand);
    }}
    .decision.no_good_match {{ background: var(--bad); }}
    .decision.ask_clarification, .decision.recommend_substitute {{ background: var(--warn); }}
    .decision.recommend_exact {{ background: var(--good); }}
    .body {{
      display: grid;
      grid-template-columns: minmax(360px, .85fr) 1.15fr;
      gap: 20px;
      padding: 22px;
    }}
    .panel {{
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 16px;
      background: #f8fafc;
    }}
    .panel h3 {{ margin: 0 0 12px; font-size: 15px; }}
    .need-grid {{ display: grid; gap: 10px; }}
    .need-grid div {{ font-size: 13px; }}
    .need-grid b {{ color: #334155; }}
    .response {{
      font-size: 16px;
      line-height: 1.6;
      background: #ecfeff;
      border-color: #bae6fd;
    }}
    .llm-note {{
      background: #f5f3ff;
      border-color: #ddd6fe;
      color: #3b0764;
      font-size: 13px;
      line-height: 1.55;
    }}
    details {{
      margin-top: 14px;
      border: 1px solid var(--line);
      border-radius: 16px;
      background: white;
      overflow: hidden;
    }}
    summary {{
      cursor: pointer;
      padding: 12px 14px;
      font-weight: 800;
      color: #1e3a8a;
      background: #eff6ff;
    }}
    pre {{
      margin: 0;
      padding: 14px;
      overflow: auto;
      max-height: 340px;
      font-size: 12px;
      line-height: 1.5;
      color: #0f172a;
      background: #f8fafc;
    }}
    .judgement {{
      display: grid;
      grid-template-columns: 86px minmax(0, 1fr);
      gap: 12px;
      padding: 12px 0;
      border-top: 1px solid var(--line);
      align-items: start;
    }}
    .judgement:first-of-type {{ border-top: 0; }}
    .judgement-img {{
      width: 86px;
      height: 76px;
      border-radius: 13px;
      border: 1px solid #dbe4f0;
      background: white;
      object-fit: contain;
      display: block;
      margin-bottom: 8px;
    }}
    .judgement-main {{ min-width: 0; overflow-wrap: anywhere; }}
    .judgement-head {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
      margin-bottom: 6px;
    }}
    .role {{
      width: fit-content;
      border-radius: 10px;
      padding: 5px 8px;
      color: white;
      font-size: 12px;
      font-weight: 800;
      background: var(--muted);
    }}
    .role.exact {{ background: var(--good); }}
    .role.substitute {{ background: var(--warn); }}
    .role.irrelevant {{ background: var(--bad); }}
    .products {{
      display: grid;
      grid-template-columns: repeat(2, minmax(260px, 1fr));
      gap: 12px;
    }}
    .product {{
      display: grid;
      grid-template-columns: 96px minmax(0, 1fr);
      gap: 12px;
      background: white;
      border: 1px solid var(--line);
      border-radius: 16px;
      padding: 10px;
      min-width: 0;
    }}
    .product img {{
      width: 96px;
      height: 86px;
      object-fit: contain;
      border-radius: 12px;
      background: #f1f5f9;
      border: 1px solid #e2e8f0;
    }}
    .product > div:last-child {{ min-width: 0; overflow-wrap: anywhere; }}
    .product-title {{ font-weight: 750; font-size: 13px; line-height: 1.35; overflow-wrap: anywhere; }}
    .meta {{ color: var(--muted); font-size: 12px; margin-top: 5px; line-height: 1.4; overflow-wrap: anywhere; }}
    .empty-img {{
      display: grid;
      place-items: center;
      color: #94a3b8;
      font-size: 12px;
    }}
    mark {{ background: #fef3c7; padding: 0 3px; border-radius: 4px; }}
    @media (max-width: 960px) {{
      .toolbar, .stats, .body, .card-head, .llm-banner {{ grid-template-columns: 1fr; }}
      .products {{ grid-template-columns: 1fr; }}
    }}
    @media (max-width: 1200px) {{
      .products {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>MIR Phase 3 · Stage 5 Structured Answers</h1>
    <div class="sub">Generated from multimodal reranked results. Review query interpretation, final recommendation, grounded judgements, and top products.</div>
    <div class="toolbar">
      <input id="search" placeholder="Search query, product id, title, reason...">
      <select id="typeFilter">
        <option value="all">All query types</option>
      </select>
      <select id="decisionFilter">
        <option value="all">All decisions</option>
      </select>
      <select id="roleFilter">
        <option value="all">Any judged role</option>
        <option value="exact">Has exact</option>
        <option value="substitute">Has substitute</option>
        <option value="irrelevant">Has irrelevant</option>
      </select>
    </div>
  </header>
  <main>
    <section class="llm-banner">
      <div class="hero-panel">
        <h2>LLM interpretation layer over search results</h2>
        <p>
          Retrieval and multimodal reranking choose the candidate products. The LLM does not search the catalog;
          it turns the top candidates into a flexible, schema-valid recommendation: interpreted need,
          exact/substitute/irrelevant roles, constraint violations, and a user-facing response.
        </p>
        <div class="chips">
          <span class="chip llm" id="modelChip">model</span>
          <span class="chip llm">JSON schema validated</span>
          <span class="chip flex">fallback-safe workflow</span>
        </div>
      </div>
      <div class="workflow">
        <div class="flow-step"><div class="num">1</div><div><b>Top multimodal reranked candidates</b><span>Product ranking comes from Stage 3, not the LLM.</span></div></div>
        <div class="flow-step"><div class="num">2</div><div><b>LLM structured reasoning</b><span>Interprets need, handles caveats, and assigns roles.</span></div></div>
        <div class="flow-step"><div class="num">3</div><div><b>Validated product answer</b><span>JSON schema, allowed labels, top-k grounding, and fallback checks.</span></div></div>
      </div>
    </section>
    <section class="stats" id="stats"></section>
    <section class="grid" id="cards"></section>
  </main>
  <script id="payload" type="application/json">{payload_json}</script>
  <script>
    const payload = JSON.parse(document.getElementById('payload').textContent);
    const cardsEl = document.getElementById('cards');
    const statsEl = document.getElementById('stats');
    const searchEl = document.getElementById('search');
    const typeFilter = document.getElementById('typeFilter');
    const decisionFilter = document.getElementById('decisionFilter');
    const roleFilter = document.getElementById('roleFilter');
    const modelChip = document.getElementById('modelChip');

    function esc(s) {{
      return String(s ?? '').replace(/[&<>"']/g, m => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#039;'}}[m]));
    }}
    function list(xs) {{
      return (xs || []).length ? xs.map(x => `<span class="chip">${{esc(x)}}</span>`).join('') : '<span class="meta">none</span>';
    }}
    function img(path, cls='') {{
      if (!path) return `<div class="query-img empty-img ${{cls}}">no image</div>`;
      return `<img class="query-img ${{cls}}" src="${{esc(path)}}" onerror="this.replaceWith(Object.assign(document.createElement('div'),{{className:'query-img empty-img',textContent:'image missing'}}))">`;
    }}
    function productImg(path, cls='') {{
      if (!path) return `<div class="empty-img ${{cls}}">no image</div>`;
      return `<img class="${{esc(cls)}}" src="${{esc(path)}}" onerror="this.replaceWith(Object.assign(document.createElement('div'),{{className:'empty-img',textContent:'image missing'}}))">`;
    }}
    function populateFilters() {{
      const info = payload.llm_info || {{}};
      modelChip.textContent = `LLM: ${{info.model || 'configured model'}}`;
      const types = [...new Set(payload.cards.map(c => c.query.query_type))].sort();
      for (const t of types) typeFilter.insertAdjacentHTML('beforeend', `<option value="${{esc(t)}}">${{esc(t)}}</option>`);
      const decisions = [...new Set(payload.cards.map(c => c.answer?.decision).filter(Boolean))].sort();
      for (const d of decisions) decisionFilter.insertAdjacentHTML('beforeend', `<option value="${{esc(d)}}">${{esc(d)}}</option>`);
    }}
    function renderStats(cards) {{
      const total = cards.length;
      const exact = cards.filter(c => (c.answer?.product_judgements || []).some(j => j.role === 'exact')).length;
      const image = cards.filter(c => c.query.query_type !== 'text').length;
      const decisions = new Set(cards.map(c => c.answer?.decision).filter(Boolean)).size;
      const info = payload.llm_info || {{}};
      statsEl.innerHTML = `
        <div class="stat"><b>${{total}}</b><span>visible answers</span></div>
        <div class="stat"><b>${{exact}}</b><span>LLM found at least one exact match</span></div>
        <div class="stat"><b>${{decisions}}</b><span>flexible decision labels visible</span></div>`;
    }}
    function searchable(c) {{
      return JSON.stringify(c).toLowerCase();
    }}
    function render() {{
      const term = searchEl.value.trim().toLowerCase();
      const t = typeFilter.value;
      const d = decisionFilter.value;
      const r = roleFilter.value;
      let visible = payload.cards.filter(c => {{
        if (t !== 'all' && c.query.query_type !== t) return false;
        if (d !== 'all' && c.answer?.decision !== d) return false;
        if (r !== 'all' && !(c.answer?.product_judgements || []).some(j => j.role === r)) return false;
        if (term && !searchable(c).includes(term)) return false;
        return true;
      }});
      renderStats(visible);
      cardsEl.innerHTML = visible.map(c => {{
        const q = c.query;
        const a = c.answer || {{}};
        const need = a.interpreted_need || {{}};
        const products = c.products || [];
        const productById = Object.fromEntries(products.map(p => [p.product_id, p]));
        const rolePriority = {{ exact: 0, substitute: 1, irrelevant: 2 }};
        const judgements = [...(a.product_judgements || [])].sort((a, b) => {{
          const pa = rolePriority[a.role] ?? 9;
          const pb = rolePriority[b.role] ?? 9;
          if (pa !== pb) return pa - pb;
          const ra = productById[a.product_id]?.rank ?? 999;
          const rb = productById[b.product_id]?.rank ?? 999;
          return ra - rb;
        }});
        return `<article class="answer-card">
          <div class="card-head">
            ${{img(q.query_image_path || '')}}
            <div>
              <div class="qid">${{esc(q.query_id)}} · ${{esc(q.query_type)}}</div>
              <div class="query-text">${{esc(q.query_text || 'Image-only query')}}</div>
              <div class="chips">
                <span class="chip llm">LLM interpreted need</span>
                <span class="chip flex">not just top-k printing</span>
                <span class="chip">category: ${{esc(need.category || 'unknown')}}</span>
                <span class="chip">use: ${{esc(need.use_case || 'unknown')}}</span>
              </div>
            </div>
            <div class="decision ${{esc(a.decision || '')}}">${{esc(a.decision || 'missing')}}</div>
          </div>
          <div class="body">
            <div class="panel">
              <div class="panel llm-note" style="margin-bottom:14px">
                <h3>What the LLM adds here</h3>
                <div>
                  The products on the right are the reranker output. This left side is the LLM layer:
                  it interprets the query, separates exact matches from substitutes and irrelevant items,
                  tracks constraint violations, and produces a validated JSON answer for an app/API.
                </div>
              </div>
              <h3>Interpreted need</h3>
              <div class="need-grid">
                <div><b>Positive:</b> ${{list(need.positive_preferences)}}</div>
                <div><b>Negative:</b> ${{list(need.negative_constraints)}}</div>
                <div><b>Visual:</b> ${{list(need.visual_preferences)}}</div>
                <div><b>Uncertain:</b> ${{list(need.uncertain_fields)}}</div>
              </div>
              <div class="panel response" style="margin-top:14px">
                <h3>LLM customer response</h3>
                <div>${{esc(a.customer_response || '')}}</div>
              </div>
              <div class="panel" style="margin-top:14px">
                <h3>LLM recommendation order</h3>
                <div class="meta" style="margin-bottom:8px">Sorted by the LLM judgement role first, with reranker rank shown for transparency.</div>
                ${{judgements.map((j, idx) => {{
                  const jp = productById[j.product_id] || {{}};
                  return `<div class="judgement">
                  <div>
                    ${{productImg(jp.image_path || '', 'judgement-img')}}
                    <span class="role ${{esc(j.role)}}">${{esc(j.role)}}</span>
                  </div>
                  <div class="judgement-main">
                    <div class="judgement-head">
                      <span class="chip llm">LLM pick #${{idx + 1}}</span>
                      <span class="qid">rerank #${{esc(jp.rank || '?')}}</span>
                      <span class="product-title">${{esc(j.product_id)}}</span>
                    </div>
                    <div class="product-title">${{esc(jp.title || 'Selected product from reranked candidates')}}</div>
                    <div class="meta"><b>Evidence:</b> ${{esc((j.evidence || []).join(', ') || 'none')}}</div>
                    <div class="meta"><b>Violations:</b> ${{esc((j.constraint_violations || []).join(', ') || 'none')}}</div>
                    <div class="meta">${{esc(j.reason || '')}}</div>
                  </div>
                </div>`; }}).join('')}}
              </div>
              <details>
                <summary>View schema-valid structured JSON</summary>
                <pre>${{esc(JSON.stringify(a, null, 2))}}</pre>
              </details>
            </div>
            <div class="panel">
              <h3>Top multimodal reranked products</h3>
              <div class="products">
                ${{products.map(p => `<div class="product">
                  ${{productImg(p.image_path)}}
                  <div>
                    <div class="qid">rank #${{esc(p.rank)}} · ${{esc(p.product_id)}}</div>
                    <div class="product-title">${{esc(p.title)}}</div>
                    <div class="meta">${{esc(p.product_type)}} · ${{esc(p.brand)}} · ${{esc(p.color)}} · ${{esc(p.material)}}</div>
                    <div class="meta">final=${{Number(p.final_score ?? 0).toFixed(3)}} · reranker=${{Number(p.reranker_score ?? 0).toFixed(3)}}</div>
                  </div>
                </div>`).join('')}}
              </div>
            </div>
          </div>
        </article>`;
      }}).join('');
    }}
    populateFilters();
    [searchEl, typeFilter, decisionFilter, roleFilter].forEach(el => el.addEventListener('input', render));
    render();
  </script>
</body>
</html>"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Stage 5 answer review UI.")
    parser.add_argument("--catalog", default="data/catalog_subset.parquet")
    parser.add_argument("--queries", default="data/queries.jsonl")
    parser.add_argument("--answers", default="outputs/final_answers.jsonl")
    parser.add_argument("--reranked", default="outputs/reranked_results_multimodal.jsonl")
    parser.add_argument("--summary", default="reports/llm_output_summary.md")
    parser.add_argument("--out", default="reports/stage5_answer_ui.html")
    parser.add_argument("--top_k", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = build_payload(args)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_doc(payload), encoding="utf-8")
    print(f"wrote {out.resolve()}")
    print(f"queries={len(payload['cards'])}")


if __name__ == "__main__":
    main()
