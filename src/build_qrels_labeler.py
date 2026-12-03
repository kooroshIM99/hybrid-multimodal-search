"""Build a static, browser-based qrels labeling interface.

This script does not assign relevance labels.  It only pools candidate products
from the available retrieval/reranking runs and generates a self-contained HTML
review UI.  Human labels can then be exported as data/qrels.jsonl.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


RUNS = [
    ("retrieval", "Stage 2 hybrid prefusion", "outputs/retrieval_results.jsonl"),
    ("text_rerank", "Stage 3 text reranker top-100", "outputs/reranked_results.jsonl"),
    (
        "multimodal_rerank",
        "Stage 3 multimodal reranker top-50",
        "outputs/reranked_results_multimodal.jsonl",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build qrels labeling HTML.")
    parser.add_argument("--catalog", default="data/catalog_subset.parquet")
    parser.add_argument("--queries", default="data/queries.jsonl")
    parser.add_argument("--out", default="reports/qrels_labeler.html")
    parser.add_argument("--pool_size", type=int, default=15)
    parser.add_argument("--top_per_run", type=int, default=8)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def clean(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null"}:
        return ""
    return " ".join(text.split())


def rel_from_html(html_path: Path, target: str, project_root: Path) -> str:
    if not target:
        return ""
    target_path = Path(target)
    if not target_path.is_absolute():
        target_path = project_root / target_path
    return Path("../" + str(target_path.relative_to(project_root))).as_posix()


def compact_product(row: Any, html_path: Path, project_root: Path) -> dict[str, Any]:
    return {
        "product_id": clean(getattr(row, "product_id", "")),
        "title": clean(getattr(row, "title", "")),
        "brand": clean(getattr(row, "brand", "")),
        "product_type": clean(getattr(row, "product_type", "")),
        "category_path": clean(getattr(row, "category_path", "")),
        "color": clean(getattr(row, "color", "")),
        "material": clean(getattr(row, "material", "")),
        "style": clean(getattr(row, "style", "")),
        "dimensions": clean(getattr(row, "dimensions", "")),
        "description": clean(getattr(row, "description", ""))[:700],
        "bullet_points": clean(getattr(row, "bullet_points", ""))[:700],
        "image_src": rel_from_html(
            html_path, clean(getattr(row, "image_path", "")), project_root
        ),
    }


def build_payload(args: argparse.Namespace, project_root: Path) -> dict[str, Any]:
    html_path = project_root / args.out
    catalog = pd.read_parquet(project_root / args.catalog).reset_index(drop=True)
    catalog_by_id = {row.product_id: row for row in catalog.itertuples(index=False)}
    queries = load_jsonl(project_root / args.queries)

    run_records = {}
    run_meta = []
    for key, label, rel_path in RUNS:
        path = project_root / rel_path
        if not path.exists():
            continue
        records = {rec["query_id"]: rec for rec in load_jsonl(path)}
        run_records[key] = records
        run_meta.append({"key": key, "label": label, "path": rel_path})

    query_cards = []
    for query in queries:
        qid = query["query_id"]
        pooled: dict[str, dict[str, Any]] = {}
        for run_key, records in run_records.items():
            rec = records.get(qid)
            if not rec:
                continue
            for hit in rec.get("results", [])[: args.top_per_run]:
                pid = hit["product_id"]
                item = pooled.setdefault(
                    pid,
                    {
                        "product_id": pid,
                        "runs": {},
                        "best_rank": 10_000,
                    },
                )
                item["best_rank"] = min(item["best_rank"], int(hit["rank"]))
                item["runs"][run_key] = {
                    "rank": hit.get("rank"),
                    "source": hit.get("source"),
                    "dense_score": hit.get("dense_score"),
                    "sparse_score": hit.get("sparse_score"),
                    "prefusion_score": hit.get("prefusion_score"),
                    "cross_encoder_score": hit.get("cross_encoder_score"),
                    "reranker_score": hit.get("reranker_score"),
                    "final_score": hit.get("final_score"),
                }

        candidates = sorted(
            pooled.values(),
            key=lambda item: (
                item["best_rank"],
                item["product_id"],
            ),
        )[: args.pool_size]
        candidates.sort(
            key=lambda item: hashlib.sha256(
                f"{qid}:{item['product_id']}".encode("utf-8")
            ).hexdigest()
        )
        for item in candidates:
            row = catalog_by_id[item["product_id"]]
            item["product"] = compact_product(row, html_path, project_root)

        query_cards.append(
            {
                "query_id": qid,
                "query_text": query.get("query_text"),
                "query_type": query.get("query_type"),
                "query_image_src": rel_from_html(
                    html_path, clean(query.get("query_image_path")), project_root
                ),
                "split": query.get("split"),
                "candidates": candidates,
            }
        )

    existing_qrels = []
    qrels_path = project_root / "data/qrels.jsonl"
    if qrels_path.exists():
        existing_qrels = load_jsonl(qrels_path)

    return {
        "generated_from": {
            "catalog": args.catalog,
            "queries": args.queries,
            "runs": run_meta,
            "pool_size": args.pool_size,
            "top_per_run": args.top_per_run,
        },
        "existing_qrels": existing_qrels,
        "queries": query_cards,
    }


def render_html(payload: dict[str, Any]) -> str:
    data = json.dumps(payload, ensure_ascii=False)
    escaped_data = html.escape(data, quote=False)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>MIR Phase 3 qrels labeler</title>
  <style>
    :root {{
      --bg: #f6f7f9;
      --panel: #ffffff;
      --text: #1f2937;
      --muted: #64748b;
      --border: #d9e0ea;
      --good: #16a34a;
      --mid: #d97706;
      --bad: #dc2626;
      --accent: #2563eb;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
    }}
    header {{
      position: sticky;
      top: 0;
      z-index: 10;
      background: rgba(255,255,255,0.96);
      border-bottom: 1px solid var(--border);
      padding: 12px 18px;
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 12px;
      align-items: center;
    }}
    h1 {{ margin: 0 0 4px; font-size: 20px; }}
    .sub {{ color: var(--muted); font-size: 13px; }}
    .current-query {{
      margin-top: 6px;
      padding: 8px 10px;
      background: #eff6ff;
      border: 1px solid #bfdbfe;
      border-radius: 10px;
      font-size: 14px;
      line-height: 1.35;
    }}
    .actions {{ display: flex; gap: 8px; flex-wrap: wrap; }}
    button, select, input, textarea {{
      font: inherit;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: white;
    }}
    button {{
      padding: 8px 10px;
      cursor: pointer;
      font-weight: 650;
    }}
    button.primary {{ background: var(--accent); border-color: var(--accent); color: white; }}
    button:disabled {{ opacity: 0.45; cursor: not-allowed; }}
    main {{
      display: grid;
      grid-template-columns: 280px 1fr;
      min-height: calc(100vh - 72px);
    }}
    aside {{
      border-right: 1px solid var(--border);
      background: white;
      padding: 12px;
      overflow: auto;
      max-height: calc(100vh - 72px);
      position: sticky;
      top: 72px;
    }}
    .query-nav {{
      display: grid;
      gap: 6px;
      margin-top: 10px;
    }}
    .query-btn {{
      width: 100%;
      text-align: left;
      padding: 9px;
      border-radius: 8px;
      background: #fff;
    }}
    .query-btn.active {{ border-color: var(--accent); box-shadow: 0 0 0 2px #dbeafe; }}
    .query-btn.done {{ background: #f0fdf4; }}
    .query-btn.partial {{ background: #fffbeb; }}
    .workspace {{ padding: 18px; }}
    .query-panel {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 16px;
      margin-bottom: 16px;
    }}
    .query-grid {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) 220px;
      gap: 14px;
      align-items: start;
    }}
    .query-image, .product-image {{
      width: 100%;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: #f8fafc;
      object-fit: contain;
    }}
    .query-image {{ max-height: 220px; }}
    .cards {{ display: grid; gap: 12px; }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 12px;
      display: grid;
      grid-template-columns: 180px minmax(0, 1fr) 280px;
      gap: 14px;
      align-items: start;
    }}
    .product-image {{ height: 180px; }}
    .title {{ font-weight: 750; margin-bottom: 6px; }}
    .meta {{ color: var(--muted); font-size: 13px; line-height: 1.45; }}
    .runs {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 6px;
      margin: 8px 0;
    }}
    .run {{
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 6px;
      font-size: 12px;
      background: #f8fafc;
    }}
    body.blind .runs {{ display: none; }}
    body.blind .rank-hint {{ display: none; }}
    .judge {{
      border-left: 1px solid var(--border);
      padding-left: 12px;
    }}
    .score-buttons {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 6px;
      margin-bottom: 8px;
    }}
    .score-buttons button.selected[data-score="2"] {{ background: #dcfce7; border-color: var(--good); }}
    .score-buttons button.selected[data-score="1"] {{ background: #fef3c7; border-color: var(--mid); }}
    .score-buttons button.selected[data-score="0"] {{ background: #fee2e2; border-color: var(--bad); }}
    textarea {{
      width: 100%;
      min-height: 84px;
      padding: 8px;
      resize: vertical;
    }}
    .hint {{ color: var(--muted); font-size: 12px; margin-top: 6px; }}
    .badge {{
      display: inline-block;
      padding: 2px 7px;
      border-radius: 999px;
      background: #e2e8f0;
      font-size: 12px;
      margin-right: 4px;
    }}
    .toolbar {{
      display: flex;
      gap: 8px;
      align-items: center;
      flex-wrap: wrap;
      margin: 12px 0;
    }}
    .export-box {{
      width: 100%;
      min-height: 220px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      direction: ltr;
      white-space: pre;
    }}
    .hidden {{ display: none; }}
    @media (max-width: 1100px) {{
      main {{ grid-template-columns: 1fr; }}
      aside {{ position: static; max-height: none; border-right: 0; border-bottom: 1px solid var(--border); }}
      .card {{ grid-template-columns: 150px 1fr; }}
      .judge {{ grid-column: 1 / -1; border-left: 0; border-top: 1px solid var(--border); padding-left: 0; padding-top: 10px; }}
      .query-grid {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <script id="payload" type="application/json">{escaped_data}</script>
  <header>
    <div>
      <h1>MIR Phase 3 qrels labeler</h1>
      <div class="sub" id="statusLine"></div>
      <div class="current-query" id="currentQueryLine"></div>
    </div>
    <div class="actions">
      <button id="prevBtn">Previous</button>
      <button id="nextBtn">Next</button>
      <button id="saveQueryBtn">Save current Q</button>
      <button class="primary" id="exportBtn">Export JSONL</button>
    </div>
  </header>
  <main>
    <aside>
      <div class="sub">
        Label only relevance. Ignore which run found the product unless you
        explicitly disable blind mode.
        <br><b>2</b>=strong, <b>1</b>=partial/substitute, <b>0</b>=irrelevant.
      </div>
      <div class="toolbar">
        <label><input type="checkbox" id="blindMode" checked> blind mode</label>
        <label><input type="checkbox" id="hideDone"> hide completed</label>
      </div>
      <div class="query-nav" id="queryNav"></div>
    </aside>
    <section class="workspace">
      <div id="queryPanel"></div>
      <div class="cards" id="cards"></div>
      <div class="query-panel hidden" id="exportPanel">
        <h2>Export</h2>
        <p class="sub" id="exportHint">Copy this into <code>data/qrels.jsonl</code>, or download it.</p>
        <div class="actions">
          <button class="primary" id="copyExportBtn">Copy</button>
          <button id="downloadExportBtn">Download qrels.jsonl</button>
        </div>
        <textarea class="export-box" id="exportText"></textarea>
      </div>
    </section>
  </main>
  <script>
    const payload = JSON.parse(document.getElementById('payload').textContent);
    const storageKey = 'mir_phase3_qrels_labels_v1';
    function initialLabelsFromQrels() {{
      const out = {{}};
      for (const row of payload.existing_qrels || []) {{
        out[key(row.query_id, row.product_id)] = {{
          query_id: row.query_id,
          product_id: row.product_id,
          relevance: Number(row.relevance),
          reason: row.reason || ''
        }};
      }}
      return out;
    }}
    let labels = Object.assign(
      initialLabelsFromQrels(),
      JSON.parse(localStorage.getItem(storageKey) || '{{}}')
    );
    let current = 0;

    function key(qid, pid) {{ return `${{qid}}::${{pid}}`; }}
    function save() {{ localStorage.setItem(storageKey, JSON.stringify(labels)); }}
    function esc(s) {{
      return String(s ?? '').replace(/[&<>"']/g, ch => ({{
        '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
      }}[ch]));
    }}
    function fmt(x) {{
      if (x === null || x === undefined || Number.isNaN(Number(x))) return '—';
      return Number(x).toFixed(4);
    }}
    function progressForQuery(q) {{
      const total = q.candidates.length;
      const done = q.candidates.filter(c => labels[key(q.query_id, c.product_id)]?.relevance !== undefined).length;
      return {{done, total}};
    }}
    function allProgress() {{
      let done = 0, total = 0;
      for (const q of payload.queries) {{
        const p = progressForQuery(q);
        done += p.done; total += p.total;
      }}
      return {{done, total}};
    }}
    function renderNav() {{
      const nav = document.getElementById('queryNav');
      const hideDone = document.getElementById('hideDone').checked;
      nav.innerHTML = '';
      payload.queries.forEach((q, idx) => {{
        const p = progressForQuery(q);
        if (hideDone && p.done === p.total) return;
        const btn = document.createElement('button');
        btn.className = 'query-btn' + (idx === current ? ' active' : '') + (p.done === p.total ? ' done' : p.done ? ' partial' : '');
        btn.innerHTML = `<b>${{esc(q.query_id)}}</b> <span class="badge">${{esc(q.query_type)}}</span><br><span class="sub">${{p.done}}/${{p.total}} labeled</span>`;
        btn.onclick = () => {{ current = idx; render(); }};
        nav.appendChild(btn);
      }});
    }}
    function runBlock(c) {{
      const runs = payload.generated_from.runs;
      return runs.map(r => {{
        const info = c.runs[r.key];
        if (!info) return `<div class="run"><b>${{esc(r.key)}}</b><br>not pooled</div>`;
        return `<div class="run"><b>${{esc(r.key)}}</b><br>rank=${{info.rank ?? '—'}}<br>final=${{fmt(info.final_score ?? info.prefusion_score)}}<br>dense=${{fmt(info.dense_score)}} sparse=${{fmt(info.sparse_score)}}</div>`;
      }}).join('');
    }}
    function defaultReason(q, c, score) {{
      const title = c.product.title || c.product.product_type || c.product_id;
      if (score === 2) return `Strong match for query: ${{q.query_text || q.query_type}}. Product: ${{title}}.`;
      if (score === 1) return `Partial match / useful substitute. Product: ${{title}}.`;
      if (score === 0) return `Not relevant or violates a query constraint. Product: ${{title}}.`;
      return '';
    }}
    function setScore(q, c, score) {{
      const k = key(q.query_id, c.product_id);
      if (score === null) {{
        delete labels[k];
      }} else {{
        const old = labels[k] || {{}};
        labels[k] = {{
          query_id: q.query_id,
          product_id: c.product_id,
          relevance: score,
          reason: old.reason || defaultReason(q, c, score)
        }};
      }}
      save();
      render();
    }}
    function updateReason(qid, pid, value) {{
      const k = key(qid, pid);
      if (!labels[k]) labels[k] = {{query_id: qid, product_id: pid}};
      labels[k].reason = value;
      save();
      renderStatus();
      renderNav();
    }}
    function renderStatus() {{
      const p = allProgress();
      const q = payload.queries[current];
      const qp = progressForQuery(q);
      document.getElementById('statusLine').textContent =
        `${{p.done}}/${{p.total}} total labels · current ${{q.query_id}}: ${{qp.done}}/${{qp.total}}`;
      document.getElementById('currentQueryLine').innerHTML =
        `<b>Current query:</b> ${{esc(q.query_id)}} <span class="badge">${{esc(q.query_type)}}</span> ` +
        `${{esc(q.query_text || '[image-only query]')}}`;
      document.getElementById('prevBtn').disabled = current === 0;
      document.getElementById('nextBtn').disabled = current === payload.queries.length - 1;
    }}
    function renderQuery(q) {{
      const panel = document.getElementById('queryPanel');
      panel.innerHTML = `
        <div class="query-panel">
          <div class="query-grid">
            <div>
              <h2>${{esc(q.query_id)}} <span class="badge">${{esc(q.query_type)}}</span></h2>
              <p><b>Query text:</b> ${{esc(q.query_text || '—')}}</p>
              <p><b>What to judge:</b> whether the product below satisfies this query. The product evidence is the image, title, metadata, and description/bullets.</p>
              <p class="sub"><b>Rule:</b> 2=exact/strong, 1=partial/substitute, 0=irrelevant or violates explicit negative constraint.</p>
            </div>
            <div>${{q.query_image_src ? `<img class="query-image" src="${{esc(q.query_image_src)}}" alt="query image">` : ''}}</div>
          </div>
        </div>`;
    }}
    function renderCards(q) {{
      const container = document.getElementById('cards');
      container.innerHTML = '';
      q.candidates.forEach((c, idx) => {{
        const l = labels[key(q.query_id, c.product_id)] || {{}};
        const p = c.product;
        const card = document.createElement('div');
        card.className = 'card';
        card.innerHTML = `
          <div>
            <img class="product-image" src="${{esc(p.image_src)}}" alt="product image">
            <div class="hint">Candidate #${{idx + 1}} <span class="rank-hint">· best pooled rank ${{c.best_rank}}</span></div>
          </div>
          <div>
            <div class="title">${{esc(p.title)}}</div>
            <div class="meta">
              <div><b>ID:</b> ${{esc(c.product_id)}}</div>
              <div><b>Type:</b> ${{esc(p.product_type || '—')}}</div>
              <div><b>Brand:</b> ${{esc(p.brand || '—')}}</div>
              <div><b>Color:</b> ${{esc(p.color || '—')}} · <b>Material:</b> ${{esc(p.material || '—')}} · <b>Style:</b> ${{esc(p.style || '—')}}</div>
              <div><b>Category:</b> ${{esc(p.category_path || '—')}}</div>
              <div class="runs">${{runBlock(c)}}</div>
              <details open>
                <summary>Description / bullets</summary>
                <p>${{esc(p.description || '—')}}</p>
                <p>${{esc(p.bullet_points || '')}}</p>
              </details>
            </div>
          </div>
          <div class="judge">
            <div class="score-buttons">
              ${{[2,1,0].map(s => `<button data-score="${{s}}" class="${{l.relevance === s ? 'selected' : ''}}">${{s}}</button>`).join('')}}
              <button data-score="clear">Clear</button>
            </div>
            <textarea placeholder="reason...">${{esc(l.reason || '')}}</textarea>
            <div class="hint">Use concise reasons; mention visual match, category, color/material, and negative constraints.</div>
          </div>
        `;
        card.querySelectorAll('button[data-score]').forEach(btn => {{
          btn.onclick = () => {{
            const val = btn.dataset.score === 'clear' ? null : Number(btn.dataset.score);
            setScore(q, c, val);
          }};
        }});
        card.querySelector('textarea').oninput = (e) => updateReason(q.query_id, c.product_id, e.target.value);
        container.appendChild(card);
      }});
    }}
    function exportRows(onlyCurrent=false) {{
      const rows = [];
      const queryList = onlyCurrent ? [payload.queries[current]] : payload.queries;
      for (const q of queryList) {{
        for (const c of q.candidates) {{
          const l = labels[key(q.query_id, c.product_id)];
          if (l && l.relevance !== undefined) {{
            rows.push({{
              query_id: q.query_id,
              product_id: c.product_id,
              relevance: Number(l.relevance),
              reason: String(l.reason || '').trim()
            }});
          }}
        }}
      }}
      return rows;
    }}
    function exportJsonl(onlyCurrent=false) {{
      const rows = exportRows(onlyCurrent);
      return rows.map(r => JSON.stringify(r)).join('\\n') + (rows.length ? '\\n' : '');
    }}
    function showExport(onlyCurrent=false) {{
      const panel = document.getElementById('exportPanel');
      panel.classList.remove('hidden');
      document.getElementById('exportText').value = exportJsonl(onlyCurrent);
      document.getElementById('exportHint').innerHTML = onlyCurrent
        ? `Saved in browser. Current query JSONL is shown below; copy it if needed.`
        : `Copy this into <code>data/qrels.jsonl</code>, or download it.`;
      panel.scrollIntoView({{behavior: 'smooth'}});
    }}
    function saveCurrentQuery() {{
      save();
      showExport(true);
    }}
    function render() {{
      const q = payload.queries[current];
      renderStatus();
      renderNav();
      renderQuery(q);
      renderCards(q);
      document.body.classList.toggle('blind', document.getElementById('blindMode').checked);
    }}
    document.getElementById('prevBtn').onclick = () => {{ if (current > 0) {{ current--; render(); }} }};
    document.getElementById('nextBtn').onclick = () => {{ if (current < payload.queries.length - 1) {{ current++; render(); }} }};
    document.getElementById('hideDone').onchange = renderNav;
    document.getElementById('blindMode').onchange = () => {{
      document.body.classList.toggle('blind', document.getElementById('blindMode').checked);
    }};
    document.getElementById('saveQueryBtn').onclick = saveCurrentQuery;
    document.getElementById('exportBtn').onclick = () => showExport(false);
    document.getElementById('copyExportBtn').onclick = async () => {{
      const text = document.getElementById('exportText').value || exportJsonl(false);
      document.getElementById('exportText').value = text;
      await navigator.clipboard.writeText(text);
    }};
    document.getElementById('downloadExportBtn').onclick = () => {{
      const blob = new Blob([exportJsonl()], {{type: 'application/jsonl'}});
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url; a.download = 'qrels.jsonl'; a.click();
      URL.revokeObjectURL(url);
    }};
    render();
  </script>
</body>
</html>
"""


def main() -> None:
    args = parse_args()
    project_root = Path.cwd()
    payload = build_payload(args, project_root)
    out = project_root / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(payload), encoding="utf-8")
    total = sum(len(q["candidates"]) for q in payload["queries"])
    print(f"wrote {out}")
    print(f"queries={len(payload['queries'])} candidates={total}")


if __name__ == "__main__":
    main()
