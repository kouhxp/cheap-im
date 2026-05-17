"""Background worker: search + chart tasks.

Consumes tasks from an asyncio.Queue. For each task:

- `search`: call Serper's web search API, return top results as a single
  text blob. The orchestrator injects this as a system note on the next
  foreground turn.
- `chart`: optionally call Serper for source data, then call DeepSeek-V3.2
  via DeepInfra to produce a Chart.js v4 config object, validate the JSON,
  push it to the browser over WebSocket. Notify the orchestrator on
  completion.

The worker never speaks. The foreground decides what to say.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal

import httpx

log = logging.getLogger(__name__)

SERPER_URL = "https://google.serper.dev/search"
BACKGROUND_MODEL = "deepseek-ai/DeepSeek-V3.2"

_CHART_PROMPT_PATH = Path(__file__).parent / "prompts" / "chart.txt"
_SEARCH_QUERIES_PROMPT_PATH = Path(__file__).parent / "prompts" / "search_queries.txt"


def _load_chart_prompt() -> str:
    return _CHART_PROMPT_PATH.read_text(encoding="utf-8")


def _load_search_queries_prompt() -> str:
    return _SEARCH_QUERIES_PROMPT_PATH.read_text(encoding="utf-8")


@dataclass
class BackgroundTask:
    task_id: str
    type: Literal["search", "chart"]
    context: str
    submitted_at: float
    # Filled in when complete:
    result_text: str | None = None
    chart_spec: dict[str, Any] | None = None
    error: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    # Search-only: domains pulled from the organic results. Chart tasks
    # do NOT search; they read these off whichever search task the
    # orchestrator linked to them via `linked_search_text` /
    # `linked_search_domains`.
    source_domains: list[str] = field(default_factory=list)
    # Chart-only: snapshot of the most recent search task's result_text
    # and source_domains at the time this chart was delegated. The
    # orchestrator wires these up. None means "no search preceded this
    # chart"; the chart will be built from `context` alone, and no
    # `Source:` line is shown.
    linked_search_text: str | None = None
    linked_search_domains: list[str] = field(default_factory=list)


@dataclass
class BackgroundContext:
    """Wired up by the orchestrator and passed to the worker."""

    client: httpx.AsyncClient  # shared with foreground; DeepInfra
    in_queue: asyncio.Queue[BackgroundTask]
    out_queue: asyncio.Queue[BackgroundTask]
    push_chart: Callable[[dict[str, Any]], Awaitable[None]]
    serper_api_key: str | None = field(default_factory=lambda: os.environ.get("SERPER_API_KEY"))


def new_task(type: Literal["search", "chart"], context: str) -> BackgroundTask:
    return BackgroundTask(
        task_id=uuid.uuid4().hex[:8],
        type=type,
        context=context,
        submitted_at=asyncio.get_event_loop().time(),
    )


async def worker_loop(ctx: BackgroundContext) -> None:
    """Long-running task that consumes BackgroundTask items and publishes
    results. One worker is enough for the demo workload."""
    while True:
        task = await ctx.in_queue.get()
        log.info("background: starting %s task %s: %r", task.type, task.task_id, task.context[:80])
        try:
            if task.type == "search":
                await _do_search(ctx, task)
            elif task.type == "chart":
                await _do_chart(ctx, task)
            else:
                task.error = f"unknown task type: {task.type}"
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            log.exception("background task %s failed", task.task_id)
            task.error = f"{type(exc).__name__}: {exc}"
        finally:
            await ctx.out_queue.put(task)
            ctx.in_queue.task_done()


async def _do_search(ctx: BackgroundContext, task: BackgroundTask) -> None:
    """Run a search task. Decomposes the context into 1–5 focused web
    queries, runs them concurrently against Serper, aggregates snippets
    and source domains.

    The decomposition step exists because a single Serper query for a
    cross-entity question ("funding raised by Anthropic, OpenAI, Mistral,
    Thinking Machines") tends to return mostly results for the noisiest
    entity, leaving the others unrepresented. One query per entity is
    the only reliable way to surface all the numbers.

    Single-topic queries pass through unchanged: the decomposer returns
    one query that's close to the original.

    Results land in:
      - `task.result_text`: formatted snippets, each block tagged with
        the query that produced it.
      - `task.source_domains`: deduped top organic-result domains, capped
        at 3 (kept short so they fit cleanly into a chart subtitle if a
        later chart task picks them up).
    """
    if not ctx.serper_api_key:
        task.error = "SERPER_API_KEY not set"
        return

    queries = await _decompose_search_queries(ctx, task)
    if not queries:
        # Decomposer failed (model error or bad JSON). Fall back to the
        # raw context as a single query — same behaviour the search task
        # had before decomposition existed. Still useful, just not as
        # good for multi-entity questions.
        queries = [task.context]
        log.info("background: search task %s decompose failed; single-query fallback",
                 task.task_id)
    else:
        log.info("background: search task %s decomposed into %d queries: %r",
                 task.task_id, len(queries), queries)

    # Run all queries concurrently. return_exceptions=True so one
    # Serper hiccup doesn't poison the whole batch.
    results = await asyncio.gather(
        *(_serper_query(ctx.serper_api_key, q) for q in queries),
        return_exceptions=True,
    )

    blocks: list[str] = []
    domains: list[str] = []
    seen_domains: set[str] = set()
    for q, r in zip(queries, results):
        if isinstance(r, Exception):
            log.warning("background: search task %s query %r failed: %s",
                        task.task_id, q, r)
            continue
        snippets = _format_serper(r)
        if snippets and snippets != "(no results)":
            # Tag each block with its query. Without the tag, several
            # untitled blobs are hard to disambiguate when the entity
            # name doesn't repeat in every snippet.
            blocks.append(f"[Query: {q}]\n{snippets}")
        for d in _serper_domains(r):
            if d not in seen_domains:
                seen_domains.add(d)
                domains.append(d)

    task.result_text = "\n\n".join(blocks) if blocks else "(no results)"
    # Cap at 3: subtitle real estate is small and the top 3 are
    # almost always the authoritative ones.
    task.source_domains = domains[:3]
    log.info("background: search task %s -> %d chars, %d source(s)",
             task.task_id, len(task.result_text or ""), len(task.source_domains))


async def _decompose_search_queries(
    ctx: BackgroundContext, task: BackgroundTask
) -> list[str]:
    """Ask the background model to split a search context into 1–5
    focused web queries. Returns [] on any failure; the caller treats
    that as "fall back to single-query mode".

    Bias toward cumulative/lifetime metrics rather than single events:
    when the user asks for "funding raised by X", they almost always
    mean total/lifetime funding, not the most recent round. The prompt
    addresses this explicitly because the foreground LLM tends to
    parrot the user's wording into context ("funding rounds"), which
    would otherwise route searches at individual rounds.

    The prompt also asks for ASR cleanups ("Mistro" -> "Mistral",
    "thinking labs" -> "Thinking Machines"). Whisper occasionally
    mangles uncommon proper nouns, and a misspelled entity name ruins
    the search before it begins.
    """
    prompt = _load_search_queries_prompt().replace("{context}", task.context)
    body = {
        "model": BACKGROUND_MODEL,
        "messages": [
            {"role": "system", "content": "You output only JSON. No prose."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.1,
        # Five short queries fit comfortably in 200 tokens.
        "max_tokens": 200,
        "response_format": {"type": "json_object"},
    }
    try:
        resp = await ctx.client.post("/chat/completions", json=body)
        resp.raise_for_status()
        data = resp.json()
    except Exception:  # noqa: BLE001
        log.warning("background: search task %s decompose call failed",
                    task.task_id, exc_info=True)
        return []

    if usage := data.get("usage"):
        task.input_tokens += usage.get("prompt_tokens") or 0
        task.output_tokens += usage.get("completion_tokens") or 0

    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return []

    parsed = _parse_json_object(content)
    if not isinstance(parsed, dict):
        return []
    raw = parsed.get("queries")
    if not isinstance(raw, list):
        return []

    cleaned: list[str] = []
    for q in raw:
        if isinstance(q, str):
            q = q.strip()
            if q:
                cleaned.append(q)
    # Hard cap at 5; a runaway decomposition would multiply Serper costs.
    return cleaned[:5]


async def _serper_query(api_key: str, query: str, num: int = 5) -> dict[str, Any]:
    """Run a single Serper query and return the raw response JSON."""
    payload = {"q": query, "num": num}
    headers = {"X-API-KEY": api_key, "Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=15.0) as c:
        resp = await c.post(SERPER_URL, headers=headers, json=payload)
        resp.raise_for_status()
        return resp.json()


def _format_serper(data: dict[str, Any]) -> str:
    """Render Serper's top results into a compact text blob suitable for
    a system note to Llama 8B. Skip noise like images and people-also-ask."""
    parts: list[str] = []
    if answer := data.get("answerBox"):
        if a := answer.get("answer") or answer.get("snippet"):
            parts.append(f"Direct answer: {a}")
    if kg := data.get("knowledgeGraph"):
        if desc := kg.get("description"):
            parts.append(f"Knowledge graph: {desc}")
    for i, r in enumerate(data.get("organic", [])[:5], start=1):
        title = r.get("title", "").strip()
        snippet = r.get("snippet", "").strip()
        if title or snippet:
            parts.append(f"{i}. {title}: {snippet}")
    return "\n".join(parts) if parts else "(no results)"


def _serper_domains(data: dict[str, Any]) -> list[str]:
    """Extract the organic-result domains from a Serper response,
    deduped in order. The caller is responsible for capping length.

    We use the hostname as-is (after stripping `www.`) rather than
    collapsing to the registrable domain. Different subdomains often
    represent meaningfully different pages — `data.bls.gov` and
    `bls.gov` aren't the same source — and the public-suffix
    rabbithole isn't worth it for a chart subtitle.
    """
    out: list[str] = []
    seen: set[str] = set()
    for r in data.get("organic", []):
        link = r.get("link")
        if not isinstance(link, str):
            continue
        d = _domain_from_url(link)
        if d and d not in seen:
            seen.add(d)
            out.append(d)
    return out


def _domain_from_url(url: str) -> str:
    """Pull a bare lowercased hostname out of a URL. Returns "" on
    malformed input rather than raising — search-result rows with a
    weird link field shouldn't take the task down."""
    s = url.strip()
    if not s:
        return ""
    if "://" in s:
        s = s.split("://", 1)[1]
    s = s.split("/", 1)[0]
    s = s.split("?", 1)[0]
    s = s.split(":", 1)[0]
    s = s.strip().lower()
    if s.startswith("www."):
        s = s[4:]
    return s


async def _do_chart(ctx: BackgroundContext, task: BackgroundTask) -> None:
    """Generate a Chart.js v4 spec from a natural-language context.

    The chart task does NO web search of its own. If the foreground
    wanted the chart grounded in real data, it should have delegated a
    `search` task first; the orchestrator passes that search's snippets
    and source domains into this task via `linked_search_text` and
    `linked_search_domains`.

    The model fills in a tiny data envelope (chart type, title, x, y,
    labels) and Python assembles the full Chart.js config from a
    template. This is roughly 1/4 the tokens of the old "emit a full
    Chart.js config" approach, which was the biggest factor in chart
    latency.

    On envelope-validation failure, retry once with stricter wording.
    On a second failure, fall back to a hand-built bar chart from
    numeric extraction so the user gets *some* visible output.
    """
    context = task.context
    if task.linked_search_text:
        # The foreground delegated a search before this chart. Splice its
        # snippets in so the envelope model has real numbers to extract.
        context = (
            f"{task.context}\n\n"
            f"Data from a prior web search (use these numbers; do not invent):\n"
            f"{task.linked_search_text}"
        )

    prompt = _load_chart_prompt().replace("{context}", context)

    envelope = await _ask_for_envelope(ctx, prompt, task)
    if envelope is None:
        retry_prompt = (
            prompt
            + "\n\nIMPORTANT: Your previous attempt was not valid JSON or did "
            "not match the schema. Output ONLY the JSON object, starting "
            "with `{` and ending with `}`. No prose. No markdown fences."
        )
        envelope = await _ask_for_envelope(ctx, retry_prompt, task)

    if envelope is None:
        spec = _fallback_chart_from_context(task.context)
        log.warning("background: chart task %s fell back to hand-built spec", task.task_id)
    else:
        # Inject sources from the linked search, overriding anything the
        # model put in `sources` itself. The model is not authoritative
        # about citations — only Serper is.
        if task.linked_search_domains:
            envelope["sources"] = list(task.linked_search_domains)
        else:
            envelope.pop("sources", None)
        spec = _build_chartjs_from_envelope(envelope)

    task.chart_spec = spec
    task.result_text = "Chart rendered."
    await ctx.push_chart(spec)
    log.info(
        "background: chart task %s rendered (%s, %d linked source(s))",
        task.task_id, spec.get("type"), len(task.linked_search_domains),
    )


async def _ask_for_envelope(
    ctx: BackgroundContext, prompt: str, task: BackgroundTask
) -> dict[str, Any] | None:
    body = {
        "model": BACKGROUND_MODEL,
        "messages": [
            {"role": "system", "content": "You output only JSON. No prose."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        # The envelope is small — chart type, title, label arrays, ~6
        # numeric values typical. 300 is comfortable headroom; the old
        # full-Chart.js-config path needed 1200.
        "max_tokens": 300,
        "response_format": {"type": "json_object"},
    }
    resp = await ctx.client.post("/chat/completions", json=body)
    resp.raise_for_status()
    data = resp.json()
    if usage := data.get("usage"):
        task.input_tokens += usage.get("prompt_tokens") or 0
        task.output_tokens += usage.get("completion_tokens") or 0
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None
    envelope = _parse_json_object(content)
    if envelope is not None and _validate_envelope(envelope):
        return envelope
    return None


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def _parse_json_object(text: str) -> dict[str, Any] | None:
    cleaned = _FENCE_RE.sub("", text).strip()
    try:
        out = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    return out if isinstance(out, dict) else None


_ALLOWED_CHART_TYPES = {"bar", "line", "pie", "doughnut", "scatter"}


def _validate_envelope(env: dict[str, Any]) -> bool:
    """Light schema check on the envelope the model emits."""
    chart = env.get("chart")
    if not isinstance(chart, str) or chart not in _ALLOWED_CHART_TYPES:
        return False
    if chart == "scatter":
        # Scatter is special: either scatter_points OR matching x/y lists.
        pts = env.get("scatter_points")
        if isinstance(pts, list) and pts:
            return all(
                isinstance(p, dict)
                and isinstance(p.get("x"), (int, float))
                and isinstance(p.get("y"), (int, float))
                for p in pts
            )
        # Fall through to x/y check.
    x = env.get("x")
    if not isinstance(x, list) or not x:
        return False
    # series wins over y; either path must produce same-length numeric data.
    series = env.get("series")
    if isinstance(series, list) and series:
        for s in series:
            if not isinstance(s, dict):
                return False
            data = s.get("data")
            if not isinstance(data, list) or len(data) != len(x):
                return False
            if not all(isinstance(v, (int, float)) for v in data):
                return False
        return True
    y = env.get("y")
    if not isinstance(y, list) or len(y) != len(x):
        return False
    return all(isinstance(v, (int, float)) for v in y)


# Palette used when the model doesn't supply per-dataset colors. Picked to
# read well on the dark background chart.html uses; chart.html overrides
# tick/grid colors so we only need to worry about the data colors here.
_PALETTE = [
    "#4F8AC9",
    "#E08E45",
    "#6FBF73",
    "#C47B7B",
    "#B58FD6",
    "#D9C36A",
    "#7BB7C8",
    "#D67BA8",
]


def _build_chartjs_from_envelope(env: dict[str, Any]) -> dict[str, Any]:
    """Translate the small envelope the model emits into a full Chart.js
    v4 config. One template per chart type. Visual styling (dark mode
    ticks, etc.) is applied in chart.html's applyDarkDefaults, so we
    only need to set structure + data + per-dataset colors here.
    """
    chart_type = env["chart"]
    title = str(env.get("title") or "")
    x_label = env.get("x_label")
    y_label = env.get("y_label")
    source_line = _format_sources(env.get("sources"))

    if chart_type == "scatter":
        return _build_scatter(env, title, x_label, y_label, source_line)

    labels = [str(v) for v in env["x"]]

    # Build datasets: either a single dataset from `y`, or multiple from
    # `series`.
    series = env.get("series")
    if isinstance(series, list) and series:
        datasets = []
        for i, s in enumerate(series):
            color = _PALETTE[i % len(_PALETTE)]
            datasets.append(
                _make_dataset(
                    chart_type,
                    label=str(s.get("label") or f"series {i + 1}"),
                    data=list(s["data"]),
                    color=color,
                    # Multi-series: one color per series (the color *is*
                    # the series identity). Single-dataset bar/pie below
                    # uses per-element colors instead.
                    multi_value=False,
                )
            )
    else:
        datasets = [
            _make_dataset(
                chart_type,
                label=y_label or title or "value",
                data=list(env["y"]),
                color=_PALETTE[0],
                # Per-element colors for the single-dataset case on chart
                # types where each element is its own category (bars,
                # pie/doughnut slices). Line gets a single color because
                # it's one continuous series, not a set of independent
                # values. Multi-series charts above always use one color
                # per series — the color *is* the series identity there.
                multi_value=chart_type in ("bar", "pie", "doughnut"),
            )
        ]

    spec: dict[str, Any] = {
        "type": chart_type,
        "data": {"labels": labels, "datasets": datasets},
        "options": {
            "plugins": {
                "title": {"display": bool(title), "text": title},
            },
        },
    }

    if source_line:
        spec["options"]["plugins"]["subtitle"] = _source_subtitle(source_line)

    # Pie/doughnut don't use scales; only set them for cartesian charts.
    if chart_type in ("bar", "line"):
        scales: dict[str, Any] = {}
        if x_label:
            scales["x"] = {"title": {"display": True, "text": str(x_label)}}
        if y_label:
            scales["y"] = {"title": {"display": True, "text": str(y_label)},
                           "beginAtZero": True}
        else:
            scales["y"] = {"beginAtZero": True}
        if scales:
            spec["options"]["scales"] = scales

    return spec


def _make_dataset(
    chart_type: str,
    *,
    label: str,
    data: list[float],
    color: str,
    multi_value: bool,
) -> dict[str, Any]:
    """Build one Chart.js dataset entry. The styling differences between
    chart types live here.

    multi_value=True means we want one color per data point (pies,
    doughnuts, single-color-per-bar bars with grouped colors). False
    means a single color for the whole series.
    """
    ds: dict[str, Any] = {"label": label, "data": list(data)}
    if multi_value:
        colors = [_PALETTE[i % len(_PALETTE)] for i in range(len(data))]
        ds["backgroundColor"] = colors
    else:
        ds["backgroundColor"] = color
        ds["borderColor"] = color
    if chart_type == "line":
        ds["tension"] = 0.25
        ds["fill"] = False
    return ds


def _build_scatter(
    env: dict[str, Any],
    title: str,
    x_label: Any,
    y_label: Any,
    source_line: str = "",
) -> dict[str, Any]:
    """Scatter has a different data shape: list of {x, y} points instead
    of paired labels + values."""
    pts = env.get("scatter_points")
    if isinstance(pts, list) and pts:
        points = [{"x": float(p["x"]), "y": float(p["y"])} for p in pts]
    else:
        xs = env.get("x") or []
        ys = env.get("y") or []
        points = [{"x": float(x), "y": float(y)} for x, y in zip(xs, ys)]
    spec: dict[str, Any] = {
        "type": "scatter",
        "data": {
            "datasets": [
                {
                    "label": title or "points",
                    "data": points,
                    "backgroundColor": _PALETTE[0],
                    "borderColor": _PALETTE[0],
                }
            ],
        },
        "options": {
            "plugins": {"title": {"display": bool(title), "text": title}},
            "scales": {
                "x": {"type": "linear", "position": "bottom"},
                "y": {"beginAtZero": True},
            },
        },
    }
    if source_line:
        spec["options"]["plugins"]["subtitle"] = _source_subtitle(source_line)
    if x_label:
        spec["options"]["scales"]["x"]["title"] = {"display": True, "text": str(x_label)}
    if y_label:
        spec["options"]["scales"]["y"]["title"] = {"display": True, "text": str(y_label)}
    return spec


def _source_subtitle(source_line: str) -> dict[str, Any]:
    """Build the Chart.js v4 subtitle plugin config for the source line.

    Anchored at the bottom of the chart in large white text so it reads
    from across a room. The chart container in chart.html is dark, so
    pure white reads well at this size; the spec's explicit `color`
    wins over chart.html's `applyDarkDefaults` (which only touches
    `title`, not `subtitle`).

    `padding.top` separates the source line from the chart body and
    `position: "bottom"` flips it from the default top placement. The
    20px font is roughly 2x the prior 11px — visible from across a room
    without crowding out the data on small charts. If you find it too
    big on dense charts, drop to 16px; if too small on a big display,
    push to 24-28px.
    """
    return {
        "display": True,
        "position": "bottom",
        "align": "start",
        "text": source_line,
        "color": "#ffffff",
        "font": {"size": 20, "weight": "bold"},
        "padding": {"top": 12, "bottom": 4},
    }


def _format_sources(sources: Any) -> str:
    """Render a `sources` list as `Source: a.com, b.com` for the chart
    subtitle. Defensive: drops non-strings, strips whitespace and any
    scheme/path the field accidentally contains, dedupes case-insensitively
    while preserving order. Returns "" when nothing is usable so the
    caller can skip the subtitle entirely.

    The orchestrator only ever populates `sources` from Serper's organic
    results (via _serper_domains, which already produces clean hostnames),
    so most of this normalization is belt-and-braces for the case where
    the envelope model added a `sources` field on its own — which we now
    overwrite anyway. Keeping the cleanup means the function stays safe
    no matter where the data came from.
    """
    if not isinstance(sources, list) or not sources:
        return ""
    cleaned: list[str] = []
    seen: set[str] = set()
    for s in sources:
        if not isinstance(s, str):
            continue
        d = s.strip()
        if not d:
            continue
        if "://" in d:
            d = d.split("://", 1)[1]
        d = d.split("/", 1)[0].strip().lower()
        if d.startswith("www."):
            d = d[4:]
        if not d or d in seen:
            continue
        seen.add(d)
        cleaned.append(d)
    if not cleaned:
        return ""
    return "Source: " + ", ".join(cleaned)


_NUMBER_RE = re.compile(r"(-?\d+(?:\.\d+)?)")


def _fallback_chart_from_context(context: str) -> dict[str, Any]:
    """Pull numbers out of the context and build a bar chart. If we can't
    find any, plot a single bar of value 1 with the whole context as
    the label, so the user gets visible feedback that something happened."""
    numbers = [float(m) for m in _NUMBER_RE.findall(context)]
    if not numbers:
        return {
            "type": "bar",
            "data": {
                "labels": [context[:40] or "value"],
                "datasets": [{"label": "value", "data": [1], "backgroundColor": "#888"}],
            },
            "options": {"plugins": {"title": {"display": True, "text": "Chart (fallback)"}}},
        }
    labels = [f"v{i + 1}" for i in range(len(numbers))]
    return {
        "type": "bar",
        "data": {
            "labels": labels,
            "datasets": [
                {
                    "label": "values",
                    "data": numbers,
                    "backgroundColor": ["#4F8AC9"] * len(numbers),
                }
            ],
        },
        "options": {"plugins": {"title": {"display": True, "text": "Chart (fallback)"}}},
    }


def render_completed_as_system_note(task: BackgroundTask) -> str:
    """Format a finished BackgroundTask as a system note the foreground
    model can use. The shape matches the example in the prompt
    ("System note: SEARCH RESULT: ...")."""
    if task.error:
        return f"BACKGROUND TASK FAILED ({task.type}): {task.error}"
    if task.type == "search":
        return f"SEARCH RESULT: {task.result_text or '(empty)'}"
    if task.type == "chart":
        return f"CHART RENDERED ({task.chart_spec.get('type', '?') if task.chart_spec else '?'}): {task.result_text or 'ok'}"
    return f"TASK COMPLETED ({task.type}): {task.result_text or 'ok'}"
