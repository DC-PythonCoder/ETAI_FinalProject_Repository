"""Wrap the sections in one self-contained, scrolling, interactive HTML document."""
from __future__ import annotations

from html import escape

from dashboard.screens import Screen

MENU = {
    "problem": "Problem", "cleaning": "Data", "validation": "Validation", "classifier": "Classifier",
    "regression": "Regression", "explain": "SHAP", "beyond": "Beyond", "explore": "Explore",
    "kaggle": "Kaggle",
}

CSS = """
:root { --accent: #2f5fd0; --tint: #e6ecfb; --ink: #1f2933; --muted: #6b7682; --line: #e3e7ec;
  --bg: #ffffff; --soft: #f6f7f9; }
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
html, body { margin: 0; background: var(--bg); color: var(--ink);
  font-family: "Segoe UI", system-ui, -apple-system, Roboto, Arial, sans-serif; }
.menu { position: sticky; top: 0; z-index: 10; display: flex; align-items: center; gap: 4px;
  padding: 10px 4vw; background: var(--bg); border-bottom: 1px solid var(--line);
  overflow-x: auto; white-space: nowrap; }
.menu .brand { font-weight: 700; margin-right: 14px; }
.menu-link { color: var(--muted); text-decoration: none; padding: 6px 10px; border-radius: 6px;
  font-size: 15px; }
.menu-link:hover { background: var(--soft); color: var(--ink); }
.menu-link.on { background: var(--tint); color: var(--accent); font-weight: 600; }
.screen { padding: 56px 4vw 48px; border-bottom: 1px solid var(--line); scroll-margin-top: 52px;
  display: flex; flex-direction: column; gap: 22px; }
.kicker { font-size: 15px; letter-spacing: .12em; text-transform: uppercase; color: var(--muted);
  font-weight: 600; }
.headline { font-size: clamp(26px, 2.4vw, 44px); font-weight: 700; line-height: 1.15; margin: 0;
  max-width: 70ch; }
.numbers { display: flex; flex-wrap: wrap; gap: 20px 56px; }
.num b { display: block; font-size: clamp(38px, 3.6vw, 68px); line-height: 1; color: var(--accent);
  font-weight: 700; }
.num span { display: block; font-size: 16px; color: var(--muted); margin-top: 6px; max-width: 28ch; }
.visuals { display: flex; gap: 3vw; align-items: flex-start; }
.visuals > * { flex: 1 1 0; min-width: 0; }
.visuals > :only-child { max-width: 1000px; }
.visuals > :only-child:has(.explorer) { max-width: none; }
.visuals svg, .visuals img { width: 100%; height: auto; max-height: 72vh; object-fit: contain; }
.facts { font-size: clamp(18px, 1.5vw, 26px); line-height: 1.6; margin: 0; padding-left: 1.2em; }
.note { font-size: 15px; color: var(--muted); margin: 0; max-width: 110ch; }
.source { font-size: 12px; color: var(--muted); }
svg text { pointer-events: none; }
svg .legend, svg .legend text { cursor: pointer; pointer-events: auto; }
svg .legend.off { opacity: .35; }
svg.hide-a .s-a, svg.hide-b .s-b { display: none; }
svg [data-tip]:hover { opacity: .8; }
svg .pt { cursor: pointer; }
svg .pt.on { stroke: var(--ink); stroke-width: 3; }
.kaggle-detail { font-size: 17px; margin: 8px 0 0; padding: 10px 14px; background: var(--soft);
  border-radius: 8px; }
#tip { position: fixed; z-index: 20; pointer-events: none; background: var(--ink); color: #fff;
  font-size: 14px; padding: 6px 10px; border-radius: 6px; max-width: 320px; }
.explorer { display: flex; flex-direction: column; gap: 12px; }
.ex-controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; }
.chip { font: inherit; font-size: 15px; padding: 6px 12px; border-radius: 999px; cursor: pointer;
  border: 1px solid var(--line); background: var(--bg); color: var(--ink); }
.chip[aria-pressed="true"] { background: var(--accent); border-color: var(--accent); color: #fff; }
.ex-search { font: inherit; font-size: 15px; padding: 7px 12px; border: 1px solid var(--line);
  border-radius: 8px; min-width: 260px; }
.ex-table { width: 100%; border-collapse: collapse; font-size: 15px; font-variant-numeric: tabular-nums; }
.ex-table th { text-align: left; padding: 8px 10px; border-bottom: 2px solid var(--line); cursor: pointer;
  user-select: none; color: var(--muted); font-weight: 600; white-space: nowrap; }
.ex-table th[aria-sort="ascending"]::after { content: " ▲"; color: var(--accent); }
.ex-table th[aria-sort="descending"]::after { content: " ▼"; color: var(--accent); }
.ex-table td { padding: 7px 10px; border-bottom: 1px solid var(--line); }
.ex-table td.num, .ex-table th.num { text-align: right; }
.ex-table td.empty { text-align: center; color: var(--muted); padding: 24px; }
.ex-table tbody tr:hover { background: var(--soft); }
.ex-pager { display: flex; align-items: center; gap: 14px; justify-content: flex-end; }
.ex-pager button { font: inherit; font-size: 15px; padding: 6px 14px; border-radius: 8px; cursor: pointer;
  border: 1px solid var(--line); background: var(--soft); color: var(--ink); }
.ex-pager button:disabled { opacity: .35; cursor: default; }
.ex-info { color: var(--muted); font-size: 15px; }
#explain .visuals { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); }
@media (max-width: 1000px) { #explain .visuals { grid-template-columns: 1fr; } }
@media (max-width: 1000px) { .visuals { flex-direction: column; } .ex-search { min-width: 0; width: 100%; } }
"""

JS = """
(function () {
  // Menu: highlight the section in view.
  var links = {};
  document.querySelectorAll(".menu-link").forEach(function (l) { links[l.getAttribute("href").slice(1)] = l; });
  if ("IntersectionObserver" in window) {
    var obs = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (!e.isIntersecting) return;
        Object.keys(links).forEach(function (k) { links[k].classList.toggle("on", k === e.target.id); });
      });
    }, { rootMargin: "-45% 0px -50% 0px" });
    document.querySelectorAll("section.screen").forEach(function (s) { obs.observe(s); });
  }

  // Tooltips for every element with data-tip, kept inside the window.
  var tip = document.getElementById("tip");
  function hideTip() { tip.hidden = true; }
  window.addEventListener("scroll", hideTip, { passive: true });
  document.addEventListener("mouseleave", hideTip);
  document.addEventListener("mousemove", function (e) {
    var t = e.target.closest && e.target.closest("[data-tip]");
    if (!t) { hideTip(); return; }
    tip.textContent = t.getAttribute("data-tip");
    tip.hidden = false;
    var w = tip.offsetWidth, h = tip.offsetHeight, x = e.clientX + 14, y = e.clientY + 14;
    if (x + w > window.innerWidth - 8) x = e.clientX - w - 14;
    if (y + h > window.innerHeight - 8) y = e.clientY - h - 14;
    tip.style.left = Math.max(8, x) + "px";
    tip.style.top = Math.max(8, y) + "px";
  });

  // Legend click hides/shows a series (data-series); Kaggle point click shows its data-detail.
  document.addEventListener("click", function (e) {
    var lg = e.target.closest && e.target.closest(".legend");
    if (lg) {
      lg.closest("svg").classList.toggle("hide-" + lg.getAttribute("data-series"));
      lg.classList.toggle("off");
      return;
    }
    var pt = e.target.closest && e.target.closest(".pt");
    if (pt) {
      var sec = pt.closest("section");
      sec.querySelectorAll(".pt.on").forEach(function (p) { p.classList.remove("on"); });
      pt.classList.add("on");
      var d = sec.querySelector(".kaggle-detail");
      if (d) d.textContent = pt.getAttribute("data-detail");
    }
  });

  // Explorer: rows from the embedded purchases-data JSON.
  var ex = document.querySelector(".explorer");
  if (!ex) return;
  var rows = JSON.parse(document.getElementById("purchases-data").textContent);
  var PER = 25, NUMERIC = [2, 3, 4];
  var state = { seg: "all", q: "", col: 2, dir: -1, page: 0 };
  var counts = {};
  rows.forEach(function (r) { counts[r[5]] = (counts[r[5]] || 0) + 1; });
  var chips = ex.querySelector(".chips");
  [["all", rows.length]].concat(Object.keys(counts).sort(function (a, b) { return counts[b] - counts[a]; })
    .map(function (k) { return [k, counts[k]]; })).forEach(function (c) {
    var b = document.createElement("button");
    b.type = "button"; b.className = "chip"; b.setAttribute("data-seg", c[0]);
    b.textContent = (c[0] === "all" ? "All" : c[0]) + " · " + c[1];
    chips.appendChild(b);
  });
  var ths = ex.querySelectorAll("th");
  ths.forEach(function (th, i) { if (NUMERIC.indexOf(i) >= 0) th.classList.add("num"); });

  function fmt(v, i) {
    if (v === null || v === undefined) return "–";
    if (i === 2) return v.toFixed(3);
    if (i === 3 || i === 4) return Math.round(v).toLocaleString("en-US");
    return String(v);
  }
  function view() {
    var q = state.q.trim();
    var out = rows.filter(function (r) {
      return (state.seg === "all" || r[5] === state.seg) &&
        (!q || String(r[0]).indexOf(q) >= 0 || String(r[1]).indexOf(q) >= 0);
    });
    out.sort(function (a, b) {
      var x = a[state.col], y = b[state.col];
      if (x === y) return 0;
      if (x === null) return 1;
      if (y === null) return -1;
      return (x < y ? -1 : 1) * state.dir;
    });
    return out;
  }
  function render() {
    var out = view(), pages = Math.max(1, Math.ceil(out.length / PER));
    state.page = Math.min(state.page, pages - 1);
    var tb = ex.querySelector("tbody");
    tb.textContent = "";
    if (!out.length) {
      var tr = document.createElement("tr"), td = document.createElement("td");
      td.colSpan = 6; td.className = "empty"; td.textContent = "No matching purchases";
      tr.appendChild(td); tb.appendChild(tr);
    }
    var start = state.page * PER, slice = out.slice(start, start + PER);
    slice.forEach(function (r) {
      var tr = document.createElement("tr");
      r.forEach(function (v, i) {
        var td = document.createElement("td");
        td.textContent = fmt(v, i);
        if (NUMERIC.indexOf(i) >= 0) td.className = "num";
        tr.appendChild(td);
      });
      tb.appendChild(tr);
    });
    ex.querySelector(".ex-info").textContent = out.length
      ? (start + 1) + "–" + (start + slice.length) + " of " + out.length : "0 of 0";
    ex.querySelector(".ex-prev").disabled = state.page === 0;
    ex.querySelector(".ex-next").disabled = state.page >= pages - 1;
    ths.forEach(function (th, i) {
      if (i === state.col) th.setAttribute("aria-sort", state.dir > 0 ? "ascending" : "descending");
      else th.removeAttribute("aria-sort");
    });
    chips.querySelectorAll(".chip").forEach(function (b) {
      b.setAttribute("aria-pressed", String(b.getAttribute("data-seg") === state.seg));
    });
  }
  chips.addEventListener("click", function (e) {
    var b = e.target.closest(".chip");
    if (!b) return;
    state.seg = b.getAttribute("data-seg"); state.page = 0; render();
  });
  ex.querySelector(".ex-search").addEventListener("input", function (e) {
    state.q = e.target.value; state.page = 0; render();
  });
  function sortBy(i) {
    if (state.col === i) state.dir = -state.dir;
    else { state.col = i; state.dir = NUMERIC.indexOf(i) >= 0 ? -1 : 1; }
    state.page = 0; render();
  }
  ths.forEach(function (th, i) {
    th.addEventListener("click", function () { sortBy(i); });
    th.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); sortBy(i); } });
  });
  ex.querySelector(".ex-prev").addEventListener("click", function () { state.page -= 1; render(); });
  ex.querySelector(".ex-next").addEventListener("click", function () { state.page += 1; render(); });
  render();
})();
"""


def _section(i: int, s: Screen, generated_from: str) -> str:
    numbers = "".join(
        f'<div class="num"><b>{escape(n.value)}</b><span>{escape(n.label)}</span></div>' for n in s.numbers
    )
    visuals = "".join(f"<div>{v}</div>" for v in s.visuals)
    parts = [
        f'<section class="screen" id="{s.key}">',
        f'<div class="kicker">{i} · {escape(s.title)}</div>',
        f'<h1 class="headline">{escape(s.headline)}</h1>' if i == 1 else f'<h2 class="headline">{escape(s.headline)}</h2>',
        f'<div class="numbers">{numbers}</div>' if s.numbers else "",
        f'<div class="visuals">{visuals}</div>',
        f'<p class="note">{escape(s.note)}</p>' if s.note else "",
        f'<p class="source">Generated from {escape(generated_from)}</p>' if i == 1 else "",
        "</section>",
    ]
    return "".join(parts)


def render_page(screens: list[Screen], *, generated_from: str) -> str:
    menu = "".join(
        f'<a class="menu-link" href="#{s.key}">{escape(MENU.get(s.key, s.title))}</a>' for s in screens
    )
    body = "".join(_section(i, s, generated_from) for i, s in enumerate(screens, 1))
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>ETAI defence</title>"
        f"<style>{CSS}</style></head><body>"
        f'<nav class="menu"><span class="brand">ETAI 2026/27</span>{menu}</nav>'
        f"<main>{body}</main>"
        '<div id="tip" hidden></div>'
        f"<script>{JS}</script></body></html>\n"
    )
