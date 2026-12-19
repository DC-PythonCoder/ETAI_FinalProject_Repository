"""Wrap the screens in one self-contained HTML document."""
from __future__ import annotations

from html import escape

from dashboard.screens import Screen

CSS = """
:root { --accent: #2f5fd0; --ink: #1f2933; --muted: #6b7682; --line: #e3e7ec; --bg: #ffffff; }
* { box-sizing: border-box; }
html, body { margin: 0; height: 100%; background: var(--bg); color: var(--ink);
  font-family: "Segoe UI", system-ui, -apple-system, Roboto, Arial, sans-serif; }
.screen { display: none; height: calc(100vh - 64px); padding: 3.2vh 4vw 1vh; flex-direction: column;
  gap: 2.2vh; overflow: auto; }
.screen.on { display: flex; }
.kicker { font-size: clamp(14px, 1.15vw, 22px); letter-spacing: .12em; text-transform: uppercase;
  color: var(--muted); font-weight: 600; }
.headline { font-size: clamp(26px, 2.6vw, 52px); font-weight: 700; line-height: 1.15; margin: 0;
  max-width: 70ch; }
.numbers { display: flex; flex-wrap: wrap; gap: 2vw 4vw; }
.num b { display: block; font-size: clamp(40px, 4.2vw, 84px); line-height: 1; color: var(--accent);
  font-weight: 700; }
.num span { display: block; font-size: clamp(14px, 1.1vw, 21px); color: var(--muted); margin-top: .5vh;
  max-width: 26ch; }
.visuals { display: flex; gap: 3vw; flex: 1; min-height: 0; align-items: flex-start; }
.visuals > * { flex: 1 1 0; min-width: 0; }
.visuals svg, .visuals img { width: 100%; height: auto; max-height: 58vh; object-fit: contain; }
.facts { font-size: clamp(18px, 1.6vw, 30px); line-height: 1.5; margin: 0; padding-left: 1.2em; }
.note { font-size: clamp(13px, 1vw, 19px); color: var(--muted); margin: 0; max-width: 110ch; }
.source { font-size: 12px; color: var(--muted); margin-top: auto; }
nav { position: fixed; left: 0; right: 0; bottom: 0; height: 64px; display: flex; align-items: center;
  gap: 18px; padding: 0 4vw; border-top: 1px solid var(--line); background: var(--bg); }
nav button { font: inherit; font-size: 17px; padding: 8px 18px; border-radius: 8px; cursor: pointer;
  border: 1px solid var(--line); background: #f6f7f9; color: var(--ink); }
nav button:disabled { opacity: .35; cursor: default; }
.track { flex: 1; height: 6px; background: var(--line); border-radius: 3px; overflow: hidden; }
.fill { height: 100%; background: var(--accent); width: 0; transition: width .2s; }
.count { font-size: 17px; color: var(--muted); min-width: 4ch; text-align: right; }
@media (max-width: 1000px) { .visuals { flex-direction: column; } .screen { height: auto; min-height: calc(100vh - 64px); } }
"""

JS = """
(function () {
  var screens = document.querySelectorAll(".screen");
  var current = 1;
  function go(n) {
    n = Math.min(8, Math.max(1, parseInt(n, 10) || 1));
    current = n;
    for (var i = 0; i < screens.length; i++) screens[i].classList.toggle("on", i === n - 1);
    document.querySelector(".fill").style.width = (n / 8 * 100) + "%";
    document.querySelector(".count").textContent = n + " / 8";
    document.getElementById("prev").disabled = n === 1;
    document.getElementById("next").disabled = n === 8;
    if (location.hash !== "#" + n) history.replaceState(null, "", "#" + n);
  }
  document.getElementById("prev").onclick = function () { go(current - 1); };
  document.getElementById("next").onclick = function () { go(current + 1); };
  document.addEventListener("keydown", function (e) {
    var k = e.key;
    if (k === "ArrowRight" || k === "PageDown" || k === " ") { go(current + 1); e.preventDefault(); }
    else if (k === "ArrowLeft" || k === "PageUp") { go(current - 1); e.preventDefault(); }
    else if (k === "Home") go(1);
    else if (k === "End") go(8);
  });
  window.addEventListener("hashchange", function () { go(location.hash.slice(1)); });
  go(location.hash.slice(1));
})();
"""


def _screen(i: int, s: Screen, generated_from: str) -> str:
    numbers = "".join(
        f'<div class="num"><b>{escape(n.value)}</b><span>{escape(n.label)}</span></div>' for n in s.numbers
    )
    visuals = "".join(f"<div>{v}</div>" for v in s.visuals)
    parts = [
        f'<section class="screen" id="s{i}" data-key="{s.key}">',
        f'<div class="kicker">{i} · {escape(s.title)}</div>',
        f'<h1 class="headline">{escape(s.headline)}</h1>',
        f'<div class="numbers">{numbers}</div>' if s.numbers else "",
        f'<div class="visuals">{visuals}</div>',
        f'<p class="note">{escape(s.note)}</p>' if s.note else "",
        f'<p class="source">Generated from {escape(generated_from)}</p>' if i == 1 else "",
        "</section>",
    ]
    return "".join(parts)


def render_page(screens: list[Screen], *, generated_from: str) -> str:
    body = "".join(_screen(i, s, generated_from) for i, s in enumerate(screens, 1))
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>ETAI defence</title>"
        f"<style>{CSS}</style></head><body>"
        f"{body}"
        '<nav><button id="prev" type="button">← Previous</button>'
        '<div class="track"><div class="fill"></div></div><span class="count"></span>'
        '<button id="next" type="button">Next →</button></nav>'
        f"<script>{JS}</script></body></html>\n"
    )
