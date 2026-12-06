// Shared helpers for the platform: DOM, number formatting, data loading, CSV.

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

/** 277603 -> "277,603"; null -> "—" (never 0). */
export const fmt = (v, d = 0) =>
  v == null || Number.isNaN(v)
    ? "—"
    : v.toLocaleString("en-GB", { minimumFractionDigits: d, maximumFractionDigits: d });

/** 0.3196 -> "32.0%"; null -> "—". */
export const pct = (v, d = 1) => (v == null ? "—" : `${(v * 100).toFixed(d)}%`);

/** Signed percentage change between two values, as a string. */
export const changePct = (v) => (v == null ? "—" : `${v >= 0 ? "+" : ""}${v.toFixed(1)}%`);

export const loadJSON = async (name) => {
  const res = await fetch(`data/${name}`, { cache: "no-cache" });
  if (!res.ok) throw new Error(`${name}: HTTP ${res.status}`);
  return res.json();
};

/** Build an element from an HTML string (single root). */
export function h(html) {
  const t = document.createElement("template");
  t.innerHTML = html.trim();
  return t.content.firstElementChild;
}

/** Escape text for interpolation into HTML. */
export const esc = (s) =>
  String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

/** Trigger a client-side CSV download (no server round-trip). */
export function downloadCSV(filename, rows) {
  const body = rows.map((r) => r.map((cell) => {
    const s = cell == null ? "" : String(cell);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  }).join(",")).join("\r\n");
  const blob = new Blob(["\ufeff" + body], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

/** A "section head" block used at the top of every content section. */
export const sectionHead = (kicker, title, lede) => `
  <header class="sec-head">
    <p class="micro">${esc(kicker)}</p>
    <h1>${esc(title)}</h1>
    ${lede ? `<p class="lede">${lede}</p>` : ""}
  </header>`;
