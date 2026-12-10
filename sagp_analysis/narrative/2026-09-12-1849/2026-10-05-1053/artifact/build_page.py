#!/usr/bin/env python
"""Build the Artifact page for the 2026-10-05 narrative from NARRATIVE.md and claims_ledger.csv (text only).

Same visual series as narrative/2026-09-12-1849/artifact (its font link and style block are reused from
head_style.html). Figures are referenced as figures/<name>.png and published as supporting files.
Every [L#] tag links to its ledger row (#L<n>) in the appendix. Usage: build_page.py OUT.html
"""
import csv
import html
import re
import sys
from pathlib import Path

D = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1])
md = (D / "NARRATIVE.md").read_text().splitlines()
ledger = list(csv.DictReader(open(D / "claims_ledger.csv")))
L = {r["id"]: r for r in ledger}
head_style = (D / "artifact" / "head_style.html").read_text()
used, missing = set(), set()


def esc(s, q=False):
    return html.escape(s, quote=q)


def inline(s):
    s = esc(s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)

    def lab(m):
        cls = {"observation": "lab-obs", "inference": "lab-inf", "hypothesis": "lab-hyp"}[m.group(1)]
        return f'<em class="lab {cls}">[{m.group(1)}{m.group(2)}]</em>'
    s = re.sub(r"\*\[(observation|inference|hypothesis)([^\]]*)\]\*", lab, s)
    s = re.sub(r"(?<![\w*])\*(?!\s)([^*]+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", s)

    def tag(m):
        out = []
        for i in re.findall(r"L\d+", m.group(0)):
            used.add(i)
            if i in L:
                t = esc(f'{L[i]["claim"]} | {L[i]["source_file"]}', True)
                out.append(f'<a class="tag" href="#{i}" title="{t}">{i}</a>')
            else:
                missing.add(i)
                out.append(f'<span class="tag-missing">{i}</span>')
        return '<span class="tags">[' + ", ".join(out) + "]</span>"
    return re.sub(r"\[L\d+(?:,\s*L\d+)*\]", tag, s)


def verdict(cell):
    for word, cls in (("NOT SUPPORTED", "v-no"), ("SUPPORTED", "v-yes"), ("SUGGESTIVE", "v-maybe")):
        if cell.startswith(word):
            return f'<span class="badge {cls}">{word}</span>' + inline(cell[len(word):])
    return inline(cell)


def table(rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    hdr, body = cells[0], cells[2:]
    vcol = next((k for k, h in enumerate(hdr) if h.lower() == "verdict"), None)
    o = ['<div class="scroll"><table class="md"><thead><tr>' + "".join(f"<th>{inline(h)}</th>" for h in hdr) + "</tr></thead><tbody>"]
    for r in body:
        o.append("<tr>" + "".join(f"<td>{verdict(c) if k == vcol else inline(c)}</td>" for k, c in enumerate(r)) + "</tr>")
    return "".join(o) + "</tbody></table></div>"


def slug(t):
    m = re.match(r"(\d+[a-z]?)\.\s", t)
    return "s" + m.group(1) if m else re.sub(r"[^a-z0-9]+", "-", t.lower()).strip("-")


# ---- split the markdown into a header (title, snapshot, answer, labels) and sections
title = md[0].lstrip("# ").strip()
body = md[1:]
blocks, toc, figs = [], [], []
i, n = 0, len(body)
para = []


def flush():
    global para
    if para:
        blocks.append(("p", " ".join(x.strip() for x in para)))
        para = []


while i < n:
    line = body[i]
    if not line.strip():
        flush(); i += 1; continue
    if line.startswith("## ") or line.startswith("### "):
        flush(); lvl = 2 if line.startswith("## ") else 3
        t = line[lvl + 1:].strip(); blocks.append((f"h{lvl}", t)); i += 1; continue
    if line.strip() == "---":
        flush(); i += 1; continue
    if line.startswith("!["):
        flush(); m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", line.strip()); blocks.append(("img", m.group(1), m.group(2))); i += 1; continue
    if line.startswith("|"):
        flush(); rows = []
        while i < n and body[i].startswith("|"):
            rows.append(body[i]); i += 1
        blocks.append(("table", rows)); continue
    m = re.match(r"^(\s*)(- |\d+\. )", line)
    if m:
        flush(); ordered = m.group(2)[0].isdigit(); items = []
        while i < n and (re.match(r"^\s*(- |\d+\. )", body[i]) or (body[i].strip() and items and not body[i].startswith(("#", "|", "!")))):
            mm = re.match(r"^\s*(- |\d+\. )(.*)", body[i])
            if mm:
                items.append(mm.group(2))
            else:
                items[-1] += " " + body[i].strip()
            i += 1
            if i < n and not body[i].strip():
                # numbered items separated by blank lines stay in one list
                j = i
                while j < n and not body[j].strip():
                    j += 1
                if j < n and ordered and re.match(r"^\d+\. ", body[j]):
                    i = j
        blocks.append(("ol" if ordered else "ul", items)); continue
    para.append(line); i += 1
flush()

# ---- render
out, cur_h2 = [], None
fig_no = 0
k = 0
while k < len(blocks):
    b = blocks[k]
    if b[0] == "h2":
        sid = slug(b[1]); toc.append([b[1], sid, []])
        out.append(f'<h2 id="{sid}">{inline(b[1])}</h2>')
    elif b[0] == "h3":
        sid = slug(b[1]) if re.match(r"\d", b[1]) else (toc[-1][1] + "-" + slug(b[1]) if toc else slug(b[1]))
        if toc:
            toc[-1][2].append((b[1], sid))
        out.append(f'<h3 id="{sid}">{inline(b[1])}</h3>')
    elif b[0] == "img":
        fig_no += 1
        cap, interp = "", ""
        if k + 1 < len(blocks) and blocks[k + 1][0] == "p" and blocks[k + 1][1].startswith("**Figure"):
            cap = blocks[k + 1][1]; k += 1
        if k + 1 < len(blocks) and blocks[k + 1][0] == "p" and blocks[k + 1][1].startswith("*Interpretation.*"):
            interp = blocks[k + 1][1][len("*Interpretation.*"):].strip(); k += 1
        fid = f"fig{fig_no}"; figs.append(fid)
        out.append(f'<figure class="fig" id="{fid}"><a class="plate" href="{esc(b[2], True)}" target="_blank" rel="noopener">'
                   f'<img src="{esc(b[2], True)}" alt="{esc(b[1], True)}" loading="lazy"></a>'
                   f'<figcaption>{inline(cap)}</figcaption></figure>')
        if interp:
            out.append(f'<div class="interp"><p><span class="interp-label">Reading the figure.</span> {inline(interp)}</p></div>')
    elif b[0] == "p":
        out.append(f"<p>{inline(b[1])}</p>")
    elif b[0] in ("ul", "ol"):
        out.append(f"<{b[0]}>" + "".join(f"<li>{inline(x)}</li>" for x in b[1]) + f"</{b[0]}>")
    elif b[0] == "table":
        out.append(table(b[1]))
    k += 1

# header: everything before the first h2 becomes the header block
first_h2 = next(idx for idx, s in enumerate(out) if s.startswith("<h2"))
head_parts, main_parts = out[:first_h2], out[first_h2:]
head_html = "".join(head_parts)
head_html = head_html.replace("<p><strong>The answer in five points.</strong></p><ol>",
                              '<div class="answer"><p class="eyebrow">The answer in five points</p><ol>', 1)
head_html = head_html.replace("</ol>", "</ol></div>", 1)

# ledger appendix
kind_cls = {"observation": "k-obs", "inference": "k-inf", "hypothesis": "k-hyp", "observation+inference": "k-mix"}
lrows = []
for r in ledger:
    src = " ".join(f"<code>{esc(x.strip())}</code>" for x in r["source_file"].split(";"))
    lrows.append(f'<tr id="{r["id"]}"><td class="id mono">{r["id"]}</td><td>{esc(r["section"])}</td><td class="claim">{esc(r["claim"])}</td>'
                 f'<td class="values mono">{esc(r["values"])}</td><td class="src">{src}</td><td class="loc">{esc(r["locator"])}</td>'
                 f'<td><span class="badge {kind_cls.get(r["kind"], "k-obs")}">{esc(r["kind"])}</span></td></tr>')
ledger_html = ('<h2 id="ledger">Claims ledger (89 rows)</h2><p class="note">Every [L#] tag above links here. <code>snap/</code> is the stage-4 snapshot '
               '<code>saasbo/sagp_analysis/r2d2/2026-10-02-1420/</code>; <code>tables/</code>, <code>figures/</code>, <code>logs/</code> and '
               '<code>rerun-stage4/</code> are this narrative\'s directory, <code>sagp_analysis/narrative/2026-10-05-1053/</code>; <code>prev/</code> is the first narrative\'s.</p>'
               '<div class="scroll"><table class="ledger"><thead><tr><th>id</th><th>section</th><th>claim</th><th>values</th><th>source</th><th>locator</th><th>kind</th></tr></thead><tbody>'
               + "".join(lrows) + "</tbody></table></div>")

toc_html = '<p class="toc-title">Contents</p><ul class="toc-list">' + "".join(
    f'<li><a href="#{sid}">{esc(t)}</a>' + ("<ul>" + "".join(f'<li><a href="#{s2}">{esc(t2)}</a></li>' for t2, s2 in subs) + "</ul>" if subs else "") + "</li>"
    for t, sid, subs in toc) + '<li><a href="#ledger">Claims ledger</a></li></ul>' + \
    '<div class="toc-figs">Figures' + "".join(f' <a href="#{f}">{f[3:]}</a>' for f in figs) + "</div>"

extra_css = """<style>
.interp{border-left:3px solid var(--line-strong);background:var(--surface);padding:10px 16px;margin:-.6rem 0 1.6rem;border-radius:0 4px 4px 0;max-width:74ch}
.interp p{margin:0;font-size:.95rem}
.interp-label{font-family:"IBM Plex Sans","Helvetica Neue",Arial,sans-serif;font-weight:600;font-size:.82rem;letter-spacing:.04em;text-transform:uppercase;color:var(--accent-ink);margin-right:.3em}
.answer ol{margin:.2rem 0 0;padding-left:1.3rem}
.answer li{margin:.5rem 0}
main p, main li{max-width:74ch}
</style>"""

page = f"""<title>sagp narrative, both priors</title>
{head_style}
{extra_css}
<div class="page">
<header class="head">
<p class="eyebrow">sagp study · narrative analysis · 2026-10-05 · supersedes the 2026-09-12 narrative</p>
<h1>{esc(title)}</h1>
</header>
<nav class="rail" aria-label="Contents"><details open><summary>Contents</summary><div class="toc-body">{toc_html}</div></details></nav>
<main class="prose">
{head_html}
{"".join(main_parts)}
{ledger_html}
<footer class="about"><p>Built from <code>NARRATIVE.md</code> and <code>claims_ledger.csv</code> in <code>sagp_analysis/narrative/2026-10-05-1053/</code> by <code>artifact/build_page.py</code>. Figures are the narrative's <code>figures/*.png</code>.</p></footer>
</main>
</div>"""
OUT.write_text(page)
print("figures", len(figs), "| tags used", len(used), "| missing", sorted(missing), "| bytes", len(page))
