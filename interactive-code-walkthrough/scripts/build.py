#!/usr/bin/env python3
"""Build an interactive code walkthrough page.

  build.py scaffold CODE_FILE WALKTHROUGH.json [--ui zh|en]   make a JSON to fill in
  build.py build    CODE_FILE WALKTHROUGH.json OUT.html       check it and write the page

The code on the page always comes from CODE_FILE. The build stops if the JSON
has drifted from it, so an explanation can never sit beside the wrong line.
"""
import argparse, html, json, re, sys
from pathlib import Path

ASSETS = Path(__file__).resolve().parent.parent / "assets"

LANG = {".ts": "typescript", ".tsx": "typescript", ".js": "javascript", ".jsx": "javascript",
        ".py": "python", ".sql": "sql", ".r": "r", ".sh": "bash", ".java": "java", ".scala": "scala",
        ".go": "go", ".c": "c", ".cpp": "cpp", ".cs": "csharp", ".rs": "rust", ".yaml": "yaml", ".yml": "yaml"}
HASH = {"python", "r", "bash", "yaml"}

UI = {
    "zh": dict(lang="zh-CN", sections="代码段落", code="原始代码，用上下方向键逐行移动", pin="固定这一行", unpin="取消固定",
               symbol="符号", example="例子", note="注意", line="第 {n} 行，{s}",
               intro="把鼠标停在任意一行，看{peer}解释。停在带虚下划线的符号上，会单独解释那个符号。点击一行可以固定，方便慢慢读。",
               with_peer="中文解释和{label}", no_peer="中文"),
    "en": dict(lang="en", sections="Code sections", code="Original code; use the up and down keys to move line by line",
               pin="Pin this line", unpin="Unpin", symbol="Symbol", example="Example", note="Watch out", line="Line {n}, {s}",
               intro="Hover over any line to read {peer}. Hover over a symbol with a dotted underline to learn that symbol. Click a line to pin it.",
               with_peer="its explanation and {label}", no_peer="its explanation"),
}


def inline_comment(lang):
    if lang in HASH:
        return r"#.*$"
    if lang == "sql":
        return r"--.*$"
    return r"//.*$"


def read_code(path):
    text = Path(path).read_text(encoding="utf-8").replace("\r\n", "\n")
    return text.rstrip("\n").split("\n")


def comment_flags(lines, lang):
    """True for every line that is only a comment, a docstring, or inside one."""
    out, block = [], None
    for ln in lines:
        s = ln.strip()
        if block:
            out.append(True)
            if block in s:
                block = None
            continue
        if lang in HASH:
            q = next((q for q in ('"""', "'''") if s.startswith(q)), None) if lang == "python" else None
            if q:
                out.append(True)
                block = None if s.count(q) >= 2 else q
            else:
                out.append(s.startswith("#"))
        else:
            if s.startswith("/*"):
                out.append(True)
                block = None if "*/" in s else "*/"
            else:
                out.append(s.startswith("--" if lang == "sql" else "//"))
    return out


def scaffold(a):
    out = Path(a.walkthrough)
    if out.exists():
        sys.exit(f"{out} already exists. Delete it first if you want to start over.")
    lines = read_code(a.code)
    lang = LANG.get(Path(a.code).suffix.lower(), "other")
    peer = None if lang == "python" else ("对应的 Python" if a.ui == "zh" else "the same in Python")
    libs = ["typescript"] if lang in ("typescript", "javascript") else []
    head = dict(title="TODO", search="TODO", language=lang, ui=a.ui, peer_label=peer, start_line=1,
                data_note="", data_table=[], symbols_from=libs, symbols=[])
    rows = [{"section": "TODO"}]
    for ln, c in zip(lines, comment_flags(lines, lang)):
        if not ln.strip():
            rows.append({"code": ln})
            continue
        r = {"code": ln, "say": "TODO"}
        if c:
            r["comment"] = True
        elif peer:
            r["peer"] = "TODO"
        rows.append(r)
    body = json.dumps(head, ensure_ascii=False, indent=1).rstrip("}").rstrip()
    body += ',\n "lines": [\n' + ",\n".join("  " + json.dumps(r, ensure_ascii=False) for r in rows) + "\n ]\n}\n"
    out.write_text(body, encoding="utf-8")
    print(f"{out}: {len(lines)} lines to explain, language {lang}")


def load_symbols(w, err):
    syms = [dict(s, own=True) for s in w.get("symbols", [])]
    for lib in w.get("symbols_from", []):
        f = ASSETS / "symbols" / f"{lib}.json"
        if not f.exists():
            err.append(f"symbols_from: no library {lib!r}; available: " + ", ".join(p.stem for p in (ASSETS / "symbols").glob("*.json")))
            continue
        syms += json.loads(f.read_text(encoding="utf-8"))
    for s in syms:
        try:
            r = re.compile(s["match"])
        except (KeyError, re.error) as e:
            err.append(f"symbol {s.get('name')!r}: bad match pattern ({e})")
            continue
        if r.groups:
            err.append(f"symbol {s['name']!r}: use (?:...) in place of (...) in match")
        if r.match(""):
            err.append(f"symbol {s['name']!r}: match accepts empty text")
        if not s.get("say"):
            err.append(f"symbol {s['name']!r}: say is empty")
    return syms


def validate(w, src):
    err, warn = [], []
    rows = [r for r in w["lines"] if "section" not in r]
    if not w["lines"] or "section" not in w["lines"][0]:
        err.append("lines must begin with a {\"section\": ...} entry")
    if len(rows) != len(src):
        err.append(f"JSON has {len(rows)} code lines, the source has {len(src)}")
    for n, (r, s) in enumerate(zip(rows, src), 1):
        if r.get("code") != s:
            err.append(f"line {n} differs from the source\n    source: {s!r}\n    json:   {r.get('code')!r}")
            break
        if s.strip() and not r.get("say"):
            err.append(f"line {n} has no explanation: {s.strip()}")
    if "TODO" in json.dumps({k: v for k, v in w.items() if k != "lines"}) or any(
            r.get(k) == "TODO" for r in w["lines"] for k in ("say", "peer", "section", "example", "note")):
        err.append("TODO entries are left")
    n = w.get("start_line", 1)
    if not (1 <= n <= len(rows)) or not rows[n - 1].get("say"):
        err.append(f"start_line {n} must be a line that has an explanation")
    syms = load_symbols(w, err)
    code_only = "\n".join(r["code"] for r in rows if not r.get("comment"))
    if not err:
        for s in syms:
            if s.get("own") and not re.search(s["match"], code_only, re.M):
                warn.append(f"symbol {s['name']!r} matches nothing in this code")
        syms = [s for s in syms if re.search(s["match"], code_only, re.M)]
        if not any(r.get("example") for r in rows):
            warn.append("no line has an example value; values from a real run make the page much easier to follow")
        if not syms:
            warn.append("no symbols are explained; add the syntax a newcomer would stumble on")
        if len(w.get("search", "")) > 600:
            warn.append("search is over 600 characters")
        secs = [r["section"] for r in w["lines"] if "section" in r]
        if len(secs) > 8:
            warn.append(f"{len(secs)} sections; 3 to 7 fit the navigation row best")
    return err, warn, syms


def rich(s):
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(s))


def build(a):
    w = json.loads(Path(a.walkthrough).read_text(encoding="utf-8"))
    src = read_code(a.code)
    err, warn, syms = validate(w, src)
    for m in warn:
        print("warning:", m)
    if err:
        sys.exit("\n".join("error: " + m for m in err))
    ui = UI[w.get("ui", "zh")]
    label = w.get("peer_label")
    peer = ui["with_peer"].format(label=label) if label else ui["no_peer"]
    intro = w.get("intro") or ui["intro"].format(peer=peer)
    foot = ""
    if w.get("data_note") or w.get("data_table"):
        t = w.get("data_table") or []
        cells = lambda row, tag: "<tr>" + "".join(f"<{tag}>{html.escape(str(c))}</{tag}>" for c in row) + "</tr>"
        table = "<table>" + cells(t[0], "th") + "".join(cells(r, "td") for r in t[1:]) + "</table>" if t else ""
        foot = f'<div class="foot">{rich(w.get("data_note", ""))}{table}</div>'
    data = dict(lines=w["lines"], symbols=[{k: s.get(k, "") for k in ("name", "match", "kind", "say")} for s in syms],
                ui={k: ui[k] for k in ("pin", "unpin", "line")}, start=w.get("start_line", 1) - 1,
                inline_comment=inline_comment(w.get("language", "")))
    # Escape "<" so that no code line can close the script element
    blob = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    fill = {"LANG": ui["lang"], "TITLE": html.escape(w["title"]), "SEARCH": html.escape(w["search"]), "INTRO": rich(intro),
            "PEER_LABEL": html.escape(label or ""), "FOOT": foot, "DATA": blob,
            **{"UI_" + k.upper(): html.escape(ui[k]) for k in ("sections", "code", "pin", "symbol", "example", "note")}}
    page = (ASSETS / "template.html").read_text(encoding="utf-8")
    # One pass, so placeholder-like text inside the code itself is left alone
    page = re.sub(r"__([A-Z]+(?:_[A-Z]+)*)__", lambda m: fill.get(m[1], m[0]), page)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"{out}: {len(src)} lines, {len(syms)} symbols, {out.stat().st_size // 1024} KB")


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sp = p.add_subparsers(dest="cmd", required=True)
s = sp.add_parser("scaffold"); s.add_argument("code"); s.add_argument("walkthrough"); s.add_argument("--ui", choices=list(UI), default="zh"); s.set_defaults(fn=scaffold)
b = sp.add_parser("build"); b.add_argument("code"); b.add_argument("walkthrough"); b.add_argument("out"); b.set_defaults(fn=build)
if __name__ == "__main__":
    a = p.parse_args()
    a.fn(a)
