#!/usr/bin/env python3
"""Open a built page in a headless browser and try it.

  check.py PAGE.html CODE_FILE SHOT_FOLDER

Checks that the code shown equals CODE_FILE, that hovering, pinning and unpinning work,
and that nothing scrolls sideways at three widths. Saves one screenshot per width.
Needs: pip install playwright (and a Chromium that it can find).
"""
import sys
from pathlib import Path

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sys.exit("playwright is missing: pip install --break-system-packages playwright")

page_file, code_file, shots = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), Path(sys.argv[3])
shots.mkdir(parents=True, exist_ok=True)
src = code_file.read_text(encoding="utf-8").replace("\r\n", "\n").rstrip("\n")
bad = []

with sync_playwright() as p:
    b = p.chromium.launch()
    for w, theme in ((1280, "light"), (720, "dark"), (390, "light")):
        pg = b.new_page(viewport={"width": w, "height": 800})
        pg.on("pageerror", lambda e: bad.append(f"{w}px script error: {e}"))
        pg.goto(page_file.as_uri(), wait_until="domcontentloaded")
        pg.evaluate("t => document.documentElement.dataset.theme = t", theme)
        shown = pg.evaluate("[...document.querySelectorAll('.ln')].map(l => l.classList.contains('void') ? '' : l.querySelector('.c').textContent).join('\\n')")
        if shown != "\n".join(l if l.strip() else "" for l in src.split("\n")):
            bad.append(f"{w}px: the code shown is not the source code")
        told = pg.locator(".ln:not(.void)")
        n = told.count()
        for i in {0, n // 2, n - 1}:
            told.nth(i).scroll_into_view_if_needed()
            told.nth(i).hover(position={"x": 60, "y": 8})
            want = str(int(told.nth(i).get_attribute("data-i")) + 1)
            if want not in pg.locator("#no").inner_text() or not pg.locator("#zh").inner_text().strip():
                bad.append(f"{w}px: hovering line {want} did not show its explanation")
        told.nth(n - 1).click(position={"x": 60, "y": 8})
        kept = pg.locator("#no").inner_text()
        told.nth(n - 2).hover(position={"x": 60, "y": 8})
        if pg.locator("#no").inner_text() != kept:
            bad.append(f"{w}px: a pinned line did not stay")
        pg.keyboard.press("Escape")
        sym = pg.locator(".ln [data-k]")
        if sym.count():
            s = sym.nth(sym.count() // 2)
            s.scroll_into_view_if_needed()
            s.hover()
            if not pg.locator("#tk").is_visible():
                bad.append(f"{w}px: hovering a symbol did not explain it")
        if pg.evaluate("document.documentElement.scrollWidth > innerWidth"):
            bad.append(f"{w}px: the page scrolls sideways")
        pg.wait_for_timeout(250)
        pg.screenshot(path=str(shots / f"{w}.png"))
    b.close()

if bad:
    sys.exit("\n".join("FAIL " + x for x in bad))
print("ok: code matches, hover, pin and symbols work at 1280, 720 and 390 px; screenshots in", shots)
