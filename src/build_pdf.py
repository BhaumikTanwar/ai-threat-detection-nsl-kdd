"""Render report/report.md to a single PDF via headless Edge/Chrome.

Usage:  python src/build_pdf.py
Output: report/Capstone_Report.pdf
"""
import base64
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"

# Optional args: <markdown stem> <output pdf name>. Defaults to the main report.
STEM = sys.argv[1] if len(sys.argv) > 1 else "report"
MD = REPORT / f"{STEM}.md"
HTML = REPORT / f"{STEM}.html"
PDF = REPORT / (sys.argv[2] if len(sys.argv) > 2 else "Capstone_Report.pdf")

BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
]

CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body {
  font-family: "Segoe UI", "Calibri", Arial, sans-serif;
  font-size: 10.5pt; line-height: 1.5; color: #15202b; margin: 0;
  text-align: justify;
}
h1, h2, h3, h4 { color: #0b2545; line-height: 1.25; text-align: left; }
h1 { font-size: 20pt; border-bottom: 2.5px solid #0b2545; padding-bottom: 5px;
     margin-top: 24px; page-break-before: always; }
h1.nobreak, h1:first-of-type { page-break-before: avoid; }
h2 { font-size: 14pt; margin-top: 20px; border-bottom: 1px solid #c8d4e3;
     padding-bottom: 3px; }
h3 { font-size: 11.8pt; margin-top: 15px; color: #1d4e89; }
h4 { font-size: 10.8pt; margin-top: 12px; color: #33587d; font-style: italic; }
p { margin: 7px 0; }
code { font-family: "Cascadia Mono", Consolas, monospace; font-size: 9pt;
       background: #eef2f7; padding: 1px 4px; border-radius: 3px; }
pre { background: #f6f8fa; border: 1px solid #d7dee8; border-left: 4px solid #1d4e89;
      border-radius: 4px; padding: 9px 11px; font-size: 8.3pt; line-height: 1.38;
      overflow-x: auto; page-break-inside: avoid; white-space: pre-wrap;
      text-align: left; }
pre code { background: none; padding: 0; font-size: 8.3pt; }
table { border-collapse: collapse; width: 100%; margin: 11px 0; font-size: 8.7pt;
        page-break-inside: avoid; }
th { background: #0b2545; color: #fff; padding: 5px 7px; text-align: left;
     font-weight: 600; }
td { padding: 4px 7px; border-bottom: 1px solid #dde4ec; }
tr:nth-child(even) td { background: #f5f8fb; }
img { max-width: 100%; display: block; margin: 12px auto 4px auto;
      page-break-inside: avoid; border: 1px solid #e2e8f0; border-radius: 3px; }
blockquote { border-left: 4px solid #1d4e89; background: #f2f6fb; margin: 11px 0;
             padding: 8px 14px; font-size: 9.6pt; }
blockquote p { margin: 4px 0; }
ul, ol { margin: 7px 0 7px 20px; padding-left: 8px; }
li { margin: 3px 0; }
hr { border: none; border-top: 1px solid #c8d4e3; margin: 18px 0; }
.caption { text-align: center; font-size: 8.8pt; color: #5b6b7d;
           font-style: italic; margin: 0 0 14px 0; page-break-before: avoid; }
.title-page { text-align: center; page-break-after: always; padding-top: 24mm; }
.title-page h1 { border: none; font-size: 24pt; page-break-before: avoid;
                 margin-bottom: 4px; text-align: center; }
.title-page .sub { font-size: 13pt; color: #1d4e89; margin-bottom: 26px; }
.title-page .meta { font-size: 10.5pt; line-height: 1.95; margin-top: 22px; }
.title-page .team { margin: 0 auto 10px auto; max-width: 92mm; }
.title-page .team table { font-size: 10.5pt; margin: 6px auto 0 auto; }
.title-page .team th { text-align: left; }
.title-page .team td { text-align: left; }
.title-page .team td:last-child, .title-page .team th:last-child { text-align: right; }
.title-page .team p { font-size: 11pt; letter-spacing: 1px; color: #1d4e89;
                      text-transform: uppercase; margin: 0; }
.toc { page-break-after: always; }
.toc ol { font-size: 10.3pt; }
.keyfinding { background: #eaf4ea; border-left: 4px solid #2e7d32;
              padding: 9px 13px; margin: 12px 0; font-size: 9.8pt; }
.warn { background: #fdf0ef; border-left: 4px solid #c44e52;
        padding: 9px 13px; margin: 12px 0; font-size: 9.8pt; }
.small { font-size: 9pt; color: #5b6b7d; }
"""


def embed_images(html: str) -> str:
    """Inline every local image as base64 so the PDF never races the file load."""
    def sub(m):
        src = m.group(1)
        p = (REPORT / src).resolve() if not Path(src).is_absolute() else Path(src)
        if not p.exists():
            p = (ROOT / src).resolve()
        if not p.exists():
            print(f"  !! missing image: {src}")
            return m.group(0)
        b64 = base64.b64encode(p.read_bytes()).decode()
        return f'src="data:image/png;base64,{b64}"'
    return re.sub(r'src="([^"]+)"', sub, html)


def main():
    if not MD.exists():
        sys.exit(f"missing {MD}")
    text = MD.read_text(encoding="utf-8")

    body = markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "attr_list", "md_in_html", "toc",
                    "sane_lists"],
    )
    body = embed_images(body)

    HTML.write_text(
        f"<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>Capstone Report</title><style>{CSS}</style></head>"
        f"<body>{body}</body></html>", encoding="utf-8")
    print(f"  -> {HTML.relative_to(ROOT)} ({len(HTML.read_bytes())/1e6:.1f} MB)")

    browser = next((b for b in BROWSERS if Path(b).exists()), None)
    if not browser:
        sys.exit("no Edge/Chrome found for PDF rendering")

    if PDF.exists():
        PDF.unlink()
    cmd = [browser, "--headless=new", "--disable-gpu", "--no-sandbox",
           "--no-pdf-header-footer", "--run-all-compositor-stages-before-draw",
           "--virtual-time-budget=20000",
           f"--print-to-pdf={PDF}", HTML.as_uri()]
    subprocess.run(cmd, check=False, capture_output=True, timeout=600)
    for _ in range(40):
        if PDF.exists() and PDF.stat().st_size > 50_000:
            break
        time.sleep(1)
    if not PDF.exists():
        sys.exit("PDF was not produced")
    print(f"  -> {PDF.relative_to(ROOT)} ({PDF.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
