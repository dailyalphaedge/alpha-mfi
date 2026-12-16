# eps_fetch.py - fetches latest S&P 500 trailing-12M as-reported EPS from multpl.com
# and writes docs/eps.json (served by GitHub Pages). If anything fails, the old file is kept.
import json
import re
import sys
import urllib.request
from datetime import datetime, timezone

URL = "https://www.multpl.com/s-p-500-earnings/table/by-month"
OUT = "docs/eps.json"

req = urllib.request.Request(URL, headers={
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
})

try:
    html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "ignore")
except Exception as e:
    print("FETCH FAILED:", e)
    sys.exit(1)

rows = re.findall(r"<tr[^>]*>\s*<td[^>]*>(.*?)</td>\s*<td[^>]*>(.*?)</td>", html, re.S)
result = None
for date_html, val_html in rows:
    date_text = re.sub(r"<[^>]+>", "", date_html).strip()
    val_text = re.sub(r"<[^>]+>", "", val_html)
    try:
        d = datetime.strptime(date_text, "%b %d, %Y")
    except ValueError:
        continue
    m = re.search(r"[0-9][0-9,]*\.[0-9]+", val_text)
    if not m:
        continue
    v = float(m.group(0).replace(",", ""))
    if v < 20 or v > 2000:
        continue
    result = {"date": d.strftime("%Y-%m-%d"), "value": v}
    break

if not result:
    print("PARSE FAILED: no valid row found")
    sys.exit(1)

out = {
    "ok": True,
    "date": result["date"],
    "value": result["value"],
    "basis": "Trailing 12M, as-reported (GAAP)",
    "source": "multpl.com (S&P Dow Jones Indices / Robert Shiller)",
    "updated": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
}
with open(OUT, "w") as f:
    json.dump(out, f)
print("OK:", out)
