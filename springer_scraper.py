#!/usr/bin/env python3
"""
Visit a list of URLs, save each HTML page, and report what happened.

Uses one requests.Session for the whole run, so cookies set during
redirects (for example Springer's idp.springer.com login check) are sent
back on later requests. This avoids the "error=cookies_not_supported"
result that plain `curl -L` gets.

Usage:
    python visit_urls.py urls.txt
    python visit_urls.py urls.txt -o pages --delay 3

urls.txt has one URL per line. Blank lines and lines starting with # are skipped.

Requires: pip install requests
"""

import argparse
import csv
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

HEADERS = {
	# "User-Agent": (
	# 	"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
	# 	"(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
	# ),
	"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
	"Accept-Language": "en-US,en;q=0.9",
}

# Text found on the page that suggests whether you can read the full text.
# These are tuned for Springer; add markers for other publishers as needed.
FULL_TEXT_MARKERS = ["download pdf"]
PAYWALL_MARKERS = [
	"access this article",
	"log in via an institution",
	"buy article pdf",
	"subscribe and save",
]


def make_session() -> requests.Session:
	session = requests.Session()
	session.headers.update(HEADERS)
	# Retry on rate limits and temporary server errors, with backoff.
	retry = Retry(
		total=5,
		backoff_factor=2,
		# status_forcelist=[429, 500, 502, 503, 504],
		# allowed_methods=["GET"],
		# respect_retry_after_header=True,
	)
	adapter = HTTPAdapter(max_retries=retry)
	session.mount("http://", adapter)
	session.mount("https://", adapter)
	return session


def downloadPage(session: requests.Session, url: str, folder):
	assert url.startswith('https://link.springer.com/')
	fileName = Path(folder) / (url[len('https://link.springer.com/'):] + '.html')
	if fileName.exists():
		return fileName.read_text(encoding='utf-8')

	resp = session.get(url, timeout=5, allow_redirects=True)
	resp.raise_for_status()
	print(resp.history)

	fileName.parent.mkdir(exist_ok=True, parents=True)
	with open(fileName, 'w', encoding='utf-8') as f:
		f.write(resp.text)
	return resp.text


def visit(session: requests.Session, url: str, out_dir: Path, index: int, timeout: float) -> dict:
	result = {
		"url": url,
		"status": "",
		"final_url": "",
		"redirects": "",
		"content_type": "",
		"access": "",
		"saved_as": "",
		"note": "",
	}
	try:
		resp = session.get(url, timeout=timeout, allow_redirects=True)
	except requests.RequestException as exc:
		result["note"] = f"request failed: {exc}"
		return result

	result["status"] = resp.status_code
	result["final_url"] = resp.url
	result["redirects"] = " -> ".join(str(r.status_code) for r in resp.history)
	result["content_type"] = resp.headers.get("Content-Type", "")

	if "cookies_not_supported" in resp.url:
		result["note"] = "login check failed: cookies not accepted"

	if "html" in result["content_type"].lower():
		html = resp.text
		name = filename_for(url, index)
		(out_dir / name).write_text(html, encoding="utf-8")
		result["saved_as"] = name
		result["access"] = judge_access(html)
	else:
		result["note"] = (result["note"] + "; " if result["note"] else "") + "not an HTML page"

	return result


def read_urls(path: Path) -> list[str]:
	urls = []
	for line in path.read_text(encoding="utf-8").splitlines():
		line = line.strip()
		if line and not line.startswith("#"):
			urls.append(line)
	return urls


def filename_for(url: str, index: int) -> str:
	parsed = urlparse(url)
	slug = f"{parsed.netloc}{parsed.path}".strip("/")
	slug = re.sub(r"[^A-Za-z0-9._-]+", "_", slug)[:150]
	return f"{index:04d}_{slug or 'page'}.html"


def judge_access(html: str) -> str:
	text = html.lower()
	paywall = any(m in text for m in PAYWALL_MARKERS)
	full = any(m in text for m in FULL_TEXT_MARKERS)
	if paywall:
		return "paywall"
	if full:
		return "full text"
	return "unknown"


def main() -> int:
	parser = argparse.ArgumentParser(description="Visit a list of URLs and save the HTML pages.")
	parser.add_argument("url_file", type=Path, help="text file with one URL per line")
	parser.add_argument("-o", "--out", type=Path, default=Path("pages"), help="folder for saved pages (default: pages)")
	parser.add_argument("--delay", type=float, default=2.0, help="seconds to wait between requests (default: 2)")
	parser.add_argument("--timeout", type=float, default=30.0, help="seconds before a request times out (default: 30)")
	args = parser.parse_args()

	urls = read_urls(args.url_file)
	if not urls:
		print("No URLs found.", file=sys.stderr)
		return 1

	args.out.mkdir(parents=True, exist_ok=True)
	session = make_session()
	results = []

	for i, url in enumerate(urls, start=1):
		r = visit(session, url, args.out, i, args.timeout)
		results.append(r)
		print(f"[{i}/{len(urls)}] {r['status'] or 'ERR'}  {r['access'] or '-':9}  {url}"
			  + (f"  ({r['note']})" if r["note"] else ""))
		if i < len(urls):
			time.sleep(args.delay)

	summary = args.out / "summary.csv"
	with summary.open("w", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
		writer.writeheader()
		writer.writerows(results)

	print(f"\nSaved pages and summary to {args.out}/ (summary.csv)")
	return 0


if __name__ == "__main__":
	sys.exit(main())
