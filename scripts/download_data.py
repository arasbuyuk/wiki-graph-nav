"""Download the Wikipedia SQL dumps needed to build the link graph.

Tables:
  page        page_id, namespace, title, is_redirect
  pagelinks   pl_from (page_id) -> pl_target_id (linktarget id)
  linktarget  lt_id -> (namespace, title)   [pagelinks no longer stores titles directly]
  redirect    rd_from (page_id) -> target title

With --cirrus DATE, also the CirrusSearch dump of that date (article texts, for the text
embeddings). It is published weekly; the dates are the folders of
https://dumps.wikimedia.org/other/cirrus_search_index/

Usage:
  uv run python scripts/download_data.py                 # simplewiki (dev)
  uv run python scripts/download_data.py --wiki enwiki   # full English Wikipedia
  uv run python scripts/download_data.py --cirrus 20261129
"""

from __future__ import annotations

import argparse
import urllib.error
import urllib.request
from pathlib import Path

from tqdm import tqdm

from wikigraph.ingest.cirrus import parse_dump_listing

BASE_URL = "https://dumps.wikimedia.org/{wiki}/{date}/{wiki}-{date}-{table}.sql.gz"
CIRRUS_URL = (
    "https://dumps.wikimedia.org/other/cirrus_search_index/{date}/index_name={wiki}_content/"
)
TABLES = ["page", "pagelinks", "linktarget", "redirect"]
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
USER_AGENT = "wiki-graph-nav/0.1 (TUM Data Engineering course project; aras.bueyuek@tum.de)"


def open_url(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(req)


def download(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"skip (exists): {dest.name}")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    with open_url(url) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        with (
            open(tmp, "wb") as f,
            tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar,
        ):
            while chunk := resp.read(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dest)


def download_cirrus(wiki: str, date: str) -> None:
    """Download every part file of the CirrusSearch dump of one date into raw/<wiki>/cirrus/."""
    folder_url = CIRRUS_URL.format(wiki=wiki, date=date)
    try:
        with open_url(folder_url) as resp:
            names = parse_dump_listing(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        if error.code == 404:
            raise SystemExit(f"no CirrusSearch dump for {wiki} on {date}: {folder_url}") from None
        raise

    out_dir = RAW_DIR / wiki / "cirrus"
    out_dir.mkdir(parents=True, exist_ok=True)
    others = [p.name for p in out_dir.glob("*.json.bz2") if p.name not in names]
    if others:
        raise SystemExit(f"{out_dir} has files of another date, remove them first: {others}")

    for name in names:
        download(folder_url + name, out_dir / name)
    print(f"done -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wiki", default="simplewiki", help="e.g. simplewiki, enwiki, dewiki")
    parser.add_argument("--date", default="latest", help="dump date like 20261101, or 'latest'")
    parser.add_argument("--tables", nargs="+", default=TABLES)
    parser.add_argument(
        "--cirrus", metavar="DATE", help="also the CirrusSearch dump, e.g. 20261129"
    )
    args = parser.parse_args()

    out_dir = RAW_DIR / args.wiki / args.date
    out_dir.mkdir(parents=True, exist_ok=True)
    for table in args.tables:
        url = BASE_URL.format(wiki=args.wiki, date=args.date, table=table)
        download(url, out_dir / f"{table}.sql.gz")
    print(f"done -> {out_dir}")

    if args.cirrus:
        download_cirrus(args.wiki, args.cirrus)


if __name__ == "__main__":
    main()
