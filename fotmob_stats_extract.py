"""Fetch FotMob stat tables as pandas DataFrames.

Import ``extract_tables`` for one entity type or ``extract_all_tables`` for both.
Each returned dictionary maps a stat key to its DataFrame.
"""

import argparse
import gzip
import json
from html.parser import HTMLParser
from urllib.request import Request, urlopen

import pandas as pd


DEFAULT_PAGES = {
    "players": "https://www.fotmob.com/leagues/86/stats/serie-b/players?season=2026-2027",
    "teams": "https://www.fotmob.com/leagues/86/stats/serie-b/teams?season=2026-2027",
}
USER_AGENT = "Mozilla/5.0 (compatible; FotMobStatsExtractor/1.0)"

class NextDataParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_next_data = False
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag == "script" and dict(attrs).get("id") == "__NEXT_DATA__":
            self.in_next_data = True

    def handle_endtag(self, tag):
        if tag == "script" and self.in_next_data:
            self.in_next_data = False

    def handle_data(self, data):
        if self.in_next_data:
            self.parts.append(data)


def fetch_bytes(url, accept):
    request = Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": accept},
    )
    with urlopen(request, timeout=30) as response:
        body = response.read()
        if response.headers.get("Content-Encoding", "").lower() == "gzip":
            body = gzip.decompress(body)
        return body


def get_page_stats(page_url, entity_type):
    html = fetch_bytes(page_url, "text/html").decode("utf-8")
    parser = NextDataParser()
    parser.feed(html)
    if not parser.parts:
        raise RuntimeError(
            "Could not find FotMob's __NEXT_DATA__ in the page response. "
            "The page may require browser access or may have changed."
        )

    next_data = json.loads("".join(parser.parts))
    page_props = next_data["props"]["pageProps"]
    stats = page_props["stats"][entity_type]
    if not isinstance(stats, list) or not stats:
        raise RuntimeError(f"The page did not expose any {entity_type} stat tables.")
    return page_props, stats


def extract_tables(entity_type="players", page_url=None):
    """Return all available tables as ``{stat_key: pandas.DataFrame}``."""
    if entity_type not in DEFAULT_PAGES:
        raise ValueError("entity_type must be 'players' or 'teams'")

    page_url = page_url or DEFAULT_PAGES[entity_type]
    page_props, stat_tables = get_page_stats(page_url, entity_type)
    details = page_props.get("details", {})
    tables = {}

    for stat in stat_tables:
        endpoint = stat.get("fetchAllUrl")
        if not endpoint:
            raise RuntimeError(f"Missing JSON endpoint for stat table: {stat.get('header')}")

        payload = json.loads(fetch_bytes(endpoint, "application/json").decode("utf-8"))
        top_lists = payload.get("TopLists")
        if not isinstance(top_lists, list):
            raise RuntimeError(f"Unexpected JSON response for endpoint: {endpoint}")

        rows = []
        for top_list in top_lists:
            stat_rows = top_list.get("StatList")
            if not isinstance(stat_rows, list):
                raise RuntimeError(f"Unexpected StatList in endpoint: {endpoint}")
            rows.extend(stat_rows)

        stat_key = stat.get("name")
        if not stat_key or stat_key in tables:
            raise RuntimeError(f"Missing or duplicate stat key for endpoint: {endpoint}")

        frame = pd.DataFrame.from_records(rows)
        frame.attrs.update(
            {
                "title": stat.get("header"),
                "category": stat.get("category"),
                "endpoint": endpoint,
                "league": details.get("name", "Serie B"),
                "league_id": details.get("id"),
                "season": details.get("selectedSeason"),
            }
        )
        tables[stat_key] = frame

    return tables


def extract_all_tables():
    """Return player and team tables as ``{entity_type: {stat_key: DataFrame}}``."""
    return {
        entity_type: extract_tables(entity_type)
        for entity_type in DEFAULT_PAGES
    }


def main():
    argument_parser = argparse.ArgumentParser(
        description="Fetch FotMob player and team stat tables as pandas DataFrames."
    )
    argument_parser.add_argument(
        "--type",
        choices=("all", *DEFAULT_PAGES),
        default="all",
        help="Stat tables to fetch (default: all)",
    )
    argument_parser.add_argument(
        "--url",
        help="Custom page URL; use with --type players or --type teams",
    )
    args = argument_parser.parse_args()

    if args.type == "all":
        if args.url:
            argument_parser.error("--url requires --type players or --type teams")
        tables = extract_all_tables()
    else:
        tables = {args.type: extract_tables(args.type, args.url)}

    for entity_type, entity_tables in tables.items():
        for stat_key, frame in entity_tables.items():
            print(
                f"{entity_type}: {frame.attrs['title']} [{stat_key}]: "
                f"{len(frame)} rows, {len(frame.columns)} columns"
            )
    return tables

if __name__ == "__main__":
    all_tables = main()
