#!/usr/bin/env python3
"""Analyze an Instagram "Download Your Information" JSON export.

Point this at the extracted `followers_and_following` directory from Instagram's
official export (Settings -> Accounts Center -> Your information and permissions
-> Download your information -> JSON format). It expects to find
`followers_*.json` and `following.json` in that directory.

Produces:
  - console summary (counts, ratio, growth by month)
  - all_followers_sorted.csv       - every follower, oldest/newest sortable
  - mutuals.csv                    - people who follow you and you follow back,
                                      sorted by relationship tenure (oldest first)
  - not_following_back.csv         - accounts you follow that don't follow you
  - not_followed_back.csv          - accounts that follow you that you don't follow
  - high_leverage_outreach.csv     - mutuals ranked for sponsorship/partnership DMs

Caveat: Instagram's export only contains username + follow timestamp, not bio,
follower count, category, or verification status. "High leverage" ranking here
is necessarily a weak heuristic (relationship tenure + brand/business keywords
found in the handle itself) — treat it as a shortlist to manually review inside
the app, not a verified list of high-value accounts. Bot-likelihood flags are a
similar heuristic guess, not a certainty.
"""
import argparse
import csv
import glob
import json
import os
import re
from collections import Counter
from datetime import datetime, timezone

BRAND_WORDS = [
    "shop", "store", "brand", "brands", "agency", "studio", "media", "mgmt", "management",
    "official", "co", "group", "team", "marketing", "pr", "ventures", "company", "collective",
    "productions", "prod", "creative", "creatives", "apparel", "wear", "clothing", "fitness",
    "coach", "coaching", "academy", "app", "hq", "network", "records", "label", "mag", "magazine",
    "press", "partners", "partner", "sponsor", "sponsorship", "brandpartnerships",
]
BRAND_RE = re.compile(r"(?:^|[._-])(" + "|".join(BRAND_WORDS) + r")(?:[._-]|$)")


def load_relationships(paths):
    """Parse Instagram's export shape: list of entries with string_list_data[0]
    holding {value|title, timestamp}. `following.json` wraps the list in a
    top-level dict; followers_*.json files are bare lists."""
    out = {}
    for path in paths:
        with open(path) as f:
            data = json.load(f)
        if isinstance(data, dict):
            for value in data.values():
                if isinstance(value, list):
                    data = value
                    break
        for entry in data:
            string_list = entry.get("string_list_data", [])
            if not string_list:
                continue
            item = string_list[0]
            username = (item.get("value") or entry.get("title") or "").strip().lower()
            timestamp = item.get("timestamp")
            if username:
                out[username] = timestamp
    return out


def looks_botty(username):
    """Heuristic guess only — not a reliable bot detector."""
    score = 0
    if re.search(r"\d{4,}$", username):
        score += 1
    if re.fullmatch(r"[a-z]+\d+[a-z]*\d*", username) and sum(c.isdigit() for c in username) >= 4:
        score += 1
    if len(username) >= 10 and sum(c.isdigit() for c in username) / len(username) > 0.35:
        score += 1
    if re.fullmatch(r"[a-z0-9]{12,}", username) and not re.search(r"[aeiou].*[aeiou]", username):
        score += 1
    return score >= 2


def brand_signal(username):
    return bool(BRAND_RE.search(username))


def fmt(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d") if ts else ""


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export_dir", help="Directory containing followers_*.json and following.json")
    parser.add_argument("-o", "--output-dir", default=".", help="Where to write CSV/JSON output (default: cwd)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    follower_files = sorted(glob.glob(os.path.join(args.export_dir, "followers_*.json")))
    following_file = os.path.join(args.export_dir, "following.json")
    if not follower_files:
        parser.error(f"No followers_*.json found in {args.export_dir}")
    if not os.path.exists(following_file):
        parser.error(f"No following.json found in {args.export_dir}")

    followers = load_relationships(follower_files)
    following = load_relationships([following_file])

    mutuals = set(followers) & set(following)
    not_following_back = set(following) - set(followers)
    not_followed_back = set(followers) - set(following)

    dated_followers = sorted(((u, ts) for u, ts in followers.items() if ts), key=lambda x: x[1])
    month_counts = Counter(
        datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m") for _, ts in dated_followers
    )
    bot_flagged = [u for u in followers if looks_botty(u)]

    now = datetime.now(tz=timezone.utc).timestamp()
    mutual_rows = []
    for u in mutuals:
        fts, gts = followers.get(u), following.get(u)
        mutual_rows.append({
            "username": u,
            "followed_you_since": fts,
            "you_followed_since": gts,
            "relationship_days": int((now - fts) / 86400) if fts else 0,
            "brand_signal": brand_signal(u),
            "bot_flag": looks_botty(u),
        })
    mutual_rows.sort(key=lambda r: r["relationship_days"], reverse=True)

    write_csv(
        os.path.join(args.output_dir, "all_followers_sorted.csv"),
        ["username", "followed_you_since", "is_mutual", "bot_flag"],
        [[u, fmt(ts), "yes" if u in mutuals else "no", "yes" if looks_botty(u) else ""] for u, ts in dated_followers],
    )
    write_csv(
        os.path.join(args.output_dir, "mutuals.csv"),
        ["username", "profile_url", "followed_you_since", "you_followed_since", "relationship_days", "bot_flag"],
        [
            [r["username"], f"https://instagram.com/{r['username']}", fmt(r["followed_you_since"]),
             fmt(r["you_followed_since"]), r["relationship_days"], "yes" if r["bot_flag"] else ""]
            for r in mutual_rows
        ],
    )
    write_csv(
        os.path.join(args.output_dir, "not_following_back.csv"),
        ["username", "profile_url", "you_followed_since"],
        [
            [u, f"https://instagram.com/{u}", fmt(following.get(u))]
            for u in sorted(not_following_back, key=lambda x: following.get(x) or 0)
        ],
    )
    write_csv(
        os.path.join(args.output_dir, "not_followed_back.csv"),
        ["username", "profile_url", "followed_you_since", "bot_flag"],
        [
            [u, f"https://instagram.com/{u}", fmt(followers.get(u)), "yes" if looks_botty(u) else ""]
            for u in sorted(not_followed_back, key=lambda x: followers.get(x) or 0)
        ],
    )

    leverage_rows = sorted(
        mutual_rows, key=lambda r: (not r["brand_signal"], -r["relationship_days"], r["bot_flag"])
    )
    write_csv(
        os.path.join(args.output_dir, "high_leverage_outreach.csv"),
        ["username", "profile_url", "followed_you_since", "relationship_days", "brand_signal_in_handle", "bot_flag"],
        [
            [r["username"], f"https://instagram.com/{r['username']}", fmt(r["followed_you_since"]),
             r["relationship_days"], "yes" if r["brand_signal"] else "", "yes" if r["bot_flag"] else ""]
            for r in leverage_rows
        ],
    )

    summary = {
        "followers_count": len(followers),
        "following_count": len(following),
        "ratio_followers_to_following": round(len(followers) / max(len(following), 1), 3),
        "mutuals_count": len(mutuals),
        "i_follow_not_following_back_count": len(not_following_back),
        "follow_me_not_followed_back_count": len(not_followed_back),
        "bot_flagged_followers_count": len(bot_flagged),
        "bot_flagged_pct": round(len(bot_flagged) / max(len(followers), 1) * 100, 2),
        "brand_signal_mutuals_count": sum(1 for r in mutual_rows if r["brand_signal"] and not r["bot_flag"]),
        "oldest_followers": [{"username": u, "date": fmt(ts)} for u, ts in dated_followers[:20]],
        "newest_followers": [{"username": u, "date": fmt(ts)} for u, ts in dated_followers[-20:][::-1]],
        "month_growth": dict(sorted(month_counts.items())),
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Followers: {summary['followers_count']}  Following: {summary['following_count']}  "
          f"Ratio: {summary['ratio_followers_to_following']}")
    print(f"Mutuals: {summary['mutuals_count']}  "
          f"You follow, no follow-back: {summary['i_follow_not_following_back_count']}  "
          f"Follow you, no follow-back: {summary['follow_me_not_followed_back_count']}")
    print(f"Bot-flagged followers (heuristic guess): {summary['bot_flagged_followers_count']} "
          f"({summary['bot_flagged_pct']}%)")
    print(f"Mutuals with brand/business-sounding handles (heuristic): {summary['brand_signal_mutuals_count']}")
    print(f"\nWrote CSVs and summary.json to {args.output_dir}")


if __name__ == "__main__":
    main()
