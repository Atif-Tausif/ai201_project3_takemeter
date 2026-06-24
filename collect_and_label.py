"""
collect_and_label.py

Collects NBA articles from public RSS feeds (no login, no API keys beyond Groq),
uses Groq (LLaMA 3.3 70B) to assign one of three labels, and saves results to
data/labeled_posts.csv.

Sources: ESPN, Google News, Bleacher Report, CBS Sports, Yahoo Sports, The Ringer.
Groq classifies each article into the same three labels used in the notebook.

Labels:
  news_transactions          - factual NBA news (trades, injuries, signings)
  game_discussion_analysis   - game/player/team analysis and performance
  opinion_debate_community   - hot takes, rankings, debates, fan content

Usage:
  python collect_and_label.py [--posts N] [--out PATH]

Requires .env:
  GROQ_API_KEY
"""

import argparse
import html
import os
import re
import time
from pathlib import Path

import feedparser
import pandas as pd
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

# ── RSS sources ───────────────────────────────────────────────────────────────
# Multiple feeds ensure all three label types are represented naturally.
# Google News search feeds require no account and are always current.

RSS_FEEDS = [
    # Breaking news & transactions → news_transactions
    ("espn_news",       "https://www.espn.com/espn/rss/nba/news"),
    ("google_trades",   "https://news.google.com/rss/search?q=NBA+trade+signing+injury+waived&hl=en-US&gl=US&ceid=US:en"),
    ("cbssports",       "https://www.cbssports.com/rss/headlines/nba/"),
    ("hoopshype",       "https://hoopshype.com/feed/"),

    # Game recaps, stats, analysis → game_discussion_analysis
    ("google_analysis", "https://news.google.com/rss/search?q=NBA+game+recap+stats+analysis+performance&hl=en-US&gl=US&ceid=US:en"),
    ("yahoo_nba",       "https://sports.yahoo.com/nba/rss.xml"),

    # Opinion, rankings, debates → opinion_debate_community
    ("google_opinion",  "https://news.google.com/rss/search?q=NBA+best+worst+ranking+debate+opinion+hot+take&hl=en-US&gl=US&ceid=US:en"),
    ("bleacher_report", "https://bleacherreport.com/nba.rss"),
    ("the_ringer",      "https://www.theringer.com/rss/nba"),
]

# ── Label definitions (mirrors planning.md exactly) ──────────────────────────

LABEL_DEFINITIONS = """
You are a content classifier for NBA basketball content. Assign EXACTLY ONE label.

LABELS:
1. news_transactions
   Content reporting factual NBA updates: trades, free-agent signings, injuries,
   suspensions, contract extensions, coaching changes, league announcements.
   Primary goal: inform about a recent event, not analyze or debate it.

2. game_discussion_analysis
   Content analyzing games, player/team performances, statistics, tactics,
   highlights, season outlooks, playoff discussions, draft analysis.
   Primary goal: evaluate or understand basketball performance.

3. opinion_debate_community
   Content with hot takes, rankings, player comparisons, legacy debates,
   hypothetical scenarios, and fan discussion.
   Primary goal: spark conversation and disagreement.

DECISION RULES FOR AMBIGUOUS CONTENT:
- If the main goal is reporting a new event → news_transactions
- If the main goal is evaluating/explaining performance → game_discussion_analysis
- If the main goal is expressing opinion or sparking debate → opinion_debate_community
- A trade story that also analyzes championship odds → news_transactions (event first)
- A stat piece framed as "this proves X is GOAT" → opinion_debate_community

Respond with ONLY the label name. No explanation. No punctuation. No quotes.
Valid responses: news_transactions | game_discussion_analysis | opinion_debate_community
"""

VALID_LABELS = {
    "news_transactions",
    "game_discussion_analysis",
    "opinion_debate_community",
}

# ── RSS fetching ──────────────────────────────────────────────────────────────

def _clean(text: str) -> str:
    """Strip HTML tags and decode entities."""
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def fetch_posts(target: int = 600) -> list[dict]:
    """
    Parse all RSS feeds and return a deduplicated list of article dicts.
    Each dict has: title, text (title + summary), url, source.
    """
    seen_urls: set[str] = set()
    posts: list[dict] = []

    for feed_name, feed_url in RSS_FEEDS:
        if len(posts) >= target:
            break
        try:
            feed = feedparser.parse(feed_url)
            count_before = len(posts)
            for entry in feed.entries:
                url = entry.get("link", "")
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)

                title = _clean(entry.get("title", ""))
                summary = _clean(entry.get("summary", "") or entry.get("description", ""))

                # Skip non-NBA entries that slipped through Google News
                combined = (title + " " + summary).lower()
                if not any(kw in combined for kw in ("nba", "lakers", "celtics", "warriors",
                                                      "knicks", "heat", "bulls", "nets", "bucks",
                                                      "basketball", "lebron", "curry", "durant")):
                    continue

                text = f"{title}\n\n{summary}" if summary else title
                if len(text) < 20:
                    continue

                posts.append({
                    "post_id": re.sub(r"[^a-z0-9]", "", url.lower())[-24:],
                    "title": title,
                    "text": text,
                    "url": url,
                    "score": 0,
                    "source": feed_name,
                })

            added = len(posts) - count_before
            print(f"  [{feed_name}] +{added} articles | total: {len(posts)}")
        except Exception as exc:
            print(f"  [{feed_name}] failed: {exc}")
        time.sleep(0.5)

    if not posts:
        print(
            "\nNo articles fetched. Check your internet connection.\n"
            "All RSS sources are public and require no login."
        )
    return posts


# ── Groq labeling ─────────────────────────────────────────────────────────────

def label_post(client: Groq, text: str, retries: int = 3) -> str | None:
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": LABEL_DEFINITIONS},
                    {"role": "user", "content": f"Classify this NBA article:\n\n{text[:1500]}"},
                ],
                temperature=0.0,
                max_tokens=10,
            )
            raw = response.choices[0].message.content.strip().lower()
            raw = re.sub(r"[^a-z_]", "", raw)
            if raw in VALID_LABELS:
                return raw
            for label in VALID_LABELS:
                if raw and (raw in label or label.startswith(raw[:12])):
                    return label
            print(f"  [warn] unparseable response: '{raw}' (attempt {attempt + 1})")
        except Exception as exc:
            print(f"  [error] Groq call failed: {exc} (attempt {attempt + 1})")
            time.sleep(2 ** attempt)
    return None


def label_all(posts: list[dict], target_per_label: int = 100) -> pd.DataFrame:
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    counts = {label: 0 for label in VALID_LABELS}
    records = []
    total_target = target_per_label * len(VALID_LABELS)

    print(f"\nLabeling articles (target: {target_per_label} per label, {total_target} total)...")
    for i, post in enumerate(posts):
        if sum(counts.values()) >= total_target:
            break

        label = label_post(client, post["text"])
        if label is None:
            continue

        if counts[label] >= target_per_label:
            continue

        counts[label] += 1
        records.append({
            "text": post["text"],
            "label": label,
            "llm_label": label,
            "title": post["title"],
            "url": post["url"],
            "score": post["score"],
            "source": post["source"],
            "post_id": post["post_id"],
        })

        if (i + 1) % 10 == 0:
            print(f"  processed {i + 1} | counts: {counts}")

        time.sleep(2)  # Groq free tier ~30 RPM

    print(f"\nFinal label counts: {counts}")
    return pd.DataFrame(records)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Collect and label NBA articles")
    parser.add_argument("--posts", type=int, default=100,
                        help="Target articles per label (default: 100)")
    parser.add_argument("--out", type=str, default="data/labeled_posts.csv",
                        help="Output CSV path (default: data/labeled_posts.csv)")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    posts = fetch_posts(target=args.posts * len(VALID_LABELS) * 3)
    print(f"\nFetched {len(posts)} unique articles")

    if not posts:
        return

    df = label_all(posts, target_per_label=args.posts)

    if df.empty:
        print("No articles were labeled — check your GROQ_API_KEY in .env")
        return

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df.to_csv(out_path, index=False)

    print(f"\nSaved {len(df)} labeled articles → {out_path}")
    print(df["label"].value_counts().to_string())
    print("\nReminder: review and correct the 'label' column before uploading to Colab.")


if __name__ == "__main__":
    main()
