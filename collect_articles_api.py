import requests
import pandas as pd
import time

API_TOKENS = [
    "dOKMtqh1UIL3WZdPwMXXm7kf16P8PlJB7cPK6Ajs",
    "rrf3Lth3P9t2cYaYRqceINukaKBMdWkC2smBPC7c",
    "eKFbC5OIm3EU2Znlk4nvxjbT1W2tA0BStM3IkEVL",
]

BASE_URL = "https://api.thenewsapi.com/v1/news/all"


WHITELIST_DOMAINS = [
    # US mainstream
    "apnews.com",
    "reuters.com",
    "nbcnews.com",
    "cnbc.com",
    "abcnews.go.com",
    "cbsnews.com",
    "foxnews.com",
    "foxbusiness.com",
    "washingtonpost.com",
    "nytimes.com",
    "usatoday.com",

    # US right
    "nypost.com",
    "breitbart.com",
    "dailycaller.com",
    "oann.com",
    "westernjournal.com",
    "theblaze.com",
    "redstate.com",
    "dailysignal.com",
    "washingtontimes.com",

    # US left 
    "cnn.com",
    "msnbc.com",
    "vox.com",
    "salon.com",
    "newrepublic.com",
    "jacobinmag.com",
    "dailykos.com",
    "theatlantic.com",

    # Canadian
    "cbc.ca",
    "globalnews.ca",
    "ctvnews.ca",
    "theglobeandmail.com",
    "nationalpost.com",
    "winnipegfreepress.com",
]

BASE_PARAMS = {
    "search": '"Donald Trump" | "President Trump" | Trump',
    "search_fields": "title,description",
    "language": "en",
    "categories": "general,politics",   
    "published_after": "2024-01-01",    
    "limit": 3,                         
    "sort": "published_at",
    "domains": ",".join(WHITELIST_DOMAINS),
}

MAX_REQUESTS_PER_TOKEN = 100           
TARGET_UNIQUE_ARTICLES = 900           
REQUEST_DELAY_SECONDS = 1              
REQUEST_TIMEOUT_SECONDS = 10           

output_file = "trump_articles_raw_combined.csv"

all_rows = []
seen_urls = set()                      # dedupe across EVERYTHING

global_page = 1                        # shared across tokens so we don't repeat pages
reached_target = False
no_more_articles = False

total_found_reported = None  # meta.found from first successful response


def is_trump_central(title: str, description: str, snippet: str) -> bool:
    text_parts = [title or "", description or "", snippet or ""]
    text = " ".join(text_parts).lower().strip()

    if not text:
        return False

    # Filter out obvious non-Trump usages
    bad_phrases = [
        "trump card",
        "trump cards",
        "trumped up",
        "trumped-up",
        "trumpet",
        "trumpets",
        "trumpeter",
        "trumpeters",
    ]
    for p in bad_phrases:
        if p in text:
            return False

    # Strong signals
    if "donald trump" in text or "president trump" in text:
        return True

    # Boolean logic
    has_trump = "trump" in text
    has_donald = "donald" in text
    has_president = "president" in text
    if has_trump and (has_donald or has_president):
        return True

    # Fallback
    if text.count("trump") >= 2:
        return True

    return False


def make_request(api_token: str, page: int) -> dict | None:
    params = BASE_PARAMS.copy()
    params["api_token"] = api_token
    params["page"] = page

    while True:
        try:
            resp = requests.get(BASE_URL, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
        except Exception as e:
            print(f"Request error with token ending in ...{api_token[-4:]} on page {page}: {e}")
            print("Stopping this token and moving to the next one.")
            return None

        if resp.status_code == 402:
            print("402 (Payment Required / daily limit reached) for this token.")
            print("Stopping this token and moving to the next one.")
            return None

        if resp.status_code == 401:
            print("401 (Unauthorized). This API key may be invalid.")
            print("Stopping this token and moving to the next one.")
            return None

        if resp.status_code == 429:
            print("429 (Too Many Requests / rate limit) for this token.")
            print("Sleeping 60s, then retrying the same req.")
            time.sleep(60)
            continue  # retry same page with same token

        if not resp.ok:
            print(f"HTTP error {resp.status_code} for token ending in: {api_token[-4:]}, page {page}.")
            print("Stopping this token and moving to the next one.")
            return None

        try:
            return resp.json()
        except ValueError as e:
            print(f"JSON decode error on token ending in: {api_token[-4:]}, page {page}: {e}")
            print("Stopping this token and moving to the next one.")
            return None


try:
    for token_index, api_token in enumerate(API_TOKENS, start=1):
        if reached_target or no_more_articles:
            break

        print(f"\n=== Using API token {token_index}/{len(API_TOKENS)} (ending in: {api_token[-4:]}) ===")

        for req_num in range(1, MAX_REQUESTS_PER_TOKEN + 1):
            if reached_target or no_more_articles:
                break

            print(f"Request #{req_num} with token #{token_index}, page={global_page}...")

            payload = make_request(api_token, global_page)
            if payload is None:
                # Some fatal error or limit hit on this token
                break

            # Meta info
            meta = payload.get("meta", {}) or {}
            if total_found_reported is None:
                total_found_reported = meta.get("found")
                print(
                    f"Meta: found={total_found_reported}, "
                    f"limit={meta.get('limit')}, page={meta.get('page')}"
                )

            articles = payload.get("data", []) or []
            returned = meta.get("returned", len(articles))

            print(f"  got {len(articles)} articles on this page (meta.returned={returned})")

            if not articles:
                print("No more articles returned (empty page).")
                no_more_articles = True
                break

            added_this_call = 0
            for a in articles:
                url = a.get("url")
                src = a.get("source")

                if src not in WHITELIST_DOMAINS:
                    continue

                if not url or url in seen_urls:
                    continue

                # Trump-focus lede filter
                title = (a.get("title") or "").strip()
                desc = (a.get("description") or "").strip()
                snippet = (a.get("snippet") or "").strip()

                if not is_trump_central(title, desc, snippet):
                    continue

                seen_urls.add(url)

                # Build coding_text
                coding_text_parts = [p for p in [title, desc, snippet] if p]
                coding_text = " ".join(coding_text_parts)

                all_rows.append({
                    "uuid": a.get("uuid"),
                    "source": src,
                    "locale": a.get("locale"),
                    "published_at": a.get("published_at"),
                    "title": title,
                    "description": desc,
                    "snippet": snippet,
                    "coding_text": coding_text, 
                    "keywords": a.get("keywords"),
                    "url": url,
                    "categories": ",".join(a.get("categories", [])) if a.get("categories") else "",
                    "language": a.get("language"),
                    "image_url": a.get("image_url"),
                    "relevance_score": a.get("relevance_score"),
                    "api_page": global_page,
                    "api_token_index": token_index,
                })
                added_this_call += 1

            print(
                f"  added {added_this_call} new unique Trump-centered articles "
                f"(total unique so far: {len(all_rows)})"
            )

            # If meta.returned < limit, reached the end of the result set
            limit_for_this_call = BASE_PARAMS.get("limit", 0)
            if returned is not None and limit_for_this_call and returned < limit_for_this_call:
                print("meta.returned < limit. No more pages after this according to API docs.")
                no_more_articles = True

            if len(all_rows) >= TARGET_UNIQUE_ARTICLES:
                print(f"Reached TARGET_UNIQUE_ARTICLES = {TARGET_UNIQUE_ARTICLES}. Stopping all requests.")
                reached_target = True
                break

            # prepare for next call
            global_page += 1
            time.sleep(REQUEST_DELAY_SECONDS)

finally:
    print("\nBuilding DataFrame and saving to CSV...")

    df = pd.DataFrame(all_rows)
    print("Total rows before final URL dedupe:", len(df))

    if not df.empty:
        df = df.drop_duplicates(subset=["url"]).reset_index(drop=True)
        print("Total unique articles after final URL dedupe:", len(df))
        df.to_csv(output_file, index=False, encoding="utf-8")
        print(f"Saved {len(df)} unique articles to {output_file}")
    else:
        print("No data collected. Nothing to save.")

    print("Done.")
