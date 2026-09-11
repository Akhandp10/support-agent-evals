"""One-off survey that produced the brand decision. Prints a markdown table of the
top brands by customer->brand reply pairs, reply length, and 'DM us' boilerplate share."""
import re
import sys

import pandas as pd

from support_agent import config

DM_RE = re.compile(r"\b(dm|direct message|send us a (private )?message)\b", re.I)


def main(top: int = 12) -> None:
    df = pd.read_csv(config.RAW_DIR / "twcs.csv", usecols=["tweet_id", "author_id", "inbound", "text", "in_response_to_tweet_id"])
    brands = df.loc[~df.inbound, "author_id"].value_counts().head(top).index
    rows = []
    by_id = df.set_index("tweet_id")
    for b in brands:
        replies = df[(df.author_id == b) & (~df.inbound)]
        parents = replies.in_response_to_tweet_id.dropna().astype(int)
        parent_inbound = by_id.reindex(parents).inbound.fillna(False)
        n_pairs = int(parent_inbound.sum())
        dm_share = replies.text.str.contains(DM_RE).mean()
        med_len = replies.text.str.len().median()
        rows.append({"brand": b, "reply_tweets": len(replies), "customer_pairs": n_pairs,
                     "median_reply_chars": med_len, "dm_boilerplate_share": round(dm_share, 3)})
    out = pd.DataFrame(rows).sort_values("customer_pairs", ascending=False)
    print(out.to_markdown(index=False))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
