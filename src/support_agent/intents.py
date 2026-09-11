"""Intent taxonomy for SpotifyCares, derived from the corpus (see docs/intent_taxonomy.md).
Keywords power the weak labeller used for stratified sampling and the simple baseline;
the LLM classifier uses the definitions and examples, not the keywords."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

OTHER = "other"


@dataclass(frozen=True)
class Intent:
    name: str
    definition: str
    examples: list[str]
    auto_handle_allowed: bool
    keywords: list[str] = field(default_factory=list)


# Order matters: weak_label() breaks ties in favour of the earlier intent, so the three
# intents that must escalate are listed first and win any tie against a self-serve intent.
INTENTS: list[Intent] = [
    Intent(
        "account_access",
        "Login or password reset fails, hacked, or deletion.",
        ["can't log in, was hacked",
         "my account was hacked and I can no longer log in"],
        False,
        ["hacked", "hack", "password", "log in", "login", "logged out", "log into", "sign in",
         "signin", "logging in", "locked out", "username", "recovery email", "reset email",
         "delete my account", "deactivated", "access my account", "account back", "stolen"],
    ),
    Intent(
        "billing_and_refund",
        "Wrong or double charge, payment fails, refund.",
        ["charged twice, want a refund",
         "I cancelled three months ago and you keep taking my money"],
        False,
        ["charged", "charge", "charges", "charging", "refund", "refunded", "billed", "billing",
         "bill", "invoice", "receipt", "money back", "debited", "credit card", "payment",
         "paypal", "gift card", "giftcard", "overcharged", "double charged", "my money",
         "prepaid", "price", "paying"],
    ),
    Intent(
        "subscription_plan",
        "Premium/Family/Student/trial plan or cancellation.",
        ["can't add son to family plan",
         "it says it can't verify me as a student when I switch plans"],
        False,
        ["student", "family plan", "premium family", "family account", "upgrade", "upgraded",
         "downgrade", "downgraded", "free trial", "trial", "subscription", "subscribe",
         "unsubscribe", "cancel", "cancelled", "hulu", "unidays", "nus", "renew", "renewal",
         "invite", "invitation", "verify", "verified", "sign up", "signup", "duo", "membership"],
    ),
    Intent(
        "playback_issue",
        "Audio won't start, skips, stutters, or shuffle/offline bugs.",
        ["songs keep skipping",
         "it says not available in offline mode, it has never done this before"],
        True,
        ["won't play", "wont play", "can't play", "cant play", "not playing", "stopped playing",
         "keeps skipping", "skipping", "skips", "skip", "stutter", "stuttering", "buffering",
         "shuffle", "offline mode", "no sound", "playback", "pausing", "paused", "pauses",
         "repeat", "volume", "queue", "can't listen", "cant listen", "won't let me listen",
         "play my", "playing", "won't stream", "streaming"],
    ),
    Intent(
        "app_bug",
        "App crashes, freezes, or broke after an update.",
        ["app crashes on share",
         "the desktop app has been unusable since the last iOS 11 update"],
        True,
        ["crash", "crashes", "crashing", "crashed", "freezes", "frozen", "freezing", "glitch",
         "bug", "error", "broken", "not working", "doesn't work", "does not work", "won't work",
         "wont work", "isn't working", "reinstall", "uninstall", "ios 11", "ios", "android",
         "desktop app", "web player", "battery", "cpu", "lagging", "app won't", "fix the app",
         "update", "updated", "blank screen", "loading"],
    ),
    Intent(
        "library_playlist_issue",
        "Saved songs, playlists or downloads gone or unsynced.",
        ["my saved songs are gone",
         "the playlist I made on my computer is not appearing on my phone"],
        True,
        ["playlist", "playlists", "saved songs", "my songs", "library", "downloaded", "download",
         "downloads", "deleted", "deleting", "disappeared", "vanished", "lost", "gone", "recover",
         "restore", "sync", "synced", "liked songs", "my music", "song limit", "download limit",
         "10k", "local file", "local files"],
    ),
    Intent(
        "content_availability",
        "Track, album, artist or country missing from Spotify.",
        ["this album isn't on Spotify",
         "you need to launch in Kenya, I am tired of using a VPN"],
        True,
        ["not on spotify", "on spotify", "album", "albums", "artist", "artists", "discography",
         "unavailable", "not available", "isn't available", "put back", "taken off", "removed",
         "remove", "launch in", "in my country", "region", "catalogue", "catalog", "licensing",
         "greyed out", "single", "ep", "track", "tracks", "mixtape", "soundtrack", "release",
         "released", "upload"],
    ),
    Intent(
        "feature_request",
        "Wants a feature that doesn't exist or was retired.",
        ["make an Apple Watch app",
         "we would like it if you supported two factor auth"],
        True,
        ["feature", "features", "suggestion", "suggest", "please add", "please make", "wish",
         "would love", "i'd love", "petition", "bring back", "option to", "ability to",
         "apple watch", "iwatch", "lyrics", "two factor", "please bring", "hope you",
         "would be great", "should be able", "add an option", "feature request", "request"],
    ),
    Intent(
        "how_to_question",
        "Asks how to use a feature that is working fine.",
        ["how do I clear the queue?",
         "how do the daily mixes work, is it based on my liked songs?"],
        True,
        ["how do i", "how can i", "how do you", "how do we", "how do", "how to", "how does",
         "how would i", "how i can", "is there a way", "where can i", "where do i", "where is the",
         "what is the best way", "any way to", "any idea how", "is it possible", "do i have to",
         "what happens if", "can you explain", "explain", "steps to", "what does this mean",
         "how long", "how are"],
    ),
    Intent(
        OTHER,
        "Praise, rants, pitches, artist/royalty, or too vague.",
        ["hey I got an issue", "thanks, excellent help"],
        False,
        [],
    ),
]
INTENT_NAMES = [i.name for i in INTENTS]
_BY_NAME = {i.name: i for i in INTENTS}


def by_name(name: str) -> Intent:
    return _BY_NAME.get(name, _BY_NAME[OTHER])


def weak_label(text: str) -> str:
    """Keyword vote: the intent with the most keyword hits wins; ties -> earlier intent; none -> other."""
    t = text.lower()
    best, best_hits = OTHER, 0
    for intent in INTENTS:
        hits = sum(1 for k in intent.keywords if re.search(r"\b" + re.escape(k) + r"\b", t))
        if hits > best_hits:
            best, best_hits = intent.name, hits
    return best


def definitions_block() -> str:
    """Compact text used inside the agent prompt (kept short for the token budget).

    Only the first (deliberately terse) example per intent goes into the prompt; the second,
    longer example is kept on the Intent for docs and few-shot use. Two examples per intent
    roughly doubled the block, which lands in every classify call.
    """
    lines = []
    for i in INTENTS:
        ex = "; ".join(f'"{e}"' for e in i.examples[:1])
        lines.append(f"- {i.name}: {i.definition} e.g. {ex}")
    return "\n".join(lines)
