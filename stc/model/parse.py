"""Tolerant parser for model transition logs (proposal §5.2): first JSON object with an "events" list,
else a regex fallback over "t=3.2 ... add" style lines. Parse failures are a reported metric, not an error."""
import json
import re

EVENT_WORDS = r"add|remove|rep|move\(\s*\w+\s*->\s*\w+\s*\)"


def _clean(events):
    out = []
    for e in events:
        try:
            out.append({"t": round(float(e["t"]), 2), "event": str(e["event"]).strip().replace(" ", "")})
        except (KeyError, TypeError, ValueError):
            continue
    return out


def parse_log(raw):
    """Returns (log, how) with how in {"json", "regex", None}. log = {"events": [...], "state": ... or None}, plus
    "start" if the JSON has one (colored cups; dropped before 2026-12-03, which made replay start from None)."""
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", raw):
        try:
            obj, _ = dec.raw_decode(raw[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("events"), list):
            log = {"events": _clean(obj["events"]), "state": obj.get("state")}
            if isinstance(obj.get("start"), str):       # colored cups: the ball's first cup (replay starts there)
                log["start"] = obj["start"].strip().lower()
            return log, "json"
    hits = re.findall(rf"t\s*[=:]?\s*(\d+(?:\.\d+)?)\s*s?\W{{0,6}}({EVENT_WORDS})", raw)
    if hits:
        return {"events": _clean({"t": t, "event": ev} for t, ev in hits), "state": None}, "regex"
    return None, None
