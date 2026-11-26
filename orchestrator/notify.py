"""Phone alerts through ntfy (https://ntfy.sh). Install the ntfy app, subscribe to your topic, and put
NTFY_TOPIC=<long random name> in .env. Optional: NTFY_SERVER (self-hosted) and NTFY_TOKEN (access token).
With no topic set every call is a no-op, so the pipeline never depends on alerts working."""
import sys
import urllib.request


def _ascii(s: str) -> str:
    return s.encode("ascii", "replace").decode("ascii")   # HTTP header values must be latin-1


def notify(message: str, title: str = "Can AI", priority: str = "default", tags: str = "") -> bool:
    """priority: min | low | default | high | urgent. tags: comma-separated ntfy tags/emoji names."""
    from .llm import secret     # lazy: llm -> costs -> notify
    topic = secret("NTFY_TOPIC")
    if not topic:
        return False
    server = (secret("NTFY_SERVER") or "https://ntfy.sh").rstrip("/")
    headers = {"Title": _ascii(title), "Priority": priority}
    if tags:
        headers["Tags"] = _ascii(tags)
    token = secret("NTFY_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(f"{server}/{topic}", data=message.encode("utf-8"), headers=headers, method="POST")
    try:
        urllib.request.urlopen(req, timeout=8).close()
        return True
    except Exception as e:      # an alert failing must never stop the pipeline
        print(f"[notify] not sent: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return False
