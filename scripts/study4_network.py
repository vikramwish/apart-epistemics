"""Process-local DNS fallback for the provider; normal TLS verification remains enabled."""

import json
import runpy
import socket
import time
import urllib.parse
import urllib.request

original = socket.getaddrinfo
cache = {}


def resolve(host, port, *args, **kwargs):
    try:
        return original(host, port, *args, **kwargs)
    except socket.gaierror:
        if host != "api.prod.adaptionlabs.ai":
            raise
        if host not in cache or time.monotonic() - cache[host][0] > 30:
            url = "https://1.1.1.1/dns-query?" + urllib.parse.urlencode({"name": host, "type": "A"})
            request = urllib.request.Request(url, headers={"accept": "application/dns-json"})
            with urllib.request.urlopen(request, timeout=10) as response:
                answer = json.load(response)
            addresses = [r["data"] for r in answer.get("Answer", []) if r["type"] == 1]
            if not addresses:
                raise OSError("DNS fallback returned no address") from None
            cache[host] = (time.monotonic(), addresses[0])
        return original(cache[host][1], port, *args, **kwargs)


if __name__ == "__main__":
    socket.getaddrinfo = resolve
    runpy.run_path("scripts/run_study4.py", run_name="__main__")
