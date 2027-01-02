"""Private subprocess for bounded direct media and YouTube downloads."""

import ipaddress
import socket
import sys
import time
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, ProxyHandler, Request

LIMIT = 1024**3
_resolve = socket.getaddrinfo


def public_addresses(*args, **kwargs):
    addresses = _resolve(*args, **kwargs)
    for entry in addresses:
        ip = ipaddress.ip_address(entry[4][0])
        if not ip.is_global or ip.is_multicast or getattr(ip, "ipv4_mapped", None):
            raise ValueError("Only public media hosts are allowed")
    return addresses


def validate(url):
    parsed = urlsplit(url)
    if (
        parsed.scheme not in ("https", "http")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.port not in (None, 80, 443)
        or len(url) > 8192
    ):
        raise ValueError("Use a public HTTP(S) URL")
    return parsed.hostname.lower()


class MediaRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(url, output):
    host = validate(url)
    headers = {}
    if host in ("youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be", "music.youtube.com"):
        import yt_dlp

        options = dict(
            quiet=True,
            noplaylist=True,
            proxy="",
            cachedir=False,
            socket_timeout=20,
            format="best[ext=mp4][protocol=https]/best[protocol=https]/bestaudio[protocol=https]",
        )
        with yt_dlp.YoutubeDL(options) as client:
            info = client.extract_info(url, download=False, ie_key="Youtube")
            if info.get("is_live"):
                raise ValueError("Live streams are unsupported")
            url = info["url"]
            validate(url)
            headers = info.get("http_headers", {})
            # We stream the file ourselves, so honor the delay normally applied by yt-dlp.
            delay = (info.get("available_at") or 0) - int(time.time())
            if delay > 0:
                time.sleep(delay)
    opener = build_opener(ProxyHandler({}), MediaRedirect())
    with opener.open(Request(url, headers=headers), timeout=30) as response:
        if response.headers.get_content_type().startswith("text/"):
            raise ValueError("Expected media")
        size = 0
        while chunk := response.read(1024**2):
            size += len(chunk)
            if size > LIMIT:
                raise ValueError("File exceeds 1 GiB")
            output.write(chunk)


if __name__ == "__main__":
    # Filter the actual connection addresses, including redirects, in this child only.
    socket.getaddrinfo = public_addresses
    fetch(sys.stdin.readline().strip(), sys.stdout.buffer)
