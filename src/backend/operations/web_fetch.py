"""Fetch bounded public web pages without allowing model-selected URLs into private networks."""

import asyncio
import ipaddress
import socket
from urllib.parse import urljoin

import aiohttp
from aiohttp.resolver import ThreadedResolver
from bs4 import BeautifulSoup
from yarl import URL

MAX_WEB_BYTES = 2 * 1024 * 1024
MAX_WEB_CHARACTERS = 12000
MAX_WEB_REDIRECTS = 3
WEB_TIMEOUT_SECONDS = 15.0


class WebFetchPolicyError(ValueError):
    """Reject a URL, resolved address or response that violates public-web limits."""


def check_address_is_public(address: str) -> None:
    """Reject loopback/private/link-local/reserved/multicast destinations, including mapped IPv4.

    Args:
        address: Literal IPv4 or IPv6 address returned by the actual connector resolver.

    Raises:
        WebFetchPolicyError: The address is not a normal globally routable unicast address.
    """
    parsed = ipaddress.ip_address(address)
    if isinstance(parsed, ipaddress.IPv6Address) and parsed.ipv4_mapped:
        parsed = parsed.ipv4_mapped
    if not parsed.is_global or parsed.is_multicast or parsed.is_reserved or parsed.is_unspecified:
        raise WebFetchPolicyError("Only public web addresses are allowed")


def validate_public_web_url(url: str) -> str:
    """Validate a public HTTP(S) URL before connecting and after every redirect.

    Args:
        url: Model-provided URL or resolved redirect target, at most 2048 characters.

    Returns:
        Canonical URL with its fragment removed; only ports 80/443 are allowed.

    Raises:
        WebFetchPolicyError: Malformed URL, credentials, unsupported scheme/port or local literal host.
    """
    try:
        if len(url) > 2048 or any(
            ord(character) < 32 or ord(character) == 127 for character in url
        ):
            raise ValueError("Invalid URL")
        parsed = URL(url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.host
            or parsed.user is not None
            or parsed.password is not None
            or parsed.port not in {80, 443}
        ):
            raise ValueError("Invalid web destination")
        host = parsed.host.rstrip(".").lower()
        if (
            host == "localhost"
            or host.endswith((".localhost", ".local", ".internal"))
            or "%" in host
        ):
            raise ValueError("Local hostname")
        try:
            ipaddress.ip_address(host)
        except ValueError:
            # The connector/OS accepts legacy numeric IPv4 spellings such as
            # 2130706433 and 0177.0.0.1. They can bypass the DNS resolver, so
            # normalize and check them here rather than treating them as names.
            try:
                legacy_address = socket.inet_ntoa(socket.inet_aton(host))
            except OSError:
                pass  # Ordinary DNS names are checked by the actual connector resolver.
            else:
                check_address_is_public(legacy_address)
                parsed = parsed.with_host(legacy_address)
        else:
            check_address_is_public(host)
        return str(parsed.with_fragment(None))
    except (ValueError, TypeError) as error:
        raise WebFetchPolicyError(
            "Only public HTTP(S) pages on ports 80/443 are allowed"
        ) from error


class PublicWebResolver(ThreadedResolver):
    """Validate the same DNS answers that the connector will use, avoiding a separate preflight lookup."""

    async def resolve(self, host: str, port: int = 0, family: int = socket.AF_INET):
        """Resolve host and reject the entire answer set if any address is nonpublic.

        Args:
            host: Destination hostname supplied by aiohttp's connector.
            port: Validated HTTP(S) destination port.
            family: IPv4/IPv6 family requested by the connector.

        Returns:
            Validated connector records with their original TLS/hostname information.
        """
        answers = await super().resolve(host, port, family)
        if not answers:
            raise WebFetchPolicyError("No public destination addresses")
        for answer in answers:
            check_address_is_public(answer["host"])
        return answers


def extract_readable_text_from_web_response(content: bytes, content_type: str, charset: str) -> str:
    """Decode a bounded response and extract text outside the API event loop.

    Args:
        content: Complete response bytes, already checked against the streaming byte cap.
        content_type: Allowed HTML/XHTML/plain-text media type.
        charset: Declared response encoding, defaulted to UTF-8 by the caller.

    Returns:
        Up to 12000 readable characters, excluding script/layout elements, or an
        explicit empty-page message. It performs no IO or persistent mutations.
    """
    text = content.decode(charset, errors="replace")
    if content_type != "text/plain":
        soup = BeautifulSoup(text, "html.parser")
        for element in soup(["script", "style", "nav", "footer", "header", "form", "aside"]):
            element.decompose()
        body = soup.find("article") or soup.find("main") or soup.find("body") or soup
        text = body.get_text(separator="\n")
    cleaned = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    return cleaned[:MAX_WEB_CHARACTERS] or "The page contains no readable text."


async def fetch_public_web_page(url: str) -> str:
    """Fetch a public text page with checked redirects, DNS answers and strict resource limits.

    Args:
        url: User/model-selected HTTP(S) link; private services are never allowed.

    Returns:
        Up to 12000 readable characters. All redirects share a 15-second deadline;
        read at most 2 MiB and reject compressed/nontext responses. No cookies,
        environment proxy credentials or caller authentication are forwarded.

    Raises:
        WebFetchPolicyError: Destination/response violates policy or redirect/size limits.
        Exception: Network, TLS, timeout or decoding failures; the tool wrapper sanitizes them.
    """

    async def fetch():
        """Keep URL checks and actual connections inside one shared total deadline."""
        current = validate_public_web_url(url)
        connector = aiohttp.TCPConnector(resolver=PublicWebResolver(), use_dns_cache=False)
        async with aiohttp.ClientSession(
            connector=connector,
            timeout=aiohttp.ClientTimeout(total=WEB_TIMEOUT_SECONDS, connect=5, sock_read=10),
            trust_env=False,
            cookie_jar=aiohttp.DummyCookieJar(),
            auto_decompress=False,
            headers={"User-Agent": "LocalMind/1.0", "Accept-Encoding": "identity"},
        ) as client:
            for redirect in range(MAX_WEB_REDIRECTS + 1):
                async with client.get(current, allow_redirects=False) as response:
                    if response.status in {301, 302, 303, 307, 308}:
                        location = response.headers.get("Location")
                        if not location or redirect == MAX_WEB_REDIRECTS:
                            raise WebFetchPolicyError("Web redirect limit exceeded")
                        current = validate_public_web_url(urljoin(current, location))
                        continue
                    response.raise_for_status()
                    if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                        raise WebFetchPolicyError("Compressed web responses are not accepted")
                    if response.content_type not in {
                        "text/html",
                        "text/plain",
                        "application/xhtml+xml",
                    }:
                        raise WebFetchPolicyError("Only text pages are supported")
                    if (
                        response.content_length is not None
                        and response.content_length > MAX_WEB_BYTES
                    ):
                        raise WebFetchPolicyError("Web page exceeds the byte limit")
                    content = bytearray()
                    async for chunk in response.content.iter_chunked(16384):
                        if len(content) + len(chunk) > MAX_WEB_BYTES:
                            raise WebFetchPolicyError("Web page exceeds the byte limit")
                        content.extend(chunk)
                    return await asyncio.to_thread(
                        extract_readable_text_from_web_response,
                        bytes(content),
                        response.content_type,
                        response.charset or "utf-8",
                    )
        raise WebFetchPolicyError("No web page response")

    return await asyncio.wait_for(fetch(), WEB_TIMEOUT_SECONDS)
