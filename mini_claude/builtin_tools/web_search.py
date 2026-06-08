"""Web search via DuckDuckGo HTML — no API key required."""
import re
import urllib.request
import urllib.parse
import urllib.error


def run_web_search(inp: dict) -> str:
    query = inp.get("query", "").strip()
    if not query:
        return "Error: query is required and must be non-empty"

    num_results = min(int(inp.get("num_results", 5)), 10)
    url = f"https://html.duckduckgo.com/html/?q={urllib.parse.quote(query)}"
    req = urllib.request.Request(url, headers={"User-Agent": "mini-claude/1.0"})

    try:
        resp = urllib.request.urlopen(req, timeout=15)
        html = resp.read().decode("utf-8", errors="replace")
    except urllib.error.URLError as e:
        return f"Search failed: {e.reason}\n\nCheck your internet connection."
    except Exception as e:
        return f"Search error: {e}"

    results = _parse_results(html, num_results)

    if not results:
        return f"No search results found for: {query}"

    lines = [f"Search results for: {query}", "=" * 60, ""]
    for i, r in enumerate(results, 1):
        lines.append(f"{i}. {r['title']}")
        lines.append(f"   URL: {r['url']}")
        lines.append(f"   {r['snippet']}")
        lines.append("")
    lines.append(f"Total results: {len(results)}")
    return "\n".join(lines)


def _parse_results(html: str, max_results: int) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    blocks = re.split(r'<div class="result results_links', html)[1:]

    for block in blocks:
        if len(results) >= max_results:
            break

        link_m = re.search(
            r'<a[^>]*class="result__a"[^>]*href="([^"]*)"[^>]*>(.*?)</a>',
            block, re.DOTALL,
        )
        snippet_m = re.search(
            r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>',
            block, re.DOTALL,
        )
        if not link_m:
            continue

        url = link_m.group(1)
        title = re.sub(r"<[^>]+>", "", link_m.group(2)).strip()
        snippet = re.sub(r"<[^>]+>", "", snippet_m.group(1) if snippet_m else "").strip()

        title = title.replace("&amp;", "&").replace("&quot;", '"').replace("&#x27;", "'")
        snippet = snippet.replace("&amp;", "&").replace("&quot;", '"').replace("&#x27;", "'")

        if url and title:
            results.append({"title": title, "url": url, "snippet": snippet[:200]})

    return results

