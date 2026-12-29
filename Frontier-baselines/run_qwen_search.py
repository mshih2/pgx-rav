"""Ask Qwen3.8-27B, the reasoner of the PGxRoute pipelines, to find the evidence itself with web search.

The model is served by vLLM and decoded as in ../PGxRoute. It answers each question with two tools
that it calls itself, by ending a reply with a tag:

  <search>QUERY</search>  a Google Search restricted to CPIC sources, run through Gemini. Only URLs
                          and titles go back to Qwen, so the search model writes no answer or summary.
  <fetch>URL</fetch>      the text of a page, PDF or CPIC API response, fetched by this script, in
                          parts of PART_CHARS characters (<fetch>URL#part=N</fetch>).

The system prompt is prompts/system_prompt_search_baseline.txt plus the tool description below; the
question, unchanged, is the first user turn.

  python run_qwen_search.py --questions questions.jsonl --out answers/qwen_search.jsonl

questions.jsonl: one {"question_id": ..., "question": ...} per line. One record per question, with
every tool call and its result, is appended to --out; questions already in it are skipped, so a run
can be resumed. README.md lists the environment variables. Needs pypdf to read PDFs.
"""
import argparse
import io
import ipaddress
import json
import os
import re
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REASONER_BASE_URL = os.environ.get("REASONER_BASE_URL", "http://127.0.0.1:8019/v1").rstrip("/")
REASONER_MODEL = os.environ.get("REASONER_MODEL", "qwen3.8-27b")
# Same decoding as PGxRoute/pgxroute/config.py
TEMPERATURE, TOP_P, MAX_TOKENS, EFFORT = 0.05, 0.95, 24000, "medium"
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", 49152))
SEARCH_MODEL = os.environ.get("SEARCH_MODEL", "gemini-3.8-flash")
MAX_TOOL_CALLS = int(os.environ.get("MAX_TOOL_CALLS", 12))
PART_CHARS = int(os.environ.get("PART_CHARS", 6000))
# An OpenAI-compatible chat-completions endpoint that serves Gemini with the google_search tool and returns
# its grounding metadata as "vertex_ai_grounding_metadata" (as a LiteLLM proxy does). The key is SEARCH_API_KEY.
SEARCH_API_URL = os.environ.get("SEARCH_API_URL", "")
N_RESULTS = 8
SEARCH_DOMAINS = ["clinpgx.org", "cpicpgx.org", "ncbi.nlm.nih.gov"]
FETCH_OK = re.compile(r"^https?://([a-z0-9-]+\.)*(clinpgx\.org|cpicpgx\.org|ncbi\.nlm\.nih\.gov)(/|$)"
                      r"|^https?://github\.com/cpicpgx/", re.I)
UA = "Mozilla/5.0 (research baseline; CPIC sources only)"

TOOLS = f"""
Tools. You cannot open web pages yourself, but you can call two tools. To call one, end your reply with exactly one tag and write nothing after it; the result comes back in the next turn.
<search>QUERY</search> runs a web search restricted to CPIC sources (clinpgx.org, cpicpgx.org, and the NCBI copies of CPIC guideline papers) and returns up to {N_RESULTS} results, each a URL and a title.
<fetch>URL</fetch> returns the text of a web page, PDF or CPIC API response from those sites, in parts of about {PART_CHARS} characters; write <fetch>URL#part=2</fetch> for the second part. A ClinPGx page is returned as its ClinPGx API record.
Find your evidence through search. Your first call is a search on the question. After that, fetch pages that a search returned, pages they link to, or further parts of them. Search again with different words when what you have read does not cover every part of the question.
You may call tools at most {MAX_TOOL_CALLS} times in total. When you are ready, write your full answer with no tag."""

# --optional-tools: the model decides whether a question needs CPIC material (used for the common questions).
SEARCH_FIRST = "Find your evidence through search. Your first call is a search on the question. After that, fetch pages that a search returned, pages they link to, or further parts of them."
SEARCH_IF_NEEDED = ("Decide for yourself whether the question needs CPIC material. "
                    "If it does not, write your full answer directly, without calling a tool. "
                    "If it does, find your evidence through search: your first call is a search on the question; "
                    "after that, fetch pages that a search returned, pages they link to, or further parts of them.")
assert SEARCH_FIRST in TOOLS

FORCE_FINAL = ("No more tool calls are available. Write your full answer now, from what you have "
               "read so far, with no tag.")


# ---------- tools ----------
def _check_public(url):
    """Any public web address may be fetched; this machine and its internal network may not."""
    u = urllib.parse.urlsplit(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError("not a web address")
    for info in socket.getaddrinfo(u.hostname, u.port or 443, type=socket.SOCK_STREAM):
        if not ipaddress.ip_address(info[4][0].split("%")[0]).is_global:
            raise ValueError("not a public web address")


class _PublicRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_public(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_opener = urllib.request.build_opener(_PublicRedirects)
_wait = threading.local()      # seconds lost to tries that failed on the site's side, in the current step


def _lost(seconds):
    _wait.s = getattr(_wait, "s", 0.0) + seconds


def _get(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
    for attempt in range(4):
        t0 = time.time()                           # busy or broken connections are retried, so a logged failure is a real one
        try:
            _check_public(url)
            with _opener.open(req, timeout=timeout) as r:
                return r.geturl(), (r.headers.get("Content-Type") or ""), r.read()
        except urllib.error.HTTPError as e:
            if attempt == 3 or e.code not in (429, 500, 502, 503, 504):
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 3:
                raise
        time.sleep(3 * (attempt + 1))
        _lost(time.time() - t0)


def _pdf_text(data):
    import logging
    logging.getLogger("pypdf").setLevel(logging.ERROR)   # font-encoding warnings; the text is fine
    from pypdf import PdfReader
    return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)


def _html_text(html):
    html = re.sub(r"(?is)<(script|style|noscript)\b.*?</\1>", " ", html)
    html = re.sub(r"(?i)<br\s*/?>|</(p|div|li|tr|h\d)>", "\n", html)
    t = re.sub(r"<[^>]+>", " ", html)
    for a, b in (("&nbsp;", " "), ("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"), ("&quot;", '"'), ("&#39;", "'")):
        t = t.replace(a, b)
    return re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n", t)).strip()


def _clinpgx_api(url):
    """A ClinPGx web page needs JavaScript; its API returns the same record as JSON."""
    m = re.match(r"^https?://(www\.)?clinpgx\.org/([a-zA-Z]+)/([A-Za-z0-9]+)", url)
    return f"https://api.clinpgx.org/v1/data/{m.group(2)}/{m.group(3)}?view=max" if m else None


def _ncbi_api(url):
    """NCBI often answers scripts with a browser check; its E-utilities API serves the same article for programs."""
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?"
    m = re.match(r"^https?://(?:pmc|www)\.ncbi\.nlm\.nih\.gov/(?:pmc/)?articles/PMC(\d+)/?(?:[?#].*)?$", url, re.I)
    if m:
        return f"{base}db=pmc&id={m.group(1)}"
    m = re.match(r"^https?://(?:pubmed\.ncbi\.nlm\.nih\.gov|www\.ncbi\.nlm\.nih\.gov/pubmed)/(\d+)/?(?:[?#].*)?$", url, re.I)
    return f"{base}db=pubmed&id={m.group(1)}&rettype=abstract&retmode=text" if m else None


# NCBI Bookshelf pages answer scripts with a browser check. NCBI offers the open-access books for programs at
# https://ftp.ncbi.nlm.nih.gov/pub/litarch/ ; "Medical Genetics Summaries" (gtrbook_NBK61999.tar.gz) is unpacked in BOOK_DIR.
# E-utilities (db=books) tells which chapter an NBK number is. Pages of any other book are requested as before.
BOOK_DIR = Path(os.environ.get("BOOK_DIR", HERE / "bookshelf" / "gtrbook_NBK61999"))
_book_lock = threading.Lock()
_chapter = {}


def _book_chapter(nbk):
    with _book_lock:                               # one request at a time, below NCBI's limit of 3 per second
        if nbk not in _chapter:
            base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
            time.sleep(0.5)
            ids = json.loads(_get(f"{base}esearch.fcgi?db=books&term=NBK{nbk}&retmode=json&retmax=50")[2])["esearchresult"]["idlist"]
            time.sleep(0.5)
            res = json.loads(_get(f"{base}esummary.fcgi?db=books&id={','.join(ids)}&retmode=json")[2])["result"] if ids else {}
            names = {res[i]["id"].split("/")[1] for i in res.get("uids", [])
                     if res[i].get("accessionid") == f"NBK{nbk}" and res[i]["id"].startswith("gtrbook/")}
            _chapter[nbk] = next((n for n in sorted(names) if re.fullmatch(r"[\w-]+", n) and (BOOK_DIR / f"{n}.nxml").exists()), None)
        return _chapter[nbk]


def _bookshelf(url):
    """-> (text, note) from the official open-access copy, or None when the page is not in it."""
    m = re.match(r"^https?://www\.ncbi\.nlm\.nih\.gov/books/NBK(\d+)(?:/([^?#]*))?(?:[?#].*)?$", url, re.I)
    name = _book_chapter(m.group(1)) if m else None
    if not name:
        return None
    rest, src = (m.group(2) or "").strip("/"), "from NCBI's open-access copy of Medical Genetics Summaries, "
    f = re.fullmatch(r"bin/([\w.-]+\.pdf)", rest, re.I)
    if f:
        path = BOOK_DIR / f.group(1)
        return (_pdf_text(path.read_bytes()), src + path.name) if path.exists() else None
    x = (BOOK_DIR / f"{name}.nxml").read_text(encoding="utf-8")
    t = re.fullmatch(r"(?:table|figure)/([\w.-]+)", rest, re.I)
    if t:                                          # a page that shows one table
        k = x.find(f'<table-wrap id="{t.group(1)}"')
        return (_html_text(x[k:x.index("</table-wrap>", k)]), src + t.group(1)) if k >= 0 else None
    if rest:
        return None
    return _html_text(x[max(0, x.find("<book-part ")):]), src + f"chapter {name}"


_cache = {}


def fetch_text(url):
    """-> (text, note). Whole document; parts are cut by the caller."""
    if url in _cache:
        return _cache[url]
    try:
        book = _bookshelf(url)
        if book and book[0]:
            _cache[url] = book
            return book
        api = _clinpgx_api(url) or _ncbi_api(url)
        final, ctype, data = _get(api or url)
        if not api and _clinpgx_api(final):        # e.g. a cpicpgx.org page that redirects
            final, ctype, data = _get(_clinpgx_api(final))
        if "pdf" in ctype or data[:5] == b"%PDF-":
            text = _pdf_text(data)
        elif "json" in ctype:
            text = json.dumps(json.loads(data), ensure_ascii=False, separators=(",", ":"))
        else:
            html = data.decode("utf-8", errors="replace")
            if "github.com" in final:              # keep the document body, drop GitHub's menus
                k = html.find('class="markdown-body')
                html = html[html.rfind("<", 0, k):] if k > 0 else html
            if api and "db=pmc" in api:
                if "<body" not in html:            # no full text in the API for this article: try the page itself
                    final, ctype, data = _get(url)
                    html = data.decode("utf-8", errors="replace")
                else:                              # start at the title, skip journal metadata
                    html = html[max(0, html.find("<article-title")):]
            text = _html_text(html)
            if len(text) < 1000 and re.search(r"reCAPTCHA|Cookies must be enabled", text):
                return "", "blocked by the site's browser check"     # not cached: a later try may pass
        out = (text, f"from {final}")
    except urllib.error.HTTPError as e:
        try:                                       # the server's own message, e.g. which filter was wrong
            detail = _html_text(e.read().decode("utf-8", errors="replace"))[:500]
        except Exception:
            detail = ""
        out = ("", f"HTTP {e.code}" + (f": {detail}" if detail else ""))
    except Exception as e:
        out = ("", f"error: {type(e).__name__}: {str(e)[:200]}")
    if out[0]:
        _cache[url] = out
    return out


def tool_fetch(arg):
    m = re.match(r"^(.*?)#part=(\d+)\s*$", arg.strip())
    url, part = (m.group(1).strip(), int(m.group(2))) if m else (arg.strip(), 1)
    text, note = fetch_text(url)
    if not text:
        return f"[fetch {url}] nothing returned ({note})", {"url": url, "part": part, "note": note, "chars": 0}
    n = max(1, -(-len(text) // PART_CHARS))
    part = min(max(part, 1), n)
    body = text[(part - 1) * PART_CHARS: part * PART_CHARS]
    head = f"[fetch {url}] part {part} of {n} ({note})"
    return head + "\n" + body, {"url": url, "part": part, "n_parts": n, "note": note, "chars": len(text)}


def _resolve(url):
    """Gemini grounding returns redirect links; follow them to the real address."""
    if "vertexaisearch.cloud.google.com" not in url:
        return url
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.geturl()
    except urllib.error.HTTPError as e:
        return e.headers.get("Location") or url
    except Exception:
        return url


def tool_search(query):
    sites = " OR ".join(f"site:{d}" for d in SEARCH_DOMAINS)
    body = {"model": SEARCH_MODEL, "temperature": 0.0,
            "messages": [{"role": "system", "content": (
                "You are a search engine. Run a Google search for the user's text as given, "
                "restricted to these sites: " + sites + ". Then list the result URLs only. "
                "Do not answer, explain or summarize anything.")},
                         {"role": "user", "content": f"{query} ({sites})"}],
            "tools": [{"google_search": {}}]}
    req = urllib.request.Request(SEARCH_API_URL, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["SEARCH_API_KEY"]})
    for attempt in range(4):
        t0 = time.time()
        try:
            r = json.load(urllib.request.urlopen(req, timeout=300))
            if any((gm or {}).get("groundingChunks") for gm in r.get("vertex_ai_grounding_metadata") or []):
                break
            err = "no search sources in the response"    # happens in about 1 call in 3; the text may hold made-up URLs, so it is never used
            _lost(time.time() - t0)
            continue
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code} {e.read().decode(errors='replace')[:200]}"
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        time.sleep(5 * (attempt + 1))
        _lost(time.time() - t0)
    else:
        if err != "no search sources in the response":
            return f"[search {query}] failed ({err})", {"query": query, "error": err, "results": []}
    res = []
    for gm in r.get("vertex_ai_grounding_metadata") or []:      # Gemini's groundingMetadata
        for ch in (gm or {}).get("groundingChunks", []) or []:
            web = ch.get("web") or {}
            u = _resolve(web.get("uri") or "")
            if u and FETCH_OK.match(u) and u not in [x["url"] for x in res]:
                res.append({"url": u, "title": web.get("title") or ""})
    res = res[:N_RESULTS]
    text = f"[search {query}] {len(res)} results\n" + "\n".join(f"{i}. {x['url']} | {x['title']}"
                                                              for i, x in enumerate(res, 1))
    return text, {"query": query, "results": res, "usage": r.get("usage", {})}


# ---------- Qwen ----------
def _post(path, body, timeout=1800):
    req = urllib.request.Request(REASONER_BASE_URL + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def n_tokens(messages):
    base = REASONER_BASE_URL[:-3] if REASONER_BASE_URL.endswith("/v1") else REASONER_BASE_URL
    req = urllib.request.Request(base + "/tokenize", json.dumps(
        {"model": REASONER_MODEL, "messages": messages, "add_generation_prompt": True,
         "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": EFFORT}}).encode(),
        {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=120))["count"]


def qwen(messages, max_tokens, temperature=TEMPERATURE):
    body = {"model": REASONER_MODEL, "messages": messages, "temperature": temperature, "top_p": TOP_P,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": EFFORT}}
    for attempt in range(3):
        if attempt:
            body["temperature"] = 0.3          # an empty completion is asked for again, as in PGxRoute
        d = _post("/chat/completions", body)
        ch = d["choices"][0]
        text = ch["message"].get("content") or ""
        if text.strip():
            return text, ch.get("finish_reason"), d.get("usage") or {}
    return text, ch.get("finish_reason"), d.get("usage") or {}


def after_think(text):
    parts = re.split(r"<\s*/\s*think\s*>", text, flags=re.I)
    return (parts[-1] if len(parts) > 1 else text).strip()


MAX_RESEND = 3        # an unfinished reply is requested again up to 3 times
OPEN_TAG = re.compile(r"<(search|fetch)>(?!.*</\1>)[^\n]*\s*$", re.S | re.I)
TAG = re.compile(r"<(search|fetch)>(.*?)</\1>\s*$", re.S | re.I)


_lock = threading.Lock()
# Failures on the site's (or the search service's) side say nothing about Qwen: the whole step is taken out,
# from the call limit, the call counts, the tokens and the time. At most MAX_SITE_FAILURES per question.
SITE_FAILURES = ("blocked_by_site", "rate_limited", "server_error", "search_error")
MAX_SITE_FAILURES = 12


def outcome(kind, meta):
    """One word for how a tool call ended; the failure log is counted by it."""
    if kind == "search":
        return "search_error" if meta.get("error") else ("ok" if meta["results"] else "search_no_results")
    if meta["chars"]:
        return "ok"
    n = meta["note"]
    if "browser check" in n:
        return "blocked_by_site"
    m = re.match(r"HTTP (\d+)", n)
    if m:
        c = int(m.group(1))
        return ("blocked_by_site" if c in (401, 403) else "rate_limited" if c == 429 else
                "page_not_found" if c in (404, 410) else "bad_request" if c < 500 else "server_error")
    return "network_or_parse_error" if n.startswith("error") else "empty_page"


def log_event(path, qid, n_call, kind, arg, meta):
    if not path:
        return
    # was this address given by an earlier search or page, or did Qwen write it itself?
    rec = {"time": time.strftime("%F %T"), "question_id": qid, "call": n_call, "tool": kind, "arg": arg,
           "outcome": outcome(kind, meta),
           "cpic_source": bool(FETCH_OK.match(arg.strip())) if kind == "fetch" else None,
           "address_seen_before": meta.get("address_seen_before"),
           "n_results": len(meta["results"]) if kind == "search" else None,
           "deducted": outcome(kind, meta) in SITE_FAILURES,
           "chars": meta.get("chars"), "note": meta.get("note") or meta.get("error")}
    with _lock, open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def answer_question(system, question, qid=None, events=None):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    log, calls, usage_all, resent = [], 0, [], 0
    t_start, deducted, site_failures = time.time(), 0.0, 0
    while True:
        t_step, _wait.s = time.time(), 0.0
        budget = MAX_MODEL_LEN - n_tokens(messages) - 64
        final_only = calls >= MAX_TOOL_CALLS or site_failures >= MAX_SITE_FAILURES or budget < 8000
        if final_only and messages[-1]["content"] != FORCE_FINAL:
            if messages[-1]["role"] == "user":
                messages[-1] = dict(messages[-1], content=messages[-1]["content"] + "\n\n" + FORCE_FINAL)
            else:
                messages.append({"role": "user", "content": FORCE_FINAL})
            budget = MAX_MODEL_LEN - n_tokens(messages) - 64
        for retry in range(MAX_RESEND + 1):
            raw, finish, usage = qwen(messages, max(256, min(MAX_TOKENS, budget)), 0.3 if retry else TEMPERATURE)
            usage_all.append(usage)
            visible = after_think(raw)
            m = TAG.search(visible)
            # neither a complete call nor an answer: a tag that was never closed, or nothing but a tag when no calls are left
            unfinished = OPEN_TAG.search(TAG.sub("", visible)) or (not TAG.sub("", visible).strip() and (final_only or not m))
            if not unfinished:
                break
            resent += 1
        if m and not final_only:
            kind, arg = m.group(1).lower(), m.group(2).strip()
            calls += 1
            result, meta = (tool_search if kind == "search" else tool_fetch)(arg)
            if kind == "fetch":
                addr = re.sub(r"#part=\d+\s*$", "", arg).strip().rstrip("/")
                meta["address_seen_before"] = any(addr in m["content"] for m in messages if m["role"] != "assistant")
            log_event(events, qid, calls, kind, arg, meta)
            site = outcome(kind, meta) in SITE_FAILURES
            if site:
                calls, site_failures = calls - 1, site_failures + 1
                deducted += time.time() - t_step
            else:
                deducted += _wait.s                # the step counts, its failed tries do not
            usage["deducted"] = site
            log.append({"turn": len(usage_all), "tool": kind, "arg": arg, "meta": meta, "result": result,
                        "outcome": outcome(kind, meta), "deducted": site})
            messages += [{"role": "assistant", "content": visible},   # thinking is not kept, as in Qwen's template
                         {"role": "user", "content": result}]
            continue
        answer = TAG.sub("", visible).strip()
        return {"answer": answer, "finish_reason": finish, "n_tool_calls": calls,
                "n_search_calls": sum(1 for x in log if x["tool"] == "search" and not x["deducted"]),
                "n_fetch_calls": sum(1 for x in log if x["tool"] == "fetch" and not x["deducted"]),
                "forced_final": final_only, "tool_log": log,
                "tokens": sum(int(u.get("prompt_tokens", 0)) + int(u.get("completion_tokens", 0)) for u in usage_all if not u.get("deducted")),
                "n_site_failures": site_failures, "n_resent": resent, "seconds": round(time.time() - t_start - deducted, 1),
                "seconds_deducted": round(deducted, 1),
                "usage": usage_all}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True, help="JSONL with question_id and question")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default=str(HERE / "prompts" / "system_prompt_search_baseline.txt"))
    ap.add_argument("--ids", default="", help="comma-separated question ids (default: all)")
    ap.add_argument("--workers", type=int, default=1, help="questions answered at the same time")
    ap.add_argument("--optional-tools", action="store_true",
                    help="let the model answer without a tool call when the question needs no CPIC material")
    a = ap.parse_args()
    if not SEARCH_API_URL or not os.environ.get("SEARCH_API_KEY"):
        ap.error("set SEARCH_API_URL and SEARCH_API_KEY")
    tools = TOOLS.replace(SEARCH_FIRST, SEARCH_IF_NEEDED) if a.optional_tools else TOOLS
    system = Path(a.prompt).read_text(encoding="utf-8").rstrip() + "\n" + tools
    qs = [json.loads(l) for l in open(a.questions, encoding="utf-8") if l.strip()]
    if a.ids:
        want = {int(x) for x in a.ids.split(",")}
        qs = [q for q in qs if q["question_id"] in want]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["question_id"] for l in open(out)} if out.exists() else set()
    events = str(out.with_suffix("")) + "_tool_events.jsonl"

    def one(q):
        try:
            rec = answer_question(system, q["question"], q["question_id"], events)
        except Exception as e:
            print(f"q{q['question_id']}: ERROR {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            return
        rec = {"answer_set": "search-baseline", "system": REASONER_MODEL, "run": "main", "call_limit": MAX_TOOL_CALLS,
               "question_id": q["question_id"], "tier": q.get("tier"), **rec}
        with _lock, open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"q{q['question_id']}: {rec['n_search_calls']} searches, {rec['n_fetch_calls']} fetches, "
              f"{rec['tokens']} tokens, {rec['seconds']} s", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, [q for q in qs if q["question_id"] not in done]))


if __name__ == "__main__":
    main()
