# Frontier-model baselines

The system prompts and runner used to ask frontier models with web search the same questions the
PGxRoute pipelines answer. The comparison asks whether a clinician would do as well with a
general-purpose frontier model and web search, which must find and correctly convey the CPIC
content that PGxRoute reads directly.

A further baseline, `run_qwen_search.py`, gives the pipelines' own reasoner, Qwen3.8-27B, web search
and a page reader, so that the answering model is the same and only the way the evidence is found
differs ([below](#same-model-search-baseline)).

## Prompts

| File | Used for |
|---|---|
| `prompts/system_prompt_paper.txt` | the frontier runs reported in the paper |
| `prompts/system_prompt_rerun.txt` | the reruns that point the models to the CPIC sources |
| `prompts/system_prompt_search_baseline.txt` | the same-model search baseline |

Each of the first two files is a whole system prompt, sent unchanged to every frontier model. The user turn is the question
text alone, with nothing added. The answers of both sets of runs and their scores are in
`../Results`.

Grok 4.5 condensed the paper prompt from three pipeline prompts of the time (API-only, an earlier
Full-pipeline reasoner and Reasoning-only), keeping their answer rules and dropping those that
presuppose retrieved text pasted into the prompt; we then edited it twice by hand. The rules kept
are: strength labels, the primary-before-conditional order, the evidence-grade vs. classification
rule, the ban on fabricated citation identifiers, the scope guard, the FINAL ANSWER line, and one
worked example on an invented gene and drug.

The rerun prompt is the paper prompt with three changes:

- a gene-drug answer may use CPIC sources only: the CPIC guideline, its supplement and the CPIC
  API;
- the sentence that lets an answer attribute a recommendation to FDA, DPWG or PharmGKB is removed;
- it lists the page of each of 29 CPIC guidelines and the address of the CPIC API, and tells the
  model it may call the API or reason from its own knowledge.

The search-baseline prompt is the rerun prompt without the list of guideline pages, so the model has
to find them; `run_qwen_search.py` adds the description of its two tools.

## Models and settings

| Model | API | Settings |
|---|---|---|
| GPT-5.4 (`gpt-5.4`), GPT-5.6-sol (`gpt-5.6-sol`) | OpenAI Responses API | `instructions` = the prompt, `input` = the question; reasoning effort `high`; tools `[web_search]`, `tool_choice` `auto`; no temperature or output cap set |
| Gemini-3.8-flash (`gemini-3.8-flash`), Gemini-3.1-pro-preview (`gemini-3.1-pro-preview`) | Gemini `generateContent` | `system_instruction` = the prompt, one user turn = the question; tools `[google_search]` (Google Search grounding); temperature 0.0 |

`--max-tool-calls N` caps the number of web-search calls of a GPT model; some GPT calls in the
paper runs and every GPT call in the reruns set it to 10. In the paper runs, each model answered
every question once and a few questions several times (`../Results/README.md` lists them). Claude
and Grok are not among the baselines: we used them heavily in this work, so their answers could be
favoured.

## Running

```bash
export OPENAI_API_KEY=...    # for gpt-*
export GEMINI_API_KEY=...    # for gemini-*
python run.py --model gpt-5.4 --questions questions.jsonl --out answers/gpt-5.4
python run.py --model gemini-3.8-flash --questions questions.jsonl --out answers/gemini-3.8-flash

# the rerun setting
python run.py --model gpt-5.4 --questions questions.jsonl --out answers_rerun/gpt-5.4 \
    --prompt prompts/system_prompt_rerun.txt --max-tool-calls 10
```

`--prompt` picks the system prompt file; the default is `prompts/system_prompt_paper.txt`.

`questions.jsonl` holds one `{"question_id": ..., "question": ...}` per line. Each answer is
written to `<out>/<question_id>.json` with the answer text, the number of search calls and the
vendor's token usage. Existing files are skipped, so a run can be resumed. `run.py` uses the
Python standard library only.

Answers can be scored with `../Verifier` (the `answer` field). The paper counts GPT tokens as API
input (with search results) plus output (with reasoning), and Gemini tokens as prompt, candidate
and thought tokens; vendor token counts are not like-for-like.

## Same-model search baseline

`run_qwen_search.py` asks Qwen3.8-27B, served with vLLM and decoded as in `../PGxRoute`. The model
calls two tools itself:

- **search:** its own query, sent to Google Search through Gemini-3.8-flash and restricted to
  clinpgx.org, cpicpgx.org and ncbi.nlm.nih.gov. It gets back up to eight URLs with titles, and no
  text written by the search model.
- **fetch:** the text of a page, PDF or CPIC API response, in parts of about 6,000 characters. Any
  public address can be fetched; ClinPGx, PubMed and PubMed Central pages are read through their APIs.

| Variable | Meaning |
|---|---|
| `REASONER_BASE_URL`, `REASONER_MODEL` | the vLLM server (default `http://127.0.0.1:8019/v1`) and its served model name (default `qwen3.8-27b`) |
| `SEARCH_API_URL`, `SEARCH_API_KEY` | an OpenAI-compatible chat-completions endpoint that serves Gemini with the `google_search` tool and returns its grounding metadata as `vertex_ai_grounding_metadata`, as a LiteLLM proxy does; required |
| `SEARCH_MODEL` | the search model (default `gemini-3.8-flash`) |
| `MAX_TOOL_CALLS` | tool calls allowed per question (default 12) |
| `MAX_MODEL_LEN` | the server's context length (default 49152) |
| `BOOK_DIR` | the unpacked `gtrbook_NBK61999` folder (default `bookshelf/gtrbook_NBK61999`) |

NCBI Bookshelf pages answer scripts with a browser check. The script does not work around it: it reads
the book *Medical Genetics Summaries* from NCBI's open-access archive
(<https://ftp.ncbi.nlm.nih.gov/pub/litarch/>, `gtrbook_NBK61999.tar.gz`), unpacked in `BOOK_DIR`.
Without that folder these pages are requested as usual and count as blocked.

```bash
pip install pypdf
export SEARCH_API_URL=... SEARCH_API_KEY=...
python run_qwen_search.py --questions questions.jsonl --out answers/qwen_search.jsonl

# questions that used all 12 calls, again with 30 (server started with --max-model-len 131072)
MAX_TOOL_CALLS=30 MAX_MODEL_LEN=131072 python run_qwen_search.py --questions questions.jsonl \
    --out answers/qwen_search_30.jsonl --ids 0,2,5
```

For the common questions the script was run with `--optional-tools`. It replaces the sentence of the
tool description that makes a search the first call with one that lets the model decide whether the
question needs CPIC material and, if not, answer without a tool call:

```bash
python run_qwen_search.py --questions common_questions.jsonl --out answers/qwen_search_common.jsonl --optional-tools
```

`tokens` adds up the input and output of every turn, so text the model has read counts again in each
later turn. Calls that fail on the site's side (blocked, rate-limited or a server error) are left out
of the call count and the tokens. The answers and scores are in `../Results/search-baseline`.

## Licence

Code and prompts: Apache License 2.0 (`LICENSE`).
