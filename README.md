<div align="center">

<img src="assets/banner.jpg" alt="blebel-ai-book-translator Banner" width="100%">

# blebel-ai-book-translator

[![Python 3.11 - 3.13](assets/badges/python.svg)](https://www.python.org/downloads/)
[![License: MIT](assets/badges/license.svg)](LICENSE)
[![LangGraph Multi-Agent](assets/badges/langgraph.svg)](https://github.com/langchain-ai/langgraph)
[![Narrative Memory: CanonArc](assets/badges/canonarc.svg)](https://github.com/jovistos/canonarc)
[![Local LLM: LM Studio](assets/badges/lmstudio.svg)](https://lmstudio.ai/)
[![Tests: 800+ Offline](assets/badges/tests.svg)](tests/)
[![Architecture: Hybrid](assets/badges/architecture.svg)](#the-blebel-hybrid-architecture)

**Turn full-length books into consistent translations through staged, verifiable AI agents, deterministic funnels, and [CanonArc](https://github.com/jovistos/canonarc) narrative memory.**

[Quickstart](#quickstart) •
[Why Agents?](#the-messy-reality-of-books-why-agents-win) •
[CanonArc Memory](#narrative-memory--continuity-qa-canonarc) •
[Interactive Wizard](#interactive-cli-wizard) •
[Model Cost Routing](#multi-llm-configuration--cost-optimization) •
[Documentation Portal](docs/README.md) •
[License](#open-source-license)

</div>

---

## The Messy Reality of Books: Why Agents Win

Translating an entire 80,000+ word book is one of the hardest NLP challenges in the wild:

* **Raw books are structurally messy:** EPUB conversions and OCR extracts are plagued by page numbers interleaved mid-sentence, running headers disguised as headings, split paragraphs, footnotes, unpredictable typography, roman numerals, and broken formatting.
* **Why pure deterministic code fails:** Hand-crafted regular expressions and fixed string scripts are brittle. A regex rule tuned for Chapter 1 will inevitably mangle Chapter 4 because author styling, scene breaks, and chapter markers evolve throughout a volume. Fixed byte or character chunking ruthlessly slices dialogue and sentences in half.
* **Why monolithic LLMs fail:** Throwing full manuscripts (or huge multi-thousand-word blocks) into a single LLM context causes **catastrophic drift**: character names mutate mid-story, locations are translated inconsistently, paragraphs are silently omitted, hallucinated text appears, and token costs explode.

### The BleBel Hybrid Architecture

**blebel-ai-book-translator** solves this dilemma by coupling **fuzzy agentic intelligence** with **deterministic byte-for-byte funnels**:

1. **Specialized LangGraph Agents for Messy Structural Reasoning:**  
   Four autonomous agents tackle the fuzzy, unpredictable tasks—discovering true chapter boundaries (`Split Agent`), scrubbing OCR headers and page damage (`Preprocess Agent`), researching and adapting front/back matter (`Matter Agent`), and harmonizing titles and TOC alignment (`Postprocess Agent`)—**all without ever reading the sensitive body prose**.
2. **Deterministic Funnels for Zero-Drift Guarantees:**  
   Exact slicing, Named Entity Recognition (NER), chunk assembly, pre-commit QA auditing, and EPUB packaging run through verifiable, deterministic Python code with **zero LLM intervention**.
3. **Entity-Locked Translation & [CanonArc](https://github.com/jovistos/canonarc) Narrative Memory:**  
   Powered by [**CanonArc**](https://github.com/jovistos/canonarc) by default (`full` profile), a single-file SQLite narrative memory engine (`canonarc.sqlite`) bootstraps the book's Series Bible, dynamically retrieves relevant entities and inflections per chunk, tracks `Vi`/`ti` registers, Voice Bank anchors, and episodic memory, and runs pre-commit QA auto-repair across entire books and multi-book series.

---

## Key Highlights & Features

| Capability | What It Does | Why It Matters |
| :--- | :--- | :--- |
| ⚡ **Full Markdown Lifecycle** | Input: `EPUB`, `PDF`, `TXT`, or `MD`. Processing: `Markdown`. Output: `Markdown` + `EPUB 3`. | Clean, transparent, human-readable intermediate text at every single stage. You can inspect or edit any chapter with standard text tools. |
| 🧩 **[CanonArc](https://github.com/jovistos/canonarc) Narrative Memory & QA** | Single-file SQLite world-state engine (`canonarc.sqlite`) with Series Bible bootstrapping, dynamic inflection-aware lookup, `Vi`/`ti` register tracking, Voice Bank, Episodic Memory, and pre-commit QA auto-repair. | Keeps character names, registers, dialogue voices, and terminology 100% consistent from page 1 to the final epilogue and across multi-book series. |
| 🧠 **Granular LLM Cost Routing** | Assign different models and providers to individual stages in `book_translator.toml`. | Route cheap/fast models (e.g. DeepSeek Flash, Gemini Flash) to structural tasks, and frontier models or local offline LLMs (LM Studio) to translation. |
| ⏯️ **Pause, Resume & Chapter Subsets** | Durable manifests track every step. Run `--skip-if-present`, or test with `--first-chapters 3`. | Never lose progress when an API times out. Preview translation tone on 3 chapters before spending budget on an 80-chapter volume. |
| 📊 **Real-Time Token & Cost Auditing** | Live console meters track prompt tokens, completion tokens, LLM calls, and per-chapter timings. | Full transparency into API spending. Run `--dry-run` to inspect token budgets without spending a cent. |
| 🧙 **Interactive CLI Wizard** | Beautiful terminal UI (`book-translator wizard`) with guided presets and book auto-detection. | Translating a book requires zero memorization of CLI arguments. Just run the wizard and pick your options. |
| 🖼️ **Illustration Preservation** | Docling extracts illustrations and vector media into `images/`, preserving placement. | Your output EPUB retains original book illustrations, cover art, and inline drawings. |

---

## Pipeline Architecture

The pipeline decomposes book translation into **11 verifiable stages** (Stage 6's legacy glossary step was folded into Stage 4's CanonArc Series Bible; numbering 1–5 and 7–12 is preserved for directory compatibility). See the full visual flowchart in [System Architecture](docs/architecture/overview.md#1-high-level-architecture-diagram).

### Stage Reference Matrix

| Stage | Name | Engine / Tool | Purpose & Guarantees | Output Path |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Convert** | `docling` | Converts EPUB/PDF/TXT to clean Markdown and extracts book illustrations. | `01-markdown/` + `images/` |
| **2** | **Split** | LangGraph Agent | Discovers chapter beginnings without reading prose; performs byte-exact cuts. | `02-chapters/` |
| **3** | **Preprocess** | LangGraph Agent | Eliminates running headers, orphan page numbers, and OCR scanning noise. | `03-preprocessed/` |
| **4** | **Dictionary & Series Bible** | CLASSLA / Stanza + [CanonArc](https://github.com/jovistos/canonarc) | Funnels entity-bearing sentences and bootstraps the locked CanonArc Series Bible (`canonarc.sqlite`, `bible.json`, `glossary.csv`). | `04-reduced/`, `04-reduced-unique/` & `04-glossary/` |
| **5** | **Chunk** | `chonkie` | Recursively cuts chapters into ~1,000-token chunks at natural paragraph boundaries. | `05-chunks/` |
| **7** | **Matter** | LangGraph Agent + Multimodal Model | Localizes title, foreword, bio, credits BleBel, prunes imprint, and recreates cover/plates multimodally (multimodal model required). | `07-matter/` + `08-translations/` |
| **8** | **Translate** | DeepSeek / LM Studio + [CanonArc](https://github.com/jovistos/canonarc) | Translates chunks with strict JSON schema, CanonArc narrative memory & pre-commit QA auto-repair, and prompt auditing. | `08-translations/` |
| **9** | **Assemble** | Deterministic | Reassembles translated chunks back into complete, formatted chapters. | `09-translated-chapters/` |
| **10**| **Postprocess** | LangGraph Agent | Verifies chapter titles, TOC headings, and opening paragraph formatting. | `10-postprocessed-chapters/` |
| **11**| **Bind** | Deterministic | Concatenates all localized chapters into a single unified Markdown file. | `11-translated-book.md` |
| **12**| **EPUB** | `markdown-it-py` | Compiles a valid EPUB 3 volume with NCX/nav TOC, styling, and embedded artwork. | `12-translated-book.epub` |

---

## Quickstart

### 1. Requirements & Installation

BleBel requires **Python 3.11, 3.12, or 3.13**.

> [!IMPORTANT]
> **Python 3.14+ is not currently supported.** Key upstream dependencies (`torch`, `stanza`, `protobuf`) rely on C-extensions that are incompatible with Python 3.14's strict metaclass C-API (`TypeError: Metaclasses with custom tp_new are not supported`). If your system `python3` defaults to 3.14+, explicitly invoke `python3.13`, `python3.12`, or an Anaconda/Miniconda Python 3.13 binary.

```bash
# Clone the repository
git clone https://github.com/jovistos/blebel-ai-book-translator.git
cd blebel-ai-book-translator

# Create and activate a virtual environment (use python3.13/3.12 explicitly)
python3.13 -m venv .venv_book_translator
# Or if python3 is already 3.11-3.13: python3 -m venv .venv_book_translator
# Or with Anaconda/Miniconda: /path/to/anaconda3/bin/python3 -m venv .venv_book_translator

source .venv_book_translator/bin/activate

# Install all dependencies and the local package in one command
# (--no-deps bypasses classla's outdated torch<=2.6 pin, as requirements.txt is already fully frozen)
pip install --no-deps -r requirements.txt -e .
```

### 2. Configure Credentials

Create a `.env` file in the project root:

```bash
# Cloud Providers:
DEEPSEEK_API_KEY=sk-your-deepseek-key      # Default: DeepSeek Flash (V4.1) / V4.1 Pro
OPENAI_API_KEY=sk-your-openai-key          # Optional: GPT-4.1 Mini, GPT-4o, GPT-5
GEMINI_API_KEY=AIzaSy-your-gemini-key      # Optional: Gemini 3.8 Flash (text) / Gemini 3.1 Flash Image (matter cover recreation)
ANTHROPIC_API_KEY=sk-ant-your-claude-key   # Optional: Claude Haiku 5.5 / Sonnet 5.5

# Local / Offline Execution:
# No API keys required! Just launch LM Studio on http://127.0.0.1:1234
```

### 3. Place Your Book & Run a First Translation

Drop any `.epub`, `.pdf`, `.txt`, or `.md` file into `data/input/`, then either launch the interactive wizard or preview the first 3 chapters from the CLI:

```bash
# Option A: Guided interactive setup (recommended for your first book)
book-translator wizard

# Option B: CLI preview of the first 3 chapters
# (Defaults: --source-language en --target-language sr; pass any ISO 639 code)
book-translator-pipeline "MyBook.epub" \
  --source-language en \
  --target-language de \
  --first-chapters 3 \
  --with-translate \
  --with-postprocess \
  --cpu
```

**What you get in `data/output/<book>/`:**
```text
data/output/MyBook/
├── canonarc.sqlite             # Single-file narrative memory & Series Bible DB
├── 01-markdown/  + images/     # Extracted Markdown & original book illustrations
├── 04-glossary/                # bible.json, glossary.csv (human-editable), glossary.md
├── 08-translations/            # Per-chunk translations + prompt audit logs
├── 11-translated-book.md       # Complete translated Markdown manuscript
└── 12-translated-book.epub     # Publisher-ready EPUB 3 with TOC & illustrations
```

---

## Interactive CLI Wizard

The easiest way to translate or prepare a book is via the **interactive terminal wizard**. It automatically scans `data/input/` for books, presents workflow presets, lets you choose providers, and configures chapter subsets:

```bash
book-translator wizard
# or: python scripts/run_wizard.py
```

```text
┌────────────────────────────────────────────────────────┐
│           BleBel Book Translation Pipeline             │
│      Interactive Step-by-Step Configuration Wizard     │
└────────────────────────────────────────────────────────┘

Available Books in data/input/:
  [1] my-book.epub (2.4 MB)
  [2] another-book.pdf (1.8 MB)

Select Workflow Preset:
  [1] Full Pipeline (Convert ➔ Split ➔ Series Bible ➔ Translate ➔ EPUB)
  [2] Preview / Test Run (Translate only first N chapters to verify quality)
  [3] Preparation & Series Bible Only (Stages 1-5: Zero translation cost)
  [4] Translate & Assemble Existing Chunks (Resume existing prepared chunks)
  [5] Convert Only (Stage 1: Extract Markdown & illustrations)
  [6] Custom Window (--start-at, --stop-after)
```

---

## Command-Line Usage

Prefer running via CLI commands or headless scripts? The pipeline offers full granular control (put input files in `data/input/`, and override `--source-language` / `--target-language` as needed — defaults are `en` → `sr`):

### 1. Zero-Cost Structure & Series Bible Preparation
Run stages 1 through 5 to convert the book, split and clean chapters, build the CanonArc Series Bible, and chunk the text without spending any translation tokens:

```bash
book-translator-pipeline "MyBook.epub" --cpu
```

### 2. Preview First Few Chapters
Translate only the first 3 chapters to preview tone, formatting, and translation quality before running the entire volume:

```bash
book-translator-pipeline "MyBook.epub" \
  --first-chapters 3 \
  --with-translate \
  --with-postprocess \
  --cpu
```

### 3. Translate 100% Offline with Local LM Studio
Translate without sending data to the cloud or incurring API costs using [LM Studio](https://lmstudio.ai/). The pipeline auto-detects whichever model is currently loaded:

```bash
book-translator-pipeline "MyBook.epub" \
  --with-translate \
  --translate-provider lmstudio \
  --skip-if-present \
  --cpu
```

### 4. Resume an Interrupted Run
If a network hiccup or rate limit occurs, re-run with `--skip-if-present`. The pipeline skips all completed chapters and chunks, picking up right where it stopped:

```bash
book-translator-pipeline "MyBook.epub" \
  --with-translate \
  --skip-if-present \
  --cpu
```

### 5. Validate Without Spending Tokens (`--dry-run`)
Inspect token budgets, file mappings, and agent execution plans without calling paid models or writing files:

```bash
book-translator-pipeline "MyBook.epub" --dry-run
```

---

## Narrative Memory & Continuity QA (`canonarc`)

BleBel uses [**CanonArc**](https://github.com/jovistos/canonarc) as its default narrative memory, Series Bible, and continuity QA engine (installed automatically as a core dependency). All narrative state lives in a single portable SQLite file (`data/output/<book>/canonarc.sqlite`) and is configurable from both the CLI and the **Interactive Wizard** (`book-translator wizard`).

### How CanonArc Works Across the Pipeline

1. **Series Bible Bootstrap (Stage 4):** From the entity-bearing sentences extracted by NER, CanonArc builds a locked Step 0 Series Bible of characters, locations, organizations, artifacts, and domain terms—complete with target-language translations, gender/declension notes, aliases, and inflections. It exports human-editable `04-glossary/bible.json`, `glossary.csv` (Excel-ready), and `glossary.md`.
2. **Human-in-the-Loop Sync & Multi-Book Inheritance:** Edit `glossary.csv` or `bible.json` anytime before translation—BleBel automatically syncs your edits into `canonarc.sqlite`. For sequels, pass `--series-bible data/output/Book1/04-glossary/bible.json` to inherit Book 1's locked cast and terminology.
3. **Dynamic Per-Chunk Context & State Tracking (Stage 8):** Instead of dumping the whole glossary into every prompt, CanonArc retrieves only the entities, aliases, and inflections relevant to the current chunk. In `state` and `full` profiles, it also tracks character moods, newly introduced epithets, directed formal/informal address registers (e.g. `Vi`/`ti` T–V distinctions between specific speaker pairs), dialogue **Voice Bank** anchors, and chapter-level **Episodic Memory** summaries so plot beats and flashbacks stay consistent.
4. **Pre-Commit QA & Auto-Repair (Stage 8):** Before committing a translated chunk, CanonArc runs deterministic checks (`ExonymLeak`, `TargetTermCompliance`, `ScriptConsistency` to catch mixed Latin/Cyrillic alphabets, `PlaceholderPreservation`, `UntranslatedSource`, and `OmissionGuard`). If any check fails, BleBel sends exact repair instructions back to the translator and re-audits automatically (disable with `--no-canonarc-audit`).
5. **Timeline Branching & Standalone Audit:** Use `--canonarc-timeline <name>` to test alternative models or runs against the same Series Bible without overwriting `main`, and run `book-translator audit` after translation to scan the full book for continuity issues and near-duplicate entities (exports JSON, CSV, and text reports).

### Profiles (`--canonarc-profile`)

| Profile | Extra Stage 8 LLM Calls | What's Active | Best For |
| :--- | :---: | :--- | :--- |
| **`full`** *(default)* | Per-chunk + chapter consolidation | Everything in `state` + dialogue **Voice Bank** harvesting + **Episodic Memory** chapter consolidation + background relationship edges. | Complex fiction, mysteries, multi-book series |
| **`state`** | Per-chunk state extraction | Everything in `lexicon` + per-chunk character mood, aliases/epithets, and directed formal/informal (`Vi`/`ti`) register tracking. | Standard novels |
| **`lexicon`** | None *(repair retries only)* | Step 0 Series Bible + dynamic inflection-aware lookup + deterministic pre-commit QA & auto-repair. | Non-fiction, psychology, technical books |
| **`off`** | None | Disables glossary building and narrative memory; translates chunks standalone. | Explicit opt-out / plain translation |

```bash
# Non-fiction: Series Bible + dynamic lookup + pre-commit QA (zero extra extraction calls):
book-translator-pipeline "MyBook.epub" --with-translate --canonarc-profile lexicon

# Novel with formal/informal register & mood tracking:
book-translator-pipeline "Novel.epub" --with-translate --canonarc-profile state

# Book 2 in a series inheriting Book 1's locked characters & places:
book-translator-pipeline "Book2.epub" --with-translate --canonarc-profile full \
  --series-bible data/output/Book1/04-glossary/bible.json

# Experiment on a separate timeline without touching `main`:
book-translator-pipeline "Novel.epub" --with-translate --canonarc-timeline draft-v2

# Run a standalone post-translation continuity & localization QA audit:
book-translator audit "Novel.epub" --fail-on-error
```

---

## Multi-LLM Configuration & Cost Optimization

Books are long, and calling frontier models for simple tasks is needlessly expensive. BleBel allows you to **mix and match models per stage** in `book_translator.toml`:

```toml
# book_translator.toml

# Global default: Fast and affordable DeepSeek Flash
[llm]
provider = "deepseek"
model = "deepseek-flash"
temperature = 0.0

# Stage 2 (Split Agent): Use ultra-fast Gemini 3.8 Flash to locate chapters
[llm.split]
provider = "gemini"
model = "gemini-3.8-flash"

# Stage 3 (Preprocess Agent): Scrub OCR artifacts with DeepSeek Flash
[llm.preprocess]
model = "deepseek-flash"

# Stage 4 (Glossary Agent): Lock terminology with Claude Haiku 5.5
[llm.dictionary]
provider = "claude"
model = "anthropic/claude-haiku-5-5"

# CanonArc Narrative Memory & Series Bible extractor:
[llm.canonarc]
model = "deepseek-flash"

# Stage 7 (Matter Image Recreation): Multimodal model with native image generation
# (Note: Gemini 3.8 Flash is text-only; an image-capable model is required here)
[llm.matter_image]
provider = "gemini"
model = "gemini-nano-banana-2.1"  # or "gemini-3.1-flash-image"

# Stage 8 (Body Translation): Use local, free, offline LM Studio
[llm.translate]
provider = "lmstudio"
# No model string needed — auto-detects model loaded in LM Studio!
```

You can also override any stage directly from the command line:
```bash
book-translator-pipeline "Book.epub" \
  --llm split.model=deepseek-flash \
  --llm translate.provider=lmstudio
```

---

## Real-Time Token & Progress Monitoring

During translation, BleBel provides live, streaming visibility into token consumption:

```text
  [Stage 8] Body Translation (LM Studio · Qwen2.5-14B)
    ✓ Chapter 01 (3 chunks) ·    4,120 tok ·  18.2s
    ✓ Chapter 02 (4 chunks) ·    5,830 tok ·  24.1s
    ✓ Chapter 03 (3 chunks) ·    3,940 tok ·  17.0s
    ─────────────────────────────────────────────
    Tokens: 13,890 total (9,240 in, 4,650 out) over 3 chapter(s), 10 call(s)
```

Need to audit prompt tokens across preprocessing? Run:
```bash
python scripts/audit_preprocess_tokens.py
```

---

## Systematic Documentation Suite

For in-depth architectural guides, schemas, and API references, explore the [`docs/`](docs/README.md) directory:

* 📖 **[Documentation Portal](docs/README.md)**: Master index and role-based reading guides.
* 🏛️ **[System Architecture](docs/architecture/overview.md)**: Core design invariants, plan-action separation, and reversibility.
* 🤖 **[LangGraph Agents Deep Dive](docs/architecture/langgraph-agents.md)**: State machines, tools, and fallback policies for all 4 agents.
* 📦 **[Pipeline Stages 1 to 6](docs/pipeline/stages-1-to-6.md)**: Ingestion, chapter splitting, cleaning, dictionary funnel, and chunking.
* 🚀 **[Pipeline Stages 7 to 12](docs/pipeline/stages-7-to-12.md)**: Matter localization, body translation, assembly, postprocessing, bind, and EPUB 3 packaging.
* ⚙️ **[Models & Providers Configuration](docs/configuration/models-and-providers.md)**: Detailed provider setups, LM Studio, Ollama, API keys, and TOML reference.
* 💻 **[CLI Reference](docs/cli/reference.md)**: Full manual for all 18 CLI subcommands, flags, and helper scripts.
* 📁 **[Data Layout & Contracts](docs/data-layout-and-contracts.md)**: Directory conventions, manifest JSON schemas, traces, and prompt audit files.
* 🧪 **[Development & Testing](docs/development/contributing-and-testing.md)**: Setup, 800+ offline pytest suite, snapshot testing, Ruff, and Mypy.

---

## Testing & Verification

BleBel comes with an extensive, **100% offline test suite** of over 800 test cases:

```bash
# Run the complete offline test suite
pytest

# Run linter and type checker
ruff check .
mypy
```

---

## Open Source License

This project is open-source software licensed under the **[MIT License](LICENSE)**—one of the most permissive and developer-friendly open-source licenses available. 

You are free to use, modify, distribute, copy, merge, publish, and integrate this software into private or commercial projects without restrictive copyleft requirements.

---

<div align="center">
Made with care for book lovers, authors, and translation engineers everywhere.
</div>
