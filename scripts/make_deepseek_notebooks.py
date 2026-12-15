"""Generate DeepSeek (mini_agent) variants of the course's light notebooks.

The originals stay untouched; each output notebook lives next to its source with a
``-deepseek`` suffix. Run from anywhere:

    python scripts/make_deepseek_notebooks.py

The generated notebooks use ``mini_agent.py`` (repo root) instead of Microsoft Agent
Framework + Azure Foundry, and call DeepSeek's OpenAI-compatible API.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BOOTSTRAP = """import sys
from pathlib import Path

# Jupyter 可能从仓库根目录或 notebook 所在目录启动。
root = next((p for p in (Path.cwd(), *Path.cwd().parents) if (p / "mini_agent.py").is_file()), None)
if root is None:
    raise RuntimeError("请在课程仓库内打开 notebook，以便找到 mini_agent.py。")
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

from mini_agent import preflight
"""

SETUP_MD = """## Setup

运行前确认：

1. 仓库根目录的 `.env` 里有 `DEEPSEEK_API_KEY`（必填）、`DEEPSEEK_BASE_URL`（默认 `https://api.deepseek.com`）、`DEEPSEEK_MODEL`（默认 `deepseek-flash`）。
2. 已安装依赖：`pip install openai python-dotenv pydantic`。
3. notebook 的 kernel 选课程虚拟环境（`venv`）。

本 notebook 不使用 Microsoft Agent Framework 或 Azure：`mini_agent.py`（仓库根目录）提供 `@tool`、`as_agent()`、`run()`、session 和结构化输出，直接调用 DeepSeek 的 OpenAI 兼容接口。
"""

# (source notebook, output notebook, kind)
TARGETS: list[tuple[str, str, str]] = [
    ("01-intro-to-ai-agents/code_samples/01-python-agent-framework.ipynb", "01-python-deepseek.ipynb", "maf"),
    ("02-explore-agentic-frameworks/code_samples/02-python-agent-framework.ipynb", "02-python-deepseek.ipynb", "maf"),
    ("03-agentic-design-patterns/code_samples/03-python-agent-framework.ipynb", "03-python-deepseek.ipynb", "maf"),
    ("04-tool-use/code_samples/04-python-agent-framework.ipynb", "04-python-deepseek.ipynb", "maf"),
    ("05-agentic-rag/code_samples/05-python-agent-framework.ipynb", "05-python-deepseek.ipynb", "maf"),
    ("06-building-trustworthy-agents/code_samples/06-human-in-the-loop.ipynb", "06-human-in-the-loop-deepseek.ipynb", "raw"),
    ("06-building-trustworthy-agents/code_samples/06-system-message-framework.ipynb", "06-system-message-framework-deepseek.ipynb", "raw"),
    ("07-planning-design/code_samples/07-python-agent-framework.ipynb", "07-python-deepseek.ipynb", "maf"),
    ("09-metacognition/code_samples/09-python-agent-framework.ipynb", "09-python-deepseek.ipynb", "maf"),
    ("10-ai-agents-production/code_samples/10-python-agent-framework.ipynb", "10-python-deepseek.ipynb", "maf"),
    ("11-agentic-protocols/code_samples/11-mcp-agent-framework.ipynb", "11-mcp-deepseek.ipynb", "maf"),
    ("12-context-engineering/code_samples/12-chat_summarization.ipynb", "12-chat_summarization-deepseek.ipynb", "maf"),
    ("13-agent-memory/13-agent-memory.ipynb", "13-agent-memory-deepseek.ipynb", "maf"),
]

DROP_LINES = [
    r"^from agent_framework\.foundry import FoundryChatClient\s*$",
    r"^from azure\.identity import .*$",
    r'^logging\.getLogger\("agent_framework\.foundry"\).*$',
    r"^# Create the Microsoft Foundry client\s*$",
    r'^print\("Microsoft Foundry client configured"\)\s*$',
]

REPLACE_LINES = [
    (r"^from agent_framework import tool\s*$", "from mini_agent import tool"),
    (r"^%pip install agent-framework.*$", "%pip install openai python-dotenv pydantic -q"),
]

MD_REPLACEMENTS = [
    ("Microsoft Agent Framework (MAF)", "mini_agent"),
    ("Microsoft Agent Framework", "mini_agent"),
    ("MAF", "mini_agent"),
    ("FoundryChatClient", "MiniClient"),
    ("Microsoft Foundry project", "DeepSeek API"),
    ("Microsoft Foundry", "DeepSeek"),
    ("Azure OpenAI", "DeepSeek"),
    ("AZURE_AI_PROJECT_ENDPOINT", "DEEPSEEK_BASE_URL"),
    ("AZURE_AI_MODEL_DEPLOYMENT_NAME", "DEEPSEEK_MODEL"),
    ("AZURE_OPENAI_ENDPOINT", "DEEPSEEK_BASE_URL"),
    ("AZURE_OPENAI_DEPLOYMENT", "DEEPSEEK_MODEL"),
    ("gpt-5-mini", "deepseek-flash"),
    ("`az login`", "`.env` 里的 `DEEPSEEK_API_KEY`"),
    ("Azure CLI", "DeepSeek API key"),
]

BANNED_CODE = ("agent_framework", "FoundryChatClient", "course_auth", "azure", "AZURE_", "DefaultAzureCredential")

CLIENT_CALL = re.compile(r"^[ \t]*\w+[ \t]*=[ \t]*FoundryChatClient\((?:.|\n)*?\n[ \t]*\)[ \t]*\n", re.M)
ENV_LINE = re.compile(r'^\s*(endpoint|deployment_name|model)\s*=\s*os\.getenv\("AZURE_')

RAW_SETUP_HITL = """import json
import os
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DEMO_MODE = True  # set False to use real input() prompts

# Per-run unique log filename so demo runs don't overwrite each other and
# the notebook doesn't touch any pre-existing gate_log.jsonl in the working
# directory.
GATE_LOG_PATH = Path(
    f"gate_log_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.jsonl"
)

# 本 notebook 直接调用 DeepSeek 的 Responses API（无状态，store 等参数会被忽略）。
base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
api_key = os.environ["DEEPSEEK_API_KEY"]
deployment = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
"""

RAW_SETUP_SYSTEM_MESSAGE = """import os
from dotenv import load_dotenv

load_dotenv()

from openai import OpenAI

# 本示例直接调用 DeepSeek 的 Responses API（无状态，store 等参数会被忽略）。
base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
api_key = os.environ["DEEPSEEK_API_KEY"]
deployment = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
"""

RAW_CLIENT_CELL = """client = OpenAI(base_url=base_url, api_key=api_key)
"""


def src(cell: dict) -> str:
    return "".join(cell["source"])


def set_src(cell: dict, text: str) -> None:
    cell["source"] = text.splitlines(keepends=True)


def code_cells(cells: list[dict]) -> list[int]:
    return [i for i, cell in enumerate(cells) if cell["cell_type"] == "code"]


def clear_outputs(cells: list[dict]) -> None:
    for cell in cells:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None


def apply_line_rules(text: str) -> str:
    kept: list[str] = []
    for line in text.splitlines():
        if any(re.match(pattern, line) for pattern in DROP_LINES):
            continue
        for pattern, replacement in REPLACE_LINES:
            if re.match(pattern, line):
                line = replacement
                break
        kept.append(line)
    return "\n".join(kept) + ("\n" if kept else "")


def truncate_env_block(text: str) -> str:
    """Drop the Azure env-var validation block (preflight() already validates the env)."""
    if "AZURE_AI_PROJECT_ENDPOINT" not in text:
        return text
    lines = text.splitlines()
    cut = next((n for n, line in enumerate(lines) if ENV_LINE.match(line)), None)
    if cut is None:
        raise ValueError("cell references AZURE_AI_PROJECT_ENDPOINT but has no env assignment to cut at")
    tail = "\n".join(lines[cut:])
    if re.search(r"^\s*(def |class |.*\.as_agent\()", tail, re.M):
        raise ValueError("refusing to truncate a cell that defines agents or functions after the env block")
    return "\n".join(lines[:cut]) + ("\n" if cut else "")


def rewrite_markdown(cells: list[dict], replace_maf_terms: bool) -> None:
    for cell in cells:
        if cell["cell_type"] != "markdown":
            continue
        text = src(cell)
        first = next((line for line in text.splitlines() if line.strip()), "")
        if re.match(r"^#{1,3}\s*(Setup|Prerequisites)\b", first) or "Before running this notebook" in text:
            set_src(cell, SETUP_MD)
            continue
        for old, new in MD_REPLACEMENTS:
            if old == "MAF" and not replace_maf_terms:
                continue
            text = text.replace(old, new)
        set_src(cell, text)


def transform_maf(cells: list[dict]) -> None:
    indices = code_cells(cells)
    client_i = next(i for i in indices if "FoundryChatClient(" in src(cells[i]))
    match = re.search(r"^(\w+)\s*=\s*FoundryChatClient\(", src(cells[client_i]), re.M)
    if match is None:
        raise ValueError("could not find the FoundryChatClient variable name")
    name = match.group(1)

    preflight_i = next((i for i in indices if "foundry_preflight" in src(cells[i])), None)
    if preflight_i is not None:
        set_src(cells[preflight_i], BOOTSTRAP)
        bootstrap_i = preflight_i
    else:
        install_i = next((i for i in indices if src(cells[i]).lstrip().startswith("%pip")), None)
        insert_at = (install_i + 1) if install_i is not None else indices[0]
        cells.insert(insert_at, {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": []})
        set_src(cells[insert_at], BOOTSTRAP)
        bootstrap_i = insert_at
        client_i += 1 if insert_at <= client_i else 0

    # The client cell often also holds the imports: keep them, drop only the Azure parts.
    client_text = truncate_env_block(CLIENT_CALL.sub("", apply_line_rules(src(cells[client_i]))))
    set_src(cells[client_i], client_text.rstrip("\n") + f"\n\n{name} = preflight()\n")

    for i in code_cells(cells):
        if i in {bootstrap_i, client_i}:
            continue
        set_src(cells[i], apply_line_rules(src(cells[i])))

    # drop `import logging` when nothing else uses logging any more
    if not any("logging." in src(cells[i]) for i in code_cells(cells)):
        for i in code_cells(cells):
            if i != bootstrap_i:
                set_src(cells[i], re.sub(r"^import logging\n", "", src(cells[i]), flags=re.M))

    for i in code_cells(cells):
        if i not in {bootstrap_i, client_i}:
            set_src(cells[i], truncate_env_block(src(cells[i])))


def transform_raw(cells: list[dict], path: str) -> None:
    setup = RAW_SETUP_HITL if "human-in-the-loop" in path else RAW_SETUP_SYSTEM_MESSAGE
    indices = code_cells(cells)
    setup_i = next(i for i in indices if "get_bearer_token_provider" in src(cells[i]) or "AZURE_OPENAI_ENDPOINT" in src(cells[i]))
    client_i = next((i for i in indices if "client = OpenAI(" in src(cells[i])), None)

    if client_i is None or client_i == setup_i:
        set_src(cells[setup_i], setup + "\n" + RAW_CLIENT_CELL)
    else:
        set_src(cells[setup_i], setup)
        set_src(cells[client_i], RAW_CLIENT_CELL)


def assert_clean(cells: list[dict], path: str) -> None:
    for i, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        text = src(cell)
        for word in BANNED_CODE:
            if word in text:
                raise AssertionError(f"{path} cell {i} still references {word}")


def main() -> None:
    for source, output, kind in TARGETS:
        source_path = ROOT / source
        notebook = json.loads(source_path.read_text(encoding="utf-8"))
        cells = notebook["cells"]

        if kind == "maf":
            transform_maf(cells)
        else:
            transform_raw(cells, source)

        rewrite_markdown(cells, replace_maf_terms=(kind == "maf"))
        clear_outputs(cells)
        assert_clean(cells, output)

        target = source_path.parent / output
        target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {target.relative_to(ROOT)} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
