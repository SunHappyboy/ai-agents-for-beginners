"""Generate LangGraph + DeepSeek variants of the three orchestration notebooks.

Sources (Microsoft Agent Framework + Azure Foundry) stay untouched. Outputs:

    08-multi-agent/code_samples/08-python-langgraph-deepseek.ipynb
    10-ai-agents-production/code_samples/10-expense_claim-demo-langgraph-deepseek.ipynb
    11-agentic-protocols/code_samples/11-a2a-langgraph-deepseek.ipynb

Run:  python scripts/make_langgraph_notebooks.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BOOTSTRAP = """import os
from pathlib import Path

from dotenv import load_dotenv

# Jupyter 可能从仓库根目录或 notebook 所在目录启动。
root = next((p for p in (Path.cwd(), *Path.cwd().parents) if (p / "requirements.txt").is_file()), None)
if root is None:
    raise RuntimeError("请在课程仓库内打开 notebook。")
load_dotenv(root / ".env")

from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
    api_key=os.environ["DEEPSEEK_API_KEY"],
    model=os.environ.get("DEEPSEEK_MODEL", "deepseek-flash"),
)
print("DeepSeek model ready:", model.model_name)
"""

SETUP_MD = """## Setup

运行前确认：

1. 仓库根目录的 `.env` 里有 `DEEPSEEK_API_KEY`（必填）、`DEEPSEEK_BASE_URL`（默认 `https://api.deepseek.com`）、`DEEPSEEK_MODEL`（默认 `deepseek-flash`）。
2. 已安装依赖：`pip install langgraph langchain-openai python-dotenv`。
3. notebook 的 kernel 选课程虚拟环境（`venv`）。

本 notebook 用 **LangGraph**（MIT）替代 Microsoft Agent Framework 的 `WorkflowBuilder`，模型走 DeepSeek 的 OpenAI 兼容接口。
"""

STREAM_HELPER = """def stream_workflow(graph, state):
    \"\"\"按节点（= agent）署名流式打印，等价于原教程里按 author_name 分段打印。

    subgraphs=True 让 create_react_agent 这类子图内部的 token 也能流出来；
    子图 chunk 的 namespace[0] 形如 "EmailAgent:xxxx"，取冒号前就是外层节点名。
    \"\"\"
    last_author = None
    for item in graph.stream(state, stream_mode="messages", subgraphs=True):
        if len(item) == 3:
            namespace, chunk, metadata = item
        elif len(item) == 2 and isinstance(item[1], tuple):
            namespace, (chunk, metadata) = item
        else:
            namespace, (chunk, metadata) = (), item
        author = metadata.get("langgraph_node", "unknown")
        if namespace and isinstance(namespace[0], str):
            author = namespace[0].split(":")[0]
        if author != last_author:
            if last_author is not None:
                print()
            print(f"\\n{'='*50}")
            print(f"🤖 {author}:")
            print(f"{'='*50}")
            last_author = author
        text = chunk.content
        if isinstance(text, str):
            print(text, end="", flush=True)
"""


def md(text: str) -> tuple[str, str]:
    return ("markdown", text.strip("\n") + "\n")


def code(text: str) -> tuple[str, str]:
    return ("code", text.strip("\n") + "\n")


# --------------------------------------------------------------------------- 08

LESSON_08 = [
    md(
        """
# Lesson 08 - Multi-Agent Design Pattern (LangGraph + DeepSeek)

多 agent 模式：把一个复杂任务拆给若干专职 agent，用编排把它们串起来。本 notebook 用 LangGraph 的
`StateGraph` 复刻原教程的 `WorkflowBuilder` 顺序管线，模型走 DeepSeek。
"""
    ),
    md(SETUP_MD),
    code(BOOTSTRAP),
    md(
        """
## Why Multi-Agent Systems?

像行程规划这类任务需要多种专长——后勤、本地知识、预算——单个 agent 全包会迅速失控。

多 agent 用**专职化**解决：每个 agent 只管一块，产出质量高于通才；**可扩展**：加一个 agent（如航班专家）不必重写
已有流程。agent 之间通过结构化管线传递上下文。
"""
    ),
    md("## Creating Specialized Agents"),
    code(
        """
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph


class TripState(TypedDict):
    request: str
    plan: str
    review: str
    final: str


def planner_node(state: TripState) -> dict:
    reply = model.invoke(
        [
            SystemMessage(
                "You are a travel planning specialist. Create detailed trip itineraries based on the "
                "traveler's preferences. Include daily schedules, must-see attractions, and logistical tips."
            ),
            HumanMessage(state["request"]),
        ]
    )
    return {"plan": reply.content}


def concierge_node(state: TripState) -> dict:
    reply = model.invoke(
        [
            SystemMessage(
                "You are a travel concierge who reviews and enhances trip plans. Review the plan for "
                "completeness, add local insider tips, suggest restaurants, and identify potential issues. "
                "Provide your feedback in a constructive format."
            ),
            HumanMessage(f"Original request: {state['request']}\\n\\nDraft plan:\\n{state['plan']}"),
        ]
    )
    return {"review": reply.content}

"""
        + STREAM_HELPER
    ),
    md(
        """
## Building a Sequential Workflow

`StateGraph` 把 agent 变成图上的节点：每个节点读状态、写状态，边决定顺序。这里是两步管线——
**TravelPlanner** 起草行程，**TravelConcierge** 审阅并加强。
"""
    ),
    code(
        """
workflow = StateGraph(TripState)
workflow.add_node("TravelPlanner", planner_node)
workflow.add_node("TravelConcierge", concierge_node)
workflow.add_edge(START, "TravelPlanner")
workflow.add_edge("TravelPlanner", "TravelConcierge")
workflow.add_edge("TravelConcierge", END)
graph = workflow.compile()

stream_workflow(graph, {"request": "Plan a 5-day trip to Paris for a food-loving couple on a $3000 budget."})
"""
    ),
    md(
        """
## Adding More Agents to the Workflow

多 agent 模式最大的好处就是好扩展。下面加一个 **BudgetReviewer**，按预算核查方案、标出可能超支的项并给省钱替代。
管线变成三个 agent：

```
TravelPlanner → TravelConcierge → BudgetReviewer
```
"""
    ),
    code(
        """
def budget_node(state: TripState) -> dict:
    reply = model.invoke(
        [
            SystemMessage(
                "You are a budget-conscious travel advisor. Review the proposed trip plan and concierge "
                "enhancements against the traveler's stated budget. Estimate costs for flights, hotels, meals, "
                "and activities. Flag anything that risks exceeding the budget and suggest cost-saving "
                "alternatives while preserving the trip's quality."
            ),
            HumanMessage(
                f"Original request: {state['request']}\\n\\nDraft plan:\\n{state['plan']}\\n\\n"
                f"Concierge review:\\n{state['review']}"
            ),
        ]
    )
    return {"final": reply.content}


extended_workflow = StateGraph(TripState)
extended_workflow.add_node("TravelPlanner", planner_node)
extended_workflow.add_node("TravelConcierge", concierge_node)
extended_workflow.add_node("BudgetReviewer", budget_node)
extended_workflow.add_edge(START, "TravelPlanner")
extended_workflow.add_edge("TravelPlanner", "TravelConcierge")
extended_workflow.add_edge("TravelConcierge", "BudgetReviewer")
extended_workflow.add_edge("BudgetReviewer", END)
extended_graph = extended_workflow.compile()

stream_workflow(extended_graph, {"request": "Plan a 5-day trip to Paris for a food-loving couple on a $3000 budget."})
"""
    ),
    md(
        """
## Summary

你学到了：

1. **创建专职 agent**——规划、礼宾、预算审查各司其职。
2. **用 `StateGraph` + `add_edge` 把 agent 串成顺序工作流**（对应原教程的 `WorkflowBuilder`）。
3. **流式输出**——`stream_mode="messages"` 配合 `metadata["langgraph_node"]` 就能知道是哪个 agent 在说话。
4. **扩展工作流**——加节点和边，不动已有节点。

想继续深入（并发 fan-out/fan-in、条件路由、暂停等人工输入），见 LangGraph 文档的
[interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts) 与
[checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointers)——它们正好对应本教程第 14、16 课的内容。
"""
    ),
]

# --------------------------------------------------------------------------- 10 expense demo

LESSON_10 = [
    md(
        """
# Expense Claim Analysis (LangGraph + DeepSeek)

用两个 agent 处理本地小票图片：OCR agent 从图片抽取差旅费用，Email agent 生成报销邮件。
agent 根据任务上下文自己决定调用哪个函数。

Steps:
1. OCR Agent 读本地收据图片，抽取结构化差旅费用。
2. Email Agent 生成报销邮件。

差旅报销场景：员工出差开会，公司按政策报销合理差旅支出——交通（往返机票、机场出租车、当地交通）、
住宿（三晚商务酒店）、餐饮（按每日标准）、杂费（停车、酒店上网、小费），以及凭证（所有小票 + 报销单）。
"""
    ),
    md(SETUP_MD),
    code(BOOTSTRAP),
    md(
        """
## Define Expense Models

用 Pydantic 模型表示单笔支出，并写一个 `ExpenseFormatter` 把原始查询转成结构化数据。

每笔支出的格式：
`{'date': '07-Mar-2025', 'description': 'flight to destination', 'amount': 675.99, 'category': 'Transportation'}`
"""
    ),
    code(
        """
from typing import List

from pydantic import BaseModel, Field


class Expense(BaseModel):
    date: str = Field(..., description="Date of expense in dd-MMM-yyyy format")
    description: str = Field(..., description="Expense description")
    amount: float = Field(..., description="Expense amount")
    category: str = Field(..., description="Expense category (e.g., Transportation, Meals, Accommodation, Miscellaneous)")


class ExpenseFormatter(BaseModel):
    raw_query: str = Field(..., description="Raw query input containing expense details")

    def parse_expenses(self) -> List[Expense]:
        \"\"\"把 'date|description|amount|category' 分号分隔的字符串解析成 Expense 列表。\"\"\"
        expense_list = []
        for expense_str in self.raw_query.split(";"):
            if expense_str.strip():
                parts = expense_str.strip().split("|")
                if len(parts) == 4:
                    date, description, amount, category = parts
                    try:
                        expense = Expense(
                            date=date.strip(),
                            description=description.strip(),
                            amount=float(amount.strip()),
                            category=category.strip(),
                        )
                        expense_list.append(expense)
                    except ValueError as e:
                        print(f"[LOG] Parse Error: Invalid data in '{expense_str}': {e}")
        return expense_list
"""
    ),
    md(
        """
## Defining Tools - Generating the Email

用 LangChain 的 `@tool` 装饰器暴露一个函数：它算总金额并把明细格式化成邮件正文。
工具描述和参数说明来自 docstring 与 `Field(description=...)`。
"""
    ),
    code(
        """
from typing import Annotated

from langchain_core.tools import tool
from pydantic import Field


@tool
def generate_expense_email(
    expense_data: Annotated[
        str,
        Field(description="Semicolon-separated expense entries in 'date|description|amount|category' format"),
    ]
) -> str:
    \"\"\"Generate an email to submit an expense claim to the Finance Team.\"\"\"
    formatter = ExpenseFormatter(raw_query=expense_data)
    expenses = formatter.parse_expenses()
    if not expenses:
        return "No valid expenses found to include in the email."
    total_amount = sum(e.amount for e in expenses)
    email_body = "Dear Finance Team,\\n\\n"
    email_body += "Please find below the details of my expense claim:\\n\\n"
    for e in expenses:
        email_body += f"- {e.date} | {e.description}: ${e.amount:.2f} ({e.category})\\n"
    email_body += f"\\nTotal Amount: ${total_amount:.2f}\\n\\n"
    email_body += "Receipts for all expenses are attached for your reference.\\n\\n"
    email_body += "Thank you,\\n[Your Name]"
    return email_body
"""
    ),
    md(
        """
## Loading Travel Expense Receipt Images

把收据图片读成 base64 data URL，作为多模态内容交给视觉模型（DeepSeek `deepseek-flash` 支持图片输入）。
"""
    ),
    code(
        """
import base64


def load_receipt_image(image_path: str = "receipt.jpg") -> str:
    \"\"\"把收据图片读成 data URL，供视觉模型读取。\"\"\"
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"
"""
    ),
    md(
        """
## Processing Expenses

定义两个节点并串成顺序工作流：

- OCR 节点从用户消息里的收据图片抽取结构化支出。
- Email 节点拿抽取结果，用 `generate_expense_email` 工具生成报销邮件；工具调用循环交给
  LangGraph 预置的 `create_react_agent`。
- `StateGraph` + `add_edge` 组成顺序管线：OCR Agent → Email Agent。
"""
    ),
    code(
        """
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import create_react_agent


class ExpenseState(TypedDict):
    receipt_path: str
    expenses: str
    email: str


OCR_INSTRUCTIONS = (
    "You are an expert OCR assistant specialized in extracting structured data from receipt images. "
    "Analyze the receipt image supplied in the user message and extract "
    "travel-related expense details in the format: 'date|description|amount|category' separated by semicolons. "
    "Follow these rules: "
    "- Date: Convert dates (e.g., '4/4/22') to 'dd-MMM-yyyy' (e.g., '04-Apr-2022'). "
    "- Description: Extract item names. "
    "- Amount: Use numeric values (e.g., '4.50' from '$4.50'). "
    "- Category: Infer from context (e.g., 'Meals' for food, 'Transportation' for travel, "
    "'Accommodation' for lodging, 'Miscellaneous' otherwise). "
    "Ignore totals, subtotals, or service charges unless they are itemized expenses. "
    "If no expenses are found, return 'No expenses detected'. "
    "Return only the structured data, no additional text."
)

EMAIL_INSTRUCTIONS = (
    "You are an expense claim email generator. Take the travel expense data from the previous agent "
    "(in 'date|description|amount|category' format separated by semicolons) and use the "
    "'generate_expense_email' tool to produce a professional expense claim email. "
    "Pass the semicolon-separated expense data directly to the tool."
)

OCR_PROMPT = (
    "Please extract the raw text from the receipt image, focusing on travel expenses like dates, "
    "descriptions, amounts, and categories (e.g., Transportation, Accommodation, Meals, Miscellaneous)."
)

email_agent = create_react_agent(model, tools=[generate_expense_email])


def ocr_node(state: ExpenseState) -> dict:
    message = HumanMessage(
        content=[
            {"type": "text", "text": OCR_PROMPT},
            {"type": "image_url", "image_url": {"url": load_receipt_image(state["receipt_path"])}},
        ]
    )
    reply = model.invoke([SystemMessage(OCR_INSTRUCTIONS), message])
    return {"expenses": reply.content}


def email_node(state: ExpenseState) -> dict:
    result = email_agent.invoke(
        {
            "messages": [
                SystemMessage(EMAIL_INSTRUCTIONS),
                HumanMessage(state["expenses"]),
            ]
        }
    )
    return {"email": result["messages"][-1].content}

"""
        + STREAM_HELPER
    ),
    md(
        """
## Main function

编译工作流并运行：先 OCR 抽费用，再生成报销邮件。
"""
    ),
    md(
        """
> **Note:** 收据以 data URL 形式作为 `image_url` 内容块传入，DeepSeek 收到的是图片输入而不是普通文本。
"""
    ),
    code(
        """
workflow = StateGraph(ExpenseState)
workflow.add_node("OCRAgent", ocr_node)
workflow.add_node("EmailAgent", email_node)
workflow.add_edge(START, "OCRAgent")
workflow.add_edge("OCRAgent", "EmailAgent")
workflow.add_edge("EmailAgent", END)
graph = workflow.compile()

stream_workflow(graph, {"receipt_path": "receipt.jpg"})
"""
    ),
]

# --------------------------------------------------------------------------- 11 A2A

LESSON_11 = [
    md(
        """
# Lesson 11 - Agent-to-Agent (A2A) Protocol (LangGraph + DeepSeek)

A2A 协议的三个要点（Discovery / Message Passing / Task Lifecycle）在下面用 LangGraph 的顺序工作流做进程内演示，
模型走 DeepSeek。真跑跨服务 A2A 需要 `a2a-sdk`（仓库已 pin 在 `11-agentic-protocols/code_samples/requirements-a2a.txt`）。
"""
    ),
    md(SETUP_MD),
    code(BOOTSTRAP),
    md(
        """
## What is the A2A Protocol?

**Agent-to-Agent (A2A)** 是让 AI agent 互相通信、发现彼此、协作的开放标准——即使它们由不同框架实现、部署在不同服务上。

关键概念：

- **Discovery** – agent 发布描述自身能力的 *Agent Card*，别的 agent（或编排器）据此找到合适的专家。
- **Message Passing** – agent 通过统一协议交换结构化消息，跨实现也能互相理解与完成任务。
- **Task Lifecycle** – A2A 定义 *submitted*、*working*、*completed*、*failed* 等状态，编排器能看到被委派任务的进展。

本课用三个专职旅行 agent 串成工作流来模拟 A2A 式协作：每个 agent 贡献自己的专长，并把结果传给下一个。
"""
    ),
    md("## Creating Specialized Travel Agents"),
    code(
        """
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph


class TravelState(TypedDict):
    request: str
    currency: str
    activities: str
    brief: str


def currency_node(state: TravelState) -> dict:
    reply = model.invoke(
        [
            SystemMessage(
                "You are a currency exchange specialist. You help travelers understand:\\n"
                "- Current exchange rates between currencies\\n"
                "- Best times to exchange money\\n"
                "- Tips for getting the best rates\\n"
                "When asked about a destination, provide relevant currency information."
            ),
            HumanMessage(state["request"]),
        ]
    )
    return {"currency": reply.content}


def activity_node(state: TravelState) -> dict:
    reply = model.invoke(
        [
            SystemMessage(
                "You are a local activities specialist. You recommend:\\n"
                "- Must-see attractions and hidden gems\\n"
                "- Local experiences and cultural activities\\n"
                "- Restaurant and dining recommendations\\n"
                "Tailor suggestions to the traveler's interests."
            ),
            HumanMessage(f"Trip request: {state['request']}\\n\\nCurrency notes:\\n{state['currency']}"),
        ]
    )
    return {"activities": reply.content}


def manager_node(state: TravelState) -> dict:
    reply = model.invoke(
        [
            SystemMessage(
                "You are a travel manager who coordinates between specialist agents.\\n"
                "When planning a trip:\\n"
                "1. Gather currency information from the currency specialist\\n"
                "2. Get activity recommendations from the activity planner\\n"
                "3. Synthesize everything into a cohesive travel brief\\n"
                "Present the final plan in an organized, easy-to-read format."
            ),
            HumanMessage(
                f"Trip request: {state['request']}\\n\\nCurrency notes:\\n{state['currency']}\\n\\n"
                f"Activity ideas:\\n{state['activities']}"
            ),
        ]
    )
    return {"brief": reply.content}

"""
        + STREAM_HELPER
    ),
    md(
        """
## Multi-Agent Collaboration via Workflow

三个 agent 串成顺序工作流，模拟 A2A 的消息传递：

1. **CurrencyExchangeAgent** 收到用户请求，给出汇率与换汇建议。
2. **ActivityPlannerAgent** 拿到带上下文的请求，补上活动推荐。
3. **TravelManagerAgent** 综合两者，产出最终旅行简报。
"""
    ),
    code(
        """
workflow = StateGraph(TravelState)
workflow.add_node("CurrencyExchangeAgent", currency_node)
workflow.add_node("ActivityPlannerAgent", activity_node)
workflow.add_node("TravelManagerAgent", manager_node)
workflow.add_edge(START, "CurrencyExchangeAgent")
workflow.add_edge("CurrencyExchangeAgent", "ActivityPlannerAgent")
workflow.add_edge("ActivityPlannerAgent", "TravelManagerAgent")
workflow.add_edge("TravelManagerAgent", END)
graph = workflow.compile()

stream_workflow(graph, {"request": "Plan a week-long trip to Tokyo. I love food, temples, and technology."})
"""
    ),
    md(
        """
## Understanding A2A in Production

生产环境里 A2A 能解锁跨服务场景：

| Capability | Description |
|---|---|
| **Cross-framework interop** | 一个框架写的 agent 可以把任务委派给任何 A2A 兼容框架的 agent，实现跨组织互操作 |
| **Service boundaries** | agent 可以分布在不同微服务、云区域甚至不同组织，仍能协作 |
| **Dynamic discovery** | 编排器可在运行时查询 Agent Card 注册表，为子任务找到最合适的专家 |
| **Streaming & push notifications** | A2A 支持 SSE 实时进度与长任务的推送通知 |

上面搭的工作流是这个模式的进程内简化版。真实部署里每个 agent 会暴露 HTTP 端点、发布 Agent Card，
并通过 A2A 的 JSON-RPC 协议通信。
"""
    ),
    md(
        """
## Summary

你学到了：

1. **A2A 协议是什么**——agent 间发现、消息传递、任务管理的开放标准。
2. **如何创建专职 agent**——汇率、活动、旅行经理三个角色。
3. **如何把 agent 接成工作流**——用 LangGraph 的 `StateGraph` 建模顺序消息传递（对应原教程的 `WorkflowBuilder`）。
4. **A2A 在生产里怎么用**——跨框架、跨服务协作，动态发现与流式更新。
"""
    ),
]

TARGETS: list[tuple[str, str, list[tuple[str, str]]]] = [
    (
        "08-multi-agent/code_samples/08-python-agent-framework.ipynb",
        "08-python-langgraph-deepseek.ipynb",
        LESSON_08,
    ),
    (
        "10-ai-agents-production/code_samples/10-expense_claim-demo.ipynb",
        "10-expense_claim-demo-langgraph-deepseek.ipynb",
        LESSON_10,
    ),
    (
        "11-agentic-protocols/code_samples/11-a2a-agent-framework.ipynb",
        "11-a2a-langgraph-deepseek.ipynb",
        LESSON_11,
    ),
]


def main() -> None:
    for source, output, cells in TARGETS:
        source_path = ROOT / source
        metadata = json.loads(source_path.read_text(encoding="utf-8")).get("metadata", {})
        notebook = {
            "cells": [
                {
                    "cell_type": cell_type,
                    "metadata": {},
                    "source": text.splitlines(keepends=True),
                    **({"outputs": [], "execution_count": None} if cell_type == "code" else {}),
                }
                for cell_type, text in cells
            ],
            "metadata": metadata,
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        target = source_path.parent / output
        target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {target.relative_to(ROOT)} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
