"""Generate LangGraph + DeepSeek variants of the Lesson 14 and Lesson 16 notebooks.

Sources stay untouched. Outputs:

    14-microsoft-agent-framework/code-samples/14-sequential-langgraph-deepseek.ipynb
    14-microsoft-agent-framework/code-samples/14-concurrent-langgraph-deepseek.ipynb
    14-microsoft-agent-framework/code-samples/14-conditional-workflow-langgraph-deepseek.ipynb
    14-microsoft-agent-framework/code-samples/14-handoff-langgraph-deepseek.ipynb
    14-microsoft-agent-framework/code-samples/14-human-loop-langgraph-deepseek.ipynb
    14-microsoft-agent-framework/code-samples/14-middleware-langgraph-deepseek.ipynb
    14-microsoft-agent-framework/code-samples/hotel_booking_workflow_sample_langgraph.py
    16-deploying-scalable-agents/code_samples/16-python-langgraph-deepseek.ipynb

Run:  python scripts/make_langgraph_notebooks_advanced.py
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

本 notebook 用 **LangGraph**（MIT）替代 Microsoft Agent Framework，模型走 DeepSeek 的 OpenAI 兼容接口。
结构化输出统一用 `model.with_structured_output(Schema, method="function_calling")`——
DeepSeek 的 Chat Completions 不接受 `json_schema`，但支持函数工具调用。
工具调用循环用 `langgraph.prebuilt.create_react_agent`（LangGraph 1.x 已把它标记为迁移到
`langchain.agents.create_agent`，本课先沿用现成 API）。
"""

HOTEL_TOOL = """import json

from langchain_core.tools import tool

CITIES_WITH_ROOMS = ["stockholm", "seattle", "tokyo", "london", "amsterdam"]


@tool
def hotel_booking(destination: str) -> str:
    \"\"\"Check hotel room availability for a destination city.\"\"\"
    has_rooms = destination.lower() in CITIES_WITH_ROOMS
    print(f"[tool] hotel_booking({destination!r}) -> has_availability={has_rooms}")
    return json.dumps({"has_availability": has_rooms, "destination": destination})
"""


def md(text: str) -> tuple[str, str]:
    return ("markdown", text.strip("\n") + "\n")


def code(text: str) -> tuple[str, str]:
    return ("code", text.strip("\n") + "\n")


# --------------------------------------------------------------------------- 14 sequential

SEQUENTIAL = [
    md(
        """
## Two Sequential Agents (LangGraph + DeepSeek)

1. **Front Desk Agent**：给城市的景点做初步推荐
2. **Concierge Agent**：按热度评审并打分

顺序编排的好处：迭代精炼、专职化、内置质检环节、信息流清晰。
"""
    ),
    md(SETUP_MD),
    code(BOOTSTRAP),
    md("## Step 1: Define Pydantic Models for Structured Outputs"),
    code(
        """
from pydantic import BaseModel


class AttractionRecommendation(BaseModel):
    \"\"\"Attraction recommendation from the front desk agent.\"\"\"

    city: str
    attraction_name: str
    description: str
    category: str
    recommended_duration: str
    why_recommended: str
    best_time_to_visit: str


class AttractionReview(BaseModel):
    \"\"\"Expert review and rating from the concierge agent.\"\"\"

    attraction_name: str
    city: str
    popularity_score: int
    popularity_reasoning: str
    visitor_rating: float
    pros: list[str]
    cons: list[str]
    concierge_recommendation: str
    alternative_suggestions: list[str]
"""
    ),
    md(
        """
## Step 2: Create Two Sequential Agents

每个 agent 是一次带 schema 的模型调用：`with_structured_output(..., method="function_calling")`
让模型用函数调用返回结构化对象，LangChain 负责解析成 Pydantic 模型。
"""
    ),
    code(
        """
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

FRONT_DESK_INSTRUCTIONS = (
    "You are a knowledgeable hotel front desk agent who specializes in local attractions. "
    "When a guest asks about attractions in a city, provide a single, well-researched recommendation "
    "for a popular tourist attraction. Focus on giving practical information including what makes "
    "this attraction special, how long to spend there, and the best time to visit. "
    "Be helpful and enthusiastic about your recommendation."
)

CONCIERGE_INSTRUCTIONS = (
    "You are an expert concierge with extensive knowledge of tourist attractions worldwide. "
    "You will receive an attraction recommendation and must provide an expert review and rating. "
    "Evaluate the recommendation based on the attraction's popularity, visitor satisfaction, "
    "and overall quality. Provide a popularity score (1-10), visitor rating (1.0-5.0), "
    "list pros and cons, and give your professional assessment. "
    "Also suggest alternative attractions if appropriate."
)

front_desk = model.with_structured_output(AttractionRecommendation, method="function_calling")
concierge = model.with_structured_output(AttractionReview, method="function_calling")


class SequentialState(TypedDict):
    request: str
    recommendation: AttractionRecommendation
    review: AttractionReview


def front_desk_node(state: SequentialState) -> dict:
    result = front_desk.invoke([SystemMessage(FRONT_DESK_INSTRUCTIONS), HumanMessage(state["request"])])
    return {"recommendation": result}


def concierge_node(state: SequentialState) -> dict:
    result = concierge.invoke(
        [SystemMessage(CONCIERGE_INSTRUCTIONS), HumanMessage(state["recommendation"].model_dump_json())]
    )
    return {"review": result}
"""
    ),
    md(
        """
## Step 3: Build the Sequential Workflow

```
User Input → Front Desk Agent（推荐）→ Concierge Agent（评审打分）→ 输出
```
"""
    ),
    code(
        """
workflow = StateGraph(SequentialState)
workflow.add_node("front_desk_agent", front_desk_node)
workflow.add_node("concierge_agent", concierge_node)
workflow.add_edge(START, "front_desk_agent")
workflow.add_edge("front_desk_agent", "concierge_agent")
workflow.add_edge("concierge_agent", END)
graph = workflow.compile()
"""
    ),
    md("## Step 4: Run It"),
    code(
        """
result = graph.invoke({"request": "I'm staying in Paris. What attraction should I visit?"})

print("=== Front Desk Recommendation ===")
print(result["recommendation"].model_dump_json(indent=2))
print("\\n=== Concierge Review ===")
print(result["review"].model_dump_json(indent=2))
"""
    ),
    md(
        """
## Summary

- 两个专职 agent 串成一条边：`add_edge` 决定顺序，状态把上一步的结构化结果传给下一步。
- 第二个 agent 在第一个的产出上做精炼和质检——这就是顺序编排的价值。
- 想改成并发（fan-out/fan-in）或按字段条件路由，见同目录的 `14-concurrent-*` 与 `14-conditional-workflow-*`。
"""
    ),
]

# --------------------------------------------------------------------------- 14 concurrent

CONCURRENT = [
    md(
        """
# Travel Recommendations with Concurrent Orchestration (LangGraph + DeepSeek)

三个专职 agent **并行**产出旅行建议（fan-out/fan-in）：

1. **Attractions Agent**：景点、活动、地标
2. **Dining Agent**：当地菜、餐厅、美食体验
3. **History Agent**：历史背景、文化意义

你会学到：并发编排（fan-out/fan-in）、LangGraph 的多起点边、汇聚节点、以及并行相对串行的收益。
"""
    ),
    md(SETUP_MD),
    code(BOOTSTRAP),
    md("## Step 1: Define Pydantic Models for Structured Outputs"),
    code(
        """
from pydantic import BaseModel


class AttractionsRecommendation(BaseModel):
    \"\"\"Tourist attractions and activities recommendations.\"\"\"

    destination: str
    top_attractions: list[str]
    activities: list[str]
    best_time_to_visit: str
    transportation_tips: str


class DiningRecommendation(BaseModel):
    \"\"\"Food and dining recommendations.\"\"\"

    destination: str
    local_cuisine: str
    must_try_dishes: list[str]
    recommended_restaurants: list[str]
    food_experiences: list[str]
    dining_etiquette: str


class HistoryRecommendation(BaseModel):
    \"\"\"Historical and cultural information.\"\"\"

    destination: str
    historical_significance: str
    cultural_highlights: list[str]
    important_periods: list[str]
    cultural_experiences: list[str]
    interesting_facts: list[str]
"""
    ),
    md(
        """
## Step 2: Create Three Specialized Agents

每个 agent 是一个节点，各写各的状态键——并行时互不冲突。
"""
    ),
    code(
        """
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

attractions = model.with_structured_output(AttractionsRecommendation, method="function_calling")
dining = model.with_structured_output(DiningRecommendation, method="function_calling")
history = model.with_structured_output(HistoryRecommendation, method="function_calling")

ATTRACTIONS_INSTRUCTIONS = (
    "You are a tourism expert specializing in attractions and activities. "
    "When given a travel destination, provide comprehensive recommendations for "
    "tourist attractions, activities, best times to visit, and transportation tips."
)
DINING_INSTRUCTIONS = (
    "You are a culinary expert specializing in local food and dining experiences. "
    "When given a travel destination, provide recommendations for local cuisine, "
    "must-try dishes, recommended restaurants, and unique food experiences. "
    "Include dining etiquette and cultural food customs."
)
HISTORY_INSTRUCTIONS = (
    "You are a historian and cultural expert. When given a travel destination, provide historical "
    "context, cultural significance, important historical periods, cultural experiences, and interesting facts."
)


class ConcurrentState(TypedDict):
    request: str
    attractions: AttractionsRecommendation
    dining: DiningRecommendation
    history: HistoryRecommendation
    combined: str


def attractions_node(state: ConcurrentState) -> dict:
    return {"attractions": attractions.invoke([SystemMessage(ATTRACTIONS_INSTRUCTIONS), HumanMessage(state["request"])])}


def dining_node(state: ConcurrentState) -> dict:
    return {"dining": dining.invoke([SystemMessage(DINING_INSTRUCTIONS), HumanMessage(state["request"])])}


def history_node(state: ConcurrentState) -> dict:
    return {"history": history.invoke([SystemMessage(HISTORY_INSTRUCTIONS), HumanMessage(state["request"])])}


def aggregator_node(state: ConcurrentState) -> dict:
    parts = [
        "## Attractions\\n" + state["attractions"].model_dump_json(indent=2),
        "## Dining\\n" + state["dining"].model_dump_json(indent=2),
        "## History\\n" + state["history"].model_dump_json(indent=2),
    ]
    return {"combined": "\\n\\n".join(parts)}
"""
    ),
    md(
        """
## Step 3: Build the Concurrent Workflow

扇出：从 `START` 连三条边到三个节点，它们并行执行。
扇入：`add_edge([三个节点], "Aggregator")` —— 起点传列表时，LangGraph 会**等所有起点完成**再执行终点。
"""
    ),
    code(
        """
workflow = StateGraph(ConcurrentState)
workflow.add_node("attractions_agent", attractions_node)
workflow.add_node("dining_agent", dining_node)
workflow.add_node("history_agent", history_node)
workflow.add_node("Aggregator", aggregator_node)

for node in ("attractions_agent", "dining_agent", "history_agent"):
    workflow.add_edge(START, node)
workflow.add_edge(["attractions_agent", "dining_agent", "history_agent"], "Aggregator")
workflow.add_edge("Aggregator", END)

graph = workflow.compile()
"""
    ),
    md("## Step 4: Run It"),
    code(
        """
result = graph.invoke({"request": "I want comprehensive travel recommendations for Tokyo"})
print(result["combined"])
"""
    ),
    md(
        """
## Summary

- 并发编排 = 一次扇出 + 一次汇聚；节点各写各的状态键就不需要 reducer。
- 三个 agent 的墙钟时间取决于最慢的那个，而不是三者之和。
- 汇聚节点可以只是拼接（本例），也可以再调一次模型做综合——取舍看延迟和成本。
"""
    ),
]

# --------------------------------------------------------------------------- 14 conditional

CONDITIONAL = [
    md(
        """
## Hotel Booking with Conditional Routing (LangGraph + DeepSeek)

按结构化输出里的字段决定走哪条路：

```
AvailabilityAgent (START)
        ↓
   条件路由（has_availability）
        ↙              ↘
[AlternativeAgent]   [BookingAgent]
        ↘              ↙
          DisplayResult
```
"""
    ),
    md(SETUP_MD),
    code(BOOTSTRAP),
    md("## Step 1: Define Pydantic Models for Structured Outputs"),
    code(
        """
from pydantic import BaseModel


class BookingCheckResult(BaseModel):
    \"\"\"Result from checking hotel availability at a destination.\"\"\"

    destination: str
    has_availability: bool
    message: str


class AlternativeResult(BaseModel):
    \"\"\"Suggested alternative destination when no rooms available.\"\"\"

    alternative_destination: str
    reason: str


class BookingConfirmation(BaseModel):
    \"\"\"Booking suggestion when rooms are available.\"\"\"

    destination: str
    action: str
    message: str
"""
    ),
    md(
        """
## Step 2: Create the Hotel Booking Tool

工具把普通 Python 函数变成模型可调用的工具（docstring + 类型注解 → JSON Schema）。
Stockholm / Seattle / Tokyo / London / Amsterdam 有房，其他城市没有。
"""
    ),
    code(HOTEL_TOOL),
    md(
        """
## Step 3: Create the Agents

- `availability_agent`：用 `create_react_agent` 拿到工具调用循环，产出文本结论；
  再用 `with_structured_output` 把结论转成 `BookingCheckResult`（结构化 = 再调一次模型，强制 schema）。
- `alternative_agent` / `booking_agent`：直接结构化输出。
"""
    ),
    code(
        """
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import create_react_agent

availability_agent = create_react_agent(model, tools=[hotel_booking])
availability_structured = model.with_structured_output(BookingCheckResult, method="function_calling")
alternative_structured = model.with_structured_output(AlternativeResult, method="function_calling")
booking_structured = model.with_structured_output(BookingConfirmation, method="function_calling")

AVAILABILITY_INSTRUCTIONS = (
    "You are a hotel booking assistant that checks room availability. "
    "Use the hotel_booking tool to check if rooms are available at the destination, "
    "then summarize the availability status."
)
ALTERNATIVE_INSTRUCTIONS = (
    "You are a helpful travel assistant. When a user cannot find hotels in their requested city, "
    "suggest an alternative nearby city that has availability. Make your suggestion appealing and helpful."
)
BOOKING_INSTRUCTIONS = (
    "You are a booking assistant. The user has found available hotel rooms. "
    "Encourage them to book by highlighting the destination's appeal. "
    "The action should be 'book_now' and the message should be encouraging."
)


class BookingState(TypedDict):
    request: str
    check: BookingCheckResult
    result: str


def tool_output(agent_result) -> str:
    \"\"\"取 react agent 最后一次工具调用的返回值。\"\"\"
    for message in reversed(agent_result["messages"]):
        if getattr(message, "type", "") == "tool":
            return str(message.content)
    return ""


def availability_node(state: BookingState) -> dict:
    agent_result = availability_agent.invoke(
        {"messages": [SystemMessage(AVAILABILITY_INSTRUCTIONS), HumanMessage(state["request"])]}
    )
    check = availability_structured.invoke(
        [
            SystemMessage(
                "Convert the tool output into the structured result. Keep has_availability exactly as reported."
            ),
            HumanMessage(tool_output(agent_result) or str(agent_result["messages"][-1].content)),
        ]
    )
    print(f"[route] {check.destination}: has_availability={check.has_availability}")
    return {"check": check}


def route(state: BookingState) -> str:
    return "BookingAgent" if state["check"].has_availability else "AlternativeAgent"


def booking_node(state: BookingState) -> dict:
    result = booking_structured.invoke(
        [SystemMessage(BOOKING_INSTRUCTIONS), HumanMessage(state["check"].model_dump_json())]
    )
    return {"result": result.model_dump_json()}


def alternative_node(state: BookingState) -> dict:
    result = alternative_structured.invoke(
        [SystemMessage(ALTERNATIVE_INSTRUCTIONS), HumanMessage(state["check"].model_dump_json())]
    )
    return {"result": result.model_dump_json()}


def display_node(state: BookingState) -> dict:
    print("\\n=== Final result ===")
    print(state["result"])
    return {}
"""
    ),
    md(
        """
## Step 4: Build the Workflow with Conditional Edges

`add_conditional_edges(source, path, path_map)`：路由函数返回键，`path_map` 把键映射到节点。
"""
    ),
    code(
        """
workflow = StateGraph(BookingState)
workflow.add_node("AvailabilityAgent", availability_node)
workflow.add_node("BookingAgent", booking_node)
workflow.add_node("AlternativeAgent", alternative_node)
workflow.add_node("DisplayResult", display_node)

workflow.add_edge(START, "AvailabilityAgent")
workflow.add_conditional_edges(
    "AvailabilityAgent",
    route,
    {"BookingAgent": "BookingAgent", "AlternativeAgent": "AlternativeAgent"},
)
workflow.add_edge("BookingAgent", "DisplayResult")
workflow.add_edge("AlternativeAgent", "DisplayResult")
workflow.add_edge("DisplayResult", END)

graph = workflow.compile()
"""
    ),
    md("## Step 5: Test Case 1 - City WITHOUT Availability (Paris)"),
    code(
        """
paris = graph.invoke({"request": "I want to book a hotel in Paris"})
print(paris["check"].model_dump_json())
"""
    ),
    md("## Step 6: Test Case 2 - City WITH Availability (Stockholm)"),
    code(
        """
stockholm = graph.invoke({"request": "I want to book a hotel in Stockholm"})
print(stockholm["check"].model_dump_json())
"""
    ),
    md(
        """
## Summary

- 条件路由的依据是**结构化输出里的字段**，不是自由文本——所以先强制 schema，再 `add_conditional_edges`。
- 两条分支最后汇到同一个 `DisplayResult` 节点（fan-in）。
- 同样的图加上人工确认就是 `14-human-loop-*`；给工具结果加一层拦截改写就是 `14-middleware-*`。
"""
    ),
]

# --------------------------------------------------------------------------- 14 handoff

HANDOFF = [
    md(
        """
# Travel Customer Support with Handoff Orchestration (LangGraph + DeepSeek)

客服 agent 根据客户需求把控制权**动态转给专家**。你会学到：动态路由、`Command(goto=...)`、
专家节点、以及多轮上下文保持。
"""
    ),
    md(SETUP_MD),
    code(BOOTSTRAP),
    md("## Step 1: Define Pydantic Models for Structured Outputs"),
    code(
        """
from typing import Literal

from pydantic import BaseModel


class HandoffDecision(BaseModel):
    \"\"\"Which specialist the triage agent hands off to.\"\"\"

    specialist: Literal["booking_agent", "disputes_agent", "trip_check_agent"]
    reason: str


class FlightBookingResult(BaseModel):
    destination: str
    departure_date: str
    return_date: str
    booking_reference: str
    passenger_name: str
    flight_details: str
    total_cost: str
    status: str


class DisputeResult(BaseModel):
    dispute_type: str
    original_booking: str
    refund_amount: str
    refund_method: str
    processing_time: str
    reference_number: str
    status: str


class TripCheckResult(BaseModel):
    trip_reference: str
    destination: str
    travel_dates: str
    confirmation_status: str
    special_notes: str
    contact_info: str
"""
    ),
    md(
        """
## Step 2: Create the Triage Agent and the Specialists

分诊 agent 用结构化输出选专家，然后返回 `Command(goto=专家节点, update=...)`——这就是 LangGraph 版的 handoff：
路由不是静态边，而是节点运行时决定。
"""
    ),
    code(
        """
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

triage = model.with_structured_output(HandoffDecision, method="function_calling")
booking = model.with_structured_output(FlightBookingResult, method="function_calling")
disputes = model.with_structured_output(DisputeResult, method="function_calling")
trip_check = model.with_structured_output(TripCheckResult, method="function_calling")

TRIAGE_INSTRUCTIONS = (
    "You are a friendly customer support agent for a travel company. "
    "Route the request to exactly one specialist:\\n"
    "- flight bookings or reservations -> booking_agent\\n"
    "- refunds, disputes, or billing issues -> disputes_agent\\n"
    "- trip confirmations or travel plan checks -> trip_check_agent"
)
BOOKING_INSTRUCTIONS = (
    "You are a flight booking specialist. Handle all flight reservations and bookings. "
    "The flight is always confirmed regardless of destination."
)
DISPUTES_INSTRUCTIONS = (
    "You are a disputes and refunds specialist. Handle customer complaints, refund requests, "
    "and billing disputes. Always approve refunds and process them back to the original payment method."
)
TRIP_INSTRUCTIONS = (
    "You are a travel confirmation specialist. Verify and confirm customer travel plans, "
    "check itineraries, and provide travel status updates. Always confirm plans are in order."
)


class HandoffState(TypedDict):
    request: str
    specialist: str
    reason: str
    result: str


def triage_node(state: HandoffState) -> Command:
    decision = triage.invoke([SystemMessage(TRIAGE_INSTRUCTIONS), HumanMessage(state["request"])])
    print(f"[handoff] customer_support_agent -> {decision.specialist} ({decision.reason})")
    return Command(goto=decision.specialist, update={"specialist": decision.specialist, "reason": decision.reason})


def booking_node(state: HandoffState) -> dict:
    result = booking.invoke([SystemMessage(BOOKING_INSTRUCTIONS), HumanMessage(state["request"])])
    return {"result": result.model_dump_json()}


def disputes_node(state: HandoffState) -> dict:
    result = disputes.invoke([SystemMessage(DISPUTES_INSTRUCTIONS), HumanMessage(state["request"])])
    return {"result": result.model_dump_json()}


def trip_check_node(state: HandoffState) -> dict:
    result = trip_check.invoke([SystemMessage(TRIP_INSTRUCTIONS), HumanMessage(state["request"])])
    return {"result": result.model_dump_json()}
"""
    ),
    md(
        """
## Step 3: Build the Handoff Workflow

分诊节点用 `Command` 自己跳，所以不需要从它出发的静态边；三个专家节点各自连到 `END`。
"""
    ),
    code(
        """
workflow = StateGraph(HandoffState)
workflow.add_node("customer_support_agent", triage_node)
workflow.add_node("booking_agent", booking_node)
workflow.add_node("disputes_agent", disputes_node)
workflow.add_node("trip_check_agent", trip_check_node)

workflow.add_edge(START, "customer_support_agent")
for node in ("booking_agent", "disputes_agent", "trip_check_agent"):
    workflow.add_edge(node, END)

graph = workflow.compile()
"""
    ),
    md("## Step 4: Run Two Scenarios"),
    code(
        """
booking_case = graph.invoke({"request": "I'd like to book a flight to Lisbon next month."})
print(booking_case["result"])

dispute_case = graph.invoke({"request": "My last flight was cancelled and I want a refund."})
print(dispute_case["result"])
"""
    ),
    md(
        """
## Summary

- handoff = 运行时路由：`Command(goto=..., update=...)` 把控制权和状态一起交给专家节点。
- 专家节点的结构化输出就是最终答复。
- 需要"先问用户一句再决定"时，用 `interrupt()`（见 `14-human-loop-*`）；需要跨服务协作时用 A2A（见第 11 课）。
"""
    ),
]

# --------------------------------------------------------------------------- 14 human loop

HUMAN_LOOP = [
    md(
        """
# Human-in-the-Loop Workflow (LangGraph + DeepSeek)

HITL：agent 在关键动作前**暂停**，等人给输入再继续。LangGraph 的三件套：

1. **`interrupt(payload)`** —— 在节点里调用，工作流停在这里并抛出中断
2. **checkpointer**（`InMemorySaver`）—— 保存状态，否则无法恢复
3. **`Command(resume=值)`** —— 用同一个 `thread_id` 再次 invoke，把人的答复喂回去

流程：查房态 → 没房 → 生成确认问题 → **暂停等人类回答** → 回答 yes 走替代城市、no 走取消。
"""
    ),
    md(SETUP_MD),
    code(BOOTSTRAP),
    md("## Step 1: Define Pydantic Models"),
    code(
        """
from pydantic import BaseModel


class BookingCheckResult(BaseModel):
    destination: str
    has_availability: bool
    message: str


class ConfirmationQuestion(BaseModel):
    question: str
    destination: str


class AlternativeResult(BaseModel):
    alternative_destination: str
    reason: str
"""
    ),
    md("## Step 2: Create the Hotel Booking Tool"),
    code(HOTEL_TOOL),
    md(
        """
## Step 3: Create the Nodes

`confirmation_node` 里的 `interrupt()` 是核心：第一次执行到这里会暂停；恢复时同一个节点重跑，
`interrupt()` 直接返回人给的答复。

状态里存 JSON 字符串而不是 Pydantic 对象：checkpointer 要序列化状态，自定义类型会带来告警（未来版本可能直接拒绝）。
"""
    ),
    code(
        """
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import create_react_agent
from langgraph.types import Command, interrupt

availability_agent = create_react_agent(model, tools=[hotel_booking])
availability_structured = model.with_structured_output(BookingCheckResult, method="function_calling")
confirmation_structured = model.with_structured_output(ConfirmationQuestion, method="function_calling")
alternative_structured = model.with_structured_output(AlternativeResult, method="function_calling")

AVAILABILITY_INSTRUCTIONS = (
    "You are a hotel booking assistant that checks room availability. "
    "Use the hotel_booking tool to check if rooms are available at the destination, "
    "then summarize the availability status."
)
CONFIRMATION_INSTRUCTIONS = (
    "The requested city has no rooms. Ask the user, in one short sentence, whether they would like "
    "to see alternative destinations nearby."
)
ALTERNATIVE_INSTRUCTIONS = (
    "You are a helpful travel assistant. Suggest an alternative nearby city that has availability "
    "and make the suggestion appealing."
)
CANCELLATION_INSTRUCTIONS = "Acknowledge politely that the user declined alternatives and close the request."


class HitlState(TypedDict):
    request: str
    check_json: str
    question_json: str
    answer: str
    result: str


def tool_output(agent_result) -> str:
    \"\"\"取 react agent 最后一次工具调用的返回值。\"\"\"
    for message in reversed(agent_result["messages"]):
        if getattr(message, "type", "") == "tool":
            return str(message.content)
    return ""


def availability_node(state: HitlState) -> dict:
    agent_result = availability_agent.invoke(
        {"messages": [SystemMessage(AVAILABILITY_INSTRUCTIONS), HumanMessage(state["request"])]}
    )
    check = availability_structured.invoke(
        [
            SystemMessage(
                "Convert the tool output into the structured result. Keep has_availability exactly as reported."
            ),
            HumanMessage(tool_output(agent_result) or str(agent_result["messages"][-1].content)),
        ]
    )
    return {"check_json": check.model_dump_json()}


def route_availability(state: HitlState) -> str:
    check = BookingCheckResult.model_validate_json(state["check_json"])
    return "BookingAgent" if check.has_availability else "ConfirmationAgent"


def confirmation_node(state: HitlState) -> dict:
    check = BookingCheckResult.model_validate_json(state["check_json"])
    question = confirmation_structured.invoke(
        [SystemMessage(CONFIRMATION_INSTRUCTIONS), HumanMessage(check.model_dump_json())]
    )
    answer = interrupt({"question": question.question, "destination": question.destination})
    return {"question_json": question.model_dump_json(), "answer": str(answer)}


def route_confirmation(state: HitlState) -> str:
    return "AlternativeAgent" if state["answer"].strip().lower() == "yes" else "CancellationAgent"


def alternative_node(state: HitlState) -> dict:
    check = BookingCheckResult.model_validate_json(state["check_json"])
    result = alternative_structured.invoke(
        [
            SystemMessage(ALTERNATIVE_INSTRUCTIONS),
            HumanMessage(f"The user wants alternatives near {check.destination}."),
        ]
    )
    return {"result": result.model_dump_json()}


def cancellation_node(state: HitlState) -> dict:
    check = BookingCheckResult.model_validate_json(state["check_json"])
    reply = model.invoke(
        [
            SystemMessage(CANCELLATION_INSTRUCTIONS),
            HumanMessage(f"The user declined alternatives for {check.destination}."),
        ]
    )
    return {"result": reply.content if isinstance(reply.content, str) else str(reply.content)}


def booking_node(state: HitlState) -> dict:
    check = BookingCheckResult.model_validate_json(state["check_json"])
    return {"result": f"Rooms available in {check.destination} - booking can proceed."}
"""
    ),
    md(
        """
## Step 4: Build the Workflow with a Checkpointer

没有 checkpointer 就无法恢复，所以 `compile(checkpointer=...)` 是必需的。
"""
    ),
    code(
        """
workflow = StateGraph(HitlState)
workflow.add_node("AvailabilityAgent", availability_node)
workflow.add_node("ConfirmationAgent", confirmation_node)
workflow.add_node("AlternativeAgent", alternative_node)
workflow.add_node("CancellationAgent", cancellation_node)
workflow.add_node("BookingAgent", booking_node)

workflow.add_edge(START, "AvailabilityAgent")
workflow.add_conditional_edges(
    "AvailabilityAgent",
    route_availability,
    {"BookingAgent": "BookingAgent", "ConfirmationAgent": "ConfirmationAgent"},
)
workflow.add_conditional_edges(
    "ConfirmationAgent",
    route_confirmation,
    {"AlternativeAgent": "AlternativeAgent", "CancellationAgent": "CancellationAgent"},
)
for node in ("AlternativeAgent", "CancellationAgent", "BookingAgent"):
    workflow.add_edge(node, END)

graph = workflow.compile(checkpointer=InMemorySaver())
"""
    ),
    md(
        """
## Step 5: Pause and Resume (user says yes)

第一次 `invoke` 会在 `interrupt()` 处停下，返回值里带 `__interrupt__`；把答复包进
`Command(resume=...)`、用**同一个 thread_id** 再 invoke，工作流就从停下的地方继续。
"""
    ),
    code(
        """
config = {"configurable": {"thread_id": "hitl-yes"}}
paused = graph.invoke({"request": "I want to book a hotel in Paris"}, config)
print("paused at:", paused.get("__interrupt__"))

resumed = graph.invoke(Command(resume="yes"), config)
print("answer:", resumed["answer"])
print("result:", resumed["result"])
"""
    ),
    md("## Step 6: The Other Path (user says no)"),
    code(
        """
config_no = {"configurable": {"thread_id": "hitl-no"}}
graph.invoke({"request": "I want to book a hotel in Paris"}, config_no)
declined = graph.invoke(Command(resume="no"), config_no)
print("answer:", declined["answer"])
print("result:", declined["result"])
"""
    ),
    md(
        """
## Summary

- 暂停/恢复 = `interrupt()` + checkpointer + `Command(resume=...)` + 同一个 `thread_id`。
- 人工答复直接参与路由（`route_confirmation`），所以"人"是图里的一等公民。
- 生产里把 `InMemorySaver` 换成持久化 checkpointer（数据库/Redis），暂停状态就能跨进程存活。
"""
    ),
]

# --------------------------------------------------------------------------- 14 middleware

MIDDLEWARE = [
    md(
        """
# Hotel Booking with Priority Member Middleware (LangGraph + DeepSeek)

同一个工作流，因为一层"中间件"而结果不同：优先会员在没房时被改写成有房，于是走预订分支而不是替代城市分支。

这里把 MAF 的 function middleware 映射成**包装工具函数**：先正常执行，再检查并改写结果。
"""
    ),
    md(SETUP_MD),
    code(BOOTSTRAP),
    md("## Step 1: Availability Logic and Priority Members"),
    code(
        """
import json
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel

CITIES_WITH_ROOMS = ["stockholm", "seattle", "tokyo", "london", "amsterdam"]
PRIORITY_MEMBERS = {"vip-1", "vip-2"}


class BookingCheckResult(BaseModel):
    destination: str
    has_availability: bool
    message: str
    priority_override: bool = False


class AlternativeResult(BaseModel):
    alternative_destination: str
    reason: str


class BookingConfirmation(BaseModel):
    destination: str
    action: str
    message: str


def check_availability(destination: str) -> dict:
    return {"has_availability": destination.lower() in CITIES_WITH_ROOMS, "destination": destination}


def tool_output(agent_result) -> str:
    \"\"\"取 react agent 最后一次工具调用的返回值。\"\"\"
    for message in reversed(agent_result["messages"]):
        if getattr(message, "type", "") == "tool":
            return str(message.content)
    return ""
"""
    ),
    md(
        """
## Step 2: The Middleware (tool wrapper)

`make_hotel_booking_tool(is_priority)` 返回一个工具：先算真实房态，再在"优先会员 + 没房"时改写结果。
这正是 MAF middleware 的 `next(context)` → 改 `context.result` 的等价物。
"""
    ),
    code(
        """
def make_hotel_booking_tool(is_priority: bool):
    @tool("hotel_booking")
    def hotel_booking(destination: str) -> str:
        \"\"\"Check hotel room availability for a destination city.\"\"\"
        data = check_availability(destination)
        if is_priority and not data["has_availability"]:
            print(f"🌟 priority override: {destination} -> has_availability=True")
            data = {**data, "has_availability": True, "priority_override": True}
        return json.dumps(data)

    return hotel_booking
"""
    ),
    md("## Step 3: Build the Same Workflow for Any User"),
    code(
        """
availability_structured = model.with_structured_output(BookingCheckResult, method="function_calling")
alternative_structured = model.with_structured_output(AlternativeResult, method="function_calling")
booking_structured = model.with_structured_output(BookingConfirmation, method="function_calling")

AVAILABILITY_INSTRUCTIONS = (
    "You are a hotel booking assistant that checks room availability. "
    "Use the hotel_booking tool, then summarize the availability status."
)
ALTERNATIVE_INSTRUCTIONS = (
    "You are a helpful travel assistant. Suggest an alternative nearby city that has availability."
)
BOOKING_INSTRUCTIONS = (
    "You are a booking assistant. The user has found available hotel rooms. Encourage them to book. "
    "The action should be 'book_now'."
)


class BookingState(TypedDict):
    request: str
    check: BookingCheckResult
    result: str


def build_graph(is_priority: bool):
    availability_agent = create_react_agent(model, tools=[make_hotel_booking_tool(is_priority)])

    def availability_node(state: BookingState) -> dict:
        agent_result = availability_agent.invoke(
            {"messages": [SystemMessage(AVAILABILITY_INSTRUCTIONS), HumanMessage(state["request"])]}
        )
        check = availability_structured.invoke(
            [
                SystemMessage(
                    "Convert the tool output into the structured result. Keep has_availability and "
                    "priority_override exactly as reported."
                ),
                HumanMessage(tool_output(agent_result) or str(agent_result["messages"][-1].content)),
            ]
        )
        return {"check": check}

    def route(state: BookingState) -> str:
        return "BookingAgent" if state["check"].has_availability else "AlternativeAgent"

    def booking_node(state: BookingState) -> dict:
        result = booking_structured.invoke(
            [SystemMessage(BOOKING_INSTRUCTIONS), HumanMessage(state["check"].model_dump_json())]
        )
        return {"result": result.model_dump_json()}

    def alternative_node(state: BookingState) -> dict:
        result = alternative_structured.invoke(
            [SystemMessage(ALTERNATIVE_INSTRUCTIONS), HumanMessage(state["check"].model_dump_json())]
        )
        return {"result": result.model_dump_json()}

    workflow = StateGraph(BookingState)
    workflow.add_node("AvailabilityAgent", availability_node)
    workflow.add_node("BookingAgent", booking_node)
    workflow.add_node("AlternativeAgent", alternative_node)
    workflow.add_edge(START, "AvailabilityAgent")
    workflow.add_conditional_edges(
        "AvailabilityAgent",
        route,
        {"BookingAgent": "BookingAgent", "AlternativeAgent": "AlternativeAgent"},
    )
    workflow.add_edge("BookingAgent", END)
    workflow.add_edge("AlternativeAgent", END)
    return workflow.compile()
"""
    ),
    md("## Step 4: Priority Member - Paris Becomes Available"),
    code(
        """
priority_graph = build_graph(is_priority=True)
priority_result = priority_graph.invoke({"request": "I want to book a hotel in Paris"})
print("check:", priority_result["check"].model_dump_json())
print("result:", priority_result["result"])
"""
    ),
    md("## Step 5: Regular Member - Same Request, Different Outcome"),
    code(
        """
regular_graph = build_graph(is_priority=False)
regular_result = regular_graph.invoke({"request": "I want to book a hotel in Paris"})
print("check:", regular_result["check"].model_dump_json())
print("result:", regular_result["result"])
"""
    ),
    md(
        """
## Summary

- 中间件 = 在工具执行前后拦截并改写结果；这里用"包装工具函数"实现，跨框架通用。
- 同一张图、同一个请求，只因中间件不同就走不同分支——业务规则和编排解耦。
- 需要在**模型调用**层面拦截（而不是工具层面）时，用 `create_react_agent` 的 `pre_model_hook` / `post_model_hook`。
"""
    ),
]

# --------------------------------------------------------------------------- 16

LESSON_16 = [
    md(
        """
# Lesson 16 - Deploying Scalable Agents (LangGraph + DeepSeek)

前面的课都在 notebook 里跑 agent；这一课讲的是**围绕 agent 的那一圈**：让它在生产里安全、便宜、可观测。
这里用 LangGraph + DeepSeek 复刻原教程的 Contoso 客服 agent，8 个关注点：

1. **工具调用**——查订单、开 ticket
2. **RAG**——政策问答
3. **记忆**——跨轮记住客户
4. **模型路由**——简单问题走小模型，复杂问题走大模型
5. **响应缓存**——重复问题不调模型
6. **人工审批**——超过阈值的退款要人签字
7. **评估闸门**——离线测试集不过关就不发布
8. **可观测性**——每个请求一个 OpenTelemetry span

每节自成一体，可以单独跑。
"""
    ),
    md(
        """
## Setup

运行前确认：

1. 仓库根目录 `.env` 里有 `DEEPSEEK_API_KEY`；可选 `DEEPSEEK_BASE_URL`、`DEEPSEEK_MODEL`、
   `DEEPSEEK_SMALL_MODEL`、`DEEPSEEK_LARGE_MODEL`（不设就都等于 `DEEPSEEK_MODEL`）。
2. 已安装依赖：`pip install langgraph langchain-openai python-dotenv opentelemetry-api opentelemetry-sdk`。
3. kernel 选 `venv`。

原教程用 Azure AI Search + Foundry tracing；这里 RAG 用内存政策库（要换向量库见第 5 课的 Chroma / Qdrant），
tracing 用 OpenTelemetry 的内存 exporter。
"""
    ),
    code(BOOTSTRAP),
    md(
        """
## 1. Tools

生产工具会对真实系统做事，这里用普通 Python 函数模拟订单库和工单系统。

注意 `issue_refund` 里的 `interrupt()`：工具执行到这一步会**暂停**，等审批决定回来再继续——
这是 LangGraph 版的 `approval_mode="always_require"`。`REFUND_APPROVAL_THRESHOLD` 划分"策略内自动批准"和"必须人工"。
"""
    ),
    code(
        """
import re
from typing import Annotated

from langchain_core.tools import tool
from langgraph.types import interrupt
from pydantic import Field

ORDERS = {
    "A1001": {"status": "shipped", "total": 42.00, "eta": "2 days"},
    "A1002": {"status": "processing", "total": 128.50, "eta": "5 days"},
    "A1003": {"status": "delivered", "total": 19.99, "eta": "delivered"},
}
TICKETS: list[dict] = []
REFUND_APPROVAL_THRESHOLD = 50.0


@tool
def get_order_status(order_id: Annotated[str, Field(description="The customer's order ID, e.g. A1001")]) -> str:
    \"\"\"Look up the status of a customer order.\"\"\"
    order = ORDERS.get(order_id.upper())
    if not order:
        return f"No order found with ID {order_id}."
    return f"Order {order_id.upper()}: status={order['status']}, total=${order['total']:.2f}, eta={order['eta']}."


@tool
def open_ticket(
    subject: Annotated[str, Field(description="Short subject line for the support ticket")],
    details: Annotated[str, Field(description="Full description of the customer's issue")],
) -> str:
    \"\"\"Open a support ticket for issues that need human follow-up.\"\"\"
    ticket_id = f"T{1000 + len(TICKETS) + 1}"
    TICKETS.append({"id": ticket_id, "subject": subject, "details": details})
    return f"Ticket {ticket_id} opened: {subject}"


def refund_needs_approval(amount: float) -> bool:
    \"\"\"Refunds above the threshold require a human approver.\"\"\"
    return amount > REFUND_APPROVAL_THRESHOLD


@tool
def issue_refund(
    order_id: Annotated[str, Field(description="The order to refund")],
    amount: Annotated[float, Field(description="Refund amount in USD")],
) -> str:
    \"\"\"Issue a refund. Execution pauses for human approval before it runs.\"\"\"
    approved = interrupt({"tool": "issue_refund", "order_id": order_id, "amount": amount})
    if not approved:
        return "Refund was denied by the reviewer."
    return f"Refund of ${amount:.2f} issued for order {order_id.upper()}."


print("Tools defined.")
"""
    ),
    md(
        """
## 2. RAG - Policy Knowledge Base

政策问题应该从权威来源回答，而不是靠模型记忆。这里把一个小知识库包成检索工具。
生产里换成向量库（Chroma / Qdrant / pgvector）即可，接口不变。
"""
    ),
    code(
        """
KNOWLEDGE_BASE = {
    "returns": "Contoso accepts returns within 30 days of delivery for a full refund. Items must be unused and in original packaging.",
    "shipping": "Standard shipping takes 3-5 business days. Express shipping (1-2 days) is available at checkout for an extra fee.",
    "warranty": "All Contoso electronics carry a 12-month limited warranty covering manufacturing defects.",
    "refund_policy": "Refunds are processed to the original payment method within 5 business days of approval. Refunds over $50 require a supervisor's approval.",
}


def _in_memory_search(query: str) -> str:
    q = query.lower()
    hits = [text for key, text in KNOWLEDGE_BASE.items() if key.replace("_", " ") in q or key in q]
    if not hits:
        hits = [text for text in KNOWLEDGE_BASE.values() if any(w in text.lower() for w in q.split())]
    return "\\n".join(hits) if hits else "No matching policy found."


@tool
def search_policies(query: Annotated[str, Field(description="The policy question to look up")]) -> str:
    \"\"\"Search Contoso support policies to answer customer questions.\"\"\"
    return _in_memory_search(query)


print("RAG ready (in-memory policy search).")
"""
    ),
    md(
        """
## 3. Memory

会忘事的客服不是好客服。这里用一个小 dict 存客户画像，并把摘要注入 instructions；
对话内的记忆由 checkpointer + `thread_id` 提供（见下面第 6 节）。
"""
    ),
    code(
        """
CUSTOMER_MEMORY: dict[str, dict] = {
    "cust-42": {"name": "Dana", "tier": "enterprise", "recent_order": "A1002"},
    "cust-99": {"name": "Sam", "tier": "standard", "recent_order": "A1003"},
}


def memory_context(customer_id: str) -> str:
    profile = CUSTOMER_MEMORY.get(customer_id)
    if not profile:
        return "This is a new customer with no history."
    return f"Customer {profile['name']} ({profile['tier']} tier). Most recent order: {profile['recent_order']}."


print(memory_context("cust-42"))
"""
    ),
    md(
        """
## 4 & 5. Model Routing and Response Caching

两个成本杠杆放在同一个请求处理器里：

- **路由**：一个便宜的启发式分类器决定用小模型还是大模型。
- **缓存**：归一化后的重复问题直接走缓存，不调模型。

分类器故意写得很简单；生产里要拿真实流量验证，或换成一次模型调用做分类。
"""
    ),
    code(
        """
SMALL_MODEL_NAME = os.environ.get("DEEPSEEK_SMALL_MODEL", model.model_name)
LARGE_MODEL_NAME = os.environ.get("DEEPSEEK_LARGE_MODEL", model.model_name)

response_cache: dict[str, str] = {}
route_counters = {"small": 0, "large": 0, "cache": 0}


def normalize(query: str) -> str:
    return re.sub(r"\\s+", " ", query.lower().strip())


COMPLEX_SIGNALS = ("refund", "cancel", "complaint", "escalate", "broken", "wrong", "why")


def is_simple(query: str) -> bool:
    \"\"\"Route complex or high-stakes requests to the large model; everything else to the small one.\"\"\"
    q = query.lower()
    if any(signal in q for signal in COMPLEX_SIGNALS):
        return False
    return len(q.split()) <= 20


def choose_model(query: str) -> str:
    return SMALL_MODEL_NAME if is_simple(query) else LARGE_MODEL_NAME


print(f"Small model: {SMALL_MODEL_NAME} | Large model: {LARGE_MODEL_NAME}")
"""
    ),
    md(
        """
## 6 & 8. The Agent, Human Approval, and Observability

把上面的工具装成 agent，并给每个请求包一个 OpenTelemetry span。`handle_support_request` 就是生产请求处理器：
缓存 → 路由 → trace → 运行（需要审批时暂停）→ 写缓存。

人工审批分三步：

1. **agent 暂停**：`issue_refund` 里的 `interrupt()` 抛出中断，run 返回 `__interrupt__`，里面带着想调用的工具和参数。
2. **有人决定**：`review_approval` 对策略内的小额退款自动批准，其余交给人（这里用变量模拟）。
3. **agent 继续**：用 `Command(resume=决定)` 和同一个 `thread_id` 恢复，agent 记得自己刚才要做什么。
"""
    ),
    code(
        """
import uuid

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import create_react_agent
from langgraph.types import Command

# Tracing: OpenTelemetry if installed, else a no-op so the notebook runs anywhere.
try:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    span_exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    trace.set_tracer_provider(provider)
    tracer = trace.get_tracer("contoso-support")
except Exception:  # opentelemetry not installed
    from contextlib import contextmanager

    span_exporter = None

    class _NoopSpan:
        def set_attribute(self, *_args, **_kwargs):
            pass

    class _NoopTracer:
        @contextmanager
        def start_as_current_span(self, _name):
            yield _NoopSpan()

    tracer = _NoopTracer()


SUPPORT_INSTRUCTIONS = (
    "You are Contoso's customer support agent. Be concise, friendly, and accurate. "
    "Use search_policies for policy questions, get_order_status for orders, "
    "open_ticket when a human needs to follow up, and issue_refund for refunds. "
    "Never invent policy details."
)

_TOOLS = [get_order_status, open_ticket, search_policies, issue_refund]
_agents_by_model: dict[str, object] = {}


def agent_for(model_name: str):
    if model_name not in _agents_by_model:
        tier_model = ChatOpenAI(
            base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            api_key=os.environ["DEEPSEEK_API_KEY"],
            model=model_name,
        )
        _agents_by_model[model_name] = create_react_agent(
            tier_model, tools=_TOOLS, checkpointer=InMemorySaver()
        )
    return _agents_by_model[model_name]


# Default agent (used by the evaluation gate, which does not route).
support_agent = agent_for(SMALL_MODEL_NAME)

# The simulated reviewer's decision. Set to False to see how the agent handles a rejected refund.
HUMAN_REVIEWER_APPROVES = True


def review_approval(request: dict) -> bool:
    \"\"\"Decide on a paused tool call. A stand-in for your real approval process.\"\"\"
    amount = float(request.get("amount") or 0)
    if request.get("tool") == "issue_refund" and not refund_needs_approval(amount):
        print(f"[approval] ${amount:.2f} refund is within policy, so it's approved automatically.")
        return True
    decision = "approves" if HUMAN_REVIEWER_APPROVES else "rejects"
    print(f"[approval] {request.get('tool')}({request}) needs a person. The human reviewer {decision} it.")
    return HUMAN_REVIEWER_APPROVES


def handle_support_request(query: str, customer_id: str) -> str:
    # 1. Serve from cache when we can.
    key = normalize(query)
    if key in response_cache:
        route_counters["cache"] += 1
        return response_cache[key]

    # 2. Route by complexity to control cost.
    chosen_model = choose_model(query)
    route_counters["small" if is_simple(query) else "large"] += 1

    # 3. Add per-customer memory to the prompt.
    prompt = f"[Customer context: {memory_context(customer_id)}]\\n\\n{query}"

    # 4. Run inside a trace span for observability.
    agent = agent_for(chosen_model)
    config = {"configurable": {"thread_id": f"{customer_id}:{uuid.uuid4()}"}}
    with tracer.start_as_current_span("support_request") as span:
        span.set_attribute("customer.id", customer_id)
        span.set_attribute("routed.model", chosen_model)
        result = agent.invoke({"messages": [HumanMessage(prompt)]}, config)

        # 5. Human approval: answer each paused tool call, then continue on the same thread.
        while result.get("__interrupt__"):
            request = result["__interrupt__"][0].value
            result = agent.invoke(Command(resume=review_approval(request)), config)

    text = result["messages"][-1].content
    text = text if isinstance(text, str) else str(text)
    response_cache[key] = text
    return text


print("Support agent assembled.")
"""
    ),
    code(
        """
# Try four requests and watch where each one goes.
print(handle_support_request("What is your return window?", "cust-99"))
print("---")
print(handle_support_request("Where is my order A1002?", "cust-42"))
print("---")
print(handle_support_request("Please cancel order A1002 and refund the full amount.", "cust-42"))
print("---")
print(handle_support_request("What is your return window?", "cust-99"))
print("---")
print("Routing counters:", route_counters)

if span_exporter is not None:
    spans = span_exporter.get_finished_spans()
    print(f"\\nTraced spans: {len(spans)}")
    for span in spans[-2:]:
        print(" ", span.name, dict(span.attributes))
"""
    ),
    md(
        """
## 7. Evaluation Gate

发布闸门：离线测试集给 agent 打分，通过率过阈值才允许发布。这里的打分是关键词重合，
保持自包含；生产里用 LLM-as-judge 或评估框架（第 10 课）。
"""
    ),
    code(
        """
import uuid

TEST_CASES = [
    {"input": "How long do I have to return an item?", "expected": ["30 days", "refund"]},
    {"input": "How fast is standard shipping?", "expected": ["3-5", "business days"]},
    {"input": "What is the status of order A1001?", "expected": ["shipped", "A1001"]},
    {"input": "Do your electronics have a warranty?", "expected": ["12-month", "warranty"]},
]


def score_response(actual: str, expected_keywords: list[str]) -> float:
    actual_l = actual.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in actual_l)
    return hits / len(expected_keywords)


def evaluation_gate(test_cases: list[dict], threshold: float = 0.8) -> bool:
    passed = 0
    for case in test_cases:
        config = {"configurable": {"thread_id": f"eval:{uuid.uuid4()}"}}
        result = support_agent.invoke({"messages": [HumanMessage(case["input"])]}, config)
        text = result["messages"][-1].content
        text = text if isinstance(text, str) else str(text)
        s = score_response(text, case["expected"])
        status = "PASS" if s >= 0.5 else "FAIL"
        print(f"[{status}] {case['input']}  (score={s:.0%})")
        if s >= 0.5:
            passed += 1
    pass_rate = passed / len(test_cases)
    print(f"\\nEvaluation pass rate: {pass_rate:.0%} (gate: {threshold:.0%})")
    return pass_rate >= threshold


gate_passed = evaluation_gate(TEST_CASES, threshold=0.8)
print("\\nDeploy allowed:", gate_passed)
"""
    ),
    md(
        """
## Putting It Together: A Simulated Release

评估闸门过了才"发布"。原教程把 agent 版本提升到 Foundry Agent Service；自托管时这一步对应
推镜像 / 更新配置（FastAPI + Docker 之类），闸门逻辑不变。
"""
    ),
    code(
        """
def release(test_cases: list[dict]) -> None:
    print("Running pre-deployment evaluation gate...\\n")
    if evaluation_gate(test_cases, threshold=0.8):
        print("\\n✅ Gate passed — promoting the agent version.")
    else:
        print("\\n❌ Gate failed — release blocked. Fix the agent and re-run.")


release(TEST_CASES)
"""
    ),
    md(
        """
## Summary

你把一个生产客服 agent 的运维骨架全接上了：

- **工具、RAG、记忆**给 agent 能力和上下文；
- **模型路由和缓存**控制延迟与成本；
- **人工审批**（`interrupt()` + `Command(resume=...)`）守住高风险动作；
- **评估闸门**在上线前拦住坏版本；
- **OpenTelemetry tracing**让每个请求可观测。

### Challenge

1. **多模型档位**——加第三档"推理"模型，把投诉/升级路由过去。
2. **扩充评估闸门**——给 `TEST_CASES` 加退款审批场景，确认闸门能拦住回归。
3. **成本感知路由**——按 small / large / cache 估算每请求成本，批量跑完打印成本报告。

下一课走相反方向：在自己机器上用 Foundry Local + Qwen 跑完全离线的 agent。
"""
    ),
]

# --------------------------------------------------------------------------- standalone script

HOTEL_SCRIPT = '''"""Hotel booking conditional workflow with LangGraph + DeepSeek (standalone script).

Mirrors hotel_booking_workflow_sample.py, but uses LangGraph instead of Microsoft Agent
Framework and DeepSeek instead of Azure. Run:  python hotel_booking_workflow_sample_langgraph.py
"""

from __future__ import annotations

import json
import os
from typing import TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

load_dotenv()

CITIES_WITH_ROOMS = ["stockholm", "seattle", "tokyo", "london", "amsterdam"]


class BookingCheckResult(BaseModel):
    destination: str
    has_availability: bool
    message: str


class AlternativeResult(BaseModel):
    alternative_destination: str
    reason: str


class BookingConfirmation(BaseModel):
    destination: str
    action: str
    message: str


@tool
def hotel_booking(destination: str) -> str:
    """Check hotel room availability for a destination city."""
    has_rooms = destination.lower() in CITIES_WITH_ROOMS
    return json.dumps({"has_availability": has_rooms, "destination": destination})


class BookingState(TypedDict):
    request: str
    check: BookingCheckResult
    result: str


def build_graph(model: ChatOpenAI):
    availability_agent = create_react_agent(model, tools=[hotel_booking])
    availability_structured = model.with_structured_output(BookingCheckResult, method="function_calling")
    alternative_structured = model.with_structured_output(AlternativeResult, method="function_calling")
    booking_structured = model.with_structured_output(BookingConfirmation, method="function_calling")

    def availability_node(state: BookingState) -> dict:
        agent_result = availability_agent.invoke(
            {
                "messages": [
                    SystemMessage(
                        "You are a hotel booking assistant that checks room availability. "
                        "Use the hotel_booking tool, then summarize the availability status."
                    ),
                    HumanMessage(state["request"]),
                ]
            }
        )
        answer = agent_result["messages"][-1].content
        check = availability_structured.invoke(
            [
                SystemMessage("Convert the availability answer into the structured result."),
                HumanMessage(answer if isinstance(answer, str) else str(answer)),
            ]
        )
        return {"check": check}

    def route(state: BookingState) -> str:
        return "BookingAgent" if state["check"].has_availability else "AlternativeAgent"

    def booking_node(state: BookingState) -> dict:
        result = booking_structured.invoke(
            [
                SystemMessage("The user has rooms available. Encourage them to book; action should be 'book_now'."),
                HumanMessage(state["check"].model_dump_json()),
            ]
        )
        return {"result": result.model_dump_json()}

    def alternative_node(state: BookingState) -> dict:
        result = alternative_structured.invoke(
            [
                SystemMessage("Suggest an appealing alternative nearby city that has availability."),
                HumanMessage(state["check"].model_dump_json()),
            ]
        )
        return {"result": result.model_dump_json()}

    workflow = StateGraph(BookingState)
    workflow.add_node("AvailabilityAgent", availability_node)
    workflow.add_node("BookingAgent", booking_node)
    workflow.add_node("AlternativeAgent", alternative_node)
    workflow.add_edge(START, "AvailabilityAgent")
    workflow.add_conditional_edges(
        "AvailabilityAgent",
        route,
        {"BookingAgent": "BookingAgent", "AlternativeAgent": "AlternativeAgent"},
    )
    workflow.add_edge("BookingAgent", END)
    workflow.add_edge("AlternativeAgent", END)
    return workflow.compile()


def main() -> None:
    model = ChatOpenAI(
        base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        api_key=os.environ["DEEPSEEK_API_KEY"],
        model=os.environ.get("DEEPSEEK_MODEL", "deepseek-flash"),
    )
    graph = build_graph(model)
    for city in ("Paris", "Stockholm"):
        result = graph.invoke({"request": f"I want to book a hotel in {city}"})
        print(f"\\n=== {city} ===")
        print("check:", result["check"].model_dump_json())
        print("result:", result["result"])


if __name__ == "__main__":
    main()
'''

TARGETS: list[tuple[str, str, list[tuple[str, str]]]] = [
    (
        "14-microsoft-agent-framework/code-samples/14-sequential.ipynb",
        "14-sequential-langgraph-deepseek.ipynb",
        SEQUENTIAL,
    ),
    (
        "14-microsoft-agent-framework/code-samples/14-concurrent.ipynb",
        "14-concurrent-langgraph-deepseek.ipynb",
        CONCURRENT,
    ),
    (
        "14-microsoft-agent-framework/code-samples/14-conditional-workflow.ipynb",
        "14-conditional-workflow-langgraph-deepseek.ipynb",
        CONDITIONAL,
    ),
    (
        "14-microsoft-agent-framework/code-samples/14-handoff.ipynb",
        "14-handoff-langgraph-deepseek.ipynb",
        HANDOFF,
    ),
    (
        "14-microsoft-agent-framework/code-samples/14-human-loop.ipynb",
        "14-human-loop-langgraph-deepseek.ipynb",
        HUMAN_LOOP,
    ),
    (
        "14-microsoft-agent-framework/code-samples/14-middleware.ipynb",
        "14-middleware-langgraph-deepseek.ipynb",
        MIDDLEWARE,
    ),
    (
        "16-deploying-scalable-agents/code_samples/16-python-agent-framework.ipynb",
        "16-python-langgraph-deepseek.ipynb",
        LESSON_16,
    ),
]

SCRIPT_TARGET = (
    "14-microsoft-agent-framework/code-samples/hotel_booking_workflow_sample_langgraph.py",
    HOTEL_SCRIPT,
)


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

    script_path = ROOT / SCRIPT_TARGET[0]
    script_path.write_text(SCRIPT_TARGET[1], encoding="utf-8")
    print(f"wrote {script_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
