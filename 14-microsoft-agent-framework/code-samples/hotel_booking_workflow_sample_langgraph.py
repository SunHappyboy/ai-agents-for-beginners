"""Hotel booking conditional workflow with LangGraph + DeepSeek (standalone script).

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
        print(f"\n=== {city} ===")
        print("check:", result["check"].model_dump_json())
        print("result:", result["result"])


if __name__ == "__main__":
    main()
