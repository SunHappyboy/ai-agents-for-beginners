"""Offline checks for mini_agent.py (no network, no API key required).

Run with: python -m unittest discover -s tests -p test_mini_agent.py
"""

import inspect
import json
import sys
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any, Literal, Optional, Union

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pydantic import BaseModel  # noqa: E402

from mini_agent import (  # noqa: E402
    MiniClient,
    Tool,
    _build_parameters,
    _json_type,
    tool,
)


def _message(content=None, tool_calls=None, reasoning=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    if reasoning is not None:
        message.reasoning_content = reasoning
    return message


def _tool_call(call_id, name, arguments):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))


def _completion(message):
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _chunk(content=None, tool_calls=None, reasoning=None):
    delta = SimpleNamespace(content=content, tool_calls=tool_calls)
    if reasoning is not None:
        delta.reasoning_content = reasoning
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])


async def _stream(*chunks):
    for chunk in chunks:
        yield chunk


class _FakeChat:
    """Replaces MiniClient.create_chat_completion; records each request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


class SchemaTests(unittest.TestCase):
    def test_optional_and_union(self):
        self.assertEqual(_json_type(Optional[int]), {"type": "integer"})
        self.assertEqual(
            _json_type(Union[int, str]),
            {"anyOf": [{"type": "integer"}, {"type": "string"}]},
        )
        self.assertEqual(_json_type(int | None), {"type": "integer"})

    def test_literal_becomes_enum(self):
        self.assertEqual(_json_type(Literal["a", "b"]), {"type": "string", "enum": ["a", "b"]})
        self.assertEqual(_json_type(Literal[1, "a"]), {"enum": [1, "a"]})

    def test_containers_and_dict(self):
        self.assertEqual(_json_type(list[str]), {"type": "array", "items": {"type": "string"}})
        self.assertEqual(
            _json_type(set[int]),
            {"type": "array", "items": {"type": "integer"}, "uniqueItems": True},
        )
        self.assertEqual(
            _json_type(dict[str, int]),
            {"type": "object", "additionalProperties": {"type": "integer"}},
        )
        self.assertEqual(_json_type(dict[str, Any]), {"type": "object"})
        self.assertEqual(_json_type(set), {"type": "array"})
        self.assertEqual(_json_type(tuple), {"type": "array"})

    def test_variadic_parameters_are_skipped(self):
        def fn(city: Annotated[str, "城市"], *args: int, **kwargs: str) -> str: ...

        params = _build_parameters(fn)
        self.assertEqual(list(params["properties"]), ["city"])
        self.assertEqual(params["required"], ["city"])
        self.assertEqual(params["properties"]["city"]["description"], "城市")

    def test_optional_annotated_description_preserved(self):
        def fn(count: Optional[Annotated[int, "数量"]] = None) -> str: ...

        self.assertEqual(_build_parameters(fn)["properties"]["count"]["description"], "数量")

    def test_unresolved_forward_ref_warns_and_degrades_to_string(self):
        def fn(value: "UndefinedThing") -> str: ...

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            params = _build_parameters(fn)
        self.assertEqual(params["properties"]["value"], {"type": "string"})
        self.assertTrue(any("could not resolve type hints" in str(w.message) for w in caught))


class ToolTests(unittest.TestCase):
    def test_invalid_tool_names_rejected(self):
        with self.assertRaises(ValueError):
            Tool(lambda value: value)
        with self.assertRaises(ValueError):
            tool(lambda value: value)

        def bad(name: str) -> str: ...

        # 模拟非 ASCII 标识符函数名
        bad.__name__ = "天气查询"
        with self.assertRaises(ValueError):
            Tool(bad)

    def test_signature_is_preserved(self):
        def add(a: int, b: int = 1) -> int:
            """add"""
            return a + b

        wrapped = Tool(add)
        self.assertEqual(inspect.signature(wrapped), inspect.signature(add))

    def test_duplicate_tool_names_rejected(self):
        def same(x: int) -> int:
            return x

        client = MiniClient(api_key="test-key", base_url="https://example.invalid")
        with self.assertRaises(ValueError):
            client.as_agent(name="dup", tools=[same, Tool(same)])


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = MiniClient(api_key="test-key", base_url="https://example.invalid")

    def _agent(self, tools=(), instructions="system"):
        return self.client.as_agent(name="agent", instructions=instructions, tools=tools)

    async def test_tool_loop_stores_messages_and_serializes_model_result(self):
        class Plan(BaseModel):
            city: str
            days: int

        @tool
        def make_plan(city: str) -> Plan:
            """make a plan"""
            return Plan(city=city, days=2)

        fake = _FakeChat([
            _completion(_message(None, [_tool_call("call_1", "make_plan", '{"city": "Rome"}')])),
            _completion(_message("done")),
        ])
        self.client.create_chat_completion = fake.create
        agent = self._agent([make_plan])

        response = await agent.run("plan please")

        self.assertEqual(str(response), "done")
        self.assertEqual(json.loads(response.tool_calls[0]["result"]), {"city": "Rome", "days": 2})
        roles = [m["role"] for m in fake.calls[-1]["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "tool", "assistant"])

    async def test_max_turns_guard(self):
        ran = []

        @tool
        def counted(x: str) -> str:
            ran.append(x)
            return "ok"

        def always_tool(**kwargs):
            return _completion(_message(None, [_tool_call("c", "counted", '{"x": "1"}')]))

        fake = _FakeChat([always_tool() for _ in range(5)])
        self.client.create_chat_completion = fake.create
        agent = self._agent([counted])

        with self.assertRaises(RuntimeError):
            await agent.run("loop", max_turns=2)
        self.assertEqual(len(fake.calls), 2)
        # 最后一轮仍要求工具时，在执行工具之前报错
        self.assertEqual(len(ran), 1)

        with self.assertRaises(ValueError):
            agent.run("loop", max_turns=0)

    async def test_stream_tool_fragments_and_reasoning(self):
        @tool
        def get_weather(city: str) -> str:
            """weather"""
            return city + ": sunny"

        fake = _FakeChat([
            _stream(
                _chunk(reasoning="thinking"),
                _chunk(content="Checking. "),
                _chunk(tool_calls=[SimpleNamespace(index=0, id="call_1",
                                                    function=SimpleNamespace(name="get_weather", arguments='{"city":'))]),
                _chunk(tool_calls=[SimpleNamespace(index=0, id=None,
                                                    function=SimpleNamespace(name=None, arguments=' "Tokyo"}'))]),
            ),
            _stream(_chunk(content="Sunny.")),
        ])
        self.client.create_chat_completion = fake.create
        agent = self._agent([get_weather], instructions="")

        chunks = [chunk async for chunk in agent.run("weather?", stream=True)]

        self.assertEqual(chunks, ["Checking. ", "Sunny."])
        assistant = fake.calls[1]["messages"][1]
        self.assertEqual(assistant["role"], "assistant")
        self.assertEqual(assistant["reasoning_content"], "thinking")
        self.assertEqual(assistant["tool_calls"][0]["function"]["arguments"], '{"city": "Tokyo"}')

    async def test_stream_max_turns_guard(self):
        @tool
        def ping(x: str) -> str:
            return x

        fake = _FakeChat([
            _stream(_chunk(tool_calls=[SimpleNamespace(index=0, id="c",
                                                       function=SimpleNamespace(name="ping", arguments='{"x":"a"}'))]))
            for _ in range(5)
        ])
        self.client.create_chat_completion = fake.create
        agent = self._agent([ping], instructions="")

        with self.assertRaises(RuntimeError):
            async for _ in agent.run("loop", stream=True, max_turns=2):
                pass

    async def test_async_approval_callback(self):
        calls = []

        @tool(approval_mode="always_require")
        def delete(x: str) -> str:
            calls.append(x)
            return "deleted " + x

        agent = self._agent([delete], instructions="")

        async def deny(tool_obj, args):
            return False

        self.client.approval_callback = deny
        content, _ = await agent._invoke_tool("delete", '{"x": "secret"}')
        self.assertEqual(content, "Tool call denied by the user.")
        self.assertEqual(calls, [])

        async def allow(tool_obj, args):
            return True

        self.client.approval_callback = allow
        content, _ = await agent._invoke_tool("delete", '{"x": "secret"}')
        self.assertEqual(content, "deleted secret")

        def broken(tool_obj, args):
            raise EOFError("no stdin")

        self.client.approval_callback = broken
        content, _ = await agent._invoke_tool("delete", '{"x": "secret"}')
        self.assertTrue(content.startswith("Tool call denied: approval callback failed"))

    async def test_reasoning_content_passed_back_non_stream(self):
        @tool
        def ping(x: str) -> str:
            return x

        fake = _FakeChat([
            _completion(_message(None, [_tool_call("call_1", "ping", '{"x":"a"}')], reasoning="think-1")),
            _completion(_message("final", reasoning="think-2")),
        ])
        self.client.create_chat_completion = fake.create
        agent = self._agent([ping])
        session = agent.create_session()

        await agent.run("q", session=session)

        assistant = fake.calls[1]["messages"][2]
        self.assertEqual(assistant["reasoning_content"], "think-1")
        self.assertEqual(session.messages[-1]["reasoning_content"], "think-2")

    async def test_structured_output_strips_fences_and_updates_session(self):
        class Answer(BaseModel):
            answer: str

        fake = _FakeChat([
            _completion(_message("prose answer")),
            _completion(_message('```json\n{"answer": "42"}\n```')),
        ])
        self.client.create_chat_completion = fake.create
        agent = self._agent(instructions="sys")
        session = agent.create_session()

        response = await agent.run("q", session=session, options={"response_format": Answer})

        self.assertEqual(response.value, Answer(answer="42"))
        self.assertEqual(response.text, '{"answer": "42"}')
        self.assertEqual(session.messages[-1]["content"], '{"answer": "42"}')
        self.assertNotIn("tools", fake.calls[1])
        self.assertEqual(fake.calls[1]["response_format"], {"type": "json_object"})

    async def test_structured_output_retries_once(self):
        class Plan(BaseModel):
            city: str
            days: int

        fake = _FakeChat([
            _completion(_message("prose")),
            _completion(_message("not json")),
            _completion(_message('{"city":"Rome","days":4}')),
        ])
        self.client.create_chat_completion = fake.create
        agent = self._agent(instructions="sys")

        response = await agent.run("q", options={"response_format": Plan})

        self.assertEqual(response.value, Plan(city="Rome", days=4))
        self.assertEqual(len(fake.calls), 3)

    async def test_invalid_response_format_fails_before_model_call(self):
        fake = _FakeChat([_completion(_message("unused"))])
        self.client.create_chat_completion = fake.create
        agent = self._agent()

        with self.assertRaises(TypeError):
            await agent.run("q", options={"response_format": dict})
        self.assertEqual(fake.calls, [])

    def test_env_values_are_stripped(self):
        import os
        from unittest.mock import patch

        with patch.dict(os.environ, {
            "DEEPSEEK_BASE_URL": "  https://example.com/v1/  ",
            "DEEPSEEK_MODEL": "  some-model  ",
        }):
            client = MiniClient(api_key="k")
        self.assertEqual(client.base_url, "https://example.com/v1")
        self.assertEqual(client.model, "some-model")


if __name__ == "__main__":
    unittest.main()
