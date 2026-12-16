"""mini_agent - 不用 Microsoft Agent Framework 的最小 agent 运行时。

目的：让本课程的 "轻量" notebook 脱离 Azure / MAF，直接跑 DeepSeek（任意 OpenAI 兼容端点），
同时保留课程里的写法：

    @tool(approval_mode="never_require")          # docstring + 类型注解 -> JSON Schema
    agent = client.as_agent(name=..., instructions=..., tools=[...])
    response = await agent.run("...")              # str(response) 是文本
    async for chunk in agent.run("...", stream=True): ...
    session = agent.create_session(); await agent.run("...", session=session)
    result = await agent.run("...", options={"response_format": PydanticModel})  # result.value
    result = await agent.run("...", max_turns=10)  # 限制模型调用轮数（默认 10），防止工具循环失控

环境变量（从仓库根目录 .env 读取）：
    DEEPSEEK_API_KEY   必填
    DEEPSEEK_BASE_URL  默认 https://api.deepseek.com
    DEEPSEEK_MODEL     默认 deepseek-flash

与 MAF 的差异（刻意保持最小）：
    - 结构化输出用 Chat Completions 的 response_format={"type": "json_object"} + schema 提示，
      再用 pydantic 校验（DeepSeek Chat Completions 不接受 json_schema）。
    - 工具审批是同步阻塞的 input()，没有 MAF 的暂停/恢复线程。
    - 工具异常会作为 tool 消息回给模型，让模型自行纠正。
"""

from __future__ import annotations

import inspect
import json
import os
import re
import types
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Union, get_args, get_origin, get_type_hints

from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError

__all__ = [
    "Agent",
    "AgentResponse",
    "AgentSession",
    "MiniClient",
    "Tool",
    "load_env",
    "preflight",
    "tool",
]

_JSON_TYPES: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    tuple: "array",
    set: "array",
    frozenset: "array",
    dict: "object",
}

# 工具名需满足 OpenAI / DeepSeek 的 function name 约束；这里按更严格的 64 字符上限校验。
_TOOL_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


# --------------------------------------------------------------------------- env


def _repo_root() -> Path:
    for candidate in (Path.cwd(), *Path.cwd().parents):
        if (candidate / "course_auth.py").is_file() or (candidate / "requirements.txt").is_file():
            return candidate
    return Path.cwd()


def load_env(path: str | os.PathLike[str] | None = None) -> None:
    """加载仓库根目录的 .env（notebook 可能从任意目录启动）。"""
    from dotenv import load_dotenv

    load_dotenv(Path(path) if path else _repo_root() / ".env")


# --------------------------------------------------------------------------- tools


def _split_annotated(annotation: Any) -> tuple[Any, tuple[Any, ...]]:
    """``Annotated[T, ...]`` -> ``(T, metadata)``；其他类型原样返回。

    用 ``__metadata__`` 判断而不是 ``get_origin(...) is Annotated``：``__metadata__``
    是 Annotated 的规范标记，不依赖 ``get_origin`` 在不同 Python / typing_extensions
    版本间的行为差异（Python 3.9+ 的标准库 ``get_origin`` 也返回 ``Annotated``）。
    """
    metadata = getattr(annotation, "__metadata__", None)
    if metadata is not None:
        return annotation.__origin__, tuple(metadata)
    return annotation, ()


def _json_type(annotation: Any) -> dict[str, Any]:
    """类型注解 -> JSON Schema 片段（标量 / 容器 / Optional[T] / Union / Literal / pydantic 模型）。"""
    if annotation is inspect.Parameter.empty or annotation is Any:
        return {"type": "string"}
    annotation, _ = _split_annotated(annotation)

    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is Union or isinstance(annotation, types.UnionType):
        concrete = [arg for arg in args if arg is not type(None)]
        if not concrete:
            return {"type": "string"}
        if len(concrete) == 1:
            return _json_type(concrete[0])
        return {"anyOf": [_json_type(arg) for arg in concrete]}
    if origin is Literal:
        values = list(args)
        schema: dict[str, Any] = {"enum": values}
        scalar_types = {_JSON_TYPES.get(type(value)) for value in values if value is not None}
        if values and None not in values and len(scalar_types) == 1 and None not in scalar_types:
            schema["type"] = scalar_types.pop()
        return schema
    if origin in (list, set, frozenset, tuple):
        schema = {"type": "array", "items": _json_type(args[0]) if args else {"type": "string"}}
        if origin in (set, frozenset):
            schema["uniqueItems"] = True
        return schema
    if origin is dict:
        schema = {"type": "object"}
        if len(args) >= 2 and args[1] is not Any:
            schema["additionalProperties"] = _json_type(args[1])
        return schema
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation.model_json_schema()
    return {"type": _JSON_TYPES.get(annotation, "string")}


def _description_from(annotation: Any) -> str | None:
    """取出 ``Annotated[T, "描述", ...]`` 里的字符串描述；Union/Optional 成员里的也支持。"""
    annotation, metadata = _split_annotated(annotation)
    description = next((meta for meta in metadata if isinstance(meta, str)), None)
    if description is not None:
        return description
    if get_origin(annotation) is Union or isinstance(annotation, types.UnionType):
        for arg in get_args(annotation):
            description = _description_from(arg)
            if description is not None:
                return description
    return None


def _param_schema(param: inspect.Parameter) -> dict[str, Any]:
    annotation, _ = _split_annotated(param.annotation)
    description = _description_from(param.annotation)

    schema = _json_type(annotation)
    if description:
        schema["description"] = description
    return schema


def _build_parameters(fn: Callable[..., Any]) -> dict[str, Any]:
    # get_type_hints 解析字符串注解（``from __future__ import annotations``）并保留 Annotated 元数据。
    try:
        hints = get_type_hints(fn, include_extras=True)
    except Exception as exc:  # 注解里有无法解析的前向引用时退回原始注解
        warnings.warn(
            f"mini_agent: could not resolve type hints for {getattr(fn, '__name__', fn)!r} "
            f"({type(exc).__name__}: {exc}); falling back to raw annotations.",
            stacklevel=2,
        )
        hints = {}

    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, param in inspect.signature(fn).parameters.items():
        if name in {"self", "cls"}:
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue  # *args / **kwargs 无法用 JSON 对象表达，模型也不能按 schema 传它们
        annotation = hints.get(name, param.annotation)
        properties[name] = _param_schema(param.replace(annotation=annotation))
        if param.default is inspect.Parameter.empty:
            required.append(name)
    return {"type": "object", "properties": properties, "required": required}


class Tool:
    """一个可被模型调用的 Python 函数。"""

    def __init__(self, fn: Callable[..., Any], approval_mode: str = "never_require") -> None:
        if approval_mode not in {"never_require", "always_require"}:
            raise ValueError(f"approval_mode must be 'never_require' or 'always_require', got {approval_mode!r}")
        self.fn = fn
        self.name = fn.__name__
        if not _TOOL_NAME_RE.match(self.name):
            raise ValueError(
                f"tool name {self.name!r} is invalid for the API; use letters, digits, '_' or '-' (max 64 chars)."
            )
        self.approval_mode = approval_mode
        self.description = (inspect.getdoc(fn) or "").strip()
        self.parameters = _build_parameters(fn)
        self.__doc__ = fn.__doc__
        self.__signature__ = inspect.signature(fn)  # 让 inspect.signature(Tool 实例) 返回原函数签名

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.fn(*args, **kwargs)

    @property
    def spec(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return f"Tool(name={self.name!r}, approval_mode={self.approval_mode!r})"


def tool(
    fn: Callable[..., Any] | None = None,
    *,
    approval_mode: str = "never_require",
) -> Tool | Callable[[Callable[..., Any]], Tool]:
    """把函数变成工具。用法：``@tool`` 或 ``@tool(approval_mode="always_require")``。"""

    def wrap(func: Callable[..., Any]) -> Tool:
        return Tool(func, approval_mode)

    return wrap(fn) if fn is not None else wrap


# --------------------------------------------------------------------------- session / response


class AgentSession:
    """一次对话的消息历史（对应 MAF 的 ``agent.create_session()``）。"""

    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []


@dataclass
class AgentResponse:
    text: str
    value: Any = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

    def __str__(self) -> str:
        return self.text


# --------------------------------------------------------------------------- client / agent


def _default_approval(tool_obj: Tool, args: dict[str, Any]) -> bool:
    print(f"\n[approval] {tool_obj.name}({json.dumps(args, ensure_ascii=False)})")
    return input("Approve this tool call? [y/N] ").strip().lower() in {"y", "yes"}


def _strip_code_fence(text: str) -> str:
    """去掉模型偶尔包在 JSON 外层的 ``` / ```json 代码围栏。"""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


class MiniClient:
    """OpenAI 兼容的 chat completions 客户端（DeepSeek 默认）。"""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        approval_callback: Callable[[Tool, dict[str, Any]], bool] | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY", "").strip()
        if not self.api_key:
            raise RuntimeError("Set DEEPSEEK_API_KEY in the repo-root .env before creating a client.")
        self.base_url = (base_url or os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").strip().rstrip("/")
        self.model = (model or os.getenv("DEEPSEEK_MODEL") or "deepseek-flash").strip()
        self.approval_callback = approval_callback or _default_approval
        self._client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)

    async def create_chat_completion(self, **kwargs: Any) -> Any:
        """调用 Chat Completions（Agent 通过它发请求，测试也可整体替换）。"""
        return await self._client.chat.completions.create(**kwargs)

    async def close(self) -> None:
        """关闭底层 HTTP 客户端。"""
        await self._client.close()

    def as_agent(self, name: str = "Agent", instructions: str = "", tools: Any = ()) -> "Agent":
        return Agent(self, name=name, instructions=instructions, tools=tools)


class Agent:
    def __init__(self, client: MiniClient, name: str, instructions: str, tools: Any) -> None:
        self.client = client
        self.name = name
        self.instructions = instructions
        self.tools: list[Tool] = [item if isinstance(item, Tool) else Tool(item) for item in tools]
        self._by_name: dict[str, Tool] = {}
        for item in self.tools:
            if item.name in self._by_name:
                raise ValueError(f"duplicate tool name: {item.name!r}")
            self._by_name[item.name] = item

    # -- public API ---------------------------------------------------------

    def create_session(self) -> AgentSession:
        return AgentSession()

    def run(
        self,
        prompt: str,
        session: AgentSession | None = None,
        options: dict[str, Any] | None = None,
        stream: bool = False,
        max_turns: int = 10,
    ) -> Any:
        """返回 awaitable（``await agent.run(...)``）或异步迭代器（``stream=True``）。

        ``max_turns`` 限制一次 run 内的模型调用轮数（每轮可能包含多次工具调用），
        防止模型反复调用工具导致死循环。
        """
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        options = options or {}
        if stream:
            return self._run_stream(prompt, session, options, max_turns)
        return self._run_once(prompt, session, options, max_turns)

    # -- internals ----------------------------------------------------------

    def _initial_messages(self, prompt: str, session: AgentSession | None) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        if self.instructions:
            messages.append({"role": "system", "content": self.instructions})
        if session is not None:
            messages.extend(session.messages)
        messages.append({"role": "user", "content": prompt})
        return messages

    def _store(self, session: AgentSession | None, messages: list[dict[str, Any]]) -> None:
        if session is not None:
            session.messages = messages[1:] if self.instructions else messages

    def _request_kwargs(
        self,
        messages: list[dict[str, Any]],
        *,
        stream: bool = False,
        with_tools: bool = True,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"model": self.client.model, "messages": messages}
        if stream:
            kwargs["stream"] = True
        if with_tools and self.tools:
            kwargs["tools"] = [item.spec for item in self.tools]
        if response_format is not None:
            kwargs["response_format"] = response_format
        return kwargs

    async def _complete(
        self,
        messages: list[dict[str, Any]],
        *,
        with_tools: bool = True,
        response_format: dict[str, Any] | None = None,
    ) -> Any:
        kwargs = self._request_kwargs(messages, with_tools=with_tools, response_format=response_format)
        response = await self.client.create_chat_completion(**kwargs)
        return response.choices[0].message

    async def _invoke_tool(self, name: str, arguments: str) -> tuple[str, dict[str, Any]]:
        tool_obj = self._by_name.get(name)
        if tool_obj is None:
            return f"Error: unknown tool {name!r}.", {"name": name, "arguments": arguments, "result": None}
        try:
            args = json.loads(arguments or "{}")
        except json.JSONDecodeError as exc:
            return f"Error: arguments are not valid JSON ({exc}).", {"name": name, "arguments": arguments, "result": None}

        if tool_obj.approval_mode == "always_require":
            try:
                approved = self.client.approval_callback(tool_obj, args)
                if inspect.isawaitable(approved):
                    approved = await approved
            except Exception as exc:  # 默认 input() 在非交互环境会抛 EOFError
                denied = f"Tool call denied: approval callback failed ({type(exc).__name__}: {exc})."
                return denied, {"name": name, "arguments": arguments, "result": denied}
            if not approved:
                denied = "Tool call denied by the user."
                return denied, {"name": name, "arguments": arguments, "result": denied}

        try:
            result = tool_obj(**args)
            if inspect.isawaitable(result):
                result = await result
        except Exception as exc:  # 工具错误回给模型，让它自己纠正
            message = f"Error: {type(exc).__name__}: {exc}"
            return message, {"name": name, "arguments": arguments, "result": message}

        if isinstance(result, str):
            content = result
        elif isinstance(result, BaseModel):
            content = result.model_dump_json()
        else:
            content = json.dumps(result, ensure_ascii=False, default=str)
        return content, {"name": name, "arguments": arguments, "result": content}

    @staticmethod
    def _assistant_dict(message: Any) -> dict[str, Any]:
        data: dict[str, Any] = {"role": "assistant", "content": message.content}
        reasoning = getattr(message, "reasoning_content", None)
        if reasoning:  # DeepSeek thinking 模式要求后续请求原样带回 reasoning_content
            data["reasoning_content"] = reasoning
        if message.tool_calls:
            data["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.function.name, "arguments": call.function.arguments},
                }
                for call in message.tool_calls
            ]
        return data

    async def _run_once(
        self,
        prompt: str,
        session: AgentSession | None,
        options: dict[str, Any],
        max_turns: int = 10,
    ) -> AgentResponse:
        model = options.get("response_format")
        if model is not None and not (isinstance(model, type) and issubclass(model, BaseModel)):
            raise TypeError("options['response_format'] must be a pydantic BaseModel subclass")

        messages = self._initial_messages(prompt, session)
        calls: list[dict[str, Any]] = []

        for turn in range(max_turns):
            message = await self._complete(messages)
            messages.append(self._assistant_dict(message))
            if not message.tool_calls:
                break
            if turn == max_turns - 1:
                raise RuntimeError(f"agent did not finish within max_turns={max_turns} model calls")
            for call in message.tool_calls:
                content, record = await self._invoke_tool(call.function.name, call.function.arguments)
                calls.append(record)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": content})

        text = message.content or ""
        value = None
        if model is not None:
            text, value = await self._structured(messages, model)
            # 让 session 记录最终的结构化输出，而不是之前那段自由文本。
            messages[-1]["content"] = text

        self._store(session, messages)
        return AgentResponse(text=text, value=value, tool_calls=calls)

    async def _structured(self, messages: list[dict[str, Any]], model: Any) -> tuple[str, Any]:
        if not (isinstance(model, type) and issubclass(model, BaseModel)):
            raise TypeError("options['response_format'] must be a pydantic BaseModel subclass")

        schema = json.dumps(model.model_json_schema(), ensure_ascii=False)
        convo = messages + [
            {
                "role": "system",
                "content": (
                    "Reply with a single JSON object that validates against this JSON Schema. "
                    "Do not wrap it in markdown.\n" + schema
                ),
            }
        ]
        last_error = ""
        for _ in range(2):
            message = await self._complete(convo, with_tools=False, response_format={"type": "json_object"})
            raw = _strip_code_fence(message.content or "")
            try:
                return raw, model.model_validate_json(raw)
            except ValidationError as exc:
                last_error = str(exc)
                convo = convo + [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": f"That JSON was invalid: {exc}. Return corrected JSON."},
                ]
        raise RuntimeError(f"model did not return schema-valid JSON twice: {last_error}")

    async def _run_stream(
        self,
        prompt: str,
        session: AgentSession | None,
        options: dict[str, Any],
        max_turns: int = 10,
    ) -> Any:
        if options.get("response_format") is not None:
            response = await self._run_once(prompt, session, options, max_turns)
            yield response.text
            return

        messages = self._initial_messages(prompt, session)
        kwargs = self._request_kwargs(messages, stream=True)

        for turn in range(max_turns):
            stream = await self.client.create_chat_completion(**kwargs)
            text_parts: list[str] = []
            reasoning_parts: list[str] = []
            pending: dict[int, dict[str, str]] = {}

            async for chunk in stream:
                delta = chunk.choices[0].delta if chunk.choices else None
                if delta is None:
                    continue
                if delta.content:
                    text_parts.append(delta.content)
                    yield delta.content
                reasoning = getattr(delta, "reasoning_content", None)
                if reasoning:  # DeepSeek thinking 模式要求后续请求原样带回 reasoning_content
                    reasoning_parts.append(reasoning)
                for call in delta.tool_calls or []:
                    slot = pending.setdefault(call.index, {"id": "", "name": "", "arguments": ""})
                    if call.id:
                        slot["id"] = call.id
                    if call.function:
                        slot["name"] += call.function.name or ""
                        slot["arguments"] += call.function.arguments or ""

            text = "".join(text_parts)
            reasoning_text = "".join(reasoning_parts)
            if not pending:
                final: dict[str, Any] = {"role": "assistant", "content": text}
                if reasoning_text:
                    final["reasoning_content"] = reasoning_text
                messages.append(final)
                self._store(session, messages)
                return

            if turn == max_turns - 1:
                raise RuntimeError(f"agent did not finish within max_turns={max_turns} model calls")

            ordered = [pending[index] for index in sorted(pending)]
            assistant: dict[str, Any] = {
                "role": "assistant",
                "content": text or None,
                "tool_calls": [
                    {
                        "id": slot["id"],
                        "type": "function",
                        "function": {"name": slot["name"], "arguments": slot["arguments"]},
                    }
                    for slot in ordered
                ],
            }
            if reasoning_text:
                assistant["reasoning_content"] = reasoning_text
            messages.append(assistant)
            for slot in ordered:
                content, _ = await self._invoke_tool(slot["name"], slot["arguments"])
                messages.append({"role": "tool", "tool_call_id": slot["id"], "content": content})
            kwargs["messages"] = messages


def preflight() -> MiniClient:
    """notebook 里的 "preflight"：加载 .env 并返回可用客户端。"""
    load_env()
    client = MiniClient()
    print(f"mini_agent ready: {client.base_url} / {client.model}")
    return client
