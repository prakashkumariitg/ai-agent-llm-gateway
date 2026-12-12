"""The agent loop, by hand: ask the model, run the tools it requests, feed results back, repeat until it answers.

Hard limits stop runaway loops: max steps, a time budget, and the same call repeated twice in a row.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from agent_gateway.llm import ChatModel
from agent_gateway.tools import ToolRegistry

SYSTEM_PROMPT = """You are the support assistant of a payment app. You help the signed-in user with \
questions about their own account.
Rules:
- Use the tools to look up facts. Never guess balances, amounts or transactions.
- Quote rupee amounts exactly as the tools return them.
- If a tool returns an error, say you could not fetch that information. Do not make it up.
- If the question is not about the user's account or payments, politely say you can only help with
  account questions, and do not answer it.
- Answer in one or two short sentences.
/no_think"""


@dataclass(frozen=True)
class Step:
    kind: str           # "tool_call" | "tool_result" | "answer" | "stopped"
    name: str
    data: object


@dataclass
class AgentResult:
    answer: str
    stopped_reason: str  # "answered" | "max_steps" | "timeout" | "repeated_call"
    steps: list[Step] = field(default_factory=list)


class Agent:
    def __init__(self, llm: ChatModel, tools: ToolRegistry, system_prompt: str = SYSTEM_PROMPT,
                 max_steps: int = 6, time_limit_s: float = 60.0,
                 on_step: Callable[[Step], None] | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.llm = llm
        self.tools = tools
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.time_limit_s = time_limit_s
        self.on_step = on_step or (lambda step: None)
        self.clock = clock

    def run(self, question: str) -> AgentResult:
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": question}]
        steps: list[Step] = []
        started = self.clock()
        last_call: tuple[str, str] | None = None

        def record(step: Step) -> None:
            steps.append(step)
            self.on_step(step)

        def stop(reason: str) -> AgentResult:
            answer = f"Sorry, I couldn't complete that request ({reason.replace('_', ' ')}). Please try again."
            record(Step("stopped", reason, answer))
            return AgentResult(answer, reason, steps)

        for _ in range(self.max_steps):
            if self.clock() - started > self.time_limit_s:
                return stop("timeout")

            reply = self.llm.chat(messages, self.tools.schemas())

            if not reply.tool_calls:                       # no tool requested: this is the final answer
                answer = reply.content or "Sorry, I don't have an answer to that."
                record(Step("answer", "", answer))
                return AgentResult(answer, "answered", steps)

            # Keep the model's request in the history, then run each call and append its result.
            messages.append({"role": "assistant", "content": reply.content,
                             "tool_calls": [{"function": {"name": c.name, "arguments": c.arguments}}
                                            for c in reply.tool_calls]})
            for call in reply.tool_calls:
                signature = (call.name, json.dumps(call.arguments, sort_keys=True, default=str))
                if signature == last_call:
                    return stop("repeated_call")
                last_call = signature

                record(Step("tool_call", call.name, call.arguments))
                result = self.tools.run(call.name, call.arguments)
                record(Step("tool_result", call.name, result))
                messages.append({"role": "tool", "tool_name": call.name,
                                 "content": json.dumps(result, ensure_ascii=False)})

        return stop("max_steps")
