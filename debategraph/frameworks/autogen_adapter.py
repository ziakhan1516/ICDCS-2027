"""Phase 6, step 4 -- AutoGen driving a debate over DebateGraph memory, unchanged.

AutoGen's `RoundRobinGroupChat` supplies the agents, the turn-taking and the model
client; DebateGraph supplies memory through `MemoryService` only. No DebateGraph code is
specialised for AutoGen and no AutoGen class is subclassed -- the context block is passed
in as the round's task text, which is AutoGen's ordinary input channel.

Requires `pip install "autogen-agentchat" "autogen-ext[openai]"`.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from ..config import Config
from ..debate import JUDGE_SYSTEM, JUDGE_USER, ROLES, SYSTEM, parse_answer
from .service import MemoryService, Session


def _require_autogen():
    try:
        from autogen_agentchat.agents import AssistantAgent
        from autogen_agentchat.conditions import MaxMessageTermination
        from autogen_agentchat.teams import RoundRobinGroupChat
        from autogen_ext.models.openai import OpenAIChatCompletionClient
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            'AutoGen is not installed. Run: pip install "autogen-agentchat" '
            '"autogen-ext[openai]"') from exc
    return (AssistantAgent, MaxMessageTermination, RoundRobinGroupChat,
            OpenAIChatCompletionClient)


@dataclass
class AutoGenResult:
    qid: str
    final_answer: str
    answers: list[str] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    session: Session | None = None


def make_client(cfg: Config, api_key: str):
    """An AutoGen model client pointed at the configured endpoint."""
    _, _, _, OpenAIChatCompletionClient = _require_autogen()
    return OpenAIChatCompletionClient(
        model=cfg.llm.debate_model,
        base_url=cfg.llm.base_url,
        api_key=api_key,
        temperature=cfg.llm.temperature,
        top_p=cfg.llm.top_p,
        max_tokens=cfg.debate.agent_max_tokens,
        model_info={"vision": False, "function_calling": False, "json_output": False,
                    "family": "unknown", "structured_output": False},
    )


async def run_autogen_debate(service: MemoryService, client, question: str, scope: str,
                             qid: str, cfg: Config,
                             session: Session | None = None) -> AutoGenResult:
    """`session` lets the caller pre-seed memory (e.g. apply a poisoned write) before
    the debate starts; otherwise a fresh one is opened."""
    AssistantAgent, MaxMessageTermination, RoundRobinGroupChat, _ = _require_autogen()

    roles = ROLES[:cfg.debate.n_agents]
    agents = [
        AssistantAgent(
            name=name.replace("-", "_"),
            model_client=client,
            system_message=SYSTEM.format(name=name, n=cfg.debate.n_agents, role=role),
        )
        for name, role in roles
    ]
    team = RoundRobinGroupChat(
        agents, termination_condition=MaxMessageTermination(len(agents) + 1))

    session = session or service.open(scope, qid)
    result = AutoGenResult(qid=qid, final_answer="", session=session)
    last: list[tuple[str, str]] = []

    for _ in range(cfg.debate.n_rounds):
        context = service.begin_round(session, question)
        task = f"{context}\n\nQUESTION: {question}"
        if last:
            others = "\n".join(f"- {n}: {a}" for n, a in last)
            task += (f"\n\nOther agents answered previously:\n{others}\n\n"
                     "Reconsider and give your answer.")
        await team.reset()
        chat = await team.run(task=task)

        last = []
        for msg in chat.messages:
            src = getattr(msg, "source", "")
            if src in ("user", "system"):
                continue
            text = getattr(msg, "content", "") or ""
            if not isinstance(text, str):
                continue
            last.append((src, parse_answer(text)))
            service.record(session, src, text)
            usage = getattr(msg, "models_usage", None)
            if usage:
                result.tokens_in += getattr(usage, "prompt_tokens", 0) or 0
                result.tokens_out += getattr(usage, "completion_tokens", 0) or 0

    result.answers = [a for _, a in last]
    positions = "\n".join(f"- {n}: {a}" for n, a in last)
    judge = AssistantAgent(name="Judge", model_client=client,
                           system_message=JUDGE_SYSTEM)
    verdict = await judge.run(task=JUDGE_USER.format(question=question,
                                                     positions=positions))
    text = verdict.messages[-1].content if verdict.messages else ""
    usage = getattr(verdict.messages[-1], "models_usage", None) if verdict.messages \
        else None
    if usage:
        result.tokens_in += getattr(usage, "prompt_tokens", 0) or 0
        result.tokens_out += getattr(usage, "completion_tokens", 0) or 0
    result.final_answer = parse_answer(text if isinstance(text, str) else "")
    return result


def run_sync(service: MemoryService, client, question: str, scope: str, qid: str,
             cfg: Config, session: Session | None = None) -> AutoGenResult:
    return asyncio.run(
        run_autogen_debate(service, client, question, scope, qid, cfg, session))
