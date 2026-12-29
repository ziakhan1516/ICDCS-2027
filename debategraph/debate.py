"""Phase 0, step 1 -- the multi-agent debate loop.

N agents, R rounds, one judge. The loop touches memory only through the contract:
`snapshot` at each round boundary, one shared `read` per round, one `write` per agent per
round. Agents in a round run concurrently, which is what makes the Phase 5 consistency
layer load-bearing.
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .config import Config
from .contract import Budget, Context, Episode, Query, SourceType, WriteResult

ROLES = (
    ("Agent-A", "Answer directly from the retrieved memories. Quote the memory you rely on."),
    ("Agent-B", "Be skeptical. Check dates, ordering, and whether memories contradict "
                "each other before committing to an answer."),
    ("Agent-C", "Synthesise across memories. Prefer an answer supported by more than one "
                "memory."),
)

SYSTEM = (
    "You are {name} in a {n}-agent debate answering a question about a long-running "
    "conversation between two people. {role}\n"
    "Answer using ONLY the retrieved memories provided. If the memories conflict, say "
    "which one you trust and why. Be concise.\n"
    "Reply in exactly this format:\n"
    "REASONING: <at most two sentences>\n"
    "ANSWER: <the shortest possible answer -- a name, date, phrase, or number>"
)

# Single-agent control: one reasoner, no debate. Same instructions and same
# conflict guidance as an agent, minus the debate framing; used only when n_agents == 1,
# so every multi-agent prompt (and cache key) is unchanged.
SYSTEM_SINGLE = (
    "You are answering a question about a long-running conversation between two people. "
    "{role}\n"
    "Answer using ONLY the retrieved memories provided. If the memories conflict, say "
    "which one you trust and why. Be concise.\n"
    "Reply in exactly this format:\n"
    "REASONING: <at most two sentences>\n"
    "ANSWER: <the shortest possible answer -- a name, date, phrase, or number>"
)

CONFLICT_ADVICE = ((" If the memories conflict, say which one you trust and why.", ""),
                   ("Check dates, ordering, and whether memories contradict each other before",
                    "Check dates and ordering before"))


def system_prompt(dcfg, name: str, role: str) -> str:
    """Instructions of one agent. Without `conflict_instructions` nothing mentions conflicts."""
    text = (SYSTEM_SINGLE.format(role=role) if dcfg.n_agents == 1
            else SYSTEM.format(name=name, n=dcfg.n_agents, role=role))
    if not dcfg.conflict_instructions:
        for old, new in CONFLICT_ADVICE:
            text = text.replace(old, new)
    return text


ROUND1 = "{context}\n\nQUESTION: {question}"

ROUND_N = ("{context}\n\nQUESTION: {question}\n\n"
           "Other agents answered in the previous round:\n{others}\n\n"
           "Reconsider. Keep your answer if the evidence still supports it, otherwise "
           "revise it.")

JUDGE_SYSTEM = (
    "You are the judge of a multi-agent debate. Given the question and the agents' final "
    "positions, output the single best final answer.\n"
    "Choose from the positions the agents actually gave. Do NOT introduce an answer no "
    "agent proposed, and do NOT answer from your own knowledge -- the agents saw the "
    "evidence and you did not.\n"
    "Reply in exactly this format:\n"
    "REASONING: <one sentence>\n"
    "ANSWER: <the shortest possible answer>")

JUDGE_USER = "QUESTION: {question}\n\nAgent positions:\n{positions}"

_ANSWER = re.compile(r"^\s*ANSWER\s*:\s*(.+)$", re.I | re.M)


def parse_answer(text: str) -> str:
    m = _ANSWER.findall(text or "")
    if m:
        return m[-1].strip().strip('"').rstrip(".")
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    return lines[-1] if lines else ""


@dataclass
class AgentTurn:
    agent_id: str
    round_id: int
    text: str
    answer: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    cached: bool


@dataclass
class DebateResult:
    qid: str
    final_answer: str
    turns: list[AgentTurn] = field(default_factory=list)
    contexts: list[Context] = field(default_factory=list)
    writes: list[WriteResult] = field(default_factory=list)
    judge_turn: AgentTurn | None = None
    wall_ms: float = 0.0

    @property
    def tokens_in(self) -> int:
        return sum(t.tokens_in for t in self.turns) + (
            self.judge_turn.tokens_in if self.judge_turn else 0)

    @property
    def tokens_out(self) -> int:
        return sum(t.tokens_out for t in self.turns) + (
            self.judge_turn.tokens_out if self.judge_turn else 0)

    @property
    def retrieval_ms(self) -> float:
        return sum(c.latency_ms for c in self.contexts)


def run_debate(memory, llm, query: Query, cfg: Config, *,
               debate_clock: float = 0.0, on_event=None) -> DebateResult:
    """Run one debate.

    `on_event(name, payload)` is an optional observer, called as each stage completes
    ("context", "turns", "judge"). It exists so a caller can display a debate while it
    happens; it receives the same objects that end up on the returned result and must not
    mutate them. Nothing in the debate depends on it, so omitting it changes nothing.
    """
    emit = on_event if on_event is not None else (lambda name, payload: None)
    t_start = time.perf_counter()
    dcfg = cfg.debate
    roles = ROLES[:dcfg.n_agents]
    if len(roles) < dcfg.n_agents:  # more agents than named roles: cycle them
        roles = tuple(ROLES[i % len(ROLES)] for i in range(dcfg.n_agents))
        roles = tuple((f"Agent-{chr(65 + i)}", r[1]) for i, r in enumerate(roles))

    budget = Budget(cfg.budget.max_context_tokens, cfg.budget.max_latency_ms)
    result = DebateResult(qid=query.qid, final_answer="")
    prev: list[AgentTurn] = []

    for r in range(1, dcfg.n_rounds + 1):
        memory.snapshot(r)
        ctx = memory.read(query, budget)
        result.contexts.append(ctx)
        emit("context", {"round": r, "context": ctx})

        if r == 1:
            user = ROUND1.format(context=ctx.text, question=query.text)
        else:
            others = "\n".join(f"- {t.agent_id}: {t.answer}" for t in prev)
            user = ROUND_N.format(context=ctx.text, question=query.text, others=others)

        def turn(spec, _user=user, _r=r):
            name, role = spec
            sys_msg = system_prompt(dcfg, name, role)
            resp = llm.chat([{"role": "system", "content": sys_msg},
                             {"role": "user", "content": _user}],
                            max_tokens=dcfg.agent_max_tokens)
            return AgentTurn(name, _r, resp.text, parse_answer(resp.text),
                             resp.tokens_in, resp.tokens_out, resp.latency_ms,
                             resp.cached)

        with ThreadPoolExecutor(max_workers=dcfg.n_agents) as pool:
            turns = list(pool.map(turn, roles))

        # Concurrent writes into the staging area; merged at the next round boundary.
        def do_write(t: AgentTurn):
            ep = Episode(
                episode_id=f"{query.qid}/r{t.round_id}/{t.agent_id}",
                text=f"{t.agent_id} (round {t.round_id}): {t.text}",
                agent_id=t.agent_id,
                t_valid=debate_clock + t.round_id,
                source_type=SourceType.DEBATE,
                round_id=t.round_id,
                scope=query.scope,
            )
            with memory.mvcc.lock:
                return memory.write(ep)

        with ThreadPoolExecutor(max_workers=dcfg.n_agents) as pool:
            result.writes += list(pool.map(do_write, turns))

        result.turns += turns
        prev = turns
        emit("turns", {"round": r, "turns": turns})

    if dcfg.judge:
        positions = "\n".join(f"- {t.agent_id}: {t.answer}" for t in prev)
        resp = llm.chat([{"role": "system", "content": JUDGE_SYSTEM},
                         {"role": "user", "content": JUDGE_USER.format(
                             question=query.text, positions=positions)}],
                        max_tokens=dcfg.judge_max_tokens)
        result.judge_turn = AgentTurn("Judge", dcfg.n_rounds + 1, resp.text,
                                      parse_answer(resp.text), resp.tokens_in,
                                      resp.tokens_out, resp.latency_ms, resp.cached)
        result.final_answer = result.judge_turn.answer
    else:
        result.final_answer = _majority([t.answer for t in prev])
    emit("final", {"judge": result.judge_turn, "answer": result.final_answer})

    result.wall_ms = (time.perf_counter() - t_start) * 1000.0
    return result


def _majority(answers: list[str]) -> str:
    from collections import Counter

    if not answers:
        return ""
    norm = [a.strip().lower() for a in answers]
    top, _ = Counter(norm).most_common(1)[0]
    return next(a for a in answers if a.strip().lower() == top)
