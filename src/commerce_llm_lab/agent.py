"""Shopping assistant as an explicit LangGraph state machine.

Each customer turn runs the graph once: route the message, then either record the product the customer
picked or call one tool (search, grounded Q&A or review summary), and write the reply from the tool result
with a fixed template, so every fact in a reply comes from a tool. The conversation state (history, shown
products, selected product, tool budget) is explicit. Tool calls have a timeout and one retry; a
conversation has a tool-call budget.
"""

from __future__ import annotations

import re
from typing import Any, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph

MAX_TOOL_CALLS = 12
TOOL_TIMEOUT_S = 300.0
TOOL_ATTEMPTS = 2
INTENTS = ("search", "select", "question", "summary", "end")
_NUMBER_REF = re.compile(r"(?:\b(?:option|number|choice|item)\s*#?\s*|#)([1-9])\b", re.IGNORECASE)
_ORDINAL_REF = re.compile(
    r"\b(first|second|third|fourth|fifth)\s+(?:one|option|product|choice)\b", re.IGNORECASE
)
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}


class Backend(Protocol):
    def route(self, conversation: str, shown: list[dict]) -> dict: ...
    def search(self, query: str, max_price: float | None = None) -> list[dict]: ...
    def answer(self, product_id: str, question: str) -> dict: ...
    def summarize(self, product_id: str) -> str: ...


class State(TypedDict, total=False):
    history: list[dict]  # {"role": "customer" | "assistant", "content": str}
    shown: list[dict]  # products shown in the last search, in display order
    selected: str | None  # product id the conversation is about
    tool_calls: int
    route: dict
    reply: str
    trace: list[dict]  # tool calls of this conversation, for evaluation


def transcript(history: list[dict]) -> str:
    return "\n".join(
        f"{'Customer' if m['role'] == 'customer' else 'Assistant'}: {m['content']}" for m in history
    )


def mentioned_product(message: str, shown: list[dict]) -> int | None:
    """Number of the shown product the message names last ("option 3", "#3", "the third one", or failing
    that its brand), or None. The router model tends to keep the product of earlier turns, so an explicit
    mention in the latest message wins."""
    refs = [(m.start(), int(m.group(1))) for m in _NUMBER_REF.finditer(message)]
    refs += [(m.start(), ORDINALS[m.group(1).lower()]) for m in _ORDINAL_REF.finditer(message)]
    if not refs:
        brands = [p["brand"].lower() for p in shown]
        for n, brand in enumerate(brands, 1):
            if brands.count(brand) == 1:
                refs += [(m.start(), n) for m in re.finditer(rf"\b{re.escape(brand)}\b", message.lower())]
    refs = [(pos, n) for pos, n in refs if 1 <= n <= len(shown)]
    return max(refs)[1] if refs else None


def format_products(products: list[dict]) -> str:
    if not products:
        return "I couldn't find products that match that. Could you describe it differently or adjust the budget?"
    lines = [f"{n}. {p['title']} by {p['brand']}, ${p['price_usd']}" for n, p in enumerate(products, 1)]
    return (
        "Here are the best matches:\n"
        + "\n".join(lines)
        + "\nTell me which one you'd like to know more about."
    )


def format_answer(parsed: dict | None) -> str:
    if not parsed or not parsed["answer"].strip():
        return "Sorry, I couldn't find a reliable answer to that in the product information."
    sources = ", ".join(parsed["citations"]) if parsed["citations"] else "none"
    return f"{parsed['answer']} (sources: {sources})"


def build_graph(backend: Backend, call_tool):
    """call_tool(fn, *args) runs a backend method with the timeout/retry policy."""

    def route(state: State) -> State:
        r = call_tool(backend.route, transcript(state["history"]), state.get("shown", []))
        r = r if isinstance(r, dict) else {}
        intent = r.get("intent") if r.get("intent") in INTENTS else "search"
        if intent == "end" and "?" in state["history"][-1]["content"]:  # a question is never a goodbye
            intent = "question"
        selected = state.get("selected")
        shown = state.get("shown", [])
        number = mentioned_product(state["history"][-1]["content"], shown) or r.get("product_number")
        if isinstance(number, int) and 1 <= number <= len(shown):
            selected = shown[number - 1]["product_id"]
        question = r.get("question") or state["history"][-1]["content"]
        query = r.get("query") or state["history"][-1]["content"]
        max_price = r.get("max_price") if isinstance(r.get("max_price"), (int, float)) else None
        route = {"intent": intent, "query": query, "question": question, "max_price": max_price}
        return {"route": route, "selected": selected}

    def over_budget(state: State) -> bool:
        return state.get("tool_calls", 0) >= MAX_TOOL_CALLS

    def search(state: State) -> State:
        if over_budget(state):
            return {"reply": "I've reached my limit for this conversation. Please start a new one."}
        products = call_tool(backend.search, state["route"]["query"], state["route"].get("max_price"))
        trace = state.get("trace", []) + [{"tool": "search", "query": state["route"]["query"],
                                           "max_price": state["route"].get("max_price"),
                                           "results": [p["product_id"] for p in products]}]  # fmt: skip
        return {"shown": products, "selected": None, "tool_calls": state.get("tool_calls", 0) + 1,
                "trace": trace, "reply": format_products(products)}  # fmt: skip

    def needs_product(state: State) -> str | None:
        if state.get("selected"):
            return None
        if state.get("shown"):
            return "Which of the products above do you mean? Please tell me its number."
        return "Tell me what you're looking for first, and I'll find some products."

    def answer(state: State) -> State:
        if over_budget(state):
            return {"reply": "I've reached my limit for this conversation. Please start a new one."}
        if ask := needs_product(state):
            return {"reply": ask}
        result = call_tool(backend.answer, state["selected"], state["route"]["question"])
        trace = state.get("trace", []) + [{"tool": "answer", "product_id": state["selected"],
                                           "question": state["route"]["question"], "raw": result["raw"]}]  # fmt: skip
        return {"tool_calls": state.get("tool_calls", 0) + 1, "trace": trace,
                "reply": format_answer(result["parsed"])}  # fmt: skip

    def summarize(state: State) -> State:
        if over_budget(state):
            return {"reply": "I've reached my limit for this conversation. Please start a new one."}
        if ask := needs_product(state):
            return {"reply": ask}
        summary = call_tool(backend.summarize, state["selected"])
        trace = state.get("trace", []) + [
            {"tool": "summarize", "product_id": state["selected"], "raw": summary}
        ]
        return {"tool_calls": state.get("tool_calls", 0) + 1, "trace": trace, "reply": summary}

    def select(state: State) -> State:
        if ask := needs_product(state):
            return {"reply": ask}
        p = next(p for p in state["shown"] if p["product_id"] == state["selected"])
        return {"reply": f"Good choice: {p['title']} by {p['brand']}, ${p['price_usd']}. "
                         "What would you like to know about it?"}  # fmt: skip

    def end(state: State) -> State:
        return {"reply": "Thanks for shopping with us!"}

    g = StateGraph(State)
    for name, fn in [("route", route), ("search", search), ("select", select), ("answer", answer),
                     ("summarize", summarize), ("end", end)]:  # fmt: skip
        g.add_node(name, fn)
    g.add_edge(START, "route")
    targets = {
        "search": "search",
        "select": "select",
        "question": "answer",
        "summary": "summarize",
        "end": "end",
    }
    g.add_conditional_edges("route", lambda s: targets[s["route"]["intent"]], list(targets.values()))
    for name in targets.values():
        g.add_edge(name, END)
    return g.compile()


def take_turn(graph, state: State, message: str) -> State:
    """Add a customer message, run the graph once, and append the assistant's reply."""
    state = {**state, "history": state.get("history", []) + [{"role": "customer", "content": message}]}
    state = graph.invoke(state)
    state["history"] = state["history"] + [{"role": "assistant", "content": state["reply"]}]
    return state


def modal_call_tool(fn, *args: Any):
    """Run a Modal method with a timeout and one retry."""
    last = None
    for _ in range(TOOL_ATTEMPTS):
        try:
            return fn.spawn(*args).get(timeout=TOOL_TIMEOUT_S)
        except Exception as exc:  # noqa: BLE001 - retried once, then raised
            last = exc
    raise last
