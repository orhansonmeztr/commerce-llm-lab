import json

from commerce_llm_lab import agent

PRODUCTS = [
    {"product_id": "P1", "title": "Mini Fryer", "brand": "Zor", "price_usd": 30},
    {"product_id": "P2", "title": "Big Fryer", "brand": "Kel", "price_usd": 90},
]


class FakeBackend:
    def __init__(self, routes):
        self.routes = list(routes)
        self.calls = []

    def route(self, conversation, shown):
        return self.routes.pop(0)

    def search(self, query, max_price=None):
        self.calls.append(("search", query) if max_price is None else ("search", query, max_price))
        return PRODUCTS

    def answer(self, product_id, question):
        self.calls.append(("answer", product_id, question))
        parsed = {"answerable": True, "answer": f"About {product_id}.", "citations": ["listing"]}
        return {"raw": json.dumps(parsed), "parsed": parsed}

    def summarize(self, product_id):
        self.calls.append(("summarize", product_id))
        return f"Summary of {product_id} [{product_id}-R01]."


def direct(fn, *args):
    return fn(*args)


def run(routes, messages):
    backend = FakeBackend(routes)
    graph = agent.build_graph(backend, direct)
    state = {}
    for m in messages:
        state = agent.take_turn(graph, state, m)
    return state, backend


def test_search_then_question_about_the_chosen_product():
    state, backend = run(
        [{"intent": "search", "query": "small fryer"},
         {"intent": "question", "product_number": 2, "question": "Is it loud?"}],
        ["I need a small fryer", "Is the second one loud?"],
    )  # fmt: skip
    assert backend.calls == [("search", "small fryer"), ("answer", "P2", "Is it loud?")]
    assert state["selected"] == "P2"
    assert state["history"][-1]["content"] == "About P2. (sources: listing)"
    assert [t["tool"] for t in state["trace"]] == ["search", "answer"]


def test_question_without_a_chosen_product_asks_which_one():
    state, backend = run(
        [{"intent": "search", "query": "fryer"}, {"intent": "question", "question": "Is it loud?"}],
        ["fryer please", "is it loud?"],
    )
    assert backend.calls == [("search", "fryer")]
    assert "number" in state["history"][-1]["content"]


def test_question_without_a_question_field_uses_the_customer_message_and_unknown_intents_search():
    # The router once copied its schema text into "query"; a question must never be taken from there.
    _, backend = run(
        [{"intent": "dance"},
         {"intent": "question", "product_number": 1, "query": "search query, if intent is search"}],
        ["fryer", "Is #1 dishwasher safe?"],
    )  # fmt: skip
    assert backend.calls[0][0] == "search"
    assert backend.calls[1] == ("answer", "P1", "Is #1 dishwasher safe?")


def test_tool_budget_stops_tool_calls():
    routes = [{"intent": "search", "query": "x"}] * (agent.MAX_TOOL_CALLS + 2)
    state, backend = run(routes, ["x"] * (agent.MAX_TOOL_CALLS + 2))
    assert len(backend.calls) == agent.MAX_TOOL_CALLS
    assert "limit" in state["history"][-1]["content"]


def test_a_question_is_never_treated_as_a_goodbye():
    _, backend = run(
        [{"intent": "search", "query": "fryer"}, {"intent": "end", "product_number": 1}],
        ["fryer", "number 1. will it fit my counter?"],
    )
    assert backend.calls[1] == ("answer", "P1", "number 1. will it fit my counter?")


def test_budget_is_passed_to_search():
    _, backend = run([{"intent": "search", "query": "fryer", "max_price": 80}], ["fryer under 80"])
    assert backend.calls == [("search", "fryer", 80)]


def test_picking_a_shown_product_selects_it_without_a_new_search():
    state, backend = run(
        [{"intent": "search", "query": "fryer"},
         {"intent": "select", "product_number": 2},
         {"intent": "question", "question": "Is it loud?"}],
        ["fryer", "number 2 looks right", "is it loud?"],
    )  # fmt: skip
    assert backend.calls == [("search", "fryer"), ("answer", "P2", "Is it loud?")]
    assert "Big Fryer" in state["history"][3]["content"]


def test_select_without_a_valid_number_asks_which_one():
    state, backend = run(
        [{"intent": "search", "query": "fryer"}, {"intent": "select", "product_number": 7}],
        ["fryer", "that one"],
    )
    assert backend.calls == [("search", "fryer")]
    assert "number" in state["history"][-1]["content"]


def test_the_latest_explicit_mention_overrides_the_routers_product_number():
    # The router kept product 2 although the customer asked about option 1.
    _, backend = run(
        [{"intent": "search", "query": "fryer"},
         {"intent": "question", "product_number": 2, "question": "Is it loud?"},
         {"intent": "question", "product_number": 2, "question": "Is it loud?"}],
        ["fryer", "option 2, is it loud?", "What about option 1? Is it loud?"],
    )  # fmt: skip
    assert backend.calls[1:] == [("answer", "P2", "Is it loud?"), ("answer", "P1", "Is it loud?")]


def test_mentioned_product():
    shown = [{"brand": "Zor"}, {"brand": "Kel"}, {"brand": "Zor"}]
    assert agent.mentioned_product("#2 looks weak. #1 seems right", shown) == 1
    assert agent.mentioned_product("Number 3 looks promising", shown) == 3
    assert agent.mentioned_product("the second one please", shown) == 2
    assert agent.mentioned_product("how about the Kel?", shown) == 2
    assert agent.mentioned_product("is the Zor quiet?", shown) is None  # two shown products share the brand
    assert agent.mentioned_product("first time buying one, needs 3, 6 and 9 mm guards", shown) is None
    assert agent.mentioned_product("option 7", shown) is None
