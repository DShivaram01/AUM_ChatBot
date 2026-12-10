"""Department/year COS listing queries bypass the Mistral router."""

import pytest

from pipeline import classifier


@pytest.fixture
def router_calls(monkeypatch):
    calls = []

    def fake_router(query, llm_tok, llm_model):
        calls.append(query)
        return "general_aum"

    monkeypatch.setattr(classifier, "_classify_topic_llm", fake_router)
    return calls


@pytest.mark.parametrize("query", [
    "give few projects related to math department from 2024",
    "list research projects in the chemistry department",
    "psychology posters",
    "research projects from 2025",
    "give few projects related to proteins and computational biology",
])
def test_dept_or_year_with_listing_intent_routes_to_cos(router_calls, query):
    routing_path = []
    assert classifier.classify_topic(query, None, None, None, False, object(), object(),
                                     routing_path=routing_path) == "cos"
    assert routing_path == ["department/year filter with COS listing intent"]
    assert router_calls == []


@pytest.mark.parametrize("query", [
    "what is the cost of tuition in 2024",
    "how do I contact the math department",
    "chemistry lab hours",
    "write a paper about the chemistry department",
    "what research projects are happening at the gym",
])
def test_queries_without_both_signals_still_use_router(router_calls, query):
    classifier.classify_topic(query, None, None, None, False, object(), object(), routing_path=[])
    assert router_calls == [query]
