"""The LangGraph graph. Each agent is a node that reads the shared state and adds to it."""

from langgraph.graph import END, START, StateGraph

from . import forecast
from .state import State


def build():
    graph = StateGraph(State)
    graph.add_node("forecast_agent", forecast.run)
    graph.add_edge(START, "forecast_agent")
    graph.add_edge("forecast_agent", END)
    return graph.compile()
