"""The LangGraph graph. Each agent is a node that reads the shared state and adds to it."""

from langgraph.graph import END, START, StateGraph

from . import alert, forecast, report
from .state import State


def build():
    graph = StateGraph(State)
    graph.add_node("forecast_agent", forecast.run)
    graph.add_edge(START, "forecast_agent")
    graph.add_node("alert_agent", alert.run)
    graph.add_edge("forecast_agent", "alert_agent")
    graph.add_node("weather_report_agent", report.run)
    graph.add_edge("alert_agent", "weather_report_agent")
    graph.add_edge("weather_report_agent", END)
    return graph.compile()
