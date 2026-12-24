"""The LangGraph graph. Each agent is a node that reads the shared state and adds to it."""

import logging

import pandas as pd
from langgraph.graph import END, START, StateGraph

from . import alert, drift, forecast, llm, report
from .state import State

log = logging.getLogger(__name__)


def _guarded(name, agent, empty):
    """If one agent breaks, the others still run and their results are saved."""
    def node(state):
        try:
            return agent(state)
        except Exception as exc:
            log.exception("%s broke", name)
            return {**empty, "calls": [llm.crash(name, exc)]}
    return node


def build():
    nothing = pd.DataFrame()
    graph = StateGraph(State)
    # nothing works without a forecast, so this one is allowed to stop the run
    graph.add_node("forecast_agent", forecast.run)
    graph.add_node("alert_agent", _guarded("alert_agent", alert.run, {"hazards": [], "new_alerts": nothing}))
    graph.add_node("weather_report_agent", _guarded("weather_report_agent", report.run, {"new_report": nothing}))
    graph.add_node("drift_agent", _guarded("drift_agent", drift.run, {"drift": nothing}))
    graph.add_edge(START, "forecast_agent")
    graph.add_edge("forecast_agent", "alert_agent")
    graph.add_edge("alert_agent", "weather_report_agent")
    graph.add_edge("weather_report_agent", "drift_agent")
    graph.add_edge("drift_agent", END)
    return graph.compile()
