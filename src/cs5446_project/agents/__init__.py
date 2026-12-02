"""Agents, planners and workers.

Add one import line per new module so its `@register_*` decorators run.
"""

from cs5446_project.agents.base import Agent, Planner, Worker
from cs5446_project.agents.greedy_planner import GreedyPlanner
from cs5446_project.agents.hierarchical import HierarchicalAgent
from cs5446_project.agents.learned import HRLAgent, LearnedWorker
from cs5446_project.agents.llm_convo_hist_planner import ConvoHistLLMPlanner
from cs5446_project.agents.llm_react_planner import ReactLLMPlanner
from cs5446_project.agents.llm_zs_planner import ZeroShotLLMPlanner
from cs5446_project.agents.mpc import CEMWorker, ModelCEMWorker
from cs5446_project.agents.neural_flat import NeuralFlatAgent
from cs5446_project.agents.neural_planner import NeuralPlanner
from cs5446_project.agents.neural_worker import NeuralWorker
from cs5446_project.agents.random_agents import RandomAgent, RandomPlanner, RandomWorker
from cs5446_project.agents.scripted import PushController, ScriptedAgent, ScriptedWorker
from cs5446_project.agents.subgoal_hier import SubgoalHierarchicalAgent

__all__ = [
    "Agent",
    "Planner",
    "Worker",
    "CEMWorker",
    "GreedyPlanner",
    "ModelCEMWorker",
    "HRLAgent",
    "HierarchicalAgent",
    "NeuralFlatAgent",
    "NeuralPlanner",
    "NeuralWorker",
    "LearnedWorker",
    "RandomAgent",
    "RandomPlanner",
    "RandomWorker",
    "PushController",
    "ScriptedAgent",
    "ScriptedWorker",
    "ReactLLMPlanner",
    "ZeroShotLLMPlanner",
    "ConvoHistLLMPlanner",
    "SubgoalHierarchicalAgent",
]
