"""Name-to-class registries so new algorithms plug into the CLI without editing it.

To add an algorithm, decorate its class and make sure its module is imported
in `cs5446_project/agents/__init__.py`:

    @register_planner("llm")
    class LLMPlanner(Planner): ...

Constructor conventions:
    Agent: `cls(observation_space, action_space, **kwargs)`
    Planner: `cls(**kwargs)`
    Worker: `cls(action_space, **kwargs)`; if `cls.needs_env` is True, also `env=env`

Attributes:
    AGENTS: Registered `Agent` classes by name.
    PLANNERS: Registered `Planner` classes by name.
    WORKERS: Registered `Worker` classes by name.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

import gymnasium as gym

T = TypeVar("T", bound=type)

AGENTS: dict[str, type] = {}
PLANNERS: dict[str, type] = {}
WORKERS: dict[str, type] = {}


def _register(table: dict[str, type], name: str) -> Callable[[T], T]:
    def decorator(cls: T) -> T:
        if name in table:
            raise ValueError(f"{name!r} is already registered to {table[name].__name__}")
        table[name] = cls
        return cls

    return decorator


def register_agent(name: str) -> Callable[[T], T]:
    """Class decorator that registers an `Agent` under `name`.

    Args:
        name: Name used to select the agent, e.g. on the CLI.

    Returns:
        A decorator that registers the class and returns it unchanged.

    Raises:
        ValueError: If `name` is already registered.
    """
    return _register(AGENTS, name)


def register_planner(name: str) -> Callable[[T], T]:
    """Class decorator that registers a `Planner` under `name`.

    Args:
        name: Name used to select the planner, e.g. on the CLI.

    Returns:
        A decorator that registers the class and returns it unchanged.

    Raises:
        ValueError: If `name` is already registered.
    """
    return _register(PLANNERS, name)


def register_worker(name: str) -> Callable[[T], T]:
    """Class decorator that registers a `Worker` under `name`.

    Args:
        name: Name used to select the worker, e.g. on the CLI.

    Returns:
        A decorator that registers the class and returns it unchanged.

    Raises:
        ValueError: If `name` is already registered.
    """
    return _register(WORKERS, name)


def _lookup(table: dict[str, type], kind: str, name: str) -> type:
    try:
        return table[name]
    except KeyError:
        raise KeyError(f"unknown {kind} {name!r}; available: {sorted(table)}") from None


def _build_worker(env: gym.Env, name: str, kwargs: dict):
    cls = _lookup(WORKERS, "worker", name)
    # Privileged workers (e.g. simulator-based MPC) set `needs_env = True`.
    if getattr(cls, "needs_env", False):
        kwargs = {"env": env, **kwargs}
    return cls(env.action_space, **kwargs)


def build_agent(
    env: gym.Env,
    agent: str = "random",
    planner: str | None = None,
    worker: str | None = None,
    agent_kwargs: dict | None = None,
    planner_kwargs: dict | None = None,
    worker_kwargs: dict | None = None,
):
    """Constructs a registered agent for `env`.

    When `agent` is "hierarchical", the named planner and worker are built
    first and passed to the agent's constructor.

    Args:
        env: Environment whose spaces the agent is built for.
        agent: Registered agent name.
        planner: Registered planner name (hierarchical only; default "random").
        worker: Registered worker name (hierarchical only; default "random").
        agent_kwargs: Extra keyword arguments for the agent constructor.
        planner_kwargs: Extra keyword arguments for the planner constructor.
        worker_kwargs: Extra keyword arguments for the worker constructor.

    Returns:
        The constructed `Agent`.

    Raises:
        KeyError: If any name is not registered.
    """
    from cs5446_project import agents  # noqa: F401  (populates the registries)

    agent_kwargs = agent_kwargs or {}
    if agent == "hierarchical":
        agent_kwargs = {
            "planner": _lookup(PLANNERS, "planner", planner or "random")(**(planner_kwargs or {})),
            "worker": _build_worker(env, worker or "random", worker_kwargs or {}),
            **agent_kwargs,
        }
    cls = _lookup(AGENTS, "agent", agent)
    return cls(env.observation_space, env.action_space, **agent_kwargs)
