"""Run settings used by the CLI. Edit the values here to change what runs.

Attributes:
    OBS_TYPE: What the agent receives as `obs`: "state" (agent xy, block xy,
        block angle), "pixels", "pixels_agent_pos" or
        "environment_state_agent_pos". With "pixels", the hierarchical agent
        reads the state off the RGB frame (`perception.py`) instead of using
        the env's true state.
    IMAGE_SIZE: Side of the RGB frame, in pixels, for the "pixels" types.
        512 is one image pixel per arena pixel, the precision the finest
        (1 px / 1 deg) commands need; gym-pusht's default is 96.
    MAX_EPISODE_STEPS: Episode time limit in env steps (actions), i.e.
        `MAX_EPISODE_STEPS / CONTROL_HZ` simulated seconds. Episodes also end
        early on success (coverage > 95%).
    CONTROL_HZ: Actions per second. Must divide 100 (the physics rate): 1, 2,
        4, 5, 10, 20, 25, 50 or 100. Published Push-T results use 10.
    CONTAIN_BLOCK: Keep the T inside the arena walls (see
        `env.ContainBlockWrapper`). False gives the original gym-pusht
        dynamics, where the pusher can force the T through a wall.
    RANDOM_GOAL: Draw a random goal pose (position and rotation) every
        episode. False gives gym-pusht's fixed goal `(256, 256, pi/4)`.
    EPISODES: Number of episodes per run.
    SEED: Seed of the first episode; episode `i` uses `SEED + i`. Sets both the
        T's start pose and the agent's randomness, so runs are reproducible.
"""

OBS_TYPE = "state"
IMAGE_SIZE = 512
MAX_EPISODE_STEPS = 600
CONTROL_HZ = 10
CONTAIN_BLOCK = True
RANDOM_GOAL = True

EPISODES = 20
SEED = 22
