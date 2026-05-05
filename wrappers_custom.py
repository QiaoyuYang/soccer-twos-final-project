"""Custom wrappers for soccer-twos training.

RewardShapeWrapper: adds dense shaping terms on top of the sparse goal reward.
Reward components (per step):
    sparse:       env reward (+/- on goal, small step penalty)
    ball_to_goal: positive when ball moves toward opponent goal (+x for blue)
    approach:     positive when player closes distance to ball
    possession:   small bonus when player is within R of ball
    ball_x:       small bonus when ball is on opponent half (x > 0)

Designed for variation=team_vs_policy, single_player=True (info is a flat dict
with player_info and ball_info).
"""
import gym
import numpy as np


class RewardShapeWrapper(gym.RewardWrapper):
    OPP_GOAL_X = 16.0  # approximate, opponent goal is at +x
    POSSESSION_RADIUS = 1.5

    def __init__(
        self,
        env,
        w_ball_to_goal=0.05,
        w_approach=0.02,
        w_possession=0.005,
        w_ball_x=0.001,
    ):
        super().__init__(env)
        self.w_ball_to_goal = w_ball_to_goal
        self.w_approach = w_approach
        self.w_possession = w_possession
        self.w_ball_x = w_ball_x
        self._prev_player_to_ball = None

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        self._prev_player_to_ball = None
        return obs

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        shaped = self._shape(reward, info)
        return obs, shaped, done, info

    def _shape(self, base_reward, info):
        # info is the dict returned from TeamVsPolicyWrapper => info[0] of underlying
        # which has player_info and ball_info when soccer_twos_only=True
        if not isinstance(info, dict) or "ball_info" not in info:
            return base_reward
        ball_pos = info["ball_info"]["position"]
        ball_vel = info["ball_info"]["velocity"]
        player_pos = info["player_info"]["position"]

        # ball_to_goal: encourage ball moving toward opponent goal (+x)
        ball_to_goal = float(ball_vel[0]) * self.w_ball_to_goal

        # approach: positive delta in (-distance) means closer
        d = float(np.linalg.norm(np.array(ball_pos) - np.array(player_pos)))
        approach = 0.0
        if self._prev_player_to_ball is not None:
            approach = (self._prev_player_to_ball - d) * self.w_approach
        self._prev_player_to_ball = d

        # possession bonus
        possession = self.w_possession if d < self.POSSESSION_RADIUS else 0.0

        # ball-on-opponent-half bonus
        ball_x_bonus = self.w_ball_x * float(ball_pos[0])

        return float(base_reward) + ball_to_goal + approach + possession + ball_x_bonus


def make_env(env_config):
    """Factory for RLLib. Reads keys from env_config:
        - shape_reward: bool (default False)
        - all other keys forwarded to soccer_twos.make
    """
    import soccer_twos

    cfg = dict(env_config) if env_config else {}
    shape_reward = cfg.pop("shape_reward", False)
    if hasattr(env_config, "worker_index"):
        cfg["worker_id"] = (
            env_config.worker_index * env_config.get("num_envs_per_worker", 1)
            + env_config.vector_index
        )
    env = soccer_twos.make(**cfg)
    if shape_reward:
        env = RewardShapeWrapper(env)
    return env
