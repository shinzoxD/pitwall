"""Explicit Gymnasium adapters for the unchanged controlled strategy tasks.

Importing this module does not register environments. Policy observations and
info expose public state only; scenarios/RNG seeds never appear in info.
"""
from __future__ import annotations

from dataclasses import asdict

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .multistop import MULTI_INTERFACE_VERSION, MULTI_OBSERVATION_SIZE, MultiStopConfig
from .rl import TRAIN_SEED_MAX, _make_env
from .traffic import TRAFFIC_INTERFACE_VERSION, TRAFFIC_OBSERVATION_SIZE, TrafficConfig

FINAL_SEED_MIN=9_000_000
PUBLIC_INFO_KEYS=frozenset({"completed_laps","tyre_age","compound","stops_used","hard_used",
    "invalid_actions","valid_finish","race_time","finish_position","position_penalty_seconds","objective_seconds"})


class PitwallGymEnv(gym.Env):
    metadata={"render_modes":[]}

    def __init__(self,task="multi_stop",race_config=None,*,regime="nominal",randomize_config=True,
                 potential_shaping=True,reward_scale=.1,render_mode=None):
        super().__init__()
        if task not in {"multi_stop","traffic"}:
            raise ValueError("Gym adapter supports multi_stop or traffic")
        if render_mode is not None:
            raise ValueError("This adapter has no render mode")
        if not np.isfinite(reward_scale) or reward_scale<=0:
            raise ValueError("Reward scale must be finite and positive")
        expected=TrafficConfig if task=="traffic" else MultiStopConfig
        config=race_config or expected()
        if not isinstance(config,expected) or (task=="multi_stop" and isinstance(config,TrafficConfig)):
            raise ValueError("Race configuration does not match Gym task")
        self.task,self.race_config,self.regime=task,config,regime
        self.randomize_config=bool(randomize_config)
        self.potential_shaping=bool(potential_shaping)
        self.reward_scale=float(reward_scale)
        self.interface_version=TRAFFIC_INTERFACE_VERSION if task=="traffic" else MULTI_INTERFACE_VERSION
        size=TRAFFIC_OBSERVATION_SIZE if task=="traffic" else MULTI_OBSERVATION_SIZE
        limit=np.finfo(np.float32).max
        self.observation_space=spaces.Box(-limit,limit,shape=(size,),dtype=np.float32)
        self.action_space=spaces.Discrete(3)
        self._core=None
        self._needs_reset=True
        self._audit={"frames":0,"episodes":0,"invalid_actions":0,"sampled_scenarios":0,
                     "minimum_seed":None,"maximum_seed":None,"nontraining_scenarios":0}

    def _features(self):
        result=np.asarray(self._core.observation().features,dtype=np.float32).copy()
        if not self.observation_space.contains(result) or not np.isfinite(result).all():
            raise ValueError("Simulator observation violates finite Gym feature contract")
        return result

    def _info(self):
        observation=self._core.observation()
        own=observation.ego if self.task=="traffic" else observation
        outcome=self._core.info()
        result={"completed_laps":int(observation.completed_laps),"tyre_age":int(own.tyre_age),
            "compound":str(own.current_compound),"stops_used":int(own.stops_used),"hard_used":bool(own.hard_used),
            "invalid_actions":int(outcome["invalid_actions"]),"valid_finish":bool(outcome["valid_finish"])}
        if self._core.done:
            result["race_time"]=float(outcome["race_time"])
            if self.task=="traffic":
                for key in ["finish_position","position_penalty_seconds","objective_seconds"]:
                    result[key]=int(outcome[key]) if key=="finish_position" else float(outcome[key])
        assert set(result)<=PUBLIC_INFO_KEYS
        return result

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        options={} if options is None else dict(options)
        if set(options)-{"scenario_seed"}:
            raise ValueError("Only explicit scenario_seed reset options are supported")
        if "scenario_seed" in options:
            scenario_seed=options["scenario_seed"]
            if type(scenario_seed) is not int or not 0<=scenario_seed<FINAL_SEED_MIN:
                raise ValueError("Fixed scenario seeds must lie below the reserved9M final range")
        else:
            scenario_seed=int(self.np_random.integers(0,TRAIN_SEED_MAX))
        self._core=_make_env(scenario_seed,self.race_config,self.task,self.regime,
            randomize_config=self.randomize_config,randomization_mode="relative_priors_v2")
        self._needs_reset=False
        self._audit["sampled_scenarios"]+=1
        self._audit["minimum_seed"]=scenario_seed if self._audit["minimum_seed"] is None else min(self._audit["minimum_seed"],scenario_seed)
        self._audit["maximum_seed"]=scenario_seed if self._audit["maximum_seed"] is None else max(self._audit["maximum_seed"],scenario_seed)
        self._audit["nontraining_scenarios"]+=int(scenario_seed>=TRAIN_SEED_MAX)
        return self._features(),self._info()

    def step(self,action):
        if self._needs_reset or self._core is None:
            raise RuntimeError("reset is required before step or after termination")
        if not self.action_space.contains(action):
            raise ValueError("Action is outside the discrete Gym action space")
        action=int(action)
        legal=bool(self._core.action_mask()[action])
        before=self._core.potential() if self.potential_shaping else 0.
        _,reward,done,_=self._core.step(action)
        if self.potential_shaping:
            reward+=self._core.potential()-before
        self._needs_reset=bool(done)
        self._audit["frames"]+=1
        self._audit["invalid_actions"]+=int(not legal)
        self._audit["episodes"]+=int(done)
        # Intrinsic race completion and illegal strategies are terminations,
        # never time-limit truncations. No auto-reset is performed here.
        return self._features(),float(reward*self.reward_scale),bool(done),False,self._info()

    def action_masks(self):
        if self._core is None:
            raise RuntimeError("reset is required before querying action masks")
        return np.asarray(self._core.action_mask(),dtype=bool).copy()

    def audit_counts(self):
        """Trainer-side provenance only; never included in policy-facing info."""
        return dict(self._audit)


class MultiStopGymEnv(PitwallGymEnv):
    def __init__(self,race_config=None,**kwargs):
        super().__init__("multi_stop",race_config,**kwargs)


class TrafficGymEnv(PitwallGymEnv):
    def __init__(self,race_config=None,**kwargs):
        super().__init__("traffic",race_config,**kwargs)


def register_envs():
    """Opt-in registration; package import has no registry side effects."""
    for name,entry in [("PitwallBench/MultiStop-v0","MultiStopGymEnv"),("PitwallBench/Traffic-v0","TrafficGymEnv")]:
        if name not in gym.registry:
            gym.register(name,entry_point=f"pitwall_bench.newgym_env:{entry}")
