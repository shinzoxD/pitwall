"""Native SB3-Contrib MaskablePPO reference, separate from custom PPO/DQN.

Standard library learning is invoked one complete rollout at a time so that
validation occurs after updates. Schedules are constant. Native zip files do
not provide exact live-environment/RNG/partial-rollout recovery.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import shutil
import sys
import time
from dataclasses import asdict,dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable import distributions,policies
from sb3_contrib.common.maskable import buffers as mask_buffers
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common import base_class,on_policy_algorithm
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common import buffers as sb3_buffers,policies as sb3_policies
from stable_baselines3.common.vec_env import dummy_vec_env,base_vec_env

from . import multistop,newgym_env,policies as own_policies,rl,sim,traffic
from .multistop import MultiStopConfig,multi_config_from_mapping
from .newgym_env import PitwallGymEnv
from .traffic import TrafficConfig,traffic_config_from_mapping

IMPLEMENTATION_VERSION="native_sb3_maskable_ppo_reference_v1"
EXPECTED_LIBRARY_VERSIONS={"gymnasium":"1.4.0","stable-baselines3":"2.9.2","sb3-contrib":"2.9.2"}


@dataclass(frozen=True)
class SB3ReferenceConfig:
    task:str="multi_stop"
    total_steps:int=303104
    seed:int=17
    n_envs:int=32
    rollout_steps:int=128
    hidden:int=128
    epochs:int=4
    batch_size:int=512
    learning_rate:float=3e-4
    gamma:float=1.
    gae_lambda:float=.95
    clip_range:float=.2
    clip_range_vf:float=.5
    ent_coef:float=.01
    vf_coef:float=.5
    max_grad_norm:float=.5
    target_kl:float=.03
    reward_scale:float=.1
    potential_shaping:bool=True
    randomize_config:bool=True
    validation_every:int=25000
    validation_count:int=96
    device:str="cpu"
    cpu_threads:int=2
    max_seconds:float|None=1800.

    def __post_init__(self):
        if self.task not in {"multi_stop","traffic"} or self.gamma!=1.:
            raise ValueError("Use multi_stop/traffic and undiscounted gamma1")
        sizes=[self.n_envs,self.rollout_steps,self.hidden,self.epochs,self.batch_size,self.validation_every,self.validation_count]
        if any(type(value)is not int or value<1 for value in sizes) or not 1<=self.cpu_threads<=2:
            raise ValueError("Positive rollout/training sizes and one/two CPU threads required")
        rollout=self.n_envs*self.rollout_steps
        if type(self.total_steps)is not int or self.total_steps<0 or self.total_steps%rollout:
            raise ValueError("Total frames must be a nonnegative whole number of vector rollouts")
        if self.batch_size>rollout or rollout%self.batch_size:
            raise ValueError("Batch size must divide the vector rollout")
        values=[self.learning_rate,self.gae_lambda,self.clip_range,self.clip_range_vf,self.ent_coef,
                self.vf_coef,self.max_grad_norm,self.target_kl,self.reward_scale]
        if not np.isfinite(values).all() or min(self.learning_rate,self.clip_range,self.clip_range_vf,
                self.max_grad_norm,self.target_kl,self.reward_scale)<=0 or min(self.ent_coef,self.vf_coef)<0 or not 0<=self.gae_lambda<=1:
            raise ValueError("Invalid finite optimizer/reward configuration")
        if self.device not in {"cpu","cuda"}:
            raise ValueError("Choose a measured explicit CPU or CUDA device")
        if self.max_seconds is not None and (not np.isfinite(self.max_seconds) or self.max_seconds<0):
            raise ValueError("Wall-time budget must be finite and nonnegative")
        if type(self.seed)is not int or self.seed<0 or self.validation_count>=1_000_000:
            raise ValueError("Invalid training seed or validation count")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)


def source_identity():
    paths=[Path(__file__),*[Path(module.__file__) for module in [newgym_env,sim,multistop,traffic,own_policies,rl]]]
    return {path.name:_sha(path) for path in paths}


def runtime_identity():
    versions={name:importlib.metadata.version(name) for name in ["gymnasium","stable-baselines3","sb3-contrib","torch","numpy","cloudpickle"]}
    if any(versions[name]!=expected for name,expected in EXPECTED_LIBRARY_VERSIONS.items()):
        raise ValueError("This reference protocol requires Gymnasium1.4 and SB3/SB3-Contrib2.9.2")
    # Hash the complete Python-source boundary of the three framework packages
    # rather than a brittle hand-maintained list of direct imports. This reads
    # source bytes only; it does not import optional environment modules.
    libraries={}
    for package in ["gymnasium","stable_baselines3","sb3_contrib"]:
        package_root=Path(sys.modules[package].__file__).resolve().parent
        for path in sorted(package_root.rglob("*.py")):
            if not path.resolve().is_relative_to(package_root):
                raise ValueError("Framework Python source escapes its package root")
            libraries[f"{package}/{path.relative_to(package_root).as_posix()}"]=_sha(path)
    return {"versions":versions,"python":sys.version.split()[0],
            "library_source_sha256":libraries,
            "source_scope":"All Python files in Gymnasium/SB3/SB3-Contrib; Torch/NumPy compiled runtimes and cloudpickle are version identified."}


def _interface(task):
    return (multistop.MULTI_OBSERVATION_SIZE,multistop.MULTI_INTERFACE_VERSION) if task=="multi_stop" else (
        traffic.TRAFFIC_OBSERVATION_SIZE,traffic.TRAFFIC_INTERFACE_VERSION)


class SB3PolicyAdapter:
    """Only public feature arrays and legal masks enter the native actor."""
    def __init__(self,algorithm,task,audit_logits=False):
        size,interface=_interface(task)
        if algorithm.observation_space.shape!=(size,) or algorithm.action_space.n!=3:
            raise ValueError("Native policy/task observation or action interface differs")
        self.algorithm,self.task,self.interface=algorithm,task,interface
        # Generic evaluate_policy dispatch uses these two dimensions. This is
        # an interface facade, not a Q-network or a DQN checkpoint.
        self.model=SimpleNamespace(observation_size=size,action_count=3)
        self.audit_logits=bool(audit_logits)
        self.logit_audit={"states":0,"minimum_legal_unmasked_normalized_logit":None,
            "maximum_legal_unmasked_normalized_logit":None,"maximum_invalid_probability":0.}

    def act_many(self,observations):
        if not observations:
            return np.empty(0,dtype=np.int64)
        features=np.stack([np.asarray(observation.features,dtype=np.float32) for observation in observations])
        masks=np.stack([np.asarray(observation.action_mask,dtype=bool) for observation in observations])
        if features.shape!=(len(observations),self.model.observation_size) or masks.shape!=(len(observations),3):
            raise ValueError("Native policy input shape differs from its public contract")
        if not np.isfinite(features).all() or not masks.any(axis=1).all():
            raise ValueError("Native policy requires finite active observations and a legal action")
        actions,_=self.algorithm.predict(features,deterministic=True,action_masks=masks)
        if self.audit_logits:
            with torch.no_grad():
                tensor,_=self.algorithm.policy.obs_to_tensor(features)
                distribution=self.algorithm.policy.get_distribution(tensor,action_masks=masks).distribution
                original=distribution._original_logits.detach().cpu().numpy()
                probabilities=distribution.probs.detach().cpu().numpy()
            legal=original[masks]
            if not np.isfinite(legal).all() or not np.isfinite(probabilities).all():
                raise ValueError("Native validation logits/probabilities are not finite")
            audit=self.logit_audit
            audit["states"]+=len(features)
            low,high=float(legal.min()),float(legal.max())
            audit["minimum_legal_unmasked_normalized_logit"]=low if audit["minimum_legal_unmasked_normalized_logit"] is None else min(low,audit["minimum_legal_unmasked_normalized_logit"])
            audit["maximum_legal_unmasked_normalized_logit"]=high if audit["maximum_legal_unmasked_normalized_logit"] is None else max(high,audit["maximum_legal_unmasked_normalized_logit"])
            if (~masks).any():
                audit["maximum_invalid_probability"]=max(audit["maximum_invalid_probability"],float(probabilities[~masks].max()))
        actions=np.asarray(actions,dtype=np.int64).reshape(-1)
        if len(actions)!=len(observations) or not np.isin(actions,[0,1,2]).all() or not masks[np.arange(len(actions)),actions].all():
            raise ValueError("Native actor returned an illegal action despite masks")
        return actions

    def act(self,observation):
        return int(self.act_many([observation])[0])

    @classmethod
    def from_directory(cls,directory,checkpoint="best.zip",device="cpu"):
        directory=Path(directory)
        metadata=json.loads((directory/"training_summary.json").read_text(encoding="utf-8"))
        if _sha(directory/"experiment_protocol.json")!=metadata["experiment_protocol_sha256"]:
            raise ValueError("Native SB3 declared protocol changed")
        protocol=json.loads((directory/"experiment_protocol.json").read_text(encoding="utf-8"))
        if any(metadata.get(key)!=value for key,value in protocol.items()):
            raise ValueError("Native SB3 configuration/identity differs from its declared protocol")
        if metadata["audit"]["invalid_actions"] or metadata["audit"]["nontraining_scenarios"]:
            raise ValueError("Native SB3 training mask/seed audit failed")
        if metadata["implementation_version"]!=IMPLEMENTATION_VERSION or metadata["source_identity"]!=source_identity():
            raise ValueError("Native SB3 reference source identity changed; use its frozen source")
        if metadata["runtime_identity"]!=runtime_identity():
            raise ValueError("Native SB3 runtime identity changed")
        if checkpoint not in metadata["checkpoints"] or Path(checkpoint).name!=checkpoint:
            raise ValueError("Unknown native SB3 checkpoint")
        if _sha(directory/checkpoint)!=metadata["checkpoints"][checkpoint]["sha256"]:
            raise ValueError("Native SB3 zip artifact changed")
        algorithm=MaskablePPO.load(directory/checkpoint,device=device,force_reset=True)
        return cls(algorithm,metadata["config"]["task"])


class _WallBudget(BaseCallback):
    def __init__(self,deadline):
        super().__init__()
        self.deadline=deadline
        self.invalid_action_detected=False
    def _on_step(self):
        if any(info.get("invalid_actions",0)>0 for info in self.locals.get("infos",[])):
            self.invalid_action_detected=True
            return False
        return self.deadline is None or time.perf_counter()<self.deadline


def _audit(vec):
    rows=vec.env_method("audit_counts")
    return {key:int(sum(row[key] for row in rows)) for key in ["frames","episodes","invalid_actions","sampled_scenarios","nontraining_scenarios"]}|{
        "minimum_seed":min((row["minimum_seed"] for row in rows if row["minimum_seed"] is not None),default=None),
        "maximum_seed":max((row["maximum_seed"] for row in rows if row["maximum_seed"] is not None),default=None)}


def _save_native(algorithm,path):
    temporary=Path(path).with_name(Path(path).stem+".pending.zip")
    algorithm.save(temporary)
    temporary.replace(path)


def train_sb3_reference(output_dir,config=None,race_config=None,scenario_config_path=None):
    cfg=config or SB3ReferenceConfig()
    race=race_config or (TrafficConfig() if cfg.task=="traffic" else MultiStopConfig())
    output=Path(output_dir)
    output.mkdir(parents=True,exist_ok=True)
    if any((output/name).exists() for name in ["experiment_protocol.json","training_summary.json","best.zip","latest.zip"]):
        raise FileExistsError("Native SB3 reference output exists; use a new run directory")
    if cfg.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA explicitly requested but unavailable")
    torch.set_num_threads(cfg.cpu_threads)
    source,runtime=source_identity(),runtime_identity()
    race_dict=asdict(race)
    if scenario_config_path is not None:
        parameters=json.loads(Path(scenario_config_path).read_text(encoding="utf-8"))
        declared=traffic_config_from_mapping(parameters) if cfg.task=="traffic" else multi_config_from_mapping(parameters)
        if _canonical(asdict(declared))!=_canonical(race_dict):
            raise ValueError("Scenario configuration file and actual race configuration differ")
    configuration_sha=hashlib.sha256(_canonical({"config":asdict(cfg),"race_config":race_dict}).encode()).hexdigest()
    scenario_id=hashlib.sha256(_canonical({"race_config":race_dict,"randomization_mode":"relative_priors_v2",
        "simulator_source":{name:source[name] for name in ["sim.py","multistop.py","traffic.py","policies.py","rl.py"]}}).encode()).hexdigest()
    metadata={"implementation_version":IMPLEMENTATION_VERSION,"algorithm":"SB3-Contrib MaskablePPO",
        "checkpoint_format":"native SB3 zip; not a DQN actor","config":asdict(cfg),"race_config":race_dict,
        "configuration_sha256":configuration_sha,"scenario_family_sha256":scenario_id,
        "scenario_config_file_sha256":_sha(scenario_config_path) if scenario_config_path is not None else None,
        "dataset":{"kind":"synthetic controlled scenario family","scenario_family_sha256":scenario_id,
                   "training_seed_range":[0,1_000_000],"validation_seed_start":rl.VALIDATION_SEED_MIN,
                   "validation_count":cfg.validation_count,"final9M_used":False},
        "source_identity":source,"runtime_identity":runtime,"policy_interface_version":_interface(cfg.task)[1],
        "library_defaults":{"orthogonal_initialization":True,"optimizer":"torch.optim.Adam",
            "optimizer_eps":1e-5,"optimizer_betas":[.9,.999],"optimizer_weight_decay":0.,
            "normalize_advantage":True,"features_extractor":"FlattenExtractor"},
        "upstream_masking":{"finite_floor":-1e8,"strict_minus_infinity_mask":False,
            "limitation":"Excluded actions can regain mass if legal unmasked-normalized logits fall below the finite floor. No universal strict-mask proof is claimed.",
            "guard":"Abort collection before optimizing the current rollout if any sampled invalid action is observed.",
            "validation_audit":"Legal normalized logits before masking and invalid probability are recorded on actual validation states."},
        "differences":"Library initialization/optimizer and implementation defaults are declared; this is not an exact reproduction of the custom PPO.",
        "recovery_scope":"Native zip stores model/optimizer, not exact live env/RNG/partial rollout state. Exact resume is not claimed or exposed.",
        "validation_definition":rl.validation_definition(cfg.task),"selection":"minimum greedy validation mean; initial candidate included",
        "wall_budget":"Checked each vector step and after updates; validation/update blocks can finish beyond the soft budget."}
    (output/"experiment_protocol.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    copied={}
    for path in Path(__file__).parent.glob("*.py"):
        destination=output/"source/pitwall_bench"/path.name
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,destination)
        copied[path.name]=_sha(destination)
    (output/"source_manifest.json").write_text(json.dumps(copied,indent=2),encoding="utf-8")
    vec=DummyVecEnv([lambda:PitwallGymEnv(cfg.task,race,randomize_config=cfg.randomize_config,
        potential_shaping=cfg.potential_shaping,reward_scale=cfg.reward_scale) for _ in range(cfg.n_envs)])
    algorithm=MaskablePPO("MlpPolicy",vec,n_steps=cfg.rollout_steps,batch_size=cfg.batch_size,n_epochs=cfg.epochs,
        learning_rate=cfg.learning_rate,gamma=cfg.gamma,gae_lambda=cfg.gae_lambda,clip_range=cfg.clip_range,
        clip_range_vf=cfg.clip_range_vf,ent_coef=cfg.ent_coef,vf_coef=cfg.vf_coef,max_grad_norm=cfg.max_grad_norm,
        target_kl=cfg.target_kl,seed=cfg.seed,device=cfg.device,verbose=0,
        policy_kwargs={"net_arch":{"pi":[cfg.hidden,cfg.hidden],"vf":[cfg.hidden,cfg.hidden]},"activation_fn":nn.SiLU})
    started=time.perf_counter()
    deadline=None if cfg.max_seconds is None else started+cfg.max_seconds
    history,updates=[],[]
    best,best_at,last_validation=float("inf"),0,0
    best_rows=[]
    def validate():
        nonlocal best,best_at,best_rows,last_validation
        adapter=SB3PolicyAdapter(algorithm,cfg.task,audit_logits=True)
        rows=rl.evaluate_policy(adapter,race,cfg.validation_count)
        values=rl.validation_values(rows,cfg.task)
        if not np.isfinite(values).all() or any(row["invalid_actions"] for row in rows):
            raise ValueError("Masked native validation produced an invalid/nonfinite result")
        score=float(values.mean())
        improved=score<best
        if improved:
            best,best_at,best_rows=score,int(algorithm.num_timesteps),rows
            _save_native(algorithm,output/"best.zip")
            (output/"best_validation_cases.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
        last_validation=int(algorithm.num_timesteps)
        entry={"frames":last_validation,"library_epoch_counter":int(algorithm._n_updates),
            "validation_mean":score,"validation_p90":float(np.quantile(values,.9)),"selected":improved,
            "policy_logit_audit":adapter.logit_audit,
            "elapsed_seconds":time.perf_counter()-started}
        history.append(entry)
        (output/"training_history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
        print(json.dumps({"event":"sb3_validation",**entry,"best_score":best}),flush=True)
    stop="frame_budget"
    completed_rollouts=0
    try:
        validate()
        _save_native(algorithm,output/"initial.zip")
        _save_native(algorithm,output/"latest.zip")
        rollout_frames=cfg.n_envs*cfg.rollout_steps
        while algorithm.num_timesteps<cfg.total_steps:
            if deadline is not None and time.perf_counter()>=deadline:
                stop="wall_budget"
                break
            before_frames,before_updates=int(algorithm.num_timesteps),int(algorithm._n_updates)
            before=time.perf_counter()
            algorithm.learn(rollout_frames,reset_num_timesteps=False,callback=_WallBudget(deadline),use_masking=True)
            # Preserve the current native weights/optimizer at each collection
            # boundary, without claiming the absent env/RNG state is resumable.
            _save_native(algorithm,output/"latest.zip")
            audit=_audit(vec)
            completed=int(algorithm._n_updates)>before_updates
            completed_rollouts+=int(completed)
            updates.append({"frames":int(algorithm.num_timesteps),"collected_this_call":int(algorithm.num_timesteps)-before_frames,
                "update_completed":completed,"library_epoch_counter":int(algorithm._n_updates),
                "seconds":time.perf_counter()-before})
            (output/"optimizer_history.json").write_text(json.dumps(updates,indent=2),encoding="utf-8")
            if audit["invalid_actions"] or audit["nontraining_scenarios"]:
                stop="mask_or_training_seed_audit_failure"
                break
            if not completed:
                stop="wall_budget_partial_rollout_discarded"
                break
            if algorithm.num_timesteps-last_validation>=cfg.validation_every and (deadline is None or time.perf_counter()<deadline):
                validate()
            if completed_rollouts%5==0:
                print(json.dumps({"event":"sb3_progress","frames":int(algorithm.num_timesteps),"rollouts":completed_rollouts,
                    "elapsed_seconds":time.perf_counter()-started,"audit":audit}),flush=True)
        if algorithm.num_timesteps!=last_validation and (deadline is None or time.perf_counter()<deadline) and stop=="frame_budget":
            validate()
        _save_native(algorithm,output/"latest.zip")
        audit=_audit(vec)
        if source_identity()!=source or runtime_identity()!=runtime or (scenario_config_path is not None and _sha(scenario_config_path)!=metadata["scenario_config_file_sha256"]):
            raise ValueError("SB3 reference source/runtime/config changed during training")
        result={**metadata,"status":stop,"frames_collected":int(algorithm.num_timesteps),
            "experiment_protocol_sha256":_sha(output/"experiment_protocol.json"),
            "frames_in_completed_updates":completed_rollouts*rollout_frames,
            "library_epoch_counter":int(algorithm._n_updates),"best_validation_score":best,"best_at_frames":best_at,
            "elapsed_seconds":time.perf_counter()-started,"audit":audit,"checkpoints":{
                name:{"sha256":_sha(output/name)} for name in ["initial.zip","best.zip","latest.zip"]},
            "native_resume_exact":False,"validation_history":history,
            "training_collection_seconds":float(sum(row["seconds"] for row in updates))}
        (output/"training_summary.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
        return result
    finally:
        vec.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--task",choices=["multi_stop","traffic"],default="multi_stop")
    parser.add_argument("--seed",type=int,default=17)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    parser.add_argument("--steps",type=int,default=303104)
    parser.add_argument("--max-seconds",type=float,default=1800.)
    args=parser.parse_args()
    parameters=json.loads(args.config.read_text(encoding="utf-8"))
    race=multi_config_from_mapping(parameters) if args.task=="multi_stop" else traffic_config_from_mapping(parameters)
    result=train_sb3_reference(args.output,SB3ReferenceConfig(task=args.task,total_steps=args.steps,seed=args.seed,
        device=args.device,max_seconds=args.max_seconds),race,args.config)
    print(json.dumps({"frames":result["frames_collected"],"best_score":result["best_validation_score"],"status":result["status"]},indent=2))


if __name__=="__main__":
    main()
