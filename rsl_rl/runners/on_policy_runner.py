#  Copyright 2021 ETH Zurich, NVIDIA CORPORATION
#  SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import numpy as np
import os
import statistics
import time
import torch
from collections import deque
from torch.utils.tensorboard import SummaryWriter as TensorboardSummaryWriter
from typing import Callable

import rsl_rl
from rsl_rl.algorithms import AMP, PPO, Distillation
from rsl_rl.env import VecEnv
from rsl_rl.modules import ActorCritic, ActorCriticRecurrent, EmpiricalNormalization, StudentTeacher
from rsl_rl.storage import MotionDataset
from rsl_rl.utils import ActorCriticModelCfg, FeedForwardNetworkCfg, store_code_state


class OnPolicyRunner:
    """On-policy runner for training and evaluation."""

    def __init__(
        self,
        env: VecEnv,
        train_cfg,
        actor_critic_model: ActorCriticModelCfg | None = None,
        log_dir: None = None,
        device="cpu",
        export_dir: str = "",
    ):
        self.cfg = train_cfg
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.env = env

        # resolve training type depending on the algorithm
        if self.alg_cfg["class_name"] in ["PPO", "AMP"]:
            self.training_type = "rl"
        elif self.alg_cfg["class_name"] in ["Distillation"]:
            self.training_type = "distillation"
        else:
            raise ValueError(f"Training type not found for algorithm {self.alg_cfg['class_name']}")

        self.env_cfg_dict = self.env.cfg.to_dict()
        self.post_save_callback = None
        # ActorCritic / ActorCriticRecurrent / StudentTeacher
        actor_critic_class = eval(self.policy_cfg.pop("class_name"))
        obs, extras = self.env.get_observations()
        num_obs = obs.shape[1]

        if self.training_type == "distillation":
            if "teacher" not in extras["observations"]:
                raise ValueError("ObsGroup `teacher` must be defined for distillation algorithm")
            self.privileged_obs_type = "teacher"
            num_critic_obs = extras["observations"]["teacher"].shape[1]
        elif "critic" in extras["observations"]:
            self.privileged_obs_type = "critic"
            num_critic_obs = extras["observations"]["critic"].shape[1]
        else:
            self.privileged_obs_type = None
            num_critic_obs = num_obs

        if "amp" in extras["observations"]:
            # AMP Observations are stacked in time dimension (dim=1)
            num_amp_obs = np.prod(list(extras["observations"]["amp"].shape[1:]))
        else:
            num_amp_obs = num_obs

        if actor_critic_model is not None:
            actor_critic: ActorCritic = actor_critic_class(policy_config=actor_critic_model, **self.policy_cfg).to(
                self.device
            )
        else:
            if actor_critic_class in [ActorCritic, ActorCriticRecurrent]:
                network_config = FeedForwardNetworkCfg(
                    num_actor_obs=num_obs,
                    num_critic_obs=num_critic_obs,
                    num_actions=self.env.num_actions,
                    actor_hidden_dims=self.policy_cfg.get("actor_hidden_dims", [256, 256, 256]),
                    critic_hidden_dims=self.policy_cfg.get("critic_hidden_dims", [256, 256, 256]), activation=self.policy_cfg.get("activation", "elu"),
                )
                actor_critic: ActorCritic | ActorCriticRecurrent = actor_critic_class(
                    network_config=network_config, **self.policy_cfg
                ).to(self.device)
            elif actor_critic_class in [StudentTeacher]:
                actor_critic: StudentTeacher = StudentTeacher(
                    num_student_obs=num_obs,
                    num_teacher_obs=num_critic_obs,
                    num_actions=self.env.num_actions,
                    **self.policy_cfg
                )

        if self.alg_cfg["class_name"] == "AMP":
            self.alg_cfg["num_disc_obs"] = num_amp_obs
            dataset_class = eval(train_cfg["dataset"].pop("class_name"))
            dataset: MotionDataset = dataset_class(
                cfg=train_cfg["dataset"],
                env=self.env,
                obs_name="amp",
                device=self.device,
            )
            alg_class = eval(self.alg_cfg.pop("class_name"))
            self.alg: AMP = alg_class(actor_critic, dataset, device=self.device, **self.alg_cfg)
        elif self.alg_cfg["class_name"] == "Distillation":
            alg_class = eval(self.alg_cfg.pop("class_name"))
            self.alg: Distillation = alg_class(actor_critic, device=self.device, **self.alg_cfg)
        else:
            alg_class = eval(self.alg_cfg.pop("class_name"))
            self.alg: PPO = alg_class(actor_critic, device=self.device, **self.alg_cfg)
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]
        self.empirical_normalization = self.cfg["empirical_normalization"]
        if self.empirical_normalization:
            actor_exclude_ids = self._get_exclude_ids(
                obs_group_name="policy",
                obs_to_skip=self.cfg.get("actor_exclude_obs_norm")
            )
            self.obs_normalizer = EmpiricalNormalization(
                shape=[num_obs],
                exclude_ids=actor_exclude_ids,
                until=1.0e8,
            ).to(self.device)
            critic_exclude_ids = self._get_exclude_ids(
                obs_group_name="critic",
                obs_to_skip=self.cfg.get("critic_exclude_obs_norm")
            )
            self.critic_obs_normalizer = EmpiricalNormalization(
                shape=[num_critic_obs],
                exclude_ids=critic_exclude_ids,
                until=1.0e8,
            ).to(self.device)
        else:
            self.obs_normalizer = torch.nn.Identity()  # no normalization
            self.critic_obs_normalizer = torch.nn.Identity()  # no normalization
        # init storage and model
        self.alg.init_storage(
            self.env.num_envs,
            self.num_steps_per_env,
            [num_obs],
            [num_critic_obs],
            [self.env.num_actions],
        )

        # Log
        self.log_dir = log_dir
        self.export_dir = export_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.git_status_repos = [rsl_rl.__file__]

    def _get_exclude_ids(self, obs_group_name: str, obs_to_skip: list[str] | None) -> list[int] | None:
        if obs_to_skip is None:
            return None
        # Get all ObsTerm names (ordered) and their lengths
        obs_manager = self.env.unwrapped.observation_manager
        obs_lengths = {x: y[0] for x, y in zip(obs_manager._group_obs_term_names[obs_group_name], obs_manager.group_obs_term_dim[obs_group_name])}
        if not set(obs_to_skip).issubset(obs_lengths):
            raise ValueError(f"Provided Obs Terms {set(obs_to_skip).difference(obs_lengths)} that do not exist in ObsGroup '{obs_group_name}' to exclude from normalization")

        curr_ind = 0
        exclude_ids = []
        for obs_name, obs_length in obs_lengths.items():
            if obs_name in obs_to_skip:
                exclude_ids.extend(list(range(curr_ind, curr_ind + obs_length)))
            curr_ind += obs_length
        return exclude_ids


    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):
        # initialize writer
        if self.log_dir is not None and self.writer is None:
            # Launch either Tensorboard or Neptune & Tensorboard summary writer(s), default: Tensorboard.
            self.logger_type = self.cfg.get("logger", "tensorboard")
            self.logger_type = self.logger_type.lower()
            self.env_cfg_dict["deployment_metadata"] = {}
            if self.logger_type == "neptune":
                from rsl_rl.utils.neptune_utils import NeptuneSummaryWriter

                self.writer = NeptuneSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env_cfg_dict, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "wandb":
                from rsl_rl.utils.wandb_utils import WandbSummaryWriter

                self.writer = WandbSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env_cfg_dict, self.cfg, self.alg_cfg, self.policy_cfg)
                self.env_cfg_dict["deployment_metadata"]["wandb_run"] = self.writer.wandb_run_id
            elif self.logger_type == "tensorboard":
                self.writer = TensorboardSummaryWriter(log_dir=self.log_dir, flush_secs=10)
            else:
                raise AssertionError("logger type not found")

        # check if teacher is loaded
        if self.training_type == "distillation" and not self.alg.actor_critic.loaded_teacher:
            raise ValueError("Teacher model parameters not loaded. Please doad a teacher model to distill.")

        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )
        obs, extras = self.env.get_observations()
        critic_obs = extras["observations"].get(self.privileged_obs_type, obs)
        obs, critic_obs = obs.to(self.device), critic_obs.to(self.device)
        self.train_mode()  # switch to train mode (for dropout for example)

        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations
        for it in range(start_iter, tot_iter):
            start = time.time()
            # Rollout
            with torch.inference_mode():
                for i in range(self.num_steps_per_env):
                    actions = self.alg.act(obs, critic_obs)
                    obs, rewards, dones, infos = self.env.step(actions)
                    obs = self.obs_normalizer(obs)
                    if self.privileged_obs_type is not None:
                        critic_obs = self.critic_obs_normalizer(infos["observations"][self.privileged_obs_type])
                    else:
                        critic_obs = obs
                    obs, critic_obs, rewards, dones = (
                        obs.to(self.device),
                        critic_obs.to(self.device),
                        rewards.to(self.device),
                        dones.to(self.device),
                    )
                    self.alg.process_env_step(obs=obs, rewards=rewards, dones=dones, infos=infos)

                    if self.log_dir is not None:
                        # Book keeping
                        # note: we changed logging to use "log" instead of "episode" to avoid confusion with
                        # different types of logging data (rewards, curriculum, etc.)
                        if "episode" in infos:
                            ep_infos.append(infos["episode"])
                        elif "log" in infos:
                            ep_infos.append(infos["log"])
                        cur_reward_sum += rewards
                        cur_episode_length += 1
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0

                stop = time.time()
                collection_time = stop - start

                # Learning step
                start = stop

                if self.training_type == "rl":
                    self.alg.compute_returns(critic_obs)

            loss_dict = self.alg.update()
            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it
            if self.log_dir is not None:
                self.log(locals())
            if it % self.save_interval == 0:
                self.save(os.path.join(self.log_dir, f"model_{it}.pt"))
            ep_infos.clear()
            if it == start_iter:
                git_file_paths = []
                # This is specifically for jobs launched through Orion
                if os.getenv("GIT_DIFF_PATH") is not None:
                    git_diff_path = os.getenv("GIT_DIFF_PATH")
                    git_file_paths.append(git_diff_path)
                elif self.cfg.get("store_code_state", True):
                    # obtain all the diff files
                    git_file_paths.extend(store_code_state(self.log_dir, self.git_status_repos))
                # if possible store them to wandb
                if self.logger_type in ["wandb", "neptune"] and git_file_paths:
                    for path in git_file_paths:
                        self.writer.save_file(path)

        self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def log(self, locs: dict, width: int = 80, pad: int = 35):
        self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
        self.tot_time += locs["collection_time"] + locs["learn_time"]
        iteration_time = locs["collection_time"] + locs["learn_time"]

        ep_string = ""
        if locs["ep_infos"]:
            for key in locs["ep_infos"][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs["ep_infos"]:
                    # handle scalar and zero dimensional tensor infos
                    if key not in ep_info:
                        continue
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                # log to logger and terminal
                if "/" in key:
                    self.writer.add_scalar(key, value, locs["it"])
                    ep_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""
                else:
                    self.writer.add_scalar("Episode/" + key, value, locs["it"])
                    ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""
        mean_std = self.alg.actor_critic.action_std.mean()
        fps = int(self.num_steps_per_env * self.env.num_envs / (locs["collection_time"] + locs["learn_time"]))

        for key, value in locs["loss_dict"].items():
            self.writer.add_scalar(f"Loss/{key}", value, locs["it"])

        self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, locs["it"])
        self.writer.add_scalar("Policy/mean_noise_std", mean_std.item(), locs["it"])
        self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
        self.writer.add_scalar("Perf/collection time", locs["collection_time"], locs["it"])
        self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])
        if len(locs["rewbuffer"]) > 0:
            self.writer.add_scalar("Train/mean_reward", statistics.mean(locs["rewbuffer"]), locs["it"])
            self.writer.add_scalar("Train/mean_episode_length", statistics.mean(locs["lenbuffer"]), locs["it"])
            if self.logger_type != "wandb":  # wandb does not support non-integer x-axis logging
                self.writer.add_scalar("Train/mean_reward/time", statistics.mean(locs["rewbuffer"]), self.tot_time)
                self.writer.add_scalar(
                    "Train/mean_episode_length/time", statistics.mean(locs["lenbuffer"]), self.tot_time
                )

        # Video recording for wandb
        if self.logger_type == "wandb":
            self.writer.update_video_files(log_name="Video", fps=int(1.0 / self.env.unwrapped.step_dt))

        str = f" \033[1m Learning iteration {locs['it']}/{locs['tot_iter']} \033[0m "

        if len(locs["rewbuffer"]) > 0:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                            'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
                f"""{'Mean reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"""
                f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n"""
            )
            #   f"""{'Mean reward/step:':>{pad}} {locs['mean_reward']:.2f}\n"""
            #   f"""{'Mean episode length/episode:':>{pad}} {locs['mean_trajectory_length']:.2f}\n""")
        else:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                            'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
            )
            #   f"""{'Mean reward/step:':>{pad}} {locs['mean_reward']:.2f}\n"""
            #   f"""{'Mean episode length/episode:':>{pad}} {locs['mean_trajectory_length']:.2f}\n""")

        log_string += ep_string
        log_string += (
            f"""{'-' * width}\n"""
            f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
            f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
            f"""{'Total time:':>{pad}} {self.tot_time:.2f}s\n"""
            f"""{'ETA:':>{pad}} {self.tot_time / (locs['it'] + 1) * (
                               locs['num_learning_iterations'] - locs['it']):.1f}s\n"""
        )
        print(log_string)

    def save(self, path, infos=None):
        saved_dict = {
            **self.alg.state_dict(),
            "iter": self.current_learning_iteration,
            "infos": infos,
        }
        if self.empirical_normalization:
            saved_dict["obs_norm_state_dict"] = self.obs_normalizer.state_dict()
            saved_dict["critic_obs_norm_state_dict"] = self.critic_obs_normalizer.state_dict()
        torch.save(saved_dict, path)

        # Upload model to external logging service
        if self.logger_type in ["neptune", "wandb"]:
            self.writer.save_model(path, self.current_learning_iteration)

        # Export policy if a conversion callback is provided
        if self.post_save_callback is not None:
            self.env_cfg_dict["deployment_metadata"]["model_name"] = f"model_{self.current_learning_iteration}.pt"
            self.post_save_callback(
                self.env.unwrapped,
                self.alg.actor_critic.actor,
                self.obs_normalizer,
                self.export_dir,
                self.exported_onnx_filename,
                self.env_cfg_dict,
            )

    def load(self, path, load_optimizer=True):
        loaded_dict = torch.load(path)
        resumed_training = self.alg.actor_critic.load_state_dict(loaded_dict["model_state_dict"])
        if self.empirical_normalization:
            if resumed_training:
                self.obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
                self.critic_obs_normalizer.load_state_dict(loaded_dict["critic_obs_norm_state_dict"])
            else:
                teacher_obs_norm_state_dict = loaded_dict["obs_norm_state_dict"]
                # Set the count value to the max so the parameters stay fixed.
                teacher_obs_norm_state_dict["_count"] = torch.tensor([[1.0e8]])
                self.critic_obs_normalizer.load_state_dict(teacher_obs_norm_state_dict)
        if load_optimizer and resumed_training:
            self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
        if resumed_training:
            self.current_learning_iteration = loaded_dict["iter"]
        return loaded_dict["infos"]

    def get_inference_policy(self, device=None):
        self.eval_mode()  # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.actor_critic.to(device)
        policy = self.alg.actor_critic.act_inference
        if self.cfg["empirical_normalization"]:
            if device is not None:
                self.obs_normalizer.to(device)
            policy = lambda x: self.alg.actor_critic.act_inference(self.obs_normalizer(x))  # noqa: E731
        return policy

    def train_mode(self):
        self.alg.actor_critic.train()
        if self.empirical_normalization:
            self.obs_normalizer.train()
            self.critic_obs_normalizer.train()

    def eval_mode(self):
        self.alg.actor_critic.eval()
        if self.empirical_normalization:
            self.obs_normalizer.eval()
            self.critic_obs_normalizer.eval()

    def add_git_repo_to_log(self, repo_file_path):
        self.git_status_repos.append(repo_file_path)

    def register_post_save_callback(
        self,
        post_save_callback: Callable[[object, ActorCritic, EmpiricalNormalization, str, str, dict | None], None],
        exported_onnx_filename: str = "policy.onnx",
    ):
        """
        Register callback function to convert policy torch files to ONNX. If this function is registered, then the callback will be triggered every time the policy is saved.
        Args:
            post_save_callback: A function that converts a trained policy to ONNX format.
            It should accept (env, actor_critic, normalizer, export_model_dir, file_name) and optionally env_cfg as its arguments.
            exported_onnx_filename: File name of the converted onnx policy.
        """
        self.exported_onnx_filename = exported_onnx_filename
        self.post_save_callback = post_save_callback
