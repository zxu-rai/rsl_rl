# Copyright (c) 2025 Boston Dynamics AI Institute LLC. All rights reserved.

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim

from rsl_rl.modules import ActorCritic, Discriminator, EmpiricalNormalization
from rsl_rl.storage import MotionDataset, ReplayBuffer, RolloutStorage


class AMP:
    """Adversarial Motion Priors (AMP) training class.

    This class implements a training pipeline for Adversarial Motion Priors (AMP) with PPO as the RL algorithm.
    The AMP component consists of a discriminator that distinguishes between expert demonstrations
    and policy-generated states.
    """

    actor_critic: ActorCritic
    discriminator: Discriminator
    amp_expert_dataset: MotionDataset

    def __init__(
        self,
        actor_critic,
        amp_dataset,
        num_learning_epochs=1,
        num_mini_batches=1,
        # PPO
        clip_param=0.2,
        gamma=0.998,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.0,
        learning_rate=1e-3,
        max_grad_norm=1.0,
        use_clipped_value_loss=True,
        schedule="fixed",
        desired_kl=0.01,
        # AMP
        disc_hidden_dims=[1024, 512],
        num_disc_obs=0,
        style_reward_coeff=1,
        disc_normalization=True,
        disc_learning_rate=1e-3,
        disc_loss="LSGAN",
        amp_replay_buffer_size=1000000,
        device="cpu",
    ):
        """Initialize the AMP training class.

        Args:
            actor_critic (ActorCritic): Actor-critic model to be trained.
            num_learning_epochs (int): Number of epochs per update cycle.
            num_mini_batches (int): Number of mini-batches for each epoch.
            clip_param (float): PPO clipping parameter.
            gamma (float): Discount factor for rewards.
            lam (float): GAE (Generalized Advantage Estimation) lambda.
            value_loss_coef (float): Coefficient for value function loss in PPO.
            entropy_coef (float): Coefficient for entropy in PPO loss.
            learning_rate (float): Learning rate for the actor-critic optimizer.
            max_grad_norm (float): Maximum gradient norm for clipping.
            use_clipped_value_loss (bool): Whether to use clipped value function loss in PPO.
            schedule (str): Learning rate schedule type (e.g. 'fixed', 'adaptive').
            desired_kl (float): Desired KL divergence for adaptive learning rate.
            disc_hidden_dims (list of int): Hidden layer sizes for the discriminator.
            num_disc_obs (int): Dimension of the discriminator input.
            style_reward_coeff (float): Coefficient for the style reward term added by AMP.
            disc_normalization (bool): Whether to apply empirical normalization to discriminator inputs.
            disc_learning_rate (float): Learning rate for the discriminator optimizer.
            disc_loss (str): Type of GAN loss to use for the discriminator (e.g., "LSGAN", "WGAN").
            amp_replay_buffer_size (int): Size of the replay buffer for AMP.
            device (str): Device on which computations will be performed (e.g., 'cpu' or 'cuda').
        """
        self.device = device

        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.disc_learning_rate = disc_learning_rate
        self.disc_loss = disc_loss
        self.amp_replay_buffer_size = amp_replay_buffer_size

        # AMP / PPO components
        self.actor_critic = actor_critic
        self.actor_critic.to(self.device)
        self.discriminator = Discriminator(
            input_dim=num_disc_obs, hidden_layer_sizes=disc_hidden_dims, device=self.device
        )
        if disc_normalization:
            self.disc_normalizer = EmpiricalNormalization(shape=num_disc_obs).to(self.device)
        else:
            self.disc_normalizer = nn.Identity()
        self.discriminator.to(self.device)
        self.storage = None  # initialized later
        self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=learning_rate)
        self.transition = RolloutStorage.Transition()

        # AMP Storage
        self.amp_storage = ReplayBuffer(
            dim=self.discriminator.input_dim, buffer_size=self.amp_replay_buffer_size, device=self.device
        )
        self.amp_expert_dataset = amp_dataset

        # Optimizers for the discriminator
        disc_params = [
            {"params": self.discriminator.trunk.parameters(), "weight_decay": 10e-4, "name": "amp_trunk"},
            {"params": self.discriminator.head.parameters(), "weight_decay": 10e-2, "name": "amp_head"},
        ]
        self.disc_optimizer = optim.Adam(disc_params, lr=self.disc_learning_rate)

        # AMP / PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.style_reward_coeff = style_reward_coeff

        # symmetry
        self.symmetry_func = None

    def state_dict(self):
        """State dictionaries defining the algorithm"""
        return {
            "model_state_dict": self.actor_critic.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "discriminator_state_dict": self.discriminator.state_dict(),
            "disc_optimizer_state_dict": self.disc_optimizer.state_dict(),
        }

    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape):
        """Initialize the PPO rollout storage.

        Args:
            num_envs (int): Number of parallel environments.
            num_transitions_per_env (int): Number of transitions per environment in one rollout.
            actor_obs_shape (tuple of int): Shape of actor observations.
            critic_obs_shape (tuple of int): Shape of critic observations.
            action_shape (tuple of int): Shape of the actions.
        """
        self.storage = RolloutStorage(
            num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape, self.device
        )

    def test_mode(self) -> None:
        """Set the actor-critic model to evaluation mode."""
        self.actor_critic.test()

    def train_mode(self) -> None:
        """Set the actor-critic model to training mode."""
        self.actor_critic.train()

    def act(self, obs, critic_obs) -> torch.Tensor:
        """Select an action given current observations.

        Args:
            obs (torch.Tensor): Current observations for action selection.
            critic_obs (torch.Tensor): Observations used by the critic (value function).

        Returns:
            torch.Tensor: Actions selected by the policy.
        """
        if self.actor_critic.is_recurrent:
            self.transition.hidden_states = self.actor_critic.get_hidden_states()
        # Compute the actions and values
        self.transition.actions = self.actor_critic.act(obs).detach()
        self.transition.values = self.actor_critic.evaluate(critic_obs).detach()
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        # Need to record obs and critic_obs before env.step()
        self.transition.observations = obs
        self.transition.critic_observations = critic_obs
        return self.transition.actions

    def process_env_step(self, obs, rewards, dones, infos) -> None:
        """Process a single environment step and update the AMP storage.

        This method adds the new states into the AMP replay buffer, computes
        style rewards using the discriminator, and adds the resulting transitions
        into the PPO rollout storage.

        Args:
            obs (torch.Tensor): Next observations from the environment.
            rewards (torch.Tensor): Reward signals returned by the environment (task rewards).
            dones (torch.Tensor): Done flags indicating the end of an episode.
            infos (dict): Additional information from the environment, including 'amp' observations if available.
        """
        if "amp" in infos["observations"]:
            # Flatten history/time dimension (stack consecutive observations)
            amp_obs_ = torch.flatten(infos["observations"]["amp"], start_dim=1)
            self.amp_storage.add(amp_obs_)
            amp_obs = self.disc_normalizer(amp_obs_)
        else:
            self.amp_storage.add(obs)
            amp_obs = obs

        # Compute style reward according to the AMP framework
        with torch.no_grad():
            disc_score = self.discriminator(amp_obs).squeeze()
        style_reward = torch.clamp(1 - 0.25 * torch.square(disc_score - 1), min=0)  # Project to [0, 1]

        # Combine environment reward and style reward
        self.transition.rewards = (
            1.0 - self.style_reward_coeff
        ) * rewards.clone() + self.style_reward_coeff * style_reward.clone()
        self.transition.dones = dones

        # Bootstrapping on time outs
        if "time_outs" in infos:
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * infos["time_outs"].unsqueeze(1).to(self.device), 1
            )

        # Add amp style reward to infos for logging purposes
        infos["log"]["AMP/amp_reward"] = style_reward

        # Record the transition for PPO
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        # Reset recurrent states if any
        self.actor_critic.reset(dones)

    def compute_returns(self, last_critic_obs) -> None:
        """Compute returns and advantages for PPO using GAE.

        Args:
            last_critic_obs (torch.Tensor): Observations for the critic at the last timestep.
        """
        last_values = self.actor_critic.evaluate(last_critic_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    def update(self) -> tuple[float]:
        """Perform a combined PPO and AMP update.

        1. PPO update:
           - Minimizes the clipped surrogate loss, value loss, and encourages policy
             entropy. Optionally applies an adaptive learning rate schedule based on KL.
        2. AMP update:
           - Uses a discriminator to distinguish between policy and expert states.
           - Updates the discriminator via LSGAN or WGAN objectives.
           - Computes a gradient penalty to enforce Lipschitz constraints when WGAN is used.

        Returns:
            tuple of float: A tuple containing mean value loss, mean surrogate loss.
        """
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_amp_expert_loss = 0
        mean_amp_policy_loss = 0
        mean_amp_disc_loss = 0
        mean_grad_pen_loss = 0
        mean_policy_pred = 0
        mean_expert_pred = 0

        if self.actor_critic.is_recurrent:
            generator = self.storage.reccurent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        amp_policy_generator = self.amp_storage.mini_batch_generator(
            self.num_learning_epochs * self.num_mini_batches,
            self.storage.num_envs * self.storage.num_transitions_per_env // self.num_mini_batches,
        )

        amp_expert_generator = self.amp_expert_dataset.mini_batch_generator(
            self.num_learning_epochs * self.num_mini_batches,
            self.storage.num_envs * self.storage.num_transitions_per_env // self.num_mini_batches,
        )

        # -----------------------
        # 1. PPO Update
        # -----------------------
        for (
            obs_batch,
            critic_obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            hid_states_batch,
            masks_batch,
        ) in generator:
            self.actor_critic.act(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
            actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
            value_batch = self.actor_critic.evaluate(
                critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1]
            )
            mu_batch = self.actor_critic.action_mean
            sigma_batch = self.actor_critic.action_std
            entropy_batch = self.actor_critic.entropy

            # KL-based adaptive learning rate (if enabled)
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch))
                        - 0.5,
                        axis=-1,
                    )
                    kl_mean = torch.mean(kl)

                    if kl_mean > self.desired_kl * 2.0:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            # PPO surrogate loss
            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value function loss
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            # Final combined loss for PPO
            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
            self.optimizer.step()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates

        # -----------------------
        # 2. AMP Discriminator Update
        # -----------------------
        for sample_amp_policy, sample_amp_expert in zip(amp_policy_generator, amp_expert_generator):
            self.disc_normalizer.eval()
            policy_state = self.disc_normalizer(sample_amp_policy)
            expert_state = self.disc_normalizer(sample_amp_expert)
            self.disc_normalizer.train()

            policy_pred = self.discriminator(policy_state)
            expert_pred = self.discriminator(expert_state)

            if self.disc_loss == "LSGAN":
                expert_loss = torch.nn.MSELoss()(expert_pred, torch.ones(expert_pred.size(), device=self.device))
                policy_loss = torch.nn.MSELoss()(policy_pred, -1 * torch.ones(policy_pred.size(), device=self.device))
                disc_loss = 0.5 * (expert_loss + policy_loss)
            elif self.disc_loss == "WGAN":
                disc_loss = policy_pred.mean() - expert_pred.mean()
            else:
                raise NotImplementedError

            grad_pen_loss = self.discriminator.compute_grad_penalty(expert_state, lambda_=20)
            amp_loss = disc_loss + grad_pen_loss

            self.disc_optimizer.zero_grad()
            amp_loss.backward()
            self.disc_optimizer.step()

            mean_amp_expert_loss += expert_loss.item()
            mean_amp_policy_loss += policy_loss.item()
            mean_amp_disc_loss += amp_loss.item()
            mean_grad_pen_loss += grad_pen_loss.item()
            mean_policy_pred += policy_pred.mean().item()
            mean_expert_pred += expert_pred.mean().item()

        num_disc_updates = self.num_learning_epochs * self.num_mini_batches
        mean_amp_expert_loss /= num_disc_updates
        mean_amp_policy_loss /= num_disc_updates
        mean_amp_disc_loss /= num_disc_updates
        mean_grad_pen_loss /= num_disc_updates
        mean_policy_pred /= num_disc_updates
        mean_expert_pred /= num_disc_updates

        # Clear rollout buffer for next rollout (PPO is on-policy)
        self.storage.clear()

        # Create loss dict for logging
        losses = {
            "surrogate": mean_surrogate_loss,
            "value_function": mean_surrogate_loss,
            "amp_grad_pen": mean_grad_pen_loss,
            "amp_disc_loss": mean_amp_disc_loss,
            "amp_expert_loss": mean_amp_expert_loss,
            "amp_policy_loss": mean_amp_policy_loss,
        }

        return losses
