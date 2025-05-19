# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# torch
import torch.nn as nn
import torch.optim as optim

# rsl-rl
from rsl_rl.modules import StudentTeacher
from rsl_rl.storage import RolloutStorage


class Distillation:
    """Distillation algorithm for training a student model to mimic a teacher model."""

    actor_critic: StudentTeacher
    """The student teacher model."""

    def __init__(
        self,
        policy,
        num_learning_epochs=1,
        gradient_length=15,
        learning_rate=1e-3,
        device="cpu",
    ):
        self.device = device
        self.learning_rate = learning_rate

        # distillation components
        # Note that we call the policy actor_critic, which is factually incorrect. This is just so I don't
        # have to modify all of the other algorithm files
        self.actor_critic = policy
        self.actor_critic.to(self.device)
        self.storage = None  # initialized later
        self.optimizer = optim.Adam(self.actor_critic.student.parameters(), lr=self.learning_rate)
        self.transition = RolloutStorage.Transition()

        # distillation parameters
        self.num_learning_epochs = num_learning_epochs
        self.gradient_length = gradient_length

        self.num_updates = 0

    def state_dict(self):
        """State dictionaries defining the algorithm"""
        return {
            "model_state_dict": self.actor_critic.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }

    def init_storage(self, num_envs, num_transitions_per_env, student_obs_shape, teacher_obs_shape, actions_shape):
        # create rollout storage
        if self.gradient_length > num_transitions_per_env and self.actor_critic.is_recurrent:
            raise ValueError(
                "gradient_length should not exceed the number of transitions/steps per env."
                f"Gradient Length: {self.gradient_length}, Num Transitions: {num_transitions_per_env}"
            )
        self.storage = RolloutStorage(
            num_envs,
            num_transitions_per_env,
            student_obs_shape,
            teacher_obs_shape,
            actions_shape,
            self.device,
            training_type="distillation",
        )

    def test_mode(self) -> None:
        self.actor_critic.test()

    def train_mode(self) -> None:
        self.actor_critic.train()

    def act(self, obs, teacher_obs):
        # compute the actions
        self.transition.actions = self.actor_critic.act(obs).detach()
        self.transition.critic_actions = self.actor_critic.evaluate(teacher_obs).detach()
        # record the observations
        self.transition.observations = obs
        self.transition.critic_observations = teacher_obs
        return self.transition.actions

    def process_env_step(self, obs, rewards, dones, infos):
        # record the rewards and dones
        self.transition.rewards = rewards
        self.transition.dones = dones
        # record the transition
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.actor_critic.reset(dones)

    def update(self):
        self.num_updates += 1
        mean_behaviour_loss = 0
        loss = 0
        cnt = 0

        for epoch in range(self.num_learning_epochs):  # TODO unify num_steps_per_env and gradient_length
            self.actor_critic.reset()
            self.actor_critic.detach_hidden_states()
            for obs, _, _, critic_actions in self.storage.generator():

                # inference the student for gradient computation
                actions = self.actor_critic.act_inference(obs)

                # behaviour cloning loss
                behaviour_loss = nn.functional.mse_loss(actions, critic_actions)

                # total loss
                loss = loss + behaviour_loss

                mean_behaviour_loss += behaviour_loss.item()
                cnt += 1

                # gradient step
                if self.actor_critic.is_recurrent and cnt % self.gradient_length == 0:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                    self.actor_critic.detach_hidden_states()
                    loss = 0

            if not self.actor_critic.is_recurrent:
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                loss = 0

        mean_behaviour_loss /= cnt
        self.storage.clear()
        self.actor_critic.reset()  # TODO needed?

        # construct the loss dictionary
        loss_dict = {"behaviour": mean_behaviour_loss}

        return loss_dict
