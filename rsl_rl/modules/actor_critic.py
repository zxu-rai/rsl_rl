#  Copyright 2021 ETH Zurich, NVIDIA CORPORATION
#  SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal

from rsl_rl.utils import ActorCriticModelCfg, FeedForwardNetworkCfg


class ActorCritic(nn.Module):
    is_recurrent = False

    def __init__(
        self,
        policy_config: ActorCriticModelCfg | None = None,
        network_config: FeedForwardNetworkCfg | None = None,
        init_noise_std=1.0,
        use_log_std: bool = False,
        **kwargs,
    ):
        """
        Initializes the ActorCritic model, which can either take predefined actor and critic
        networks through `policy_config` or dynamically construct them using parameters
        provided in `network_config`.

        Args:
            policy_config (ActorCriticModelCfg, optional): A dictionary that contains prebuilt actor and critic
                models. This can be used if you want to define custom actor and critic networks.
                Example structure:
                ```
                policy_config = ActorCriticModelCfg(
                    "actor_model": nn.Module,  # Prebuilt PyTorch actor model
                    "critic_model": nn.Module  # Prebuilt PyTorch critic model
                )
                ```
                - `actor_model` (nn.Module): A neural network module defining the actor.
                - `critic_model` (nn.Module): A neural network module defining the critic.

            network_config (NetworkCfg, optional): A dictionary specifying the configuration to
                dynamically build the actor and critic networks from scratch. If `policy_config`
                is not provided, this argument should be used. Example structure:
                ```
                network_config = NetworkCfg(
                    'num_actor_obs': int,      # Number of observations for the actor
                    'num_critic_obs': int,     # Number of observations for the critic
                    'num_actions': int,        # Number of possible actions
                    'actor_hidden_dims': list[int], # List of hidden layer sizes for the actor
                    'critic_hidden_dims': list[int],# List of hidden layer sizes for the critic
                    'activation': str          # Activation function for the networks
                )
                ```
                - `num_actor_obs` (int): Number of observation features fed to the actor network.
                - `num_critic_obs` (int): Number of observation features fed to the critic network.
                - `num_actions` (int): Number of possible actions that the actor can choose from.
                - `actor_hidden_dims` (list of int): Hidden layer dimensions for the actor network.
                - `critic_hidden_dims` (list of int): Hidden layer dimensions for the critic network.
                - `activation` (str): Name of the activation function to use (e.g., `'relu'`, `'elu'`).

            init_noise_std (float, optional): Initial standard deviation for adding noise
                to the action output (used in exploration). Defaults to 1.0.

            **kwargs: Additional keyword arguments, which are currently ignored, but can be
                passed for potential future extensions.

        Notes:
            - You must provide either `policy_config` or `network_config`, but not both.
              If both are provided, an error will be raised.

        Example Usage:
            Using `policy_config`:
            ```
            actor_model = CustomActorModel()
            critic_model = CustomCriticModel()
            model = ActorCritic(policy_config={'actor_model': actor_model, 'critic_model': critic_model})
            ```

            Using `network_config`:
            ```
            network_config = NetworkCfg(
                'num_actor_obs': 24,
                'num_critic_obs': 24,
                'num_actions': 4,
                'actor_hidden_dims': [128, 64],
                'critic_hidden_dims': [128, 64],
                'activation': 'relu'
            )
            model = ActorCritic(network_config=network_config)
            ```
        """
        if kwargs:
            print(
                "ActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        if (network_config is None) and (policy_config is None):
            raise ValueError("You must define either policy_config or network_config.")
        if (network_config is not None) and (policy_config is not None):
            raise ValueError("You cannot define both policy_config and network_config.")

        super().__init__()

        # Extract policy-related configurations
        if policy_config is not None:
            self.actor = policy_config.actor_model
            self.critic = policy_config.critic_model
            num_actions = self.actor.output_dimension
        else:
            # Extract network-related configurations
            num_actor_obs = network_config.num_actor_obs
            num_critic_obs = network_config.num_critic_obs
            num_actions = network_config.num_actions
            actor_hidden_dims = network_config.actor_hidden_dims
            critic_hidden_dims = network_config.critic_hidden_dims
            activation = network_config.activation

            activation = get_activation(activation)

            mlp_input_dim_a = num_actor_obs
            mlp_input_dim_c = num_critic_obs
            # Policy
            actor_layers = []
            actor_layers.append(nn.Linear(mlp_input_dim_a, actor_hidden_dims[0]))
            actor_layers.append(activation)
            for layer_index in range(len(actor_hidden_dims)):
                if layer_index == len(actor_hidden_dims) - 1:
                    actor_layers.append(nn.Linear(actor_hidden_dims[layer_index], num_actions))
                else:
                    actor_layers.append(nn.Linear(actor_hidden_dims[layer_index], actor_hidden_dims[layer_index + 1]))
                    actor_layers.append(activation)
            self.actor = nn.Sequential(*actor_layers)

            # Value function
            critic_layers = []
            critic_layers.append(nn.Linear(mlp_input_dim_c, critic_hidden_dims[0]))
            critic_layers.append(activation)
            for layer_index in range(len(critic_hidden_dims)):
                if layer_index == len(critic_hidden_dims) - 1:
                    critic_layers.append(nn.Linear(critic_hidden_dims[layer_index], 1))
                else:
                    critic_layers.append(
                        nn.Linear(critic_hidden_dims[layer_index], critic_hidden_dims[layer_index + 1])
                    )
                    critic_layers.append(activation)
            self.critic = nn.Sequential(*critic_layers)

        # Print actor and critic networks and their parameter counts (comma formatted)
        actor_param_count = self._count_parameters(self.actor)
        critic_param_count = self._count_parameters(self.critic)

        print(f"Actor network:\n{self.actor}")
        print(f"Number of learnable parameters: {actor_param_count:,}\n")

        print(f"Critic network:\n{self.critic}")
        print(f"Number of learnable parameters: {critic_param_count:,}\n")

        # Action noise
        self.use_log_std = use_log_std
        if self.use_log_std:
            self._log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            self._std = nn.Parameter(init_noise_std * torch.ones(num_actions))

        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False

        # seems that we get better performance without init
        # self.init_memory_weights(self.memory_a, 0.001, 0.)
        # self.init_memory_weights(self.memory_c, 0.001, 0.)

    @staticmethod
    def _count_parameters(model: nn.Module) -> int:
        """Counts the number of learnable parameters in a model."""
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    @staticmethod
    # not used at the moment
    def init_weights(sequential, scales):
        [
            torch.nn.init.orthogonal_(module.weight, gain=scales[idx])
            for idx, module in enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))
        ]

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, observations):
        mean = self.actor(observations)
        if self.use_log_std:
            std = torch.exp(self._log_std).expand_as(mean)
        else:
            std = self._std.expand_as(mean)
        self.distribution = Normal(mean, std)

    def act(self, observations, **kwargs):
        self.update_distribution(observations)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations):
        actions_mean = self.actor(observations)
        return actions_mean

    def evaluate(self, critic_observations, **kwargs):
        value = self.critic(critic_observations)
        return value

    def load_state_dict(self, state_dict, strict=True):
        """Load the parameters of the actor-critic model"""
        # Backward compatibility for policies trained before log std was available
        if "std" in state_dict:
            if self.use_log_std:  # This value should be false for any policy containing `std`
                self._std = nn.Parameter(torch.ones_like(self._log_std))
                del self._log_std
                self.use_log_std = False
            state_dict["_std"] = state_dict.pop("std")

        super().load_state_dict(state_dict, strict=strict)
        return True


def get_activation(act_name):
    if act_name == "elu":
        return nn.ELU()
    elif act_name == "selu":
        return nn.SELU()
    elif act_name == "relu":
        return nn.ReLU()
    elif act_name == "crelu":
        return nn.CReLU()
    elif act_name == "lrelu":
        return nn.LeakyReLU()
    elif act_name == "tanh":
        return nn.Tanh()
    elif act_name == "sigmoid":
        return nn.Sigmoid()
    else:
        print("invalid activation function!")
        return None
