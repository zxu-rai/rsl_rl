import torch.nn as nn
from dataclasses import MISSING, dataclass


@dataclass
class FeedForwardNetworkCfg:
    num_actor_obs: int = MISSING
    """Number of observations (input features) for the actor network.
    This defines the size of the input layer for the actor model."""

    num_critic_obs: int = MISSING
    """Number of observations (input features) for the critic network.
    This defines the size of the input layer for the critic model."""

    num_actions: int = MISSING
    """Number of possible actions the actor can output.
    This defines the size of the output layer for the actor model."""

    actor_hidden_dims: list[int] = MISSING
    """List specifying the sizes of the hidden layers in the actor network.
    Each entry in the list corresponds to the number of neurons in that hidden layer."""

    critic_hidden_dims: list[int] = MISSING
    """List specifying the sizes of the hidden layers in the critic network.
    Each entry in the list corresponds to the number of neurons in that hidden layer."""

    activation: str = "elu"
    """Activation function to be used in both actor and critic networks.
    Common options include 'relu', 'tanh', and 'elu'. Determines the non-linearity applied to the output of each layer."""


@dataclass
class ActorCriticModelCfg:
    actor_model: nn.Module = MISSING
    """PyTorch neural network module for the actor model.
    This defines the structure and parameters of the actor, which maps observations to actions."""

    critic_model: nn.Module = MISSING
    """PyTorch neural network module for the critic model.
    This defines the structure and parameters of the critic, which estimates the value function given observations."""
