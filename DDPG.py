import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import matplotlib.pyplot as plt
from collections import deque, namedtuple
from IPython import display
from IPython.display import clear_output

Transition = namedtuple("Transition", ("state", "action", "next_state", "reward", "done"))

class ReplayMemory:
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)
    
# To learn a policy
class Actor(nn.Module):
    def __init__(self, num_observations, action_space_dim):
        super(Actor, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(num_observations, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, action_space_dim),
            # Put node values between -1 and 1
            nn.Tanh()
        )

    def forward(self, x):
        return self.network(x)

# To learn a q-function to evaluate future rewards (every time you feed a state and action in, it gives you a state-action value)
class Critic(nn.Module):
    def __init__(self, num_observations, action_space_dim):
        super(Critic, self).__init__()
        self.network = nn.Sequential(
            # Takes in BOTH observations and actions
            nn.Linear(num_observations + action_space_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            # Output is always one node since it is a q-value. No need for an activation function because this will output the raw q-value
            nn.Linear(128, 1)
        )

    def forward(self, obs, action):
        # Combine along dimension 1 so it is one continuous tensor to input into network
        x = torch.cat([obs, action], dim=1)
        return self.network(x)

class DDPG:
    def __init__(self, device, num_observations, action_space_dim, batch_size, actor_learning_rate, critic_learning_rate, tau, discount_factor):
        self.device = device

        self.actor_network = Actor(num_observations, action_space_dim).to(self.device)
        self.actor_target_network = Actor(num_observations, action_space_dim).to(self.device)
        actor_network_state_dict = self.actor_network.state_dict()
        self.actor_target_network.load_state_dict(actor_network_state_dict)

        self.critic_network = Critic(num_observations, action_space_dim).to(self.device)
        self.critic_target_network = Critic(num_observations, action_space_dim).to(self.device)
        critic_network_state_dict = self.critic_network.state_dict()
        self.critic_target_network.load_state_dict(critic_network_state_dict)

        self.actor_optimizer = optim.Adam(self.actor_network.parameters(), actor_learning_rate)
        self.critic_optimizer = optim.Adam(self.critic_network.parameters(), critic_learning_rate)

        self.memory = ReplayMemory(100000)

        self.batch_size = batch_size
        self.actor_learning_rate = actor_learning_rate
        self.critic_learning_rate = critic_learning_rate
        self.tau = tau
        self.discont_factor = discount_factor

        self.noise_scale = 0.2
        self.noise_final = 0.05
        self.noise_decay = 0.9998


        self.episode_rewards = []
        self.critic_losses = []
        self.actor_losses = []

    def pick_action(self, state):
        with torch.no_grad():
            # Need to unsqueeze state because actor_network processes batches (this makes it so it is a batch of size 1)
            state = torch.FloatTensor(state).unsqueeze(0)
            # Pass the unsqueezed state into the network and then remove the extra dimension
            action = self.actor_network(state).squeeze().numpy()

        # Adding noise for exploration
        action += np.random.normal(0, self.noise_scale, size=action.shape)

        self.noise_scale = max(self.noise_final, self.noise_scale * self.noise_decay)
        # Clamping it between -1 and 1 since noise could bring it out of those bounds
        return np.clip(action, -1, 1)

    def train(self):
        # Make sure memory has enough data if it wants to train so agent isn't training off of garbage
        if len(self.memory) < 5000:
            return
        
        # Grab a sample of Transitions (memory stores Transitions)
        sample = self.memory.sample(self.batch_size)
        # Create a Transition where each element becomes a tuple 
        # Ex: Transition( (state1, state2, ...), (action1, action2, ...), (next_state1, next_state2, ...), (reward1, reward2, ...),  (done1, done2, ...))
        batch = Transition(*zip(*sample))

        # Extract tuple and combine all the tensors into one tensor
        state_batch = torch.cat(batch.state)
        action_batch = torch.cat(batch.action)
        reward_batch = torch.cat(batch.reward).float()
        done_batch = torch.cat(batch.done).float()

        # Make sure nothing in this block of code backprops (makes it so agent doesn't learn here)
        with torch.no_grad():
            target_state_action_values = torch.zeros((self.batch_size, 1), device=self.device)
            # Marks the states that have a valid next_state and aren't terminal
            non_term_mask = torch.tensor([s is not None for s in batch.next_state],
                                        device=self.device, dtype=torch.bool)
            
            # Check if there are any non-terminal states
            if non_term_mask.any():
                # Create tensor of the next_states that aren't terminal
                non_terminal_next_states = torch.cat([s for s in batch.next_state if s is not None])
                next_action = self.actor_target_network(non_terminal_next_states)
                # Only evaluate non-terminal rows of the batch. If it is terminal, then it's set to 0 (that's what non_term_mask is doing)
                target_state_action_values[non_term_mask] = self.critic_target_network(non_terminal_next_states, next_action)

            # Bellman Equation!
            target_state_action_values = reward_batch.unsqueeze(1) + (1 - done_batch.unsqueeze(1)) * self.discont_factor * target_state_action_values

        current_state_action_values = self.critic_network(state_batch, action_batch)

        critic_loss = nn.MSELoss()(current_state_action_values, target_state_action_values)
        # Clear old gradients
        self.critic_optimizer.zero_grad()
        # Calculate partial derivatives and adds up gradients
        critic_loss.backward()
        # Update the weights of critic network using gradients
        self.critic_optimizer.step()

        # Put a negative so we can do gradient ascent instead of descent (we want to maximize Q, not minimize it)
        actor_loss = -self.critic_network(state_batch, self.actor_network(state_batch)).mean()
        # Clear old gradients
        self.actor_optimizer.zero_grad()
        # Calculate partial derivatives and adds up gradients
        actor_loss.backward()
        # Update the weights of critic network using gradients
        self.actor_optimizer.step()

        # For plotting
        self.critic_losses.append(critic_loss.item())
        self.actor_losses.append(actor_loss.item())

        # Softly update the target networks so training is more stable
        self._soft_update(self.critic_target_network, self.critic_network, self.tau)
        self._soft_update(self.actor_target_network,  self.actor_network,  self.tau)

    def _soft_update(self, target, source, tau):
      for target_param, source_param in zip(target.parameters(), source.parameters()):
        target_param.data.mul_(1 - tau).add_(source_param.data, alpha=tau)

    def add_episode_reward(self, time):
        self.episode_rewards.append(time)

    def plot(self, show_result=False):
      clear_output(wait=True)
      fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8,8))

      # Rewards Graph
      rewards_t = torch.tensor(self.episode_rewards, dtype=torch.float)
      ax1.set_title("Result" if show_result else "Training...")
      ax1.set_xlabel("Episode")
      ax1.set_ylabel("Reward")
      ax1.plot(rewards_t.numpy(), label="Reward")

      if len(rewards_t) >= 100:
          means = rewards_t.unfold(0, 100, 1).mean(1).view(-1)
          means = torch.cat((torch.zeros(99), means))
          ax1.plot(means.numpy(), label="100-episode avg")

      ax1.legend()

      # Loss Graph
      ax2.set_title("Losses")
      ax2.set_xlabel("Training Step")
      ax2.set_ylabel("Loss")
      ax2.plot(self.critic_losses, label="Critic Loss")
      ax2.plot(self.actor_losses, label="Actor Loss")
      ax2.legend()

      plt.tight_layout()
      display.display(fig)
      plt.pause(0.001)

    def push_memory(self, *args):
        self.memory.push(*args)

    def save_model(self):
        torch.save(self.actor_network.state_dict(), "actor_network.pth")
        torch.save(self.critic_network.state_dict(), "critic_network.pth")

    def load_model(self):
        self.actor_network.load_state_dict(torch.load("actor_network (1).pth"))
        self.actor_network.eval()