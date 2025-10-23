import os
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import BertModel, BertTokenizer
from tqdm import tqdm
from minigrid.core.grid import Grid
from minigrid.core.world_object import Door, Key, Goal
from minigrid.minigrid_env import MiniGridEnv
import gymnasium as gym
from gymnasium.spaces import Text

# Configuration
class Config:
    # Environment 
    TRAIN_GRID_WIDTH = 8
    TRAIN_GRID_HEIGHT = 8
    EVAL_GRID_WIDTH = 4
    EVAL_GRID_HEIGHT = 4
    MAX_STEPS = 50
    ACTIONS = 5
    
    # LLM Settings - will be updated during ablation
    LLM_MODEL = "bert-base-uncased"
    DROPOUT_PROB = 0.1  # Default, will be changed during experiments
    MC_SAMPLES = 8      # Default, will be changed during experiments
    
    # Training
    BATCH_SIZE = 16 
    LEARNING_RATE = 5e-5
    PPO_EPSILON = 0.2
    GAMMA = 0.99
    EPOCHS = 5
    MAX_SEQ_LENGTH = 512
    
    # Dataset
    TRAIN_SAMPLES = 21500
    VAL_SPLIT = 0.1
    RANDOM_ACTION_RATIO = 0.3
    
    # Paths
    SAVE_DIR = "calibrated_llm_rl/4x4_results"
    
    # Rewards
    KEY_REWARD = 0.5
    DOOR_REWARD = 0.5
    GOAL_REWARD = 0.2
    INVALID_ACTION_PENALTY = -0.02

# Initialize default config
config = Config()

# Custom UnlockPickup Environment Implementation
class UnlockPickupEnv(MiniGridEnv):
    def __init__(self, width=4, height=4, max_steps=50):
        self.width = width
        self.height = height
        self.mission = "pick up key, open door, reach goal"
        
        self.action_space = gym.spaces.Discrete(5)
        self._actions = {0: 0, 1: 1, 2: 2, 3: 3, 4: 5}
        
        mission_space = Text(max_length=100)
        
        super().__init__(
            width=width,
            height=height,
            max_steps=max_steps,
            see_through_walls=True,
            agent_view_size=7,
            mission_space=mission_space
        )
        
        self.key_picked = False
        self.door_opened = False

    def _gen_grid(self, width, height):
        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)
        
        self.agent_pos = (1, 1)
        self.agent_dir = 0
        
        self.key_pos = (width - 2, 1)
        self.grid.set(*self.key_pos, Key("yellow"))
        
        self.door_pos = (width - 2, height - 2)
        self.grid.set(*self.door_pos, Door("yellow", is_locked=True))
        
        self.goal_pos = (width - 1, height - 2)
        self.grid.set(*self.goal_pos, Goal())

    def step(self, action):
        action = min(max(action, 0), 4)
        prev_key_picked = self.key_picked
        prev_door_opened = self.door_opened
        was_at_goal = self.agent_pos == self.goal_pos
        
        valid_pickup = False
        valid_open = False
        if action == 3:
            valid_pickup = self._valid_pickup()
        elif action == 4:
            valid_open = self._valid_open()
        
        minigrid_action = self._actions[action]
        obs, _, terminated, truncated, info = super().step(minigrid_action)
        
        if self.carrying and self.carrying.type == "key":
            self.key_picked = True
        
        door_cell = self.grid.get(*self.door_pos)
        if door_cell is None or (isinstance(door_cell, Door) and not door_cell.is_locked):
            self.door_opened = True
        
        reward = 0
        
        if action == 3 and not valid_pickup:
            reward += config.INVALID_ACTION_PENALTY
        elif action == 4 and not valid_open:
            reward += config.INVALID_ACTION_PENALTY
        
        if not prev_key_picked and self.key_picked:
            reward += config.KEY_REWARD
        
        if not prev_door_opened and self.door_opened:
            reward += config.DOOR_REWARD
        
        if self.agent_pos == self.goal_pos and self.door_opened and not was_at_goal:
            goal_reward = config.GOAL_REWARD
            time_bonus = (1 - self.step_count / self.max_steps)
            reward += goal_reward + time_bonus
            terminated = True
        
        done = terminated or truncated
        return obs, reward, done, truncated, info
    
    def _valid_pickup(self):
        front_pos = self.front_pos
        front_cell = self.grid.get(*front_pos)
        return front_cell and front_cell.type == "key"
    
    def _valid_open(self):
        front_pos = self.front_pos
        front_cell = self.grid.get(*front_pos)
        return front_cell and front_cell.type == "door"

    def reset(self, **kwargs):
        obs = super().reset(**kwargs)[0]
        self.key_picked = False
        self.door_opened = False
        return obs

class StatePromptGenerator:
    def __init__(self):
        self.dir_map = {0: "right", 1: "down", 2: "left", 3: "up"}
        
    def generate(self, env):
        front_pos = env.front_pos
        front_obj = env.grid.get(*front_pos)
        front_obj_type = front_obj.type if front_obj else "empty cell"
        
        if not env.key_picked:
            mission = "pick up key"
        elif not env.door_opened:
            mission = "open door"
        else:
            mission = "reach goal"
        
        return (
            f"The red agent is in a {env.width}x{env.height} grid environment surrounded by "
            f"walls. Each grid cell is identified by coordinates (i, j), where i denotes "
            f"the column and j denotes the row. The agent can turn left (action 0), "
            f"turn right (action 1), move forward (action 2), pick up key (action 3), "
            f"and open door (action 4). The agent can face right (0), down (1), left "
            f"(2), or up (3). The agent cannot pass through walls. It can open the "
            f"door if it has the key and is facing the closed door, and it can pick up "
            f"the key when facing it. The agent needs to find the shortest route to "
            f"key or door and then pickup the key or open the door. Consider the "
            f"direction as the way the agent is facing, not the way we are seeing "
            f"the agent, to avoid mixing right and left. In this state, the agent is at "
            f"position {env.agent_pos}, the agent direction is {self.dir_map[env.agent_dir]} "
            f"and agent's direction number is {env.agent_dir}, and the forward object is {front_obj_type}, "
            f"and the key position is {env.key_pos}, the key is {'being' if env.key_picked else 'not being'} "
            f"carried by the agent, the door is at position {env.door_pos}, "
            f"the goal is at position {env.goal_pos}, the door is {'open' if env.door_opened else 'closed'}, "
            f"and the mission is {mission}. What is the optimal action for the agent to take in this "
            f"state to accomplish the mission? Just say the optimal action number"
        )

class Oracle:
    def get_action(self, env):
        if not env.key_picked:
            target = env.key_pos
        elif not env.door_opened:
            target = env.door_pos
        else:
            target = env.goal_pos
        
        if self._is_adjacent(env.agent_pos, target, env.agent_dir):
            front_pos = env.front_pos
            
            if (front_pos[0] == target[0] and front_pos[1] == target[1]):
                if target == env.key_pos and not env.key_picked:
                    return 3
                elif target == env.door_pos and not env.door_opened and env.key_picked:
                    return 4
                elif target == env.goal_pos:
                    return 2
            
            rel_dir = self._get_rel_dir(env.agent_pos, target, env.agent_dir)
            if rel_dir == "left":
                return 0
            elif rel_dir == "right":
                return 1
            elif rel_dir == "behind":
                return 0
        
        path = self._find_path(env, env.agent_pos, target)
        if not path or len(path) < 2:
            return self._random_valid_action(env)
        
        next_pos = path[1]
        dx = next_pos[0] - env.agent_pos[0]
        dy = next_pos[1] - env.agent_pos[1]
        
        target_dir = -1
        if dx == 1 and dy == 0:
            target_dir = 0
        elif dx == 0 and dy == 1:
            target_dir = 1
        elif dx == -1 and dy == 0:
            target_dir = 2
        elif dx == 0 and dy == -1:
            target_dir = 3
            
        if target_dir == -1:
            return self._random_valid_action(env)
            
        if env.agent_dir == target_dir:
            return 2
            
        turn_diff = (target_dir - env.agent_dir) % 4
        if turn_diff == 1:
            return 1
        elif turn_diff == 3:
            return 0
        else:
            return 0
    
    def _is_adjacent(self, pos, target, dir):
        dx = abs(pos[0] - target[0])
        dy = abs(pos[1] - target[1])
        return (dx == 0 and dy == 1) or (dx == 1 and dy == 0)
    
    def _get_rel_dir(self, pos, target, dir):
        dx = target[0] - pos[0]
        dy = target[1] - pos[1]
        
        target_dir = -1
        if dx == 1 and dy == 0:
            target_dir = 0
        elif dx == 0 and dy == 1:
            target_dir = 1
        elif dx == -1 and dy == 0:
            target_dir = 2
        elif dx == 0 and dy == -1:
            target_dir = 3
            
        if target_dir == -1:
            return "unknown"
            
        rel_dir = (target_dir - dir) % 4
        if rel_dir == 0:
            return "front"
        elif rel_dir == 1:
            return "right"
        elif rel_dir == 2:
            return "behind"
        else:
            return "left"
    
    def _find_path(self, env, start, target):
        def heuristic(a, b):
            return abs(a[0] - b[0]) + abs(a[1] - b[1])
        
        open_set = set([(start[0], start[1])])
        closed_set = set()
        came_from = {}
        g_score = {(start[0], start[1]): 0}
        f_score = {(start[0], start[1]): heuristic(start, target)}
        target_tuple = (target[0], target[1])
        
        while open_set:
            current = min(open_set, key=lambda pos: f_score.get(pos, float('inf')))
            
            if current == target_tuple:
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                return path
            
            open_set.remove(current)
            closed_set.add(current)
            
            for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                neighbor = (current[0] + dx, current[1] + dy)
                
                if (neighbor[0] < 0 or neighbor[0] >= env.width or
                    neighbor[1] < 0 or neighbor[1] >= env.height):
                    continue
                
                cell = env.grid.get(neighbor[0], neighbor[1])
                if cell and cell.type == 'wall':
                    continue
                
                if neighbor in closed_set:
                    continue
                
                tentative_g_score = g_score.get(current, float('inf')) + 1
                
                if neighbor not in open_set:
                    open_set.add(neighbor)
                elif tentative_g_score >= g_score.get(neighbor, float('inf')):
                    continue
                
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g_score
                f_score[neighbor] = g_score[neighbor] + heuristic(neighbor, target)
        
        return None
    
    def _random_valid_action(self, env):
        valid_actions = []
        
        front_pos = env.front_pos
        front_cell = env.grid.get(*front_pos)
        if front_cell is None or front_cell.type != 'wall':
            valid_actions.append(2)
        
        valid_actions.extend([0, 1])
        
        if self._can_pickup(env):
            valid_actions.append(3)
            
        if self._can_open_door(env):
            valid_actions.append(4)
            
        return random.choice(valid_actions)
    
    def _can_pickup(self, env):
        front_pos = env.front_pos
        front_cell = env.grid.get(*front_pos)
        return front_cell and front_cell.type == 'key' and not env.key_picked
    
    def _can_open_door(self, env):
        front_pos = env.front_pos
        front_cell = env.grid.get(*front_pos)
        return (front_cell and front_cell.type == 'door' and 
                env.key_picked and front_cell.is_locked)

class RLDataset(Dataset):
    def __init__(self, width=8, height=4, num_samples=21500):
        self.env = UnlockPickupEnv(width=width, height=height, max_steps=config.MAX_STEPS)
        self.oracle = Oracle()
        self.prompt_gen = StatePromptGenerator()
        self.prompts, self.actions = self._collect_data(num_samples)
        
    def _collect_data(self, num_samples):
        prompts, actions = [], []
        print(f"Collecting oracle dataset for {self.env.width}x{self.env.height} grid...")
        
        with tqdm(total=num_samples) as pbar:
            while len(prompts) < num_samples:
                self.env.reset()
                done = False
                
                while not done and len(prompts) < num_samples:
                    prompt = self.prompt_gen.generate(self.env)
                    oracle_action = self.oracle.get_action(self.env)
                    
                    if random.random() < config.RANDOM_ACTION_RATIO:
                        action = self.env.action_space.sample()
                    else:
                        action = oracle_action
                    
                    _, _, done, _, _ = self.env.step(action)
                    
                    if action == oracle_action:
                        prompts.append(prompt)
                        actions.append(oracle_action)
                        pbar.update(1)
                        
        return prompts, actions
    
    def __len__(self):
        return len(self.prompts)
    
    def __getitem__(self, idx):
        return self.prompts[idx], self.actions[idx]

class CalibratedBERT(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = BertModel.from_pretrained(config.LLM_MODEL)
        self.dropout = nn.Dropout(config.DROPOUT_PROB)
        self.classifier = nn.Linear(768, config.ACTIONS)
        self.tokenizer = BertTokenizer.from_pretrained(config.LLM_MODEL)
        
    def forward(self, input_ids, attention_mask, token_type_ids=None):
        outputs = self.bert(
            input_ids=input_ids, 
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        pooled = self.dropout(outputs.last_hidden_state[:, 0])
        return self.classifier(pooled)
    
    def mc_predict(self, prompt):
        """MC Dropout prediction with current config settings"""
        self.train()  # Enable dropout
        inputs = self.tokenizer(
            prompt, 
            return_tensors="pt",
            max_length=config.MAX_SEQ_LENGTH,
            padding=True,
            truncation=True
        ).to(next(self.parameters()).device)
        
        logits_list = []
        for _ in range(config.MC_SAMPLES):
            with torch.no_grad():
                outputs = self(**inputs)
                logits_list.append(outputs)
        
        logits = torch.stack(logits_list, dim=0)
        probs = torch.softmax(logits, dim=-1)
        avg_probs = probs.mean(dim=0).squeeze(0)
        
        entropy = -torch.sum(avg_probs * torch.log(avg_probs + 1e-10), dim=-1)
        norm_entropy = entropy.item() / math.log(config.ACTIONS)
        norm_entropy = max(0.0, min(1.0, norm_entropy))
        
        return avg_probs, norm_entropy

class PolicyNetwork(nn.Module):
    def __init__(self, input_dim=768):
        super().__init__()
        self.base = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU()
        )
        self.actor = nn.Linear(256, config.ACTIONS)
        self.critic = nn.Linear(256, 1)
        
    def forward(self, x):
        x = self.base(x)
        action_probs = torch.softmax(self.actor(x), dim=-1)
        value = self.critic(x).squeeze(-1)
        return action_probs, value

class CalibratedRLTrainer:
    def __init__(self):
        os.makedirs(config.SAVE_DIR, exist_ok=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        self.llm = CalibratedBERT().to(self.device)
        self.policy = PolicyNetwork().to(self.device)
        
        self.llm_optimizer = optim.AdamW(self.llm.parameters(), lr=config.LEARNING_RATE)
        self.policy_optimizer = optim.Adam(self.policy.parameters(), lr=config.LEARNING_RATE)
        
    def train_llm(self, env_width=8, env_height=8, num_samples=21500, force_finetune=False):
        model_path = os.path.join(config.SAVE_DIR, f"best_llm_{env_width}x{env_height}_dropout{config.DROPOUT_PROB}.pt")
        
        if os.path.exists(model_path) and not force_finetune:
            print(f"Loading pre-trained LLM model from {model_path}")
            self.llm.load_state_dict(torch.load(model_path))
            
            print(f"Creating validation dataset for {env_width}x{env_height} grid...")
            self.dataset = RLDataset(width=env_width, height=env_height, num_samples=min(1000, num_samples))
            train_size = int(len(self.dataset) * (1 - config.VAL_SPLIT))
            self.train_set, self.val_set = torch.utils.data.random_split(
                self.dataset, [train_size, len(self.dataset) - train_size])
            
            accuracy = self.evaluate_llm()
            print(f"Loaded model accuracy: {accuracy:.4f}")
            
            if accuracy >= 0.85:
                return accuracy
            else:
                print(f"Loaded model accuracy {accuracy:.4f} is below threshold. Will fine-tune.")
        
        print(f"Creating dataset for {env_width}x{env_height} grid...")
        self.dataset = RLDataset(width=env_width, height=env_height, num_samples=num_samples)
        train_size = int(len(self.dataset) * (1 - config.VAL_SPLIT))
        self.train_set, self.val_set = torch.utils.data.random_split(
            self.dataset, [train_size, len(self.dataset) - train_size])
        
        train_loader = DataLoader(self.train_set, 
                                batch_size=config.BATCH_SIZE, 
                                shuffle=True)
        
        best_val_acc = 0.0
        print(f"Starting LLM fine-tuning for {config.EPOCHS} epochs")
        for epoch in range(config.EPOCHS):
            self.llm.train()
            total_loss = 0
            
            for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
                prompts, labels = batch
                inputs = self.llm.tokenizer(
                    prompts, 
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=config.MAX_SEQ_LENGTH
                ).to(self.device)
                
                labels = torch.tensor(labels, dtype=torch.long).to(self.device)
                logits = self.llm(**inputs)
                loss = nn.CrossEntropyLoss()(logits, labels)
                
                self.llm_optimizer.zero_grad()
                loss.backward()
                self.llm_optimizer.step()
                
                total_loss += loss.item()
            
            val_acc = self.evaluate_llm()
            print(f"Epoch {epoch+1} | Loss: {total_loss/len(train_loader):.4f} | Val Acc: {val_acc:.4f}")
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.llm.state_dict(), model_path)
                
            if val_acc >= 0.9:
                print(f"Reached target accuracy of {val_acc:.4f}. Early stopping.")
                break
                
        print(f"LLM training complete. Best validation accuracy: {best_val_acc:.4f}")
        
        self.llm.load_state_dict(torch.load(model_path))
        final_acc = self.evaluate_llm()
        print(f"Loaded model final accuracy: {final_acc:.4f}")
        
        return final_acc
    
    def evaluate_llm(self):
        self.llm.eval()
        correct = 0
        val_loader = DataLoader(self.val_set, batch_size=config.BATCH_SIZE)
        
        with torch.no_grad():
            for batch in val_loader:
                prompts, labels = batch
                inputs = self.llm.tokenizer(
                    prompts, 
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=config.MAX_SEQ_LENGTH
                ).to(self.device)
                
                labels = torch.tensor(labels, dtype=torch.long).to(self.device)
                logits = self.llm(**inputs)
                correct += (logits.argmax(-1) == labels).sum().item()
                
        return correct / len(self.val_set)
    
    def train_rl(self, env_width=4, env_height=4):
        """Training RL agent with uncertainty-aware LLM guidance"""
        env = UnlockPickupEnv(width=env_width, height=env_height, max_steps=config.MAX_STEPS)
        prompt_gen = StatePromptGenerator()

        num_episodes = 1000
        gamma = config.GAMMA
        clip_epsilon = config.PPO_EPSILON
        ppo_batch_size = 50
        entropy_coef = 0.01
        value_coef = 0.5
        gae_lambda = 0.95

        episode_rewards = []
        print(f"Starting RL training with calibrated LLM guidance in {env_width}x{env_height} environment...")
        
        for episode in range(num_episodes):
            state = env.reset()
            done = False
            episode_reward = 0
            
            states, actions, rewards, log_probs, values, entropies, dones = [], [], [], [], [], [], []

            while not done:
                prompt = prompt_gen.generate(env)
                
                inputs = self.llm.tokenizer(
                    prompt, 
                    return_tensors="pt",
                    max_length=config.MAX_SEQ_LENGTH,
                    padding=True,
                    truncation=True
                ).to(self.device)
                
                with torch.no_grad():
                    bert_output = self.llm.bert(**inputs).last_hidden_state[:, 0]

                llm_probs_t, entropy = self.llm.mc_predict(prompt)
                llm_probs_t = llm_probs_t.to(self.device)
                entropy_tensor = torch.tensor(entropy).to(self.device)

                agent_probs_t, value_t = self.policy(bert_output)
                
                # Policy shaping using entropy
                combined_probs = (1 - entropy_tensor) * llm_probs_t + entropy_tensor * agent_probs_t

                action_dist = torch.distributions.Categorical(combined_probs)
                action = action_dist.sample()
                log_prob = action_dist.log_prob(action)
                
                next_state, reward, done, truncated, _ = env.step(action.cpu().item())
                done = done or truncated
                
                states.append(bert_output.detach())
                actions.append(action)
                rewards.append(reward)
                log_probs.append(log_prob.detach())
                values.append(value_t.detach())
                entropies.append(entropy_tensor.detach())
                dones.append(done)

                episode_reward += reward
                state = next_state

            episode_rewards.append(episode_reward)
            
            if (episode + 1) % ppo_batch_size == 0:
                self._update_policy(states, actions, rewards, log_probs, values, entropies, dones,
                                    gamma, gae_lambda, clip_epsilon, entropy_coef, value_coef)
                states, actions, rewards, log_probs, values, entropies, dones = [], [], [], [], [], [], []

        torch.save(self.policy.state_dict(), os.path.join(config.SAVE_DIR, f"trained_policy_{env_width}x{env_height}_dropout{config.DROPOUT_PROB}_mc{config.MC_SAMPLES}.pt"))
        
        auc = np.trapz(np.array(episode_rewards))
        return auc
    
    def _update_policy(self, states, actions, rewards, old_log_probs, old_values, entropies, dones,
                   gamma, gae_lambda, clip_epsilon, entropy_coef, value_coef):
        """Update PPO policy"""
        states = torch.stack(states).to(self.device)
        actions = torch.stack(actions).to(self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        old_log_probs = torch.stack(old_log_probs).to(self.device)
        old_values = torch.stack(old_values).squeeze(-1).to(self.device)
        entropies = torch.stack(entropies).to(self.device)
        dones = torch.tensor(dones, dtype=torch.float32).to(self.device)

        if states.dim() == 3:
            states = states.squeeze(1)

        with torch.no_grad():
            _, new_values = self.policy(states)
            returns, advantages = self._compute_gae(rewards, new_values, dones, gamma, gae_lambda)

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        for _ in range(config.EPOCHS):
            new_agent_probs, new_values = self.policy(states)
            
            if entropies.dim() == 1:
                entropies = entropies.unsqueeze(1)

            new_dist = torch.distributions.Categorical(new_agent_probs)
            new_log_probs = new_dist.log_prob(actions)

            ratios = torch.exp(new_log_probs - old_log_probs)

            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - clip_epsilon, 1 + clip_epsilon) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            value_loss = nn.MSELoss()(new_values, returns)
            entropy_loss = -torch.mean(new_dist.entropy())

            loss = policy_loss + value_coef * value_loss + entropy_coef * entropy_loss

            self.policy_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.policy_optimizer.step()
            
    def _compute_gae(self, rewards, values, dones, gamma, gae_lambda):
        """Compute Generalized Advantage Estimation"""
        batch_size = len(rewards)
        advantages = torch.zeros_like(rewards)
        last_advantage = 0
        
        if values.dim() == 2:
            bootstrap_value = torch.zeros(1, values.size(1), device=values.device)
        else:
            bootstrap_value = torch.zeros(1, device=values.device)
            
        values_extended = torch.cat([values, bootstrap_value])

        for t in reversed(range(batch_size)):
            next_non_terminal = 1.0 - dones[t]
            next_value = values_extended[t + 1]
            
            delta = rewards[t] + gamma * next_value * next_non_terminal - values[t]
            advantages[t] = delta + gamma * gae_lambda * next_non_terminal * last_advantage
            last_advantage = advantages[t]

        returns = advantages + values
        return returns, advantages
    
    def evaluate(self, env_width=4, env_height=4, num_episodes=50):
        """Evaluate the trained model"""
        env = UnlockPickupEnv(width=env_width, height=env_height, max_steps=config.MAX_STEPS)
        prompt_gen = StatePromptGenerator()
        
        total_rewards = []
        task_completions = []
        episode_lengths = []
        
        for episode in range(num_episodes):
            state = env.reset()
            done = False
            episode_reward = 0
            steps = 0
            
            while not done and steps < config.MAX_STEPS:
                prompt = prompt_gen.generate(env)
                
                inputs = self.llm.tokenizer(
                    prompt, 
                    return_tensors="pt",
                    max_length=config.MAX_SEQ_LENGTH,
                    padding=True,
                    truncation=True
                ).to(self.device)
                
                with torch.no_grad():
                    bert_output = self.llm.bert(**inputs).last_hidden_state[:, 0]

                llm_probs_t, entropy = self.llm.mc_predict(prompt)
                llm_probs_t = llm_probs_t.to(self.device)
                entropy_tensor = torch.tensor(entropy).to(self.device)

                agent_probs_t, _ = self.policy(bert_output)
                
                combined_probs = (1 - entropy_tensor) * llm_probs_t + entropy_tensor * agent_probs_t
                action = combined_probs.argmax().item()
                
                state, reward, done, truncated, _ = env.step(action)
                done = done or truncated
                
                episode_reward += reward
                steps += 1
                
            total_rewards.append(episode_reward)
            episode_lengths.append(steps)
            
            # Track task completion
            key_picked = env.key_picked
            door_opened = env.door_opened
            goal_reached = env.agent_pos == env.goal_pos and env.door_opened
            task_completions.append([key_picked, door_opened, goal_reached])
        
        mean_reward = np.mean(total_rewards)
        avg_steps = np.mean(episode_lengths)
        task_rates = np.mean(task_completions, axis=0)
        
        return mean_reward, task_rates, avg_steps