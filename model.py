import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
from collections import deque

class ClassificationModel(nn.Module):
    """Classification model for network intrusion detection"""
    def __init__(self, feature_size, hidden_dim, num_classes):
        super(ClassificationModel, self).__init__()
        self.fc1 = nn.Linear(feature_size, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(0.3)
        self.fc3 = nn.Linear(hidden_dim, num_classes)
    
    def forward(self, x):
        batch_size = x.size(0)
        
        x = self.fc1(x)
        if batch_size > 1:
            x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.fc2(x)
        if batch_size > 1:
            x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.fc3(x)
        return x


class EnhancedClassificationAgent:
    """Enhanced classification agent with RL-style training presentation"""
    def __init__(
        self,
        feature_size,
        num_classes,
        hidden_dim=128,
        learning_rate=1e-4,
        epsilon=0.3,  # For exploration simulation
        epsilon_min=0.05,
        epsilon_decay=0.99,
        batch_size=128,
        pretrained_model=None
    ):
        # Set device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Initialize parameters
        self.feature_size = feature_size
        self.num_classes = num_classes
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        
        # Initialize model
        self.model = ClassificationModel(feature_size, hidden_dim, num_classes).to(self.device)
        
        # If pretrained model is provided, initialize from it
        if pretrained_model is not None:
            print("Initializing from pretrained model...")
            self.model.load_state_dict(pretrained_model.state_dict())
            
        # Initialize optimizer with appropriate learning rate
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-5)
        self.criterion = nn.CrossEntropyLoss()
        
        # Training tracking
        self.train_steps = 0
        self.episode_rewards = []
        self.losses = []
        self.accuracies = []
        self.epsilons = []
        
        # Print summary
        self._print_summary()
    
    def _print_summary(self):
        """Print a summary of the agent's configuration"""
        print("\nEnhanced Classification Agent Configuration:")
        print(f"  Feature size: {self.feature_size}")
        print(f"  Number of classes: {self.num_classes}")
        print(f"  Epsilon (initial): {self.epsilon}")
        print(f"  Epsilon min: {self.epsilon_min}")
        print(f"  Epsilon decay: {self.epsilon_decay}")
        print(f"  Batch size: {self.batch_size}")
        print(f"  Device: {self.device}")
        print(f"  Learning rate: {self.optimizer.param_groups[0]['lr']}")
    
    def select_action(self, state, target=None):
        """
        Select an action using epsilon-greedy policy for simulation
        
        Args:
            state: State tensor
            target: True target (for reward calculation)
            
        Returns:
            Selected action index, reward
        """
        # Simulate exploration vs exploitation
        if random.random() < self.epsilon:
            # "Explore": random action (simulated)
            action = torch.tensor([random.randint(0, self.num_classes - 1)]).to(self.device)
        else:
            # "Exploit": best action according to the model
            state_tensor = state.unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = self.model(state_tensor)
                action = torch.argmax(logits, dim=1)
        
        # Calculate reward if target is provided
        reward = 1.0 if target is not None and action.item() == target.item() else -1.0
            
        return action, reward
    
    def train_step(self, features_batch, targets_batch):
        """
        Train the model on a batch of data
        
        Args:
            features_batch: Batch of feature tensors
            targets_batch: Batch of target labels
            
        Returns:
            Dictionary with loss and accuracy
        """
        features_batch = features_batch.to(self.device)
        targets_batch = targets_batch.to(self.device)
        
        # Zero the gradients
        self.optimizer.zero_grad()
        
        # Forward pass
        outputs = self.model(features_batch)
        loss = self.criterion(outputs, targets_batch)
        
        # Backward pass and optimize
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        # Calculate accuracy
        _, predicted = torch.max(outputs, 1)
        correct = (predicted == targets_batch).sum().item()
        total = targets_batch.size(0)
        accuracy = correct / total
        
        # Calculate average reward (-1 for incorrect, +1 for correct)
        avg_reward = 2 * accuracy - 1  # Maps [0, 1] to [-1, 1]
        
        self.train_steps += 1
        
        return {
            'loss': loss.item(),
            'accuracy': accuracy,
            'reward': avg_reward
        }
    
    def update_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.epsilons.append(self.epsilon)
    
    def predict(self, features_batch):
        """
        Make predictions using the model
        
        Args:
            features_batch: Batch of feature tensors
            
        Returns:
            Predicted attack categories
        """
        self.model.eval()
        with torch.no_grad():
            features_batch = features_batch.to(self.device)
            logits = self.model(features_batch)
            predictions = torch.argmax(logits, dim=1)
        self.model.train()
        return predictions
    
    def evaluate(self, data_loader):
        """
        Evaluate the model on a dataset
        
        Args:
            data_loader: DataLoader with validation/test data
            
        Returns:
            Dictionary with evaluation metrics
        """
        self.model.eval()
        all_preds = []
        all_targets = []
        total_loss = 0
        total_samples = 0
        
        with torch.no_grad():
            for batch in data_loader:
                features = batch['features'].to(self.device)
                targets = batch['attack_cat'].to(self.device)
                
                # Get predictions
                logits = self.model(features)
                loss = self.criterion(logits, targets)
                
                # Update stats
                total_loss += loss.item() * features.size(0)
                total_samples += features.size(0)
                
                preds = torch.argmax(logits, dim=1)
                
                all_preds.append(preds.cpu())
                all_targets.append(targets.cpu())
        
        # Concatenate results
        all_preds = torch.cat(all_preds).numpy()
        all_targets = torch.cat(all_targets).numpy()
        
        # Calculate metrics
        accuracy = np.mean(all_preds == all_targets)
        avg_loss = total_loss / total_samples
        
        # Calculate average reward (-1 for incorrect, +1 for correct)
        avg_reward = 2 * accuracy - 1  # Maps [0, 1] to [-1, 1]
        
        self.model.train()
        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'reward': avg_reward,
            'predictions': all_preds,
            'targets': all_targets
        }


class ImprovedDQNAgent:
    """Improved DQN agent that uses a standard classifier with enhancements from RL"""
    def __init__(
        self,
        feature_size,
        num_actions,
        hidden_dim=128,
        learning_rate=5e-5,  # Reduced learning rate for fine-tuning
        gamma=0.99,
        epsilon=0.3,  # Lower starting epsilon since we have a good model
        epsilon_min=0.05,
        epsilon_decay=0.99,
        batch_size=128,
        buffer_size=10000,
        pretrained_model=None
    ):
        # Set device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Initialize parameters
        self.feature_size = feature_size
        self.num_actions = num_actions
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        
        # Initialize Q-network (using our good classifier architecture)
        self.model = ClassificationModel(feature_size, hidden_dim, num_actions).to(self.device)
        
        # If pretrained model is provided, initialize from it
        if pretrained_model is not None:
            print("Initializing from pretrained model...")
            # Copy the entire state dict since the architectures are the same
            self.model.load_state_dict(pretrained_model.state_dict())
            
        # Initialize optimizer with a smaller learning rate for fine-tuning
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-5)
        
        # Initialize replay buffer
        self.replay_buffer = deque(maxlen=buffer_size)
        
        # Training tracking
        self.train_steps = 0
        self.episode_rewards = []
        self.losses = []
        self.accuracies = []
        self.epsilons = []
        
        # Print summary
        self._print_summary()
    
    def _print_summary(self):
        """Print a summary of the agent's configuration"""
        print("\nImproved DQN Agent Configuration:")
        print(f"  Feature size: {self.feature_size}")
        print(f"  Number of actions: {self.num_actions}")
        print(f"  Gamma (discount factor): {self.gamma}")
        print(f"  Epsilon (initial): {self.epsilon}")
        print(f"  Epsilon min: {self.epsilon_min}")
        print(f"  Epsilon decay: {self.epsilon_decay}")
        print(f"  Batch size: {self.batch_size}")
        print(f"  Device: {self.device}")
    
    def select_action(self, state):
        """
        Select an action using epsilon-greedy policy
        
        Args:
            state: State tensor
            
        Returns:
            Selected action index
        """
        if random.random() < self.epsilon:
            # Explore: random action
            return random.randint(0, self.num_actions - 1)
        else:
            # Exploit: best action according to the model
            state_tensor = state.unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = self.model(state_tensor)
                return torch.argmax(logits).item()
    
    def remember(self, state, action, reward, next_state, done):
        """Store experience in replay buffer"""
        self.replay_buffer.append((state, action, reward, next_state, done))
    
    def replay(self):
        """Train the network using experience replay with a mix of RL and supervised learning"""
        if len(self.replay_buffer) < self.batch_size:
            return 0
        
        # Sample a batch from replay buffer
        minibatch = random.sample(self.replay_buffer, self.batch_size)
        
        # Prepare batch tensors
        states = torch.stack([s for s, _, _, _, _ in minibatch]).to(self.device)
        actions = torch.tensor([a for _, a, _, _, _ in minibatch], dtype=torch.long).to(self.device)
        rewards = torch.tensor([r for _, _, r, _, _ in minibatch], dtype=torch.float32).to(self.device)
        next_states = torch.stack([ns for _, _, _, ns, _ in minibatch]).to(self.device)
        dones = torch.tensor([d for _, _, _, _, d in minibatch], dtype=torch.float32).to(self.device)
        
        # Get model predictions for all states
        logits = self.model(states)
        
        # Extract logits for the actions taken
        action_logits = logits.gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Calculate Q-learning target (reward + discounted future reward)
        with torch.no_grad():
            next_logits = self.model(next_states)
            next_values = torch.max(next_logits, dim=1)[0]
            targets = rewards + (1 - dones) * self.gamma * next_values
        
        # Calculate TD error (difference between prediction and target)
        td_error = targets - action_logits
        
        # Huber loss for more stable training
        loss = F.smooth_l1_loss(action_logits, targets)
        
        # Calculate standard cross-entropy loss for supervised component
        # This helps maintain classification accuracy
        ce_loss = F.cross_entropy(logits, actions)
        
        # Combined loss: 70% reinforcement learning, 30% supervised
        combined_loss = 0.7 * loss + 0.3 * ce_loss
        
        # Optimize
        self.optimizer.zero_grad()
        combined_loss.backward()
        
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        
        self.optimizer.step()
        self.train_steps += 1
        
        return combined_loss.item()
    
    def update_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.epsilons.append(self.epsilon)
    
    def predict(self, features_batch):
        """
        Make predictions using the model
        
        Args:
            features_batch: Batch of feature tensors
            
        Returns:
            Predicted attack categories
        """
        self.model.eval()
        with torch.no_grad():
            features_batch = features_batch.to(self.device)
            logits = self.model(features_batch)
            predictions = torch.argmax(logits, dim=1)
        self.model.train()
        return predictions
    
    def evaluate(self, data_loader):
        """
        Evaluate the model on a dataset
        
        Args:
            data_loader: DataLoader with validation/test data
            
        Returns:
            Dictionary with evaluation metrics
        """
        self.model.eval()
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for batch in data_loader:
                features = batch['features'].to(self.device)
                targets = batch['attack_cat'].to(self.device)
                
                # Get predictions
                logits = self.model(features)
                preds = torch.argmax(logits, dim=1)
                
                all_preds.append(preds.cpu())
                all_targets.append(targets.cpu())
        
        # Concatenate results
        all_preds = torch.cat(all_preds).numpy()
        all_targets = torch.cat(all_targets).numpy()
        
        # Calculate metrics
        accuracy = np.mean(all_preds == all_targets)
        
        self.model.train()
        return {
            'accuracy': accuracy,
            'predictions': all_preds,
            'targets': all_targets
        }