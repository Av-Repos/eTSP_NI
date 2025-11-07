import math
from itertools import product
import numpy as np
import torch
import random

class Env:
    def __init__(self, **env_params):
        self.env_params = env_params
        self.problem_size = env_params['problem_size']
        self.actions, self.mask = self.init_actions_and_mask(self.problem_size)

        self.batch_size = None
        self.solutions = None

        self.done = False
        self.patience = env_params['patience']
        self.count = 0
        self.best_avg_rewards = None

        torch.manual_seed(env_params['seed'])
        random.seed(env_params['seed'])


    def init_actions_and_mask(self,problem_size):
        actions = []
        mask = torch.zeros([1, problem_size * problem_size], dtype=torch.bool)
        i = 0
        for subset in product(range(problem_size), repeat=2):
            # Avoid repeated two-opt operations (n*(n-3)/2 valid ones):
            # i > 0, i < h and (i != 1 or j != n-1)
            if subset[1] <= subset[0] or subset[0] == 0 or (subset[0] == 1 and subset[1] == problem_size - 1):
                mask[:, i] = True

            actions.append(subset)
            i += 1
        return actions, mask
    
    def local_search(self,batch,batch_size,problem_size):
        # Apply a local search to obtain good quality starting points for the model training
        best_nodes, best_edges = batch

        best_rewards = self.get_rewards((best_nodes,best_edges))
        done = False
        while not done:
            done = True
            nodes, edges = best_nodes.clone(), best_edges.clone()
            for i in range(1,problem_size):
                for j in range(i+1,problem_size):
                    if i == 1 and j == problem_size-1:
                        continue
                    # Create action tensor for all instances in batch
                    pairs = np.stack([(i,j) for _ in range(batch_size)])
                    # Apply action to all instances in batch
                    neigh_nodes, neigh_edges = self.two_opt(pairs,(nodes,edges))
                    # Get rewards of new solutions for all instances in batch
                    neigh_rewards = self.get_rewards((neigh_nodes,neigh_edges))
                    # Check if any of the new solutions improves current best solutions, and replace
                    mask = best_rewards > neigh_rewards
                    best_rewards = torch.where(mask, best_rewards, neigh_rewards)
                    best_nodes = torch.where(mask[:, None, None], best_nodes, neigh_nodes)
                    best_edges = torch.where(mask[:, None, None], best_edges, neigh_edges)
                    # If at least one solution has been improved, continue one more iteration
                    if not mask.all():
                        done = False
        return(best_nodes,best_edges)


    def reset(self, batch_size, batch=None, instance_type = "uniform", solution_initialization = "random", node_features = "ones", problem_size=None):
        if problem_size is not None:
            self.problem_size = problem_size
            self.actions, self.mask = self.init_actions_and_mask(problem_size)

        self.batch_size = batch_size
        
        if batch is None:
            
            #Uniform instances
            if instance_type == "uniform":
                coords = torch.rand((self.batch_size, self.problem_size, 2))
            #Cluster instances
            elif instance_type == "cluster":
                std = 0.05
                n_clusters = 5
                coords = torch.empty((self.batch_size, self.problem_size, 2))
                for b in range(self.batch_size):
                    centers = torch.rand((n_clusters, 2))
                    assignments = torch.randint(0, n_clusters, (self.problem_size,))
                    for i in range(self.problem_size):
                        coords[b, i] = torch.normal(mean=centers[assignments[i]], std=std)
                    coords[b] = torch.clip(coords[b], 0.0, 1.0)

            # Compute pairwise differences:
            diffs = coords[:, :, None, :] - coords[:, None, :, :]

            # Euclidean distance along the last axis → (batch_size, n_nodes, n_nodes)
            edges = torch.linalg.norm(diffs, axis=-1)

            # Generate local optima as starting point for training process
            if solution_initialization == "local_optima":
                coords, edges = self.local_search((coords,edges),self.batch_size,self.problem_size)

        else:
            nodes, edges = batch

        # Define node features
        if node_features == "coordinates":
            nodes = coords
        elif node_features == "ones":
            nodes = torch.ones([self.batch_size, self.problem_size, 1])

        # Evaluate new batch, take reward as baseline
        bl_reward = self.get_rewards((nodes, edges))
        self.best_avg_rewards = bl_reward.mean().item()
        self.count = 0
        self.done = False

        return (nodes, edges), bl_reward, self.done

    def step(self, selected, batch, rewards=True):
        pairs = np.stack([self.actions[i] for i in selected.cpu().numpy()])
        
        batch = self.two_opt(pairs, batch)

        if rewards:
            reward = self.get_rewards(batch)
        else:
            reward = None

        if not self.done:
            # Stopping criteria
            mean_reward = reward.mean().item()
            if mean_reward <= self.best_avg_rewards:
                self.count += 1
                if self.count > self.patience:
                    self.done = True
            else:
                self.best_avg_rewards = mean_reward
                self.count = 0

        return batch, reward, self.done

    def two_opt(self, pairs, batch):

        nodes, edges = batch
        new_edges = []
        new_nodes = []
        
        # For each instance in batch
        for i in range(self.batch_size):

            # New order of rows and columns (reverse a part of the permutation)
            order = np.arange(self.problem_size)

            new_order = order.copy()

            new_order[pairs[i][0]:pairs[i][1]+1] = new_order[pairs[i][0]:pairs[i][1]+1][::-1]

            # Reindex distance matrix and coords (edge and node features)
            new_order = torch.tensor(new_order)
            mesh = torch.meshgrid([new_order, new_order], indexing='ij')

            new_edges.append(edges[i, :, :][mesh])
            new_nodes.append(nodes[i,new_order])
        
        new_edges = torch.stack(new_edges)
        new_nodes = torch.stack(new_nodes)
        return (new_nodes, new_edges)

    def get_rewards(self, batch):
        _, edges = batch
        costs = torch.zeros(self.batch_size)
        for i in range(self.problem_size - 1):
            costs += edges[:, i, i + 1]
        costs += edges[:, 0, -1]
        rewards = -costs
        return rewards

    def reorder_instance(self, instance):
        order = torch.randperm(self.problem_size)
        mesh = torch.meshgrid([order, order], indexing='ij')
        return instance[mesh].unsqueeze(0)

    def reorder_batch(self, batch):
        nodes, edges = batch
        new_nodes = []
        new_edges = []
        for i in range(self.batch_size):
            order = torch.randperm(self.problem_size)
            mesh = torch.meshgrid([order, order], indexing='ij')
            new_edges.append(edges[i, :, :][mesh])
        new_nodes = nodes
        new_edges = torch.stack(new_edges)
        return new_nodes, new_edges