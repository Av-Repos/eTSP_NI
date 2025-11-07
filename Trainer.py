import os
import gc
import ctypes
import psutil
import sys
import torch
from networks.model import Model
from torch.optim import AdamW as Optimizer
from torch.optim.lr_scheduler import MultiStepLR as Scheduler
from Env import Env
from utils import clip_grad_norms
import torch

class Trainer:
    def __init__(self, env_params, model_params, optimizer_params, trainer_params):
        self.env_params = env_params
        self.model_params = model_params
        self.optimizer_params = optimizer_params
        self.trainer_params = trainer_params

        if torch.cuda.is_available():
            self.device = torch.device('cuda')
            torch.set_default_tensor_type(torch.cuda.FloatTensor)
        else:
            self.device = torch.device('cpu')
            torch.set_default_tensor_type(torch.FloatTensor)

        self.env = Env(**self.env_params)

        self.model = Model(**self.model_params).to(self.device)

        self.optimizer = Optimizer(self.model.parameters(), **self.optimizer_params['optimizer'])
        self.scheduler = Scheduler(self.optimizer, **self.optimizer_params['scheduler'])
        
    def run(self):

        for epoch in range(1, self.trainer_params['n_epochs']+1):

            self.epoch = epoch

            print(f"\nEpoch {epoch}/{self.trainer_params['n_epochs']})",file=sys.stderr)

            # Train
            for ep in range(self.trainer_params['n_episodes']):
                
                # Train one episode
                r  = self.train_one_episode()

                if self.trainer_params['verbose']:
                    print(f"Epoch {epoch} - Episode {ep}/{self.trainer_params['n_episodes']}) Best rewards: {r:.3f}",file=sys.stderr)
                
                if torch.cuda.is_available():
                    gc.collect()
                    torch.cuda.empty_cache()   # releases *unused cached* memory back to the GPU driver
                    torch.cuda.ipc_collect() 
                    print(torch.cuda.memory_summary(),file=sys.stderr)
                else:
                    gc.collect()
                    libc = ctypes.CDLL("libc.so.6")
                    libc.malloc_trim(0)
                    process = psutil.Process(os.getpid())
                    print(f"Memory usage: {process.memory_info().rss / 1024 ** 2:.2f} MB",file=sys.stderr)

            # Save trained model
            if self.trainer_params["model_save_path"] != "" and epoch % self.trainer_params["save_freq"] == 0:
                torch.save(self.model.state_dict(), self.trainer_params["model_save_path"]+"_"+str(epoch)+".pth")

    def train_one_episode(self):
        # Generate new batch
        batch, bl_reward, _ = self.env.reset(self.trainer_params['train_batch_size'],
                                             solution_initialization = self.trainer_params['solution_initialization'],
                                             node_features = self.model_params['node_features'], 
                                             problem_size = self.env_params['problem_size'])
        
        t = 0
        for _ in range(self.trainer_params["n_updates"]):
            t += 1
            log_probs = []
            rewards = []
            self.optimizer.zero_grad()
            self.model.zero_grad()
            for _ in range(self.trainer_params['n_train_steps']):
                # Get action probabilities
                log_p = self.model(batch, self.env.mask)
                probs = log_p.exp()
                selected = probs.multinomial(1).squeeze(1)
                log_p = log_p.gather(1, selected.unsqueeze(-1)).squeeze(-1)
                log_probs.append(log_p)

                # Perform the action
                batch, reward, done = self.env.step(selected, batch)

                rewards.append(reward - bl_reward)

                # New baseline
                bl_reward = reward

            # Calculate discounting rewards
            t_steps = torch.arange(len(rewards))
            discounts = self.trainer_params['disc_reward_gamma'] ** t_steps
            r = [r_i * d_i for r_i, d_i in zip(rewards, discounts)]
            r = r[::-1]
            b = torch.cumsum(torch.stack(r), dim=0)
            c = [b[k, :] for k in reversed(range(b.shape[0]))]
            R = [c_i / d_i for c_i, d_i in zip(c, discounts)]

            # Compute loss and back-propagate
            policy_loss = []
            for log_prob_i, r_i in zip(log_probs, R):
                policy_loss.append(-log_prob_i * r_i)

            loss = torch.sum(torch.stack(policy_loss).T,dim=1)

            loss.backward(torch.ones_like(loss))
            
            _ = clip_grad_norms(self.optimizer.param_groups, self.trainer_params['max_grad_norm'])

            self.optimizer.step()
            self.scheduler.step()

        return self.env.best_avg_rewards