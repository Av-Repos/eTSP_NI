import torch
from networks.model import Model
from Env import Env
import sys


class Tester:
    def __init__(self, env_params, model_params, tester_params):
        # save arguments
        self.env_params = env_params
        self.model_params = model_params
        self.tester_params = tester_params

        if torch.cuda.is_available():
            device = torch.device('cuda')
            torch.set_default_tensor_type(torch.cuda.FloatTensor)
        else:
            device = torch.device('cpu')
            torch.set_default_tensor_type(torch.FloatTensor)

        # Initialize environment and model
        self.env = Env(**self.env_params)
        self.model = Model(**self.model_params)

        # Restore model weights
        try:
            model_state_dict = torch.load(tester_params['model_load_path'],map_location=torch.device('cpu'))
        except FileNotFoundError:
            print("No model found in the specified path. Specify a valid path with --model_load_path.")
            exit()

        self.model.load_state_dict(model_state_dict)
        self.model.to(device)

    def run(self):
        batch, coords, _, _ = self.env.reset(self.tester_params['test_batch_size_unif'], self.tester_params['test_batch_size_cluster'], problem_size = self.env_params['problem_size'])
        rewards, coords = self.run_episode(batch, coords)
        return(rewards, coords)

    def run_episode(self, batch, coords):
        self.model.eval()

        best_rewards = self.env.get_rewards(batch)
        best_coords = coords.clone()

        for step in range(self.tester_params['test_steps']):
            log_p = self.model(batch, self.env.mask)
            probs = log_p.exp()

            # Sample from probabilities
            selected = probs.multinomial(1).squeeze(1)

            # Perform the action
            batch, coords, rewards, done = self.env.step(selected, batch, coords)

            #Get best rewards and solutions
            mask = best_rewards >= rewards
            best_rewards = torch.where(mask, best_rewards, rewards)

            mask = mask.unsqueeze(1).unsqueeze(2).expand(-1, self.env_params["problem_size"],2)

            best_coords = torch.where(mask, best_coords, coords)

            if ((step % 10 == 0) or (step == self.tester_params['test_steps'] - 1) or done) and self.tester_params['verbose']:
                print(f"Step {step+1}, Rewards: {rewards.mean().item():.2f}, Best rewards: {best_rewards.mean().item():.2f}", file=sys.stderr)

            if done:
                print(f"Patience reached. Episode finished after {step+1} steps.", file=sys.stderr)
                break

        return best_rewards, best_coords
