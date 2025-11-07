import os
from Tester import Tester
from options.test_options import parse_test_args
import pandas as pd
import sys


def run_inference():
    env_params, model_params, tester_params = parse_test_args()
    tester = Tester(env_params=env_params, model_params=model_params, tester_params=tester_params)
    rewards, coords = tester.run()

    df = pd.DataFrame({"Instances": [i for i in range(len(rewards)) for _ in range(env_params["problem_size"])],
                       "Permutation": [i for _ in range(len(rewards)) for i in range(env_params["problem_size"])],
                       "Coords_x": [coords[i,j,0].item() for i in range(len(rewards)) for j in range(env_params["problem_size"])],
                       "Coords_y": [coords[i,j,1].item() for i in range(len(rewards)) for j in range(env_params["problem_size"])],
                       "Reward": [rewards[i].item() for i in range(len(rewards)) for _ in range(env_params["problem_size"])]})
    
    df["Type"] = ["Unif" if i < tester_params["test_batch_size_unif"] else "Cluster" for i in df["Instances"]]

    if tester_params["header"]:
        df.to_csv(sys.stdout,index=False,header=True)
    else:
        df.to_csv(sys.stdout,index=False,header=False)


if __name__ == "__main__":
    run_inference()
