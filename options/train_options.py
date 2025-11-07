import argparse


def parse_train_args():
    parser = argparse.ArgumentParser(description='Train a neural improvement heuristic on the euclidean TSP.')

    # Environment
    parser.add_argument('--seed', type=int, default="0", help='seed for reproducibility')
    parser.add_argument('--problem_size', type=int, default=20, help='problem size')
    parser.add_argument('--patience', type=int, default=10, help='patience for early stopping')

    # Model
    parser.add_argument('--embedding_dim', type=int, default=128, help='embedding dimension')
    parser.add_argument('--n_encode_layers', type=int, default=3, help='number of GNN encoder layers')
    parser.add_argument('--aggregation', type=str, default='sum', choices=['sum', 'mean', 'max'], help='aggregation function')
    parser.add_argument('--graph_aggregation', type=str, default='mean', choices=['sum', 'mean', 'max'], help='graph aggregation function')
    parser.add_argument('--normalization', type=str, default='batch', choices=['batch', 'instance', 'none'], help='normalization function')
    parser.add_argument('--n_heads', type=int, default=8, help='number of attention heads')
    parser.add_argument('--tanh_clipping', type=float, default=10., help='tanh clipping value')
    parser.add_argument('--positional_encoding', type=str, default='none', help='positional encoding to be used')
    parser.add_argument('--node_features', type=str, default='ones', help='node features to be used')


    # Optimizer
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-6, help='weight decay')
    parser.add_argument('--milestones', type=int, nargs='+', default=[501, ], help='milestones for learning rate scheduler')
    parser.add_argument('--gamma', type=float, default=0.1, help='gamma for learning rate scheduler')

    # Training
    parser.add_argument('--n_updates', type=int, default=25, help='number of updates per episode')
    parser.add_argument('--n_train_steps', type=int, default=4, help='number of training steps per update')
    parser.add_argument('--n_epochs', type=int, default=1000, help='number of epochs')
    parser.add_argument('--n_episodes', type=int, default=10, help='number of episodes per epoch')
    parser.add_argument('--train_batch_size', type=int, default=16, help='batch size for training')
    parser.add_argument('--disc_reward_gamma', type=float, default=0.9, help='discount factor for discriminator rewards')
    parser.add_argument('--max_grad_norm', type=float, default=1.0, help='maximum gradient norm')
    parser.add_argument('--solution_initialization', type=str, default="random", help='solution initialization')

    # Others
    parser.add_argument('--model_save_path', type=str, default="", help='path in which to save the model')
    parser.add_argument('--save_freq', type=int, default=10, help='model save frequency')
    parser.add_argument('--no_verbose', action='store_true', help='print results')

    args = parser.parse_args()

    env_params = {
        'seed': args.seed,
        'problem_size': args.problem_size,
        'patience': args.patience,
    }

    model_params = {
        'embedding_dim': args.embedding_dim,
        'n_encode_layers': args.n_encode_layers,
        'aggregation': args.aggregation,
        'graph_aggregation': args.graph_aggregation,
        'normalization': args.normalization,
        'n_heads': args.n_heads,
        'tanh_clipping': args.tanh_clipping,
        'positional_encoding': args.positional_encoding,
        'node_features': args.node_features
    }

    optimizer_params = {
        'optimizer': {
            'lr': args.lr,
            'weight_decay': args.weight_decay
        },
        'scheduler': {
            'milestones': args.milestones,
            'gamma': args.gamma
        }
    }

    trainer_params = {
        # Training
        'n_updates': args.n_updates,
        'n_train_steps': args.n_train_steps,
        'n_epochs': args.n_epochs,
        'n_episodes': args.n_episodes,
        'train_batch_size': args.train_batch_size,
        'disc_reward_gamma': args.disc_reward_gamma,
        'max_grad_norm': args.max_grad_norm,
        'solution_initialization': args.solution_initialization,

        # Others
        'model_save_path': args.model_save_path,
        'save_freq': args.save_freq,
        'verbose': not args.no_verbose
    }

    # Node and edge feature sizes
    if model_params["node_features"] == "coordinates":
        model_params['node_dim'] = 2
    elif model_params["node_features"] == "ones":
        model_params['node_dim'] = 1
    model_params['edge_dim'] = 2

    return env_params, model_params, optimizer_params, trainer_params
