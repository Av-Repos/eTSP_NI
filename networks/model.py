import torch
from torch import nn
from networks.gnn_encoder import GNN_Encoder
from networks.mlp_decoder import MLP_Decoder


class Model(nn.Module):
    def __init__(self, **model_params):
        super(Model, self).__init__()
        self.encoder = GNN_Encoder(**model_params)
        self.decoder = MLP_Decoder()

    def forward(self, batch, mask):

        # Nodes -> 2D coordinates, Edges -> Euclidean distance matrix
        nodes, edges = batch
        batch_size, n, _ = edges.shape

        # Create two channels for the entries in the distance matrix: 
        # - Channel 1: Edges that are included in the tour
        # - Channel 2: Edges that are NOT included in the tour
        distance_indices = torch.zeros((n, n), dtype=torch.bool)
        for i in range(n - 1):
            distance_indices[i, i + 1] = True
        distance_indices[-1, 0] = True
        self.distance_indices = distance_indices
        
        # Expand the distance mask for the whole batch
        dist_mask = self.distance_indices.expand(batch_size, -1, -1)

        # Create two masked copies of edges
        edges_near = torch.where(dist_mask, edges, torch.zeros_like(edges))
        edges_far = torch.where(~dist_mask, edges, torch.zeros_like(edges))

        # Stack along the last dimension (two separate channels)
        edges = torch.stack((edges_near, edges_far), dim=-1)

        # ENCODER
        _, edge_embedding = self.encoder(nodes, edges)
        edge_embedding = edge_embedding.view(edge_embedding.shape[0], -1, edge_embedding.shape[-1])

        # DECODER
        log_p = self.decoder(edge_embedding, mask)

        return log_p
