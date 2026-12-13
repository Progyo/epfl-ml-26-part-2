"""MPGCN (Shi et al., "Predicting Origin-Destination Flow via Multi-Perspective Graph Convolutional Network",
ICDE 2020), an ODformer baseline (arXiv:2208.08218, Table 1).

The authors did not release code. `BDGCN`, `MPGCN` and `Adj_Processor` below are copied from the PyTorch replication
https://github.com/underdoc-wang/MPGCN (files MPGCN.py and GCN.py, MIT License, notice below), with one change:
`torch.eig`, removed from PyTorch, is replaced by `torch.linalg.eigvals` in `rescale_laplacian`.

Set-up as in the replication (Main.py, Model_Trainer.py, Data_Container_OD.py): two branches, each an LSTM per cell,
three 2D graph convolution layers and a ReLU head, averaged. Branch 1 uses the static router graph, branch 2 dynamic
source and destination graphs of pairwise cosine distances between rows (columns) of the OD matrix. Kernel
random-walk diffusion of order 2, hidden 32, log(1 + x) input without further normalization, MSE, Adam lr 1e-4,
batch 4, a one-step model rolled out for longer horizons.

Differences from the replication:
* The dynamic graphs are built from the mean of each input window. The replication averages the training history
  per day of the week and looks the graph up by the target's timestamp; `predict` receives no timestamps.
* Its destination graph compares column i with row j (`distance.cosine(OD_t_avg[:,i], OD_t_avg[j,:])`); here
  columns are compared with columns.
* All-zero rows have cosine distance 1 to every row (scipy would give NaN).

---------------------------------------------------------------------------------------------------------------
MIT License

Copyright (c) 2021 underdoc-wang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import numpy as np
import torch
from torch import nn

from ntf.model.torch_model import TorchForecastingModel


# ------------------------------------------------------------------ copied from underdoc-wang/MPGCN, MPGCN.py


class BDGCN(nn.Module):        # 2DGCN: handling both static and dynamic graph input
    def __init__(self, K:int, input_dim:int, hidden_dim:int, use_bias=True, activation=None):
        super(BDGCN, self).__init__()
        self.K = K
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.use_bias = use_bias
        self.activation = activation() if activation is not None else None
        self.init_params()

    def init_params(self, b_init=0.0):
        self.W = nn.Parameter(torch.empty(self.input_dim*(self.K**2), self.hidden_dim), requires_grad=True)
        nn.init.xavier_normal_(self.W)
        if self.use_bias:
            self.b = nn.Parameter(torch.empty(self.hidden_dim), requires_grad=True)
            nn.init.constant_(self.b, val=b_init)
        return

    def forward(self, X:torch.Tensor, G:torch.Tensor or tuple):
        feat_set = list()
        if type(G) == torch.Tensor:         # static graph input: (K, N, N)
            assert self.K == G.shape[-3]
            for o in range(self.K):
                for d in range(self.K):
                    mode_1_prod = torch.einsum('bncl,nm->bmcl', X, G[o, :, :])
                    mode_2_prod = torch.einsum('bmcl,cd->bmdl', mode_1_prod, G[d, :, :])
                    feat_set.append(mode_2_prod)

        elif type(G) == tuple:              # dynamic graph input: ((batch, K, N, N), (batch, K, N, N))
            assert (len(G) == 2) & (self.K == G[0].shape[-3] == G[1].shape[-3])
            for o in range(self.K):
                for d in range(self.K):
                    mode_1_prod = torch.einsum('bncl,bnm->bmcl', X, G[0][:, o, :, :])
                    mode_2_prod = torch.einsum('bmcl,bcd->bmdl', mode_1_prod, G[1][:, d, :, :])
                    feat_set.append(mode_2_prod)
        else:
            raise NotImplementedError

        _2D_feat = torch.cat(feat_set, dim=-1)
        mode_3_prod = torch.einsum('bmdk,kh->bmdh', _2D_feat, self.W)

        if self.use_bias:
            mode_3_prod += self.b
        H = self.activation(mode_3_prod) if self.activation is not None else mode_3_prod
        return H



class MPGCN(nn.Module):
    def __init__(self, M:int, K:int, input_dim:int, lstm_hidden_dim:int, lstm_num_layers:int, gcn_hidden_dim:int, gcn_num_layers:int,
                 num_nodes:int, user_bias:bool, activation=None):
        super(MPGCN, self).__init__()
        self.M = M      # input graphs
        self.K = K      # chebyshev order
        self.num_nodes = num_nodes
        self.lstm_hidden_dim = lstm_hidden_dim
        self.lstm_num_layers = lstm_num_layers
        self.gcn_num_layers = gcn_num_layers

        # initiate a branch of (LSTM, 2DGCN, FC) for each graph input
        self.branch_models = nn.ModuleList()
        for m in range(self.M):
            branch = nn.ModuleDict()
            branch['temporal'] = nn.LSTM(input_size=input_dim, hidden_size=lstm_hidden_dim, num_layers=lstm_num_layers, batch_first=True)
            branch['spatial'] = nn.ModuleList()
            for n in range(gcn_num_layers):
                cur_input_dim = lstm_hidden_dim if n == 0 else gcn_hidden_dim
                branch['spatial'].append(BDGCN(K=K, input_dim=cur_input_dim, hidden_dim=gcn_hidden_dim, use_bias=user_bias, activation=activation))
            branch['fc'] = nn.Sequential(
                nn.Linear(in_features=gcn_hidden_dim, out_features=input_dim, bias=True),
                nn.ReLU())
            self.branch_models.append(branch)


    def init_hidden_list(self, batch_size:int):     # for LSTM initialization
        hidden_list = list()
        for m in range(self.M):
            weight = next(self.parameters()).data
            hidden = (weight.new_zeros(self.lstm_num_layers, batch_size * (self.num_nodes**2), self.lstm_hidden_dim),
                      weight.new_zeros(self.lstm_num_layers, batch_size * (self.num_nodes**2), self.lstm_hidden_dim))
            hidden_list.append(hidden)
        return hidden_list

    def forward(self, x_seq: torch.Tensor, G_list:list):
        '''
        :param x_seq: (batch, seq, O, D, 1)
        :param G_list: static graph (K, N, N); dynamic OD graph tuple ((batch, K, N, N), (batch, K, N, N))
        :return:
        '''
        assert (len(x_seq.shape) == 5)&(self.num_nodes == x_seq.shape[2] == x_seq.shape[3])
        assert len(G_list) == self.M
        batch_size, seq_len, _, _, i = x_seq.shape
        hidden_list = self.init_hidden_list(batch_size)

        lstm_in = x_seq.permute(0, 2, 3, 1, 4).reshape(batch_size*(self.num_nodes**2), seq_len, i)
        branch_out = list()
        for m in range(self.M):
            lstm_out, hidden_list[m] = self.branch_models[m]['temporal'](lstm_in, hidden_list[m])
            gcn_in = lstm_out[:,-1,:].reshape(batch_size, self.num_nodes, self.num_nodes, self.lstm_hidden_dim)
            for n in range(self.gcn_num_layers):
                gcn_in = self.branch_models[m]['spatial'][n](gcn_in, G_list[m])
            fc_out = self.branch_models[m]['fc'](gcn_in)
            branch_out.append(fc_out)
        # ensemble
        ensemble_out = torch.mean(torch.stack(branch_out, dim=-1), dim=-1)

        return ensemble_out.unsqueeze(dim=1)        # match dim for single-step pred


# --------------------------------------------------------------------- copied from underdoc-wang/MPGCN, GCN.py


class Adj_Processor():
    def __init__(self, kernel_type:str, K:int):
        self.kernel_type = kernel_type
        # chebyshev (Defferard NIPS'16)/localpool (Kipf ICLR'17)/random_walk_diffusion (Li ICLR'18)
        self.K = K if self.kernel_type != 'localpool' else 1
        # max_chebyshev_polynomial_order (Defferard NIPS'16)/max_diffusion_step (Li ICLR'18)

    def process(self, flow:torch.Tensor):
        '''
        Generate adjacency matrices
        :param flow: batch flow stat - (batch_size, Origin, Destination) torch.Tensor
        :return: processed adj matrices - (batch_size, K_supports, O, D) torch.Tensor
        '''
        batch_list = list()

        for b in range(flow.shape[0]):
            adj = flow[b, :, :]
            kernel_list = list()

            if self.kernel_type in ['localpool', 'chebyshev']:  # spectral
                adj_norm = self.symmetric_normalize(adj)
                if self.kernel_type == 'localpool':
                    localpool = torch.eye(adj_norm.shape[0]) + adj_norm  # same as add self-loop first
                    kernel_list.append(localpool)

                else:  # chebyshev
                    laplacian_norm = torch.eye(adj_norm.shape[0]) - adj_norm
                    laplacian_rescaled = self.rescale_laplacian(laplacian_norm)
                    kernel_list = self.compute_chebyshev_polynomials(laplacian_rescaled, kernel_list)

            elif self.kernel_type == 'random_walk_diffusion':  # spatial
                # diffuse k steps on transition matrix P
                P_forward = self.random_walk_normalize(adj)
                kernel_list = self.compute_chebyshev_polynomials(P_forward.T, kernel_list)

            elif self.kernel_type == 'dual_random_walk_diffusion':
                # diffuse k steps bidirectionally on transition matrix P
                P_forward = self.random_walk_normalize(adj)
                P_backward = self.random_walk_normalize(adj.T)
                forward_series, backward_series = [], []
                forward_series = self.compute_chebyshev_polynomials(P_forward.T, forward_series)
                backward_series = self.compute_chebyshev_polynomials(P_backward.T, backward_series)
                kernel_list += forward_series + backward_series[1:]  # 0-order Chebyshev polynomial is same: I

            else:
                raise ValueError('Invalid kernel_type. Must be one of [chebyshev, localpool, random_walk_diffusion, dual_random_walk_diffusion].')

            # print(f"Minibatch {b}: {self.kernel_type} kernel has {len(kernel_list)} support kernels.")
            kernels = torch.stack(kernel_list, dim=0)
            batch_list.append(kernels)
        batch_adj = torch.stack(batch_list, dim=0)
        return batch_adj

    @staticmethod
    def random_walk_normalize(A):   # asymmetric
        d_inv = torch.pow(A.sum(dim=1), -1)   # OD matrix Ai,j sum on j (axis=1)
        d_inv[torch.isinf(d_inv)] = 0.
        D = torch.diag(d_inv)
        P = torch.mm(D, A)
        return P

    @staticmethod
    def symmetric_normalize(A):
        D = torch.diag(torch.pow(A.sum(dim=1), -0.5))
        A_norm = torch.mm(torch.mm(D, A), D)
        return A_norm

    @staticmethod
    def rescale_laplacian(L):
        # rescale laplacian to arccos range [-1,1] for input to Chebyshev polynomials of the first kind
        try:
            lambda_ = torch.linalg.eigvals(L).real      # get the real parts of eigenvalues (changed: torch.eig was removed)
            lambda_max = lambda_.max()      # get the largest eigenvalue
        except:
            print("Eigen_value calculation didn't converge, using max_eigen_val=2 instead.")
            lambda_max = 2
        L_rescaled = (2 / lambda_max) * L - torch.eye(L.shape[0])
        return L_rescaled

    def compute_chebyshev_polynomials(self, x, T_k):
        # compute Chebyshev polynomials up to order k. Return a list of matrices.
        # print(f"Computing Chebyshev polynomials up to order {self.K}.")
        for k in range(self.K + 1):
            if k == 0:
                T_k.append(torch.eye(x.shape[0]))
            elif k == 1:
                T_k.append(x)
            else:
                T_k.append(2 * torch.mm(x, T_k[k-1]) - T_k[k-2])
        return T_k


# ----------------------------------------------------------------------------------------- our interface


def cosine_distance_graph(x: torch.Tensor) -> torch.Tensor:
    """(B, N, F) -> (B, N, N) pairwise cosine distances between rows (`scipy.spatial.distance.cosine`)."""
    unit = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return 1 - unit @ unit.transpose(1, 2)


class _Rollout(nn.Module):
    """The replication's MPGCN and graphs as a (B, L, N, N) -> (B, steps, N, N) module: a one-step model rolled out
    by feeding each forecast back as input (Model_Trainer.test)."""

    def __init__(self, model: MPGCN, static_graph: torch.Tensor, processor: Adj_Processor, steps: int):
        super().__init__()
        self.model, self.processor, self.steps = model, processor, steps
        self.register_buffer("static_graph", static_graph)

    def dynamic_graphs(self, x: torch.Tensor):
        """Source and destination graphs (each (B, K, N, N)) from the mean unnormalized OD matrix of each window."""
        with torch.no_grad():
            mean = torch.expm1(x).mean(dim=1).float().cpu()  # x is log(1 + OD)
            origin = self.processor.process(cosine_distance_graph(mean))
            destination = self.processor.process(cosine_distance_graph(mean.transpose(1, 2)))
        return origin.to(x.device), destination.to(x.device)

    def one_step(self, x: torch.Tensor) -> torch.Tensor:  # (B, L, N, N) -> (B, 1, N, N)
        return self.model(x.unsqueeze(-1), [self.static_graph, self.dynamic_graphs(x)])[..., 0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        predictions = []
        for _ in range(self.steps):
            step = self.one_step(x)
            predictions.append(step)
            x = torch.cat([x[:, 1:], step], dim=1)
        return torch.cat(predictions, dim=1)


class MPGCNForecastingModel(TorchForecastingModel):
    """MPGCN with the replication's defaults; trained one step ahead, rolled out to ``steps``."""

    def __init__(self, context_length: int, steps: int = 1, *, hidden: int = 32, gcn_layers: int = 3,
                 cheby_order: int = 2, kernel_type: str = "random_walk_diffusion", scaler: str = "log",
                 lr: float = 1e-4, batch_size: int = 4, max_epochs: int = 200, patience: int = 10, **kwargs):
        super().__init__(context_length, steps, scaler=scaler, lr=lr, batch_size=batch_size,
                         max_epochs=max_epochs, patience=patience, **kwargs)
        self.hidden, self.gcn_layers, self.cheby_order, self.kernel_type = hidden, gcn_layers, cheby_order, kernel_type

    def build_module(self, train: np.ndarray):
        processor = Adj_Processor(self.kernel_type, self.cheby_order)
        adjacency = torch.as_tensor(self.graph.adjacency, dtype=torch.float32)
        static_graph = processor.process(adjacency[None])[0]  # (K, N, N)
        model = MPGCN(M=2, K=len(static_graph), input_dim=1, lstm_hidden_dim=self.hidden, lstm_num_layers=1,
                      gcn_hidden_dim=self.hidden, gcn_num_layers=self.gcn_layers, num_nodes=len(self.graph.nodes),
                      user_bias=True, activation=nn.ReLU)
        return _Rollout(model, static_graph, processor, self.steps)

    def compute_loss(self, x, y):
        # The replication trains a one-step model (Main.py sets pred_len = 1) and rolls it out at test time.
        return self.loss(self.module.one_step(x), y[:, :1])
