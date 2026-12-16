"""
A graph neural network policy for the link-sleep env: one sleep decision per cable from its own state and its
neighbourhood's, with weights shared across cables, so the same network fits any topology. It is trained with PPO
exactly like the MLP policy; only the network that maps an observation to action logits and a value changes.

The flat observation (ntf.rl.environment.Observation) is cut back into per-cable features. For each direction of a
cable: utilisation with every cable awake, rerouted utilisation (if observed), forecast utilisation for t+1..t+k (if
forecasts are given) and capacity relative to the largest; plus whether the cable sleeps, whether it may sleep at
all, how recently it switched (if observed), under delays whether it carries no traffic and how soon its switch
under way lands, and the time of day. A cable is encoded once from each end, with the direction leaving that end first, so the
result does not depend on how the cable happens to be oriented.

Message passing, `layers` rounds of residual MLPs with layer norm:
    router <- router + MLP([router, mean of the states of its cables])
    cable  <- cable  + MLP([cable, router_a + router_b, |router_a - router_b|])
Actor: an MLP on each controllable cable's state gives its sleep logit (independent Bernoullis, as with the MLP).
Critic: an MLP on the mean cable state, the mean router state and the time of day.
"""
import torch
from stable_baselines3.common.policies import ActorCriticPolicy
from torch import nn

from ntf.rl.environment import Observation, cable_names
from ntf.simulator.simulator import Simulator


def topology(sim: Simulator, observe: Observation) -> dict:
    """
    What CableGNN needs to know about the network and the observation layout, as plain lists (saved with the policy).
    """
    index = {name: c for c, name in enumerate(cable_names(sim))}
    return {"n_nodes": int(sim.n), "n_links": len(sim.links),
            "ends": [[int(x) for x in sim.links[cable[0]]] for cable in sim.cables],
            "fwd": [int(cable[0]) for cable in sim.cables],
            "bwd": [int(cable[1]) if len(cable) == 2 else -1 for cable in sim.cables],  # -1: one-way cable
            "control": [index[name] for name in observe.names],
            "capacity": (sim.capacity / sim.capacity.max()).tolist(),
            "k": observe.k, "rerouted": observe.sim is not None, "history": observe.flap_window > 0,
            "delays": observe.delay_steps > 0}


def _mlp(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, outputs))


class CableGNN(nn.Module):
    """
    Plays SB3's mlp_extractor: forward() gives (one logit per controllable cable, value), and the policy's
    action_net and value_net are identities.
    """

    def __init__(self, topo: dict, hidden: int = 64, layers: int = 3):
        super().__init__()
        self.k, self.E, self.n, self.has_rerouted = topo["k"], topo["n_links"], topo["n_nodes"], topo["rerouted"]
        self.has_history = topo.get("history", False)
        self.has_delays = topo.get("delays", False)
        C, control = len(topo["fwd"]), topo["control"]
        self.n_control = len(control)
        # Link index per cable direction; a missing direction points at a padding link of zeros (index E).
        self.register_buffer("fwd", torch.tensor([f if f >= 0 else self.E for f in topo["fwd"]]))
        self.register_buffer("bwd", torch.tensor([b if b >= 0 else self.E for b in topo["bwd"]]))
        ends = torch.tensor(topo["ends"])
        self.register_buffer("end_a", ends[:, 0].contiguous())
        self.register_buffer("end_b", ends[:, 1].contiguous())
        self.register_buffer("control", torch.tensor(control))
        may_sleep = torch.zeros(C)
        may_sleep[control] = 1
        self.register_buffer("may_sleep", may_sleep)
        self.register_buffer("capacity", torch.tensor(topo["capacity"] + [0.0], dtype=torch.float32))
        degree = torch.bincount(torch.cat([ends[:, 0], ends[:, 1]]), minlength=self.n).clamp(min=1)
        self.register_buffer("degree", degree.float())

        per_direction = 2 + int(self.has_rerouted) + self.k  # all-on, [rerouted], forecasts, capacity
        flags = 2 + int(self.has_history) + 2 * int(self.has_delays)  # sleeps, may sleep, [recency], [down, switch]
        self.encode = _mlp(2 * per_direction + flags + 2, hidden, hidden)  # both directions, flags, clock
        self.router_updates = nn.ModuleList(_mlp(2 * hidden, hidden, hidden) for _ in range(layers))
        self.cable_updates = nn.ModuleList(_mlp(3 * hidden, hidden, hidden) for _ in range(layers))
        self.router_norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.cable_norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.actor = _mlp(hidden, hidden, 1)
        self.critic = _mlp(2 * hidden + 2, hidden, 1)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)  # start near p = 0.5 for every cable, as SB3 does
        nn.init.zeros_(self.actor[-1].bias)
        self.latent_dim_pi, self.latent_dim_vf = self.n_control, 1

    def _split(self, x: torch.Tensor):
        """
        The flat observation back into its parts (Observation.__call__ order).
        """
        B, E, at = len(x), self.E, 0
        forecast = None
        if self.k:
            forecast, at = x[:, :self.k * E].reshape(B, self.k, E), self.k * E
        all_on, at = x[:, at:at + E], at + E
        rerouted = None
        if self.has_rerouted:
            rerouted, at = x[:, at:at + E], at + E
        bits, at = x[:, at:at + self.n_control], at + self.n_control
        recency = None
        if self.has_history:
            recency, at = x[:, at:at + self.n_control], at + self.n_control
        delays = []  # carries no traffic, steps until its switch lands
        if self.has_delays:
            delays, at = [x[:, at:at + self.n_control], x[:, at + self.n_control:at + 2 * self.n_control]], \
                at + 2 * self.n_control
        return forecast, all_on, rerouted, bits, recency, delays, x[:, at:at + 2]

    def _at_routers(self, from_a: torch.Tensor, from_b: torch.Tensor) -> torch.Tensor:
        """
        Mean over each router's cables, taking `from_a` at their end a and `from_b` at their end b.
        """
        out = from_a.new_zeros(len(from_a), self.n, from_a.shape[-1])
        out = out.index_add(1, self.end_a, from_a).index_add(1, self.end_b, from_b)
        return out / self.degree[None, :, None]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = len(x)
        forecast, all_on, rerouted, bits, recency, delays, clock = self._split(x)
        pad = x.new_zeros(B, 1)
        per_link = [torch.cat([all_on, pad], 1)] + ([torch.cat([rerouted, pad], 1)] if rerouted is not None else [])
        link = torch.stack(per_link + [self.capacity.expand(B, -1)], -1)  # (B, E + 1, features)
        if forecast is not None:
            link = torch.cat([link, torch.cat([forecast, x.new_zeros(B, self.k, 1)], 2).transpose(1, 2)], -1)
        out_a, out_b = link[:, self.fwd], link[:, self.bwd]  # direction leaving end a, leaving end b
        sleeps = x.new_zeros(B, len(self.may_sleep)).index_copy(1, self.control, bits)
        flags = [sleeps, self.may_sleep.expand(B, -1)]
        if recency is not None:
            flags.append(x.new_zeros(B, len(self.may_sleep)).index_copy(1, self.control, recency))
        flags += [x.new_zeros(B, len(self.may_sleep)).index_copy(1, self.control, d) for d in delays]
        flags = torch.stack(flags, -1)
        clock_each = clock[:, None, :].expand(B, len(self.may_sleep), 2)
        from_a = self.encode(torch.cat([out_a, out_b, flags, clock_each], -1))
        from_b = self.encode(torch.cat([out_b, out_a, flags, clock_each], -1))
        router, cable = self._at_routers(from_a, from_b), from_a + from_b
        for update_r, update_c, norm_r, norm_c in zip(self.router_updates, self.cable_updates, self.router_norms,
                                                      self.cable_norms):
            router = norm_r(router + update_r(torch.cat([router, self._at_routers(cable, cable)], -1)))
            ra, rb = router[:, self.end_a], router[:, self.end_b]
            cable = norm_c(cable + update_c(torch.cat([cable, ra + rb, (ra - rb).abs()], -1)))
        logits = self.actor(cable[:, self.control]).squeeze(-1)
        value = self.critic(torch.cat([cable.mean(1), router.mean(1), clock], -1))
        return logits, value

    def forward_actor(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)[0]

    def forward_critic(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)[1]


class GNNPolicy(ActorCriticPolicy):
    """
    SB3 actor-critic policy with CableGNN in place of the MLP. Use with PPO and a MultiBinary action space:
        PPO(GNNPolicy, env, policy_kwargs={"topology": topology(sim, observe), "hidden": 64, "layers": 3})
    """

    def __init__(self, observation_space, action_space, lr_schedule, topology: dict | None = None,
                 hidden: int = 64, layers: int = 3, **kwargs):
        if topology is None:
            raise ValueError("GNNPolicy needs policy_kwargs['topology'] (ntf.rl.gnn.topology)")
        self.topology, self.hidden, self.layers = topology, hidden, layers
        kwargs["ortho_init"] = False  # CableGNN initialises itself
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = CableGNN(self.topology, self.hidden, self.layers)

    def _build(self, lr_schedule) -> None:
        self._build_mlp_extractor()
        self.action_net = nn.Identity()  # CableGNN already gives one logit per cable
        self.value_net = nn.Identity()  # and the value
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _get_constructor_parameters(self) -> dict:
        data = super()._get_constructor_parameters()
        data.update(topology=self.topology, hidden=self.hidden, layers=self.layers)
        return data


class PygCableGNN(CableGNN):
    """
    The same inputs and outputs as CableGNN, built from standard PyTorch Geometric parts instead of hand-written
    message passing: the routers are the nodes, every directed link an edge carrying its features (as CableGNN's
    per-direction features plus its cable's flags), `layers` GATv2Conv layers (Brody et al., "How Attentive are
    Graph Attention Networks?", ICLR 2022; torch_geometric.nn.GATv2Conv) with edge features, residual connections and
    layer norm, then the usual edge-classification readout: an MLP on the two end routers' embeddings and the
    cable's features, summed over both orientations so it does not depend on how the cable is stored. Critic: MLP on
    the mean router embedding and the time of day. Router inputs are their degree and the time of day only (no
    router identity), so the network applies to any topology.
    """

    def __init__(self, topo: dict, hidden: int = 64, layers: int = 3, heads: int = 1):
        super().__init__(topo, hidden, layers)
        from torch_geometric.nn import GATv2Conv
        del self.encode, self.router_updates, self.cable_updates, self.router_norms, self.cable_norms, self.critic
        per_direction = 2 + int(self.has_rerouted) + self.k
        flags = 2 + int(self.has_history) + 2 * int(self.has_delays)
        self.edge_dim = per_direction + flags
        # Directed links as edges: link e goes from router src[e] to dst[e]; cable c owns links fwd[c] and bwd[c].
        src = torch.empty(self.E, dtype=torch.long)
        dst = torch.empty(self.E, dtype=torch.long)
        owner = torch.empty(self.E, dtype=torch.long)
        for c, (f, b) in enumerate(zip(topo["fwd"], topo["bwd"])):
            a_end, b_end = topo["ends"][c]
            src[f], dst[f], owner[f] = a_end, b_end, c
            if b >= 0:
                src[b], dst[b], owner[b] = b_end, a_end, c
        self.register_buffer("src", src)
        self.register_buffer("dst", dst)
        self.register_buffer("owner", owner)
        self.router_in = nn.Linear(3, hidden)  # degree, clock (2)
        # One head and no added self-loops (the residual connection keeps each router's own state): 2.5x faster
        # PPO training on Abilene than 4 heads with self-loops (278 vs 111 steps/s on one CPU thread).
        self.convs = nn.ModuleList(GATv2Conv(hidden, hidden, heads=heads, concat=False, edge_dim=self.edge_dim,
                                             add_self_loops=False) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.readout = _mlp(2 * hidden + 2 * self.edge_dim, hidden, hidden)
        self.actor = _mlp(hidden, hidden, 1)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor[-1].bias)
        self.critic = _mlp(hidden + 2, hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, E, n, C = len(x), self.E, self.n, len(self.may_sleep)
        forecast, all_on, rerouted, bits, recency, delays, clock = self._split(x)
        link = [all_on] + ([rerouted] if rerouted is not None else []) + [self.capacity[:E].expand(B, -1)]
        link = torch.stack(link, -1)
        if forecast is not None:
            link = torch.cat([link, forecast.transpose(1, 2)], -1)
        cable_flags = [x.new_zeros(B, C).index_copy(1, self.control, bits), self.may_sleep.expand(B, -1)]
        if recency is not None:
            cable_flags.append(x.new_zeros(B, C).index_copy(1, self.control, recency))
        cable_flags += [x.new_zeros(B, C).index_copy(1, self.control, d) for d in delays]
        edge_attr = torch.cat([link, torch.stack(cable_flags, -1)[:, self.owner]], -1)  # (B, E, edge_dim)

        # One disjoint copy of the router graph per sample: PyG's usual batching, done by offsetting indices.
        offset = (torch.arange(B, device=x.device) * n)[:, None]
        edge_index = torch.stack([(self.src[None] + offset).reshape(-1), (self.dst[None] + offset).reshape(-1)])
        degree = (self.degree / self.degree.max())[None, :, None].expand(B, n, 1)
        h = self.router_in(torch.cat([degree, clock[:, None, :].expand(B, n, 2)], -1)).reshape(B * n, -1)
        attr = edge_attr.reshape(B * E, -1)
        for conv, norm in zip(self.convs, self.norms):
            h = norm(h + torch.relu(conv(h, edge_index, attr)))
        h = h.reshape(B, n, -1)

        pad = x.new_zeros(B, 1, self.edge_dim)
        attr_pad = torch.cat([edge_attr, pad], 1)  # one-way cables read zeros for the missing direction
        e_f, e_b = attr_pad[:, self.fwd], attr_pad[:, self.bwd]
        ha, hb = h[:, self.end_a], h[:, self.end_b]
        cable = self.readout(torch.cat([ha, hb, e_f, e_b], -1)) + self.readout(torch.cat([hb, ha, e_b, e_f], -1))
        logits = self.actor(cable[:, self.control]).squeeze(-1)
        value = self.critic(torch.cat([h.mean(1), clock], -1))
        return logits, value


class PygGNNPolicy(GNNPolicy):
    """GNNPolicy with PygCableGNN (GATv2Conv layers from PyTorch Geometric) in place of CableGNN."""

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = PygCableGNN(self.topology, self.hidden, self.layers)
