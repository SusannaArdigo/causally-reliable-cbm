from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from src.models.c2bm import C2BM
from src.models.layers.base import MLP
from src.models.layers.intervention import maybe_intervene
from src.utils import get_parents


class C2BMMessagePassing(C2BM):
    """Predict along the task's causal DAG with optional parameter sharing."""

    def __init__(self, *args, share_propagation=True, **kwargs):
        self.share_propagation = share_propagation
        super().__init__(*args, **kwargs)

    def _build_propagators(self, graph_levels, hidden_size, n_layers_propagation, activation):
        self.node_order = [node for level in graph_levels for node in level]
        self.parents = {node: get_parents(self.graph, node).tolist() for node in self.node_order}
        cardinalities = self.combo_info['cardinality']
        self.max_cardinality = max(cardinalities[node] for node in self.node_order)
        width = self.concept_hidden_size
        self.node_embeddings = nn.Embedding(len(cardinalities), width)
        message_net = MLP(
            input_size=self.max_cardinality + 2 * width,
            hidden_size=width,
            output_size=width,
            n_layers=n_layers_propagation,
            activation=activation,
        )
        update_net = MLP(
            input_size=(self.max_cardinality + 2) * width,
            hidden_size=width,
            output_size=self.max_cardinality,
            n_layers=n_layers_propagation,
            activation=activation,
        )
        if self.share_propagation:
            self.message_net = message_net
            self.update_net = update_net
        else:
            # Train separate parameters from the same initialization as the shared model.
            self.message_nets = nn.ModuleDict({
                str(node): nn.ModuleList(deepcopy(message_net) for _ in parents)
                for node, parents in self.parents.items() if parents
            })
            self.update_nets = nn.ModuleDict({
                node: deepcopy(update_net) for node in self.message_nets
            })

    def forward(self, x, c=None, intervention_index=None):
        if intervention_index is not None and c is None:
            raise ValueError('Concept values are required for interventions')

        encoded = self.encoder(x)
        names = self.combo_info['names']
        cardinalities = self.combo_info['cardinality']
        identities = self.node_embeddings.weight.unsqueeze(0).expand(x.shape[0], -1, -1)
        probabilities = {}
        for node in self.node_order:
            name = names[node]
            parents = self.parents[node]
            cardinality = cardinalities[node]
            padding = self.max_cardinality - cardinality
            if parents:
                parent_probs = torch.stack([probabilities[parent] for parent in parents], dim=1)
                target_ids = identities[:, node:node + 1].expand(-1, len(parents), -1)
                edge_inputs = torch.cat([
                    parent_probs, identities[:, parents], target_ids,
                ], dim=-1)
                if self.share_propagation:
                    messages = self.message_net(edge_inputs)
                    update_net = self.update_net
                else:
                    messages = torch.stack([
                        net(edge_inputs[:, i]) for i, net in enumerate(self.message_nets[str(node)])
                    ], dim=1)
                    update_net = self.update_nets[str(node)]
                latent = self.concept_encoders[name](encoded, to_return=['values_embs'])
                latent = F.pad(latent, (0, padding * self.concept_hidden_size))
                logits = update_net(torch.cat([
                    messages.sum(dim=1), latent, identities[:, node],
                ], dim=-1))
                probs = logits[:, :cardinality].softmax(dim=-1)
            else:
                probs = self.concept_encoders[name](encoded, to_return=['probs'])

            # Descendants receive the corrected value of an intervened concept.
            if intervention_index is not None and node < len(self.c_names):
                probs = maybe_intervene(probs, c[:, node], intervention_index[:, node])
            # Use a common message input size across binary and multiclass concepts.
            probabilities[node] = F.pad(probs, (0, padding))

        task = names.index(self.y_names[0])
        concepts = {
            names[node]: probs[:, :cardinalities[node]] for node, probs in probabilities.items()
            if node < len(self.c_names) and names[node] not in self.virtual_roots
        }
        return probabilities[task][:, :cardinalities[task]], concepts
