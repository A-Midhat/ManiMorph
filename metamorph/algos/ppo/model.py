import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.distributions.beta import Beta
from torch.distributions.normal import Normal

from metamorph.config import cfg
from metamorph.utils import model as tu

from .transformer import TransformerEncoder
from .transformer import TransformerEncoderLayerResidual
from .gnn import GNNEncoder, GNNEncoderLayerResidual, build_adjacency_matrix


class ScaledBeta:
    """Independent Beta actions transformed from [0, 1] to [-1, 1]."""

    def __init__(self, concentration1, concentration0):
        self.base_dist = Beta(concentration1, concentration0)

    @property
    def loc(self):
        return 2.0 * self.base_dist.mean - 1.0

    @property
    def stddev(self):
        return 2.0 * self.base_dist.variance.sqrt()

    def sample(self):
        return 2.0 * self.base_dist.sample() - 1.0

    def log_prob(self, value):
        unit_value = (value + 1.0) * 0.5
        eps = torch.finfo(unit_value.dtype).eps
        unit_value = unit_value.clamp(min=eps, max=1.0 - eps)
        return self.base_dist.log_prob(unit_value) - math.log(2.0)

    def entropy(self):
        return self.base_dist.entropy() + math.log(2.0)


def symlog(x):
    """Symmetric logarithmic compression (DreamerV3)."""
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x):
    """Inverse of symlog."""
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1.0)

import time
import matplotlib.pyplot as plt

from metamorph.envs.wrappers.robosuite_wrappers import *
import gym

# MLP model as single-robot baseline
class MLPModel(nn.Module):
    def __init__(self, obs_space, out_dim):
        super(MLPModel, self).__init__()
        print("[MLPModel]", obs_space)
        self.model_args = cfg.MODEL.MLP
        self.seq_len = cfg.MODEL.MAX_LIMBS
        self.limb_obs_size = limb_obs_size = obs_space["proprioceptive"].shape[0] // self.seq_len
        self.limb_out_dim = out_dim // self.seq_len

        self.input_layer = nn.Linear(obs_space["proprioceptive"].shape[0], self.model_args.HIDDEN_DIM)

        self.output_layer = nn.Linear(self.model_args.HIDDEN_DIM, out_dim)
        # for robosuite we simply concat proprio and object obs TODO: optional (results are already good)
        # unlike in the original paper they encode the field obs
        if "hfield" in cfg.ENV.KEYS_TO_KEEP:
            self.hfield_encoder = GlobalObsEncoder(obs_space.spaces["hfield"].shape[0])
            hidden_dims = [self.model_args.HIDDEN_DIM + self.hfield_encoder.obs_feat_dim] + [self.model_args.HIDDEN_DIM for _ in range(self.model_args.LAYER_NUM - 1)]
            self.hidden_layers = tu.make_mlp_default(hidden_dims)
        else:
            hidden_dims = [self.model_args.HIDDEN_DIM for _ in range(self.model_args.LAYER_NUM)]
            self.hidden_layers = tu.make_mlp_default(hidden_dims)

    def forward(self, obs, obs_mask, obs_env, obs_cm_mask, obs_context, morphology_info, return_attention=False, dropout_mask=None, unimal_ids=None):

        embedding = self.input_layer(obs)
        embedding = F.relu(embedding)

        if "hfield" in cfg.ENV.KEYS_TO_KEEP:
            hfield_embedding = self.hfield_encoder(obs_env["hfield"])
            embedding = torch.cat([embedding, hfield_embedding], 1)
        
        # hidden layers
        embedding = self.hidden_layers(embedding)

        # output layer
        output = self.output_layer(embedding)

        return output, None, 0.

# J: Max num joints between two limbs. 1 for 2D envs, 2 for unimal
class TransformerModel(nn.Module):
    def __init__(self, obs_space, decoder_out_dim):
        super(TransformerModel, self).__init__()

        self.decoder_out_dim = decoder_out_dim

        self.model_args = cfg.MODEL.TRANSFORMER
        self.seq_len = cfg.MODEL.MAX_LIMBS
        # Embedding layer for per limb obs
        limb_obs_size = obs_space["proprioceptive"].shape[0] // self.seq_len
        # --- For metamorph --- 
        context_obs_size = obs_space["context"].shape[0] // self.seq_len\
        # ----              ---- 
        
        self.d_model = cfg.MODEL.LIMB_EMBED_SIZE
        if self.model_args.PER_NODE_EMBED:
            print ('independent weights for each node')
            initrange = cfg.MODEL.TRANSFORMER.EMBED_INIT
            self.limb_embed_weights = nn.Parameter(torch.zeros(self.seq_len, len(cfg.ENV.WALKERS), limb_obs_size, self.d_model).uniform_(-initrange, initrange))
            self.limb_embed_bias = nn.Parameter(torch.zeros(self.seq_len, len(cfg.ENV.WALKERS), self.d_model))
        else:
            # self.limb_embed = nn.Linear(limb_obs_size, self.d_model)
            # --- For vanilla MetaMorph: embed proprio + context together ---
            if not (self.model_args.HYPERNET or self.model_args.FIX_ATTENTION):
                combined_obs_size = limb_obs_size + context_obs_size
                self.limb_embed = nn.Linear(combined_obs_size, self.d_model)
            else:
                self.limb_embed = nn.Linear(limb_obs_size, self.d_model)

        self.ext_feat_fusion = self.model_args.EXT_MIX

        if self.model_args.POS_EMBEDDING == "learnt":
            print ('use PE learnt')
            seq_len = self.seq_len
            self.pos_embedding = PositionalEncoding(self.d_model, seq_len)
        elif self.model_args.POS_EMBEDDING == "abs":
            print ('use PE abs')
            self.pos_embedding = PositionalEncoding1D(self.d_model, self.seq_len)

        # Encoder (Transformer or GNN)
        self.use_gnn = (cfg.MODEL.TYPE == 'gnn')

        if self.use_gnn:
            gnn_cfg = cfg.MODEL.GNN
            gnn_layer = GNNEncoderLayerResidual(
                cfg.MODEL.LIMB_EMBED_SIZE,
                nhead=gnn_cfg.NHEAD,
                head_dim=gnn_cfg.HEAD_DIM,
                dim_feedforward=gnn_cfg.DIM_FEEDFORWARD,
                dropout=gnn_cfg.DROPOUT,
                gnn_type=gnn_cfg.TYPE,
            )
            self.gnn_encoder = GNNEncoder(
                gnn_layer, gnn_cfg.NUM_LAYERS, norm=None,
            )
        else:
            encoder_layers = TransformerEncoderLayerResidual(
                cfg.MODEL.LIMB_EMBED_SIZE,
                self.model_args.NHEAD,
                self.model_args.DIM_FEEDFORWARD,
                self.model_args.DROPOUT,
            )
            self.transformer_encoder = TransformerEncoder(
                encoder_layers, self.model_args.NLAYERS, norm=None,
            )

        # Map encoded observations to per node action mu or critic value
        decoder_input_dim = self.d_model

        # if self.ext_feat_fusion == "late" and "hfield" in cfg.ENV.KEYS_TO_KEEP:
        #     self.hfield_encoder = GlobalObsEncoder(obs_space.spaces["hfield"].shape[0])
        #     decoder_input_dim += self.hfield_encoder.obs_feat_dim
        # # for robosuite 
        # if self.ext_feat_fusion == "late" and "object-state" in cfg.ENV.KEYS_TO_KEEP:
        #     self.object_encoder = GlobalObsEncoder(obs_space.spaces["object-state"].shape[0])
        #     decoder_input_dim += self.object_encoder.obs_feat_dim
               # For vanilla MetaMorph, decoder input is just transformer output.
       # For other methods, it can include late-fused features.
        if not (self.model_args.HYPERNET or self.model_args.FIX_ATTENTION):
            if self.ext_feat_fusion == "late" and "hfield" in cfg.ENV.KEYS_TO_KEEP:
                self.hfield_encoder = GlobalObsEncoder(obs_space.spaces["hfield"].shape[0])
                decoder_input_dim += self.hfield_encoder.obs_feat_dim
            # for robosuite 
            if self.ext_feat_fusion == "late" and "object-state" in cfg.ENV.KEYS_TO_KEEP and not cfg.MODEL.ADD_OBJECT_NODE:
                self.object_encoder = GlobalObsEncoder(obs_space.spaces["object-state"].shape[0])
                decoder_input_dim += self.object_encoder.obs_feat_dim

            pass 

        else:
            if self.ext_feat_fusion == "late" and "hfield" in cfg.ENV.KEYS_TO_KEEP:
                self.hfield_encoder = GlobalObsEncoder(obs_space.spaces["hfield"].shape[0])
                decoder_input_dim += self.hfield_encoder.obs_feat_dim
            # for robosuite
            # Only create object_encoder for late fusion if NOT using object-as-node
            # (when ADD_OBJECT_NODE=True, object info flows through the node graph, not late fusion)
            if self.ext_feat_fusion == "late" and "object-state" in cfg.ENV.KEYS_TO_KEEP and not cfg.MODEL.ADD_OBJECT_NODE:
                self.object_encoder = GlobalObsEncoder(obs_space.spaces["object-state"].shape[0])
                decoder_input_dim += self.object_encoder.obs_feat_dim


        # task embed
        if cfg.MODEL.TASK_EMBED_DIM > 0:
            unique_tasks = sorted(list(set(cfg.ROBOSUITE.ENV_NAMES)))
            num_tasks = len(unique_tasks)
            self.task_embed = nn.Embedding(num_tasks, cfg.MODEL.TASK_EMBED_DIM)
            # Late fusion: add task_embed_dim to decoder input for non-FiLM methods
            if cfg.MODEL.TASK_LATE_FUSION and not self.model_args.USE_HN_TASK:
                decoder_input_dim += cfg.MODEL.TASK_EMBED_DIM

        if self.model_args.PER_NODE_DECODER:
            # only support a single output layer
            initrange = cfg.MODEL.TRANSFORMER.DECODER_INIT
            self.decoder_weights = torch.zeros(decoder_input_dim, decoder_out_dim).uniform_(-initrange, initrange)
            self.decoder_weights = self.decoder_weights.repeat(self.seq_len, len(cfg.ENV.WALKERS), 1, 1)
            self.decoder_weights = nn.Parameter(self.decoder_weights)
            self.decoder_bias = torch.zeros(decoder_out_dim).uniform_(-initrange, initrange)
            self.decoder_bias = self.decoder_bias.repeat(self.seq_len, len(cfg.ENV.WALKERS), 1)
            self.decoder_bias = nn.Parameter(self.decoder_bias)
        else:
            self.decoder = tu.make_mlp_default(
                [decoder_input_dim] + self.model_args.DECODER_DIMS + [decoder_out_dim],
                final_nonlinearity=False,
            )

        if self.model_args.FIX_ATTENTION:
            print ('use fix attention')
            # the network to generate context embedding from the morphology context
            context_obs_size = obs_space["context"].shape[0] // self.seq_len
            self.context_embed_attention = nn.Linear(context_obs_size, self.model_args.CONTEXT_EMBED_SIZE)

            if self.model_args.CONTEXT_ENCODER == 'transformer':
                print ('use transformer context encoder')
                context_encoder_layers = TransformerEncoderLayerResidual(
                    self.model_args.CONTEXT_EMBED_SIZE,
                    self.model_args.NHEAD,
                    self.model_args.DIM_FEEDFORWARD,
                    self.model_args.DROPOUT,
                )
                self.context_encoder_attention = TransformerEncoder(
                    context_encoder_layers, self.model_args.CONTEXT_LAYER, norm=None,
                )
            else: # MLP context encoder: the default choice
                print ('use MLP context encoder')
                modules = [nn.ReLU()]
                for _ in range(self.model_args.LINEAR_CONTEXT_LAYER):
                    modules.append(nn.Linear(self.model_args.CONTEXT_EMBED_SIZE, self.model_args.CONTEXT_EMBED_SIZE))
                    modules.append(nn.ReLU())
                self.context_encoder_attention = nn.Sequential(*modules)
            # TODO: check if i need to include object-state here (default False)
            # whether to include hfield in attention map computation: default to False
            if self.model_args.HFIELD_IN_FIX_ATTENTION:
                self.context_hfield_encoder = GlobalObsEncoder(obs_space.spaces["hfield"].shape[0])
                self.context_compress = nn.Sequential(
                    nn.Linear(self.model_args.EXT_HIDDEN_DIMS[-1] + self.model_args.CONTEXT_EMBED_SIZE, self.model_args.CONTEXT_EMBED_SIZE), 
                    nn.ReLU(), 
                )

        if self.model_args.HYPERNET or self.model_args.USE_HN_TASK:
            print ('use HN' if self.model_args.HYPERNET else 'use HN context for FiLM')
            # the network to generate context embedding from the morphology context
            context_obs_size = obs_space["context"].shape[0] // self.seq_len
            self.context_embed_HN = nn.Linear(context_obs_size, self.model_args.CONTEXT_EMBED_SIZE)

            # HN_Embed and HN_Decoder should only use morphology context (task-agnostic)
            hn_morphology_input_dim = self.model_args.CONTEXT_EMBED_SIZE

            if self.model_args.HN_CONTEXT_ENCODER == 'linear': # the default architecture choice
                modules = [nn.ReLU()]
                for _ in range(self.model_args.HN_CONTEXT_LAYER_NUM):
                    modules.append(nn.Linear(self.model_args.CONTEXT_EMBED_SIZE, self.model_args.CONTEXT_EMBED_SIZE))
                    modules.append(nn.ReLU())
                self.context_encoder_HN = nn.Sequential(*modules)
            elif self.model_args.HN_CONTEXT_ENCODER == 'transformer':
                context_encoder_layers = TransformerEncoderLayerResidual(
                    self.model_args.CONTEXT_EMBED_SIZE,
                    self.model_args.NHEAD,
                    self.model_args.DIM_FEEDFORWARD,
                    self.model_args.DROPOUT,
                )
                self.context_encoder_HN = TransformerEncoder(
                    context_encoder_layers, self.model_args.HN_CONTEXT_LAYER_NUM, norm=None,
                )

        if self.model_args.HYPERNET:
            # HN_Embed uses only morphology context (task-agnostic)
            self.hnet_embed_weight = nn.Linear(hn_morphology_input_dim, limb_obs_size * self.d_model)
            self.hnet_embed_bias = nn.Linear(hn_morphology_input_dim, self.d_model)
            
            # The HN decoder ALWAYS operates on the output of the transformer encoder, which has dimension d_model.
            # It should NOT use the decoder_input_dim that may have been inflated by late-fusion features.
            self.decoder_dims = [self.d_model] + self.model_args.DECODER_DIMS + [decoder_out_dim]
            
            # HN_Decoder also uses only morphology context (task-agnostic)
            self.hnet_decoder_weight = []
            self.hnet_decoder_bias = []
            for i in range(len(self.decoder_dims) - 1):
                layer_w = nn.Linear(hn_morphology_input_dim, self.decoder_dims[i] * self.decoder_dims[i + 1])
                self.hnet_decoder_weight.append(layer_w)
                layer_b = nn.Linear(hn_morphology_input_dim, self.decoder_dims[i + 1])
                self.hnet_decoder_bias.append(layer_b)
            self.hnet_decoder_weight = nn.ModuleList(self.hnet_decoder_weight)
            self.hnet_decoder_bias = nn.ModuleList(self.hnet_decoder_bias)
            
        if self.model_args.USE_HN_TASK:
            print("[Model] Use HN_TASK")
            film_context_mode = cfg.MODEL.TRANSFORMER.FILM_CONTEXT_MODE
            if film_context_mode == "avg_nodes" or film_context_mode == "avg_nodes_no_object":
                hn_task_input_dim = self.model_args.CONTEXT_EMBED_SIZE + cfg.MODEL.TASK_EMBED_DIM
                film_hidden_dims = [64, 64]
            elif film_context_mode == "all_nodes":
                # All nodes concatenated: seq_len * context_embed_size + task_embed_dim  
                hn_task_input_dim = (self.seq_len * self.model_args.CONTEXT_EMBED_SIZE) + cfg.MODEL.TASK_EMBED_DIM
                film_hidden_dims = [256, 128, 64]
            elif film_context_mode == "object_only":
                # Only object node context + task embedding
                hn_task_input_dim = self.model_args.CONTEXT_EMBED_SIZE + cfg.MODEL.TASK_EMBED_DIM
                film_hidden_dims = [64, 32]
            elif film_context_mode == "task_only":
                # Pure task conditioning
                hn_task_input_dim = cfg.MODEL.TASK_EMBED_DIM
                film_hidden_dims = [64, 32]
            else:
                raise ValueError(f"Unknown FILM_CONTEXT_MODE: {film_context_mode}")
            film_out_dim = self.d_model * 2

            film_output_activation = self.model_args.FILM_OUTPUT_ACTIVATION
            if film_output_activation not in ("relu", "linear"):
                raise ValueError(
                    "FILM_OUTPUT_ACTIVATION must be 'relu' or 'linear', got "
                    f"{film_output_activation!r}"
                )

            # Preserve the historical final ReLU unless the ablation opts into
            # an unconstrained linear FiLM output.
            self.hnet_t = tu.make_mlp_default(
                [hn_task_input_dim] + film_hidden_dims + [film_out_dim],
                final_nonlinearity=(film_output_activation == "relu"),
            )
        # whether to use SWAT PE and RE: default to False
        if self.model_args.USE_SWAT_PE:
            self.swat_PE_encoder = SWATPEEncoder(self.d_model, self.seq_len)

        self.dropout = nn.Dropout(p=0.1)

        self.init_weights()
        self._maybe_identity_initialize_film()

    def _maybe_identity_initialize_film(self):
        if not self.model_args.USE_HN_TASK or not self.model_args.FILM_IDENTITY_INIT:
            return
        if self.model_args.FILM_OUTPUT_ACTIVATION != "linear":
            raise ValueError(
                "FILM_IDENTITY_INIT requires FILM_OUTPUT_ACTIVATION='linear'"
            )

        final_layer = next(
            module for module in reversed(self.hnet_t) if isinstance(module, nn.Linear)
        )
        nn.init.zeros_(final_layer.weight)
        nn.init.zeros_(final_layer.bias)
        final_layer.bias.data[: self.d_model].fill_(1.0)

    def init_weights(self):
        # init obs embedding
        if not self.model_args.PER_NODE_EMBED:
            initrange = cfg.MODEL.TRANSFORMER.EMBED_INIT
            self.limb_embed.weight.data.uniform_(-initrange, initrange)
        # init decoder
        if not self.model_args.PER_NODE_DECODER:
            initrange = cfg.MODEL.TRANSFORMER.DECODER_INIT
            self.decoder[-1].bias.data.zero_()
            self.decoder[-1].weight.data.uniform_(-initrange, initrange)

        if self.model_args.FIX_ATTENTION:
            initrange = cfg.MODEL.TRANSFORMER.EMBED_INIT
            self.context_embed_attention.weight.data.uniform_(-initrange, initrange)

        if self.model_args.HYPERNET:
            initrange = cfg.MODEL.TRANSFORMER.HN_EMBED_INIT
            self.context_embed_HN.weight.data.uniform_(-initrange, initrange)

            # initialize the hypernet following https://arxiv.org/abs/2210.11348
            initrange = cfg.MODEL.TRANSFORMER.EMBED_INIT
            self.hnet_embed_weight.weight.data.zero_()
            self.hnet_embed_weight.bias.data.uniform_(-initrange, initrange)
            self.hnet_embed_bias.weight.data.zero_()
            self.hnet_embed_bias.bias.data.zero_()

            initrange = cfg.MODEL.TRANSFORMER.DECODER_INIT
            for i in range(len(self.hnet_decoder_weight)):
                self.hnet_decoder_weight[i].weight.data.zero_()
                self.hnet_decoder_weight[i].bias.data.uniform_(-initrange, initrange)
                self.hnet_decoder_bias[i].weight.data.zero_()
                self.hnet_decoder_bias[i].bias.data.zero_()

    def _embedding_dropout(self, embedding, mask=None):
        if not self.model_args.EMBEDDING_DROPOUT or not self.training:
            return embedding, 0.
        if not self.model_args.CONSISTENT_DROPOUT:
            # Retained for explicit historical reproduction, rejected by PPO.
            return self.dropout(embedding), 0.
        if mask is None:
            mask = (torch.rand_like(embedding) >= self.dropout.p).to(embedding.dtype)
            mask = mask.permute(1, 0, 2)
        if mask.shape != (embedding.shape[1], embedding.shape[0], embedding.shape[2]):
            raise ValueError("Embedding dropout mask has incompatible shape")
        return embedding * mask.permute(1, 0, 2) / (1.0 - self.dropout.p), mask

    def _film_context(self, context, padding_mask):
        mode = self.model_args.FILM_CONTEXT_MODE
        valid = ~padding_mask.bool().T
        if mode == "avg_nodes_no_object" and cfg.MODEL.ADD_OBJECT_NODE:
            valid = valid.clone()
            valid[-1] = False
        masked = context.masked_fill(~valid.unsqueeze(-1), 0.)
        if mode == "all_nodes":
            return masked.permute(1, 0, 2).reshape(context.shape[1], -1)
        if mode == "object_only" and cfg.MODEL.ADD_OBJECT_NODE:
            return masked[-1]
        if mode == "task_only":
            return context.new_empty((context.shape[1], 0))
        if mode not in ("avg_nodes", "avg_nodes_no_object", "object_only"):
            raise ValueError(f"Unknown FILM_CONTEXT_MODE: {mode}")
        return masked.sum(dim=0) / valid.sum(dim=0).clamp_min(1).unsqueeze(-1)

    def forward(self, obs, obs_mask, obs_env, obs_cm_mask, obs_context, morphology_info, return_attention=False, dropout_mask=None, unimal_ids=None):
        # (num_limbs, batch_size, limb_obs_size) -> (num_limbs, batch_size, d_model)
        _, batch_size, limb_obs_size = obs.shape

        if "hfield" in cfg.ENV.KEYS_TO_KEEP and self.ext_feat_fusion in ["late"]:
            hfield_obs = self.hfield_encoder(obs_env["hfield"])
            hfield_obs = hfield_obs.repeat(self.seq_len, 1)
            hfield_obs = hfield_obs.reshape(self.seq_len, batch_size, -1)

        # if "object-state" in cfg.ENV.KEYS_TO_KEEP and self.ext_feat_fusion in ["late"]:
        if "object-state" in cfg.ENV.KEYS_TO_KEEP and self.ext_feat_fusion in ["late"] and hasattr(self, "object_encoder"):
            object_obs = self.object_encoder(obs_env["object-state"])
            object_obs = object_obs.repeat(self.seq_len, 1)
            object_obs = object_obs.reshape(self.seq_len, batch_size, -1)

        # Compute the pure morphology context (task-agnostic)
        # This will be used by both morphology HNs and task HN (but task HN gets additional info)
        pure_morphology_context = None
        if self.model_args.HYPERNET or self.model_args.USE_HN_TASK:
            pure_morphology_context = self.context_embed_HN(obs_context)
            if self.model_args.HN_CONTEXT_ENCODER == 'transformer':
                pure_morphology_context = self.context_encoder_HN(
                    pure_morphology_context, src_key_padding_mask=obs_mask,
                    morphology_info=morphology_info)
            else:
                pure_morphology_context = self.context_encoder_HN(pure_morphology_context)

        if self.model_args.FIX_ATTENTION:
            context_embedding_attention = self.context_embed_attention(obs_context)

            if self.model_args.CONTEXT_ENCODER == 'transformer':
                context_embedding_attention = self.context_encoder_attention(
                    context_embedding_attention, 
                    src_key_padding_mask=obs_mask, 
                    morphology_info=morphology_info)
            else:
                context_embedding_attention = self.context_encoder_attention(context_embedding_attention)
            
            if self.model_args.HFIELD_IN_FIX_ATTENTION:
                hfield_embedding = self.context_hfield_encoder(obs_env["hfield"])
                hfield_embedding = hfield_embedding.repeat(self.seq_len, 1).reshape(self.seq_len, batch_size, -1)
                context_embedding_attention = torch.cat([context_embedding_attention, hfield_embedding], dim=-1)
                context_embedding_attention = self.context_compress(context_embedding_attention)

        if self.model_args.HYPERNET and self.model_args.HN_EMBED:
            # HN_EMBED uses the pure morphology context (task-agnostic, all nodes)
            embed_weight = self.hnet_embed_weight(pure_morphology_context).reshape(self.seq_len, batch_size, limb_obs_size, self.d_model)
            embed_bias = self.hnet_embed_bias(pure_morphology_context)
            obs_embed = (obs[:, :, :, None] * embed_weight).sum(dim=-2, keepdim=False) + embed_bias
        else:
            if self.model_args.PER_NODE_EMBED:
                obs_embed = (obs[:, :, :, None] * self.limb_embed_weights[:, unimal_ids, :, :]).sum(dim=-2, keepdim=False) + self.limb_embed_bias[:, unimal_ids, :]
            else:

                # obs_embed = self.limb_embed(obs)
                # --- METAMORPH: Combine proprio + context before embedding ---
                if not (self.model_args.HYPERNET or self.model_args.FIX_ATTENTION):
                    # Concat proprio and context
                    obs_with_context = torch.cat([obs, obs_context], dim=-1)
                    obs_embed = self.limb_embed(obs_with_context)
                else:
                    # Use only proprio for embedding
                    obs_embed = self.limb_embed(obs)
        if self.model_args.EMBEDDING_SCALE: # default to true
            obs_embed *= math.sqrt(self.d_model)

        attention_maps = None

        # add PE
        if self.model_args.POS_EMBEDDING in ["learnt", "abs"]:
            obs_embed = self.pos_embedding(obs_embed)
        if self.model_args.USE_SWAT_PE:
            obs_embed = self.swat_PE_encoder(obs_embed, morphology_info['traversals'])

        obs_embed, dropout_mask = self._embedding_dropout(obs_embed, dropout_mask)

        if self.use_gnn:
            # GNN encoder: batch-first format (B, N, d_model)
            obs_embed_bf = obs_embed.permute(1, 0, 2)  # (seq, batch, d) -> (batch, seq, d)

            # Build adjacency matrix from edges
            edges = morphology_info.get('edges', None)
            if edges is None:
                # Fallback: full connectivity for valid nodes
                adj = (~obs_mask).float().unsqueeze(-1) * (~obs_mask).float().unsqueeze(-2)
            else:
                adj = build_adjacency_matrix(edges, obs_mask)

            if return_attention:
                obs_embed_bf, attention_maps = self.gnn_encoder.get_attention_maps(
                    obs_embed_bf, adj, obs_mask=obs_mask
                )
            else:
                obs_embed_bf = self.gnn_encoder(obs_embed_bf, adj, obs_mask=obs_mask)

            obs_embed_t = obs_embed_bf.permute(1, 0, 2)  # (batch, seq, d) -> (seq, batch, d)
        else:
            # Transformer encoder
            if self.model_args.FIX_ATTENTION:
                context_to_base = context_embedding_attention
            else:
                context_to_base = None

            if self.model_args.USE_SWAT_RE:
                attn_mask = morphology_info['SWAT_RE']
            else:
                attn_mask = None
            src_key_padding_mask = obs_mask

            if return_attention:
                obs_embed_t, attention_maps = self.transformer_encoder.get_attention_maps(
                    obs_embed,
                    mask=attn_mask,
                    src_key_padding_mask=src_key_padding_mask,
                    context=context_to_base,
                    morphology_info=morphology_info
                )
            else:
                # (num_limbs, batch_size, d_model)
                obs_embed_t = self.transformer_encoder(
                    obs_embed,
                    mask=attn_mask,
                    src_key_padding_mask=src_key_padding_mask,
                    context=context_to_base,
                    morphology_info=morphology_info
                )
        
        decoder_input = obs_embed_t
        if "hfield" in cfg.ENV.KEYS_TO_KEEP and self.ext_feat_fusion == "late":
            decoder_input = torch.cat([decoder_input, hfield_obs], axis=2)
        
        if "object-state" in cfg.ENV.KEYS_TO_KEEP and self.ext_feat_fusion == "late" and not cfg.MODEL.ADD_OBJECT_NODE:
            # Only add object-state to decoder if NOT using the object-node architecture
            decoder_input = torch.cat([decoder_input, object_obs], axis=2)

        # Late-fusion task embedding for non-FiLM methods
        if cfg.MODEL.TASK_LATE_FUSION and not self.model_args.USE_HN_TASK and cfg.MODEL.TASK_EMBED_DIM > 0:
            task_indices = unimal_ids.reshape(-1)
            task_emb = self.task_embed(task_indices)  # [batch_size, task_embed_dim]
            task_emb_broadcast = task_emb.unsqueeze(0).expand(self.seq_len, -1, -1)  # [seq_len, batch_size, task_embed_dim]
            decoder_input = torch.cat([decoder_input, task_emb_broadcast], dim=-1)

        if self.model_args.USE_HN_TASK:
            film_morphology_context = self._film_context(pure_morphology_context, obs_mask)

            # Get the task embedding using the passed-in `unimal_ids`
            task_indices = unimal_ids.reshape(-1)
            task_embedding = self.task_embed(task_indices)  # Shape: [batch_size, task_embed_dim]

                # Concatenate morphology context with task embedding for global modulation
            hn_task_input = torch.cat([film_morphology_context, task_embedding], dim=-1)
            film_params = self.hnet_t(hn_task_input)
            gamma, beta = torch.chunk(film_params, 2, dim=-1)

            # Apply FiLM modulation globally to all nodes
            gamma_broadcast = gamma.unsqueeze(0)  # Shape: [1, batch_size, d_model]
            beta_broadcast = beta.unsqueeze(0)    # Shape: [1, batch_size, d_model]
            decoder_input = (gamma_broadcast * decoder_input) + beta_broadcast
        
        # Generate final output through decoder
        if self.model_args.HYPERNET and self.model_args.HN_DECODER:
            output = decoder_input
            layer_num = len(self.hnet_decoder_weight)
            for i in range(layer_num):
                # HN decoder uses pure morphology context (task-agnostic, all nodes)
                layer_w = self.hnet_decoder_weight[i](pure_morphology_context).reshape(self.seq_len, batch_size, self.decoder_dims[i], self.decoder_dims[i + 1])
                layer_b = self.hnet_decoder_bias[i](pure_morphology_context)
                output = (output[:, :, :, None] * layer_w).sum(dim=-2, keepdim=False) + layer_b
                if i != (layer_num - 1):
                    output = F.relu(output)
        else:
            if self.model_args.PER_NODE_DECODER:
                output = (decoder_input[:, :, :, None] * self.decoder_weights[:, unimal_ids, :, :]).sum(dim=-2, keepdim=False) + self.decoder_bias[:, unimal_ids, :]
            else:
                output = self.decoder(decoder_input)

        # (batch_size, num_limbs, J)
        output = output.permute(1, 0, 2)
        # (batch_size, num_limbs * J)
        output = output.reshape(batch_size, -1)

        return output, attention_maps, dropout_mask
    
    


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, seq_len, dropout=0., batch_first=False):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        if batch_first:
            self.pe = nn.Parameter(torch.randn(1, seq_len, d_model))
        else:
            self.pe = nn.Parameter(torch.randn(seq_len, 1, d_model))

    def forward(self, x):
        """
        Args:
            x: Tensor, shape [seq_len, batch_size, embedding_dim]
        """
        x = x + self.pe
        return x


class SWATPEEncoder(nn.Module):
    def __init__(self, d_model, seq_len, dropout=0.):
        super().__init__()
        self.seq_len = seq_len
        self.d_model = d_model

        pe_mode = cfg.MODEL.TRANSFORMER.SWAT_PE_MODE
        all_traversals = cfg.MODEL.TRANSFORMER.TRAVERSALS
        if pe_mode == "chain":
            # Only use first 2 traversals (pre + inlcrs); postlcrs is redundant for chains
            self.num_traversals = min(2, len(all_traversals))
        else:
            self.num_traversals = len(all_traversals)

        self.pe_dim = [d_model // self.num_traversals] * self.num_traversals
        self.pe_dim[-1] = d_model - self.pe_dim[0] * (self.num_traversals - 1)
        print (self.pe_dim)
        self.swat_pe = nn.ModuleList([nn.Embedding(seq_len, dim) for dim in self.pe_dim])

    def forward(self, x, indexes):
        """
        Args:
            x: Tensor, shape [seq_len, batch_size, embedding_dim]
        """
        embeddings = []
        batch_size = x.size(1)
        for i in range(self.num_traversals):
            idx = indexes[:, :, i]
            pe = self.swat_pe[i](idx)
            embeddings.append(pe)
        embeddings = torch.cat(embeddings, dim=-1)
        x = x + embeddings
        return x


class GlobalObsEncoder(nn.Module):
    """Encoder for env obs like hfield/object-state"""

    def __init__(self, obs_dim):
        super(GlobalObsEncoder, self).__init__()
        mlp_dims = [obs_dim] + cfg.MODEL.TRANSFORMER.EXT_HIDDEN_DIMS
        self.encoder = tu.make_mlp_default(mlp_dims)
        self.obs_feat_dim = mlp_dims[-1]

    def forward(self, obs):
        return self.encoder(obs)


class ActorCritic(nn.Module):
    def __init__(self, obs_space, action_space):
        super(ActorCritic, self).__init__()
        self.seq_len = cfg.MODEL.MAX_LIMBS
        self.privileged_critic = cfg.MODEL.PRIVILEGED_CRITIC.ENABLED
        self.full_information_critic = cfg.MODEL.PRIVILEGED_CRITIC.USE_FULL_INFORMATION
        if self.privileged_critic:
            for name in ('proprioceptive', 'context'):
                if 'critic_' + name not in obs_space.spaces:
                    raise ValueError(f"Missing critic_{name} observation space")
                if obs_space['critic_' + name].shape != obs_space[name].shape:
                    raise ValueError("Actor/critic schema shapes must match")
            if 'object-state' in cfg.ENV.KEYS_TO_KEEP or cfg.ROBOSUITE.EXTERO_KEYS:
                raise ValueError("Privileged routing forbids raw object/extero bypass inputs")
        if cfg.MODEL.TYPE in ('transformer', 'gnn'):
            self.v_net = TransformerModel(obs_space, 1)
        else:
            # MLP network
            self.v_net = MLPModel(obs_space, cfg.MODEL.MAX_LIMBS)

        self.action_distribution = cfg.MODEL.ACTION_DISTRIBUTION.lower()
        if self.action_distribution not in ("gaussian", "beta"):
            raise ValueError(
                "MODEL.ACTION_DISTRIBUTION must be 'gaussian' or 'beta', got "
                f"{cfg.MODEL.ACTION_DISTRIBUTION!r}"
            )
        if self.action_distribution == "beta" and cfg.PPO.USE_SPO:
            raise ValueError("The Beta action distribution is not implemented for SPO")

        policy_output_multiplier = 2 if self.action_distribution == "beta" else 1

        if cfg.ENV_NAME == "Unimal-v0":
            if cfg.MODEL.TYPE in ('transformer', 'gnn'):
                self.mu_net = TransformerModel(obs_space, 2 * policy_output_multiplier)
            else:
                self.mu_net = MLPModel(
                    obs_space, cfg.MODEL.MAX_LIMBS * 2 * policy_output_multiplier
                )
            self.num_actions = cfg.MODEL.MAX_LIMBS * 2
        elif cfg.ENV_NAME == 'Modular-v0':
            if cfg.MODEL.TYPE in ('transformer', 'gnn'):
                self.mu_net = TransformerModel(obs_space, policy_output_multiplier)
            else:
                self.mu_net = MLPModel(
                    obs_space, cfg.MODEL.MAX_LIMBS * policy_output_multiplier
                )
            self.num_actions = cfg.MODEL.MAX_LIMBS
        elif cfg.ENV_NAME == "Robosuite-v0":
            if cfg.MODEL.TYPE in ('transformer', 'gnn'):
                # 6D => OSC_POSE, 1D => jnt space
                self.mu_net = TransformerModel(
                    obs_space,
                    cfg.MODEL.TRANSFORMER.DECODER_OUT_DIM * policy_output_multiplier,
                )
                self.num_actions = cfg.MODEL.MAX_LIMBS * cfg.MODEL.TRANSFORMER.DECODER_OUT_DIM
            else:
                self.mu_net = MLPModel(
                    obs_space, action_space.shape[0] * policy_output_multiplier
                )
                self.num_actions = action_space.shape[0]
        else:
            raise ValueError("[ActorCritic] Unsupported ENV_NAME")

        if self.action_distribution == "gaussian":
            if cfg.MODEL.ACTION_STD_FIXED:
                log_std = np.log(cfg.MODEL.ACTION_STD)
                self.log_std = nn.Parameter(
                    log_std * torch.ones(1, self.num_actions), requires_grad=False,
                )
            else:
                self.log_std = nn.Parameter(torch.zeros(1, self.num_actions))

    def forward(self, obs, act=None, return_attention=False, dropout_mask_v=None, dropout_mask_mu=None, unimal_ids=None, compute_val=True):
                
        batch_size = obs['proprioceptive'].shape[0]
        
        obs_env = {k: obs[k] for k in cfg.ENV.KEYS_TO_KEEP
                   if not k.startswith('critic_')}
        if "obs_padding_cm_mask" in obs:
            obs_cm_mask = obs["obs_padding_cm_mask"]
        else:
            obs_cm_mask = None
        obs_dict = obs
        obs, obs_mask, act_mask, obs_context, edges = (
            obs["proprioceptive"],
            obs["obs_padding_mask"],
            obs["act_padding_mask"],
            obs["context"], 
            obs["edges"], 
        )

        morphology_info = {}
        if cfg.MODEL.TRANSFORMER.USE_SWAT_PE:
            # (batch_size, seq_len, traversal_num) ->(seq_len, batch_size, traversal_num)
            morphology_info['traversals'] = obs_dict['traversals'].permute(1, 0, 2).long()
        if cfg.MODEL.TRANSFORMER.USE_SWAT_RE:
            # (batch_size, seq_len, traversal_num) ->(seq_len, batch_size, traversal_num)
            morphology_info['SWAT_RE'] = obs_dict['SWAT_RE']
        # Pass edges for GNN adjacency construction
        if cfg.MODEL.TYPE == 'gnn':
            morphology_info['edges'] = edges

        if len(morphology_info.keys()) == 0:
            morphology_info = None

        obs_mask = obs_mask.bool()
        act_mask = act_mask.bool()

        # reshape the obs for transformer/GNN input (seq_first format)
        if cfg.MODEL.TYPE in ('transformer', 'gnn'):
            obs = obs.reshape(batch_size, self.seq_len, -1).permute(1, 0, 2)
            obs_context = obs_context.reshape(batch_size, self.seq_len, -1).permute(1, 0, 2)

        # do not need to compute value function during evaluation to save time
        if compute_val:
            critic_obs, critic_context, critic_env = obs, obs_context, obs_env
            if self.privileged_critic and getattr(self, 'full_information_critic', True):
                critic_obs = obs_dict['critic_proprioceptive']
                critic_context = obs_dict['critic_context']
                critic_env = dict(obs_env, proprioceptive=critic_obs, context=critic_context)
                if cfg.MODEL.TYPE in ('transformer', 'gnn'):
                    critic_obs = critic_obs.reshape(batch_size, self.seq_len, -1).permute(1, 0, 2)
                    critic_context = critic_context.reshape(batch_size, self.seq_len, -1).permute(1, 0, 2)
            # Per limb critic values
            limb_vals, v_attention_maps, dropout_mask_v = self.v_net(
                critic_obs, obs_mask, critic_env, obs_cm_mask, critic_context, morphology_info,
                return_attention=return_attention, dropout_mask=dropout_mask_v, 
                unimal_ids=unimal_ids, 
            )
            # Zero out mask values
            limb_vals = limb_vals * (1 - obs_mask.int())
            # Use avg/max to keep the magnitidue same instead of sum
            num_limbs = self.seq_len - torch.sum(obs_mask.int(), dim=1, keepdim=True)
            val = torch.divide(torch.sum(limb_vals, dim=1, keepdim=True), num_limbs)
        else:
            val, v_attention_maps, dropout_mask_v = 0., None, 0.

        policy_output, mu_attention_maps, dropout_mask_mu = self.mu_net(
            obs, obs_mask, obs_env, obs_cm_mask, obs_context, morphology_info, 
            return_attention=return_attention, dropout_mask=dropout_mask_mu, 
            unimal_ids=unimal_ids, 
        )
        if self.action_distribution == "gaussian":
            std = torch.exp(self.log_std)
            pi = Normal(policy_output, std)
        else:
            if cfg.MODEL.TYPE in ('transformer', 'gnn'):
                per_node_dim = cfg.MODEL.TRANSFORMER.DECODER_OUT_DIM
                beta_params = policy_output.reshape(
                    batch_size, self.seq_len, 2, per_node_dim
                )
                alpha_raw = beta_params[:, :, 0, :].reshape(batch_size, -1)
                beta_raw = beta_params[:, :, 1, :].reshape(batch_size, -1)
            else:
                alpha_raw, beta_raw = torch.chunk(policy_output, 2, dim=-1)
            minimum = float(cfg.MODEL.BETA_MIN_CONCENTRATION)
            if minimum < 1.0:
                raise ValueError("MODEL.BETA_MIN_CONCENTRATION must be at least 1.0")
            alpha = minimum + F.softplus(alpha_raw)
            beta = minimum + F.softplus(beta_raw)
            pi = ScaledBeta(alpha, beta)

        if act is not None:
            # ------------------------------------------------------------------
            # act_mask is now the per-action-scalar mask.
            # ------------------------------------------------------------------
            logp = pi.log_prob(act)                      # shape (B, action_dim)
            act_mask_full = act_mask # act_mask is now the per-action-scalar mask

            # Mask out dummy scalars
            logp[act_mask_full] = 0.0
            self.limb_logp = logp
            logp = logp.sum(-1, keepdim=True)

            entropy = pi.entropy()                                    # (B, action_dim)
            entropy[act_mask_full] = 0.0
            num_valid_per_sample = (~act_mask_full).float().sum(-1)   # (B,)
            entropy = entropy.sum(-1) / num_valid_per_sample.clamp(min=1)  # (B,) per-sample

            return val, pi, logp, entropy, dropout_mask_v, dropout_mask_mu

        else:
            if return_attention:
                return val, pi, v_attention_maps, mu_attention_maps, dropout_mask_v, dropout_mask_mu
            else:
                return val, pi, None, None, dropout_mask_v, dropout_mask_mu


class Agent:
    def __init__(self, actor_critic):
        self.ac = actor_critic

    @torch.no_grad()
    def act(self, obs, return_attention=False, dropout_mask_v=None, dropout_mask_mu=None, unimal_ids=None, compute_val=True):
        val, pi, v_attention_maps, mu_attention_maps, dropout_mask_v, dropout_mask_mu = self.ac(obs, return_attention=return_attention, dropout_mask_v=dropout_mask_v, dropout_mask_mu=dropout_mask_mu, unimal_ids=unimal_ids, compute_val=compute_val)
        self.pi = pi
        if not cfg.DETERMINISTIC:
            act = pi.sample()
        else:
            act = pi.loc
        logp = pi.log_prob(act)
        act_mask_scalar = obs["act_padding_mask"].bool() # This is now the per-scalar mask
        logp[act_mask_scalar] = 0.0
        logp = logp.sum(-1, keepdim=True)
        return val, act, logp, dropout_mask_v, dropout_mask_mu

    @torch.no_grad()
    def get_value(self, obs, dropout_mask_v=None, dropout_mask_mu=None, unimal_ids=None):
        val, _, _, _, _, _ = self.ac(obs, dropout_mask_v=dropout_mask_v, dropout_mask_mu=dropout_mask_mu, unimal_ids=unimal_ids)
        return val
