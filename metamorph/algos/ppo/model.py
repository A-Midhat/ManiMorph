import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.distributions.normal import Normal
from torch.distributions.beta import Beta

from metamorph.config import cfg
from metamorph.utils import model as tu

from .transformer import TransformerEncoder
from .transformer import TransformerEncoderLayerResidual
from .gnn import GNNEncoder, GNNEncoderLayerResidual, build_adjacency_matrix
from .rodrigues import RodriNetEncoder, build_parent_index
from .ppo_plus_utils import tanh_log_det_jacobian
from . import reppo_utils


def symlog(x):
    """Symmetric logarithmic compression (DreamerV3)."""
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x):
    """Inverse of symlog."""
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1.0)

import time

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
    def __init__(self, obs_space, decoder_out_dim, extra_node_in_dim=0, final_norm=False):
        super(TransformerModel, self).__init__()

        self.decoder_out_dim = decoder_out_dim

        self.model_args = cfg.MODEL.TRANSFORMER
        self.seq_len = cfg.MODEL.MAX_LIMBS
        # Embedding layer for per limb obs. `extra_node_in_dim` widens every node's
        # input by features the caller appends after the proprioceptive vector (the
        # node's own action scalars for a Q(s,a) critic); appending keeps the
        # cos/sin joint offsets the Rodrigues encoder reads at 0 and 1.
        limb_obs_size = obs_space["proprioceptive"].shape[0] // self.seq_len + extra_node_in_dim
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

        # Encoder (Rodrigues, Transformer, or GNN)
        self.use_gnn = (cfg.MODEL.TYPE == 'gnn')
        self.use_rodrigues = self.model_args.USE_RODRIGUES
        # The "hn" kernel source needs per-node morphology context even when the
        # rest of the hypernetwork machinery is switched off, so that a pure
        # Rodrigues baseline can still be run against the hn/slot/shared ablation.
        self.rodrigues_needs_context = (
            self.use_rodrigues
            and self.model_args.RODRIGUES_KERNEL_SOURCE == 'hn'
        )

        if self.use_rodrigues and "proprioceptive" in cfg.MODEL.OBS_TO_NORM:
            # The operator's joint feature is built from the per-node
            # proprioceptive vector, whose first two entries on an arm node are
            # cos(theta) and sin(theta). VecNormalize whitening destroys that
            # encoding, and with it any chance of the operator reducing to
            # forward kinematics. Every cluster config already sets
            # MODEL.OBS_TO_NORM: [], so this only fires on a hand-rolled config.
            raise ValueError(
                "MODEL.TRANSFORMER.USE_RODRIGUES is incompatible with "
                "'proprioceptive' in MODEL.OBS_TO_NORM: normalizing the "
                "observation whitens the cos/sin joint encoding the Rodrigues "
                "operator is built on. Set MODEL.OBS_TO_NORM: [] as the cluster "
                "configs do."
            )

        if self.use_rodrigues:
            # Under FIX_ATTENTION the Rodrigues Self-Attention Layer takes its
            # queries and keys from the morphology context, exactly as the
            # transformer encoder does. Without this the ModuMorph context
            # modules would be built, run every forward, and never receive a
            # gradient, because `context_to_base` is consumed only on the
            # transformer branch.
            self.rodrigues_encoder = RodriNetEncoder(
                limb_obs_size, self.d_model, self.model_args.CONTEXT_EMBED_SIZE,
                fix_attn_ctx_dim=(self.model_args.CONTEXT_EMBED_SIZE
                                  if self.model_args.FIX_ATTENTION else None),
            )
            print('use Rodrigues encoder:', self.rodrigues_encoder.extra_repr())
        elif self.use_gnn:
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
                # Under FIX_ATTENTION this layer is fed `context_to_base`, which
                # is CONTEXT_EMBED_SIZE wide rather than LIMB_EMBED_SIZE wide.
                # Declaring the width lets the layer bridge the two, matching the
                # `fix_attn_ctx_dim` the Rodrigues encoder is handed below.
                context_dim=(self.model_args.CONTEXT_EMBED_SIZE
                             if self.model_args.FIX_ATTENTION else None),
            )
            self.transformer_encoder = TransformerEncoder(
                encoder_layers, self.model_args.NLAYERS,
                norm=nn.LayerNorm(self.d_model) if final_norm else None,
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

        if (self.model_args.HYPERNET or self.model_args.USE_HN_TASK
                or self.rodrigues_needs_context):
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
            
            # decoder_input_dim already accounts for any late-fusion inflation (object-state
            # concatenated on when ADD_OBJECT_NODE=False, see the decoder_input_dim block above),
            # so the generated weight matrix's input side has to match it exactly. For every
            # ADD_OBJECT_NODE=True config this is just d_model, same as before.
            self.decoder_dims = [decoder_input_dim] + self.model_args.DECODER_DIMS + [decoder_out_dim]
            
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

            # Create the FiLM generator network
            self.hnet_t = tu.make_mlp_default(
                [hn_task_input_dim] + film_hidden_dims + [film_out_dim]
            )
        # whether to use SWAT PE and RE: default to False
        if self.model_args.USE_SWAT_PE:
            self.swat_PE_encoder = SWATPEEncoder(self.d_model, self.seq_len)

        self.dropout = nn.Dropout(p=0.1)

        self.init_weights()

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
        if (self.model_args.HYPERNET or self.model_args.USE_HN_TASK
                or self.rodrigues_needs_context):
            pure_morphology_context = self.context_embed_HN(obs_context)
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

        # dropout
        if self.model_args.EMBEDDING_DROPOUT:
            if self.model_args.CONSISTENT_DROPOUT:
                # do dropout in a consistent way. Refer to Appendix in the paper
                if dropout_mask is None:
                    obs_embed_after_dropout = self.dropout(obs_embed)
                    dropout_mask = torch.where(obs_embed_after_dropout == 0., 0., 1.).permute(1, 0, 2)
                    obs_embed = obs_embed_after_dropout
                else:
                    obs_embed = obs_embed * dropout_mask.permute(1, 0, 2) / 0.9
            else:
                # do dropout in an inconsistent way, as in MetaMorph
                obs_embed = self.dropout(obs_embed)
                dropout_mask = 0.
        else:
            # do not do dropout
            dropout_mask = 0.

        if self.use_rodrigues:
            edges = morphology_info.get('edges', None) if morphology_info else None
            if edges is None:
                raise ValueError(
                    "USE_RODRIGUES needs `edges` in morphology_info; check the "
                    "gating in ActorCritic.forward."
                )
            parent_index = build_parent_index(edges, obs_mask)
            obs_embed_t = self.rodrigues_encoder(
                obs_embed, obs, obs_mask, parent_index,
                kernel_context=pure_morphology_context,
                fix_attention_context=(
                    context_embedding_attention
                    if self.model_args.FIX_ATTENTION else None
                ),
            )
        elif self.use_gnn:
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
            task_indices = unimal_ids.squeeze() if len(unimal_ids.shape) > 1 else unimal_ids
            task_emb = self.task_embed(task_indices)  # [batch_size, task_embed_dim]
            task_emb_broadcast = task_emb.unsqueeze(0).expand(self.seq_len, -1, -1)  # [seq_len, batch_size, task_embed_dim]
            decoder_input = torch.cat([decoder_input, task_emb_broadcast], dim=-1)

        if self.model_args.USE_HN_TASK:
            # Get context based on FILM_CONTEXT_MODE
            film_context_mode = getattr(self.model_args, 'FILM_CONTEXT_MODE', 'avg_nodes')
            
            if film_context_mode == "avg_nodes":
                # Current approach: Average across all nodes
                film_morphology_context = pure_morphology_context.mean(dim=0)  # [batch_size, context_embed_size]
            elif film_context_mode == "avg_nodes_no_object":
                # we rremove the last node (object node) when averaging
                robot_nodes_context = pure_morphology_context[:-1]  # [seq_len-1, batch_size, context_embed_size]
                film_morphology_context = robot_nodes_context.mean(dim=0)  # [batch_size, context_embed_size]
            elif film_context_mode == "all_nodes":
                # Flatten all node contexts: [seq_len, batch_size, context_embed_size] -> [batch_size, seq_len * context_embed_size]
                film_morphology_context = pure_morphology_context.permute(1, 0, 2).reshape(batch_size, -1)
            elif film_context_mode == "object_only":
                # Use only object node context (last node)
                if cfg.MODEL.ADD_OBJECT_NODE:
                    object_node_idx = self.seq_len - 1
                    film_morphology_context = pure_morphology_context[object_node_idx]  # [batch_size, context_embed_size]
                else:
                    # Fallback to avg if no object node
                    film_morphology_context = pure_morphology_context.mean(dim=0)
            else:
                raise ValueError(f"Unknown FILM_CONTEXT_MODE: {film_context_mode}")

            # Get the task embedding using the passed-in `unimal_ids`
            task_indices = unimal_ids.squeeze() if len(unimal_ids.shape) > 1 else unimal_ids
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


class ScaledBeta:
    """Beta policy over [-1, 1]^d, drop-in for `Normal`.

    A Gaussian has infinite support while the action space is bounded, so
    probability mass sits outside the feasible set and the environment's clip
    turns it into a biased estimator. A Beta has finite support and removes that
    bias (Chou et al. 2017; Petrazzini & Antonelo, arXiv:2111.02202).

    Exposes `sample`/`rsample`/`log_prob`/`entropy`/`loc` so `ActorCritic`,
    `Agent.act` and the analysis scripts keep working unchanged.

    The bound is [-1, 1] by construction rather than read from the action space:
    robosuite reports its gym action Box as (-inf, inf) -- the real limit lives
    in the controller config -- so deriving a scale from `action_space.high`
    would give inf and produce NaN actions.
    """

    _EPS = 1e-6

    def __init__(self, alpha, beta):
        self.dist = Beta(alpha, beta)

    @property
    def loc(self):
        """Deterministic action: the distribution mean, rescaled."""
        return 2.0 * self.dist.mean - 1.0

    def sample(self):
        return 2.0 * self.dist.sample() - 1.0

    def rsample(self):
        return 2.0 * self.dist.rsample() - 1.0

    def log_prob(self, act):
        unit = ((act + 1.0) / 2.0).clamp(self._EPS, 1.0 - self._EPS)
        # Change of variables u = (a+1)/2 contributes a constant -log|da/du|.
        return self.dist.log_prob(unit) - math.log(2.0)

    def entropy(self):
        return self.dist.entropy() + math.log(2.0)


class ActorCritic(nn.Module):
    def __init__(self, obs_space, action_space):
        super(ActorCritic, self).__init__()
        self.seq_len = cfg.MODEL.MAX_LIMBS
        self.use_beta = cfg.MODEL.USE_BETA_POLICY
        if self.use_beta and cfg.ENV_NAME != "Robosuite-v0":
            raise ValueError(
                "MODEL.USE_BETA_POLICY is only wired for Robosuite-v0; the "
                "Unimal/Modular action heads have not been ported."
            )
        if cfg.MODEL.TYPE in ('transformer', 'gnn'):
            self.v_net = TransformerModel(obs_space, 1)
        else:
            # MLP network
            self.v_net = MLPModel(obs_space, cfg.MODEL.MAX_LIMBS)

        if cfg.ENV_NAME == "Unimal-v0":
            if cfg.MODEL.TYPE in ('transformer', 'gnn'):
                self.mu_net = TransformerModel(obs_space, 2)
            else:
                self.mu_net = MLPModel(obs_space, cfg.MODEL.MAX_LIMBS * 2)
            self.num_actions = cfg.MODEL.MAX_LIMBS * 2
        elif cfg.ENV_NAME == 'Modular-v0':
            if cfg.MODEL.TYPE in ('transformer', 'gnn'):
                self.mu_net = TransformerModel(obs_space, 1)
            else:
                self.mu_net = MLPModel(obs_space, cfg.MODEL.MAX_LIMBS)
            self.num_actions = cfg.MODEL.MAX_LIMBS
        elif cfg.ENV_NAME == "Robosuite-v0":
            if cfg.MODEL.TYPE in ('transformer', 'gnn'):
                # 6D => OSC_POSE, 1D => jnt space. A Beta head needs two
                # concentrations per action scalar, so the decoder emits twice
                # as much per node; the action count itself is unchanged.
                self.node_out_dim = cfg.MODEL.TRANSFORMER.DECODER_OUT_DIM
                decoder_out = self.node_out_dim * (2 if self.use_beta else 1)
                self.mu_net = TransformerModel(obs_space, decoder_out)
                self.num_actions = cfg.MODEL.MAX_LIMBS * self.node_out_dim
            else:
                # hard coded it
                self.mu_net = MLPModel(obs_space, action_space.shape[0])
                self.num_actions = action_space.shape[0]
        else:
            raise ValueError("[ActorCritic] Unsupported ENV_NAME")

        if cfg.MODEL.ACTION_STD_FIXED:
            log_std = np.log(cfg.MODEL.ACTION_STD)
            self.log_std = nn.Parameter(
                log_std * torch.ones(1, self.num_actions), requires_grad=False,
            )
        else:
            self.log_std = nn.Parameter(
                torch.zeros(1, self.num_actions), requires_grad=not self.use_beta,
            )

    def forward(self, obs, act=None, return_attention=False, dropout_mask_v=None, dropout_mask_mu=None, unimal_ids=None, compute_val=True):

        batch_size = obs["proprioceptive"].shape[0]

        obs_env = {k: obs[k] for k in cfg.ENV.KEYS_TO_KEEP}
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
        # Pass edges for GNN adjacency / Rodrigues parent-index construction
        if cfg.MODEL.TYPE == 'gnn' or cfg.MODEL.TRANSFORMER.USE_RODRIGUES:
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
            # Per limb critic values
            limb_vals, v_attention_maps, dropout_mask_v = self.v_net(
                obs, obs_mask, obs_env, obs_cm_mask, obs_context, morphology_info, 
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

        mu, mu_attention_maps, dropout_mask_mu = self.mu_net(
            obs, obs_mask, obs_env, obs_cm_mask, obs_context, morphology_info, 
            return_attention=return_attention, dropout_mask=dropout_mask_mu, 
            unimal_ids=unimal_ids, 
        )
        if self.use_beta:
            # (B, L * 2D) -> two (B, L * D) blocks, node-major so the layout
            # still lines up with act_padding_mask.
            raw = mu.view(-1, self.seq_len, 2 * self.node_out_dim)
            alpha_raw, beta_raw = raw[..., :self.node_out_dim], raw[..., self.node_out_dim:]
            # softplus + 1 keeps both concentrations >= 1, which rules out the
            # U-shaped densities that appear as either parameter approaches 0.
            alpha = F.softplus(alpha_raw.reshape(mu.shape[0], -1)) + 1.0
            beta = F.softplus(beta_raw.reshape(mu.shape[0], -1)) + 1.0
            pi = ScaledBeta(alpha, beta)
        else:
            std = torch.exp(self.log_std)
            pi = Normal(mu, std)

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


def _unpack_node_obs(obs):
    """Split the flat observation dict into the per-node tensors the encoders take.

    Mirrors the prelude of `ActorCritic.forward`: returns `(obs_nodes, obs_mask,
    act_mask, obs_context, obs_env, obs_cm_mask, morphology_info)` with
    `obs_nodes`/`obs_context` in `(seq_len, batch, feat)` layout and the masks as bool.
    """
    batch_size = obs["proprioceptive"].shape[0]
    seq_len = cfg.MODEL.MAX_LIMBS
    obs_env = {k: obs[k] for k in cfg.ENV.KEYS_TO_KEEP}
    obs_cm_mask = obs.get("obs_padding_cm_mask", None)

    morphology_info = {}
    if cfg.MODEL.TRANSFORMER.USE_SWAT_PE:
        morphology_info['traversals'] = obs['traversals'].permute(1, 0, 2).long()
    if cfg.MODEL.TRANSFORMER.USE_SWAT_RE:
        morphology_info['SWAT_RE'] = obs['SWAT_RE']
    if cfg.MODEL.TYPE == 'gnn' or cfg.MODEL.TRANSFORMER.USE_RODRIGUES:
        morphology_info['edges'] = obs["edges"]
    if len(morphology_info) == 0:
        morphology_info = None

    obs_mask = obs["obs_padding_mask"].bool()
    act_mask = obs["act_padding_mask"].bool()
    obs_nodes = obs["proprioceptive"].reshape(batch_size, seq_len, -1).permute(1, 0, 2)
    obs_context = obs["context"].reshape(batch_size, seq_len, -1).permute(1, 0, 2)
    return obs_nodes, obs_mask, act_mask, obs_context, obs_env, obs_cm_mask, morphology_info


class QNet(nn.Module):
    """Q(s, a) on the morphology encoder (Amorpheus / SMP style per-limb critic).

    Each node token is its proprioceptive vector with that node's own action
    scalars appended; the decoder emits one scalar per node, which are masked
    and mean-pooled exactly as `ActorCritic` pools its per-limb values.
    """

    def __init__(self, obs_space, node_out_dim):
        super().__init__()
        self.seq_len = cfg.MODEL.MAX_LIMBS
        self.node_out_dim = node_out_dim
        self.net = TransformerModel(
            obs_space, 1, extra_node_in_dim=node_out_dim,
            final_norm=cfg.PPO_PLUS.CRITIC_FINAL_NORM,
        )

    def forward(self, obs_nodes, act, act_mask, obs_mask, obs_context, obs_env, obs_cm_mask,
                morphology_info, unimal_ids=None):
        batch_size = act.shape[0]
        act = act.masked_fill(act_mask, 0.0)
        act_nodes = act.reshape(batch_size, self.seq_len, self.node_out_dim).permute(1, 0, 2)
        x = torch.cat([obs_nodes, act_nodes], dim=-1)
        q_nodes, _, _ = self.net(
            x, obs_mask, obs_env, obs_cm_mask, obs_context, morphology_info,
            unimal_ids=unimal_ids,
        )
        q_nodes = q_nodes * (1 - obs_mask.int())
        num_limbs = self.seq_len - torch.sum(obs_mask.int(), dim=1, keepdim=True)
        return torch.sum(q_nodes, dim=1, keepdim=True) / num_limbs


class TanhGaussian:
    """Gaussian over the pre-squash variable u with a = tanh(u).

    Exposes `sample`/`loc`/`log_prob` so `Agent.act` and the evaluation scripts
    keep working. Training never calls `log_prob` on an action: the trainer
    scores the stored u through `ActorCriticPlus.log_prob_pre`. `log_prob` here
    inverts tanh with a clamp and exists only for those evaluation paths.
    """

    _EPS = 1e-6

    def __init__(self, mean, std):
        self.dist = Normal(mean, std)

    @property
    def loc(self):
        return torch.tanh(self.dist.mean)

    @property
    def stddev(self):
        return self.dist.stddev

    def sample_pre(self):
        return self.dist.sample()

    def sample(self):
        return torch.tanh(self.sample_pre())

    def log_prob_pre(self, u):
        """Per-dimension log pi(a|s) of a = tanh(u), scored from u."""
        return self.dist.log_prob(u) - tanh_log_det_jacobian(u)

    def log_prob(self, act):
        u = torch.atanh(act.clamp(-1.0 + self._EPS, 1.0 - self._EPS))
        return self.log_prob_pre(u)

    def entropy(self):
        return self.dist.entropy()


class UnboundedGaussian:
    """Plain Gaussian actor with a = u: `TanhGaussian`'s interface without the squash.

    Used when `PPO_PLUS.BOUND_ACTIONS` is off; the env wrapper clips the action
    to its box, as it does for the PPO baseline.
    """

    def __init__(self, mean, std):
        self.dist = Normal(mean, std)

    @property
    def loc(self):
        return self.dist.mean

    @property
    def stddev(self):
        return self.dist.stddev

    def sample_pre(self):
        return self.dist.sample()

    def sample(self):
        return self.sample_pre()

    def log_prob_pre(self, u):
        return self.dist.log_prob(u)

    def log_prob(self, act):
        return self.dist.log_prob(act)

    def entropy(self):
        return self.dist.entropy()


class ActorCriticPlus(nn.Module):
    """PPO+ actor-critic: tanh-Gaussian actor, `PPO_PLUS.NUM_CRITICS` Q nets, log-temperature.

    The actor decoder emits the pre-squash mean per action scalar; the log-std
    is a free per-scalar parameter, or, under `PPO_PLUS.STATE_DEPENDENT_STD`, a
    second decoder output per scalar in the node-major split the Beta head
    uses. `forward` keeps `ActorCritic`'s return
    signature so `Agent` and the evaluation tools work unchanged; `val` is the
    soft value under one action sample, which those tools do not use.
    """

    def __init__(self, obs_space, action_space):
        super().__init__()
        if cfg.ENV_NAME != "Robosuite-v0" or cfg.MODEL.TYPE not in ('transformer', 'gnn'):
            raise ValueError(
                "PPO_PLUS is wired for Robosuite-v0 with a transformer/gnn model only."
            )
        args = cfg.PPO_PLUS
        self.seq_len = cfg.MODEL.MAX_LIMBS
        self.node_out_dim = cfg.MODEL.TRANSFORMER.DECODER_OUT_DIM
        self.num_actions = self.seq_len * self.node_out_dim
        self.log_std_min = args.LOG_STD_MIN
        self.log_std_max = args.LOG_STD_MAX
        self.state_dependent_std = args.STATE_DEPENDENT_STD
        self.bound_actions = args.BOUND_ACTIONS

        if self.state_dependent_std:
            self.mu_net = TransformerModel(obs_space, 2 * self.node_out_dim)
        else:
            self.mu_net = TransformerModel(obs_space, self.node_out_dim)
            self.log_std = nn.Parameter(torch.zeros(1, self.num_actions))
        self.q_nets = nn.ModuleList(
            [QNet(obs_space, self.node_out_dim) for _ in range(args.NUM_CRITICS)]
        )
        init_temperature = args.FIXED_TEMPERATURE if args.FIXED_TEMPERATURE >= 0 else args.INIT_TEMPERATURE
        self.log_alpha = nn.Parameter(
            torch.tensor(math.log(max(init_temperature, 1e-8)), dtype=torch.float32)
        )

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def actor_parameters(self):
        params = list(self.mu_net.parameters())
        if not self.state_dependent_std:
            params.append(self.log_std)
        return params

    def critic_parameters(self):
        return self.q_nets.parameters()

    def policy(self, obs, unimal_ids=None):
        """Returns `(pi, unpacked)` where `pi` is a `TanhGaussian` over all action scalars."""
        unpacked = _unpack_node_obs(obs)
        obs_nodes, obs_mask, act_mask, obs_context, obs_env, obs_cm_mask, morphology_info = unpacked
        out, _, _ = self.mu_net(
            obs_nodes, obs_mask, obs_env, obs_cm_mask, obs_context, morphology_info,
            unimal_ids=unimal_ids,
        )
        batch_size = out.shape[0]
        if self.state_dependent_std:
            raw = out.view(batch_size, self.seq_len, 2 * self.node_out_dim)
            mean = raw[..., :self.node_out_dim].reshape(batch_size, -1)
            log_std = raw[..., self.node_out_dim:].reshape(batch_size, -1)
        else:
            mean = out
            log_std = self.log_std.expand(batch_size, -1)
        log_std = log_std.clamp(self.log_std_min, self.log_std_max)
        head = TanhGaussian if self.bound_actions else UnboundedGaussian
        return head(mean, log_std.exp()), unpacked

    @staticmethod
    def masked_log_prob(pi, u, act_mask):
        """(B, 1) log pi(a|s) summed over the valid action scalars, and (B,) their count."""
        logp = pi.log_prob_pre(u).masked_fill(act_mask, 0.0)
        n_valid = (~act_mask).float().sum(-1)
        return logp.sum(-1, keepdim=True), n_valid

    @torch.no_grad()
    def act(self, obs, unimal_ids=None, deterministic=False):
        """Returns `(act, pre_act, logp)` with act = tanh(pre_act), or act = pre_act unbounded."""
        pi, (_, _, act_mask, *_) = self.policy(obs, unimal_ids)
        u = pi.dist.mean if deterministic else pi.sample_pre()
        logp, _ = self.masked_log_prob(pi, u, act_mask)
        return (torch.tanh(u) if self.bound_actions else u), u, logp

    def log_prob_pre(self, obs, pre_act, unimal_ids=None):
        """Differentiable `(logp, n_valid, pi)` of the stored pre-squash sample."""
        pi, (_, _, act_mask, *_) = self.policy(obs, unimal_ids)
        logp, n_valid = self.masked_log_prob(pi, pre_act, act_mask)
        return logp, n_valid, pi

    def q_values(self, obs, act, unimal_ids=None):
        """(B, NUM_CRITICS) Q estimates of the executed action."""
        obs_nodes, obs_mask, act_mask, obs_context, obs_env, obs_cm_mask, morphology_info = _unpack_node_obs(obs)
        return torch.cat([
            q(obs_nodes, act, act_mask, obs_mask, obs_context, obs_env, obs_cm_mask,
              morphology_info, unimal_ids=unimal_ids)
            for q in self.q_nets
        ], dim=1)

    @torch.no_grad()
    def soft_value(self, obs, unimal_ids, alpha, num_samples):
        """(B, 1) V(s) = E_{a~pi}[mean_i Q_i(s,a) - alpha log pi(a|s)] by Monte Carlo."""
        total = 0.0
        for _ in range(num_samples):
            act, _, logp = self.act(obs, unimal_ids)
            q = self.q_values(obs, act, unimal_ids).mean(dim=1, keepdim=True)
            total = total + q - alpha * logp
        return total / num_samples

    def forward(self, obs, act=None, return_attention=False, dropout_mask_v=None,
                dropout_mask_mu=None, unimal_ids=None, compute_val=True):
        pi, _ = self.policy(obs, unimal_ids)
        if compute_val:
            val = self.soft_value(obs, unimal_ids, self.alpha.detach(), 1)
        else:
            val = 0.
        if act is not None:
            raise NotImplementedError(
                "ActorCriticPlus scores stored pre-squash samples through log_prob_pre"
            )
        return val, pi, None, None, 0., 0.


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def _reppo_head(in_dim, hidden_dim, out_dim):
    """SiLU -> Linear -> RMSNorm -> SiLU -> Linear, the reference REPPO head shape."""
    return nn.Sequential(
        nn.SiLU(), nn.Linear(in_dim, hidden_dim), RMSNorm(hidden_dim), nn.SiLU(),
        nn.Linear(hidden_dim, out_dim),
    )


class ReppoCritic(nn.Module):
    """Categorical Q(s, a) on the morphology encoder, with REPPO's latent prediction head.

    Node tokens carry their own action scalars as in `QNet`; the per-node outputs are
    mask-mean-pooled into the features f(s, a) that feed the HL-Gauss value head and the
    head that predicts f(s', a') for the auxiliary loss.
    """

    def __init__(self, obs_space, node_out_dim):
        super().__init__()
        args = cfg.REPPO
        self.seq_len = cfg.MODEL.MAX_LIMBS
        self.node_out_dim = node_out_dim
        self.feature_dim = args.CRITIC_NODE_DIM
        self.net = TransformerModel(obs_space, self.feature_dim, extra_node_in_dim=node_out_dim)
        self.value_head = _reppo_head(self.feature_dim, args.CRITIC_HEAD_DIM, args.NUM_BINS)
        self.pred_head = _reppo_head(self.feature_dim, args.CRITIC_HEAD_DIM, self.feature_dim)
        self.register_buffer("centers", reppo_utils.bin_centers(args.V_MIN, args.V_MAX, args.NUM_BINS))
        self.zero_init_scale = args.ZERO_INIT_SCALE
        self.zero_dist = nn.Parameter(
            reppo_utils.hl_gauss_targets(torch.zeros(()), args.V_MIN, args.V_MAX, args.NUM_BINS)
        )

    def forward(self, unpacked, act, unimal_ids=None):
        """Returns `(value (B,), logits (B, bins), next_pred (B, F), features (B, F))`."""
        obs_nodes, obs_mask, act_mask, obs_context, obs_env, obs_cm_mask, morphology_info = unpacked
        batch_size = act.shape[0]
        act = act.masked_fill(act_mask, 0.0)
        act_nodes = act.reshape(batch_size, self.seq_len, self.node_out_dim).permute(1, 0, 2)
        x = torch.cat([obs_nodes, act_nodes], dim=-1)
        out, _, _ = self.net(x, obs_mask, obs_env, obs_cm_mask, obs_context, morphology_info,
                             unimal_ids=unimal_ids)
        nodes = out.view(batch_size, self.seq_len, self.feature_dim)
        valid = (~obs_mask).unsqueeze(-1).float()
        features = (nodes * valid).sum(1) / valid.sum(1).clamp(min=1.0)
        logits = self.value_head(features)
        if self.zero_init_scale:
            logits = logits + self.zero_init_scale * self.zero_dist
        value = reppo_utils.categorical_to_scalar(logits, self.centers)
        return value, logits, self.pred_head(features), features


class ActorCriticReppo(nn.Module):
    """REPPO actor-critic: tanh-Gaussian actor with state-dependent std, one `ReppoCritic`,
    and the log entropy temperature and log KL multiplier, which the actor optimizer steps.

    `forward` keeps `ActorCritic`'s return signature so `Agent` and the evaluation tools
    work unchanged.
    """

    def __init__(self, obs_space, action_space):
        super().__init__()
        if cfg.ENV_NAME != "Robosuite-v0" or cfg.MODEL.TYPE not in ('transformer', 'gnn'):
            raise ValueError("REPPO is wired for Robosuite-v0 with a transformer/gnn model only.")
        args = cfg.REPPO
        self.seq_len = cfg.MODEL.MAX_LIMBS
        self.node_out_dim = cfg.MODEL.TRANSFORMER.DECODER_OUT_DIM
        self.log_std_min = args.LOG_STD_MIN
        self.log_std_max = args.LOG_STD_MAX
        self.log_std_squash = args.LOG_STD_SQUASH
        if self.log_std_squash and not self.log_std_min < 0.0 < self.log_std_max:
            raise ValueError("REPPO.LOG_STD_SQUASH needs LOG_STD_MIN < 0 < LOG_STD_MAX")
        # Shift so a zero network output still gives log-std 0 (std 1) at init.
        self.log_std_shift = math.atanh(-(self.log_std_min + self.log_std_max) / (self.log_std_max - self.log_std_min))
        self.obs_clip = args.OBS_CLIP
        self.mu_net = TransformerModel(obs_space, 2 * self.node_out_dim)
        self.critic = ReppoCritic(obs_space, self.node_out_dim)
        self.log_alpha = nn.Parameter(torch.tensor(math.log(args.ENT_START)))
        self.log_beta = nn.Parameter(torch.tensor(math.log(args.KL_START)))

    @property
    def alpha(self):
        return self.log_alpha.exp()

    @property
    def beta(self):
        return self.log_beta.exp()

    def actor_parameters(self):
        return list(self.mu_net.parameters()) + [self.log_alpha, self.log_beta]

    def critic_parameters(self):
        return list(self.critic.parameters())

    def policy(self, obs, unimal_ids=None, unpacked=None, mu_net=None):
        """Returns `(pi, unpacked)` with `pi` a `TanhGaussian` over all action scalars.

        `mu_net` substitutes another actor network of the same shape, e.g. the rollout copy.
        """
        if unpacked is None:
            unpacked = _unpack_node_obs(obs)
        obs_nodes, obs_mask, act_mask, obs_context, obs_env, obs_cm_mask, morphology_info = self._clip(unpacked)
        out, _, _ = (mu_net or self.mu_net)(obs_nodes, obs_mask, obs_env, obs_cm_mask, obs_context,
                                morphology_info, unimal_ids=unimal_ids)
        raw = out.view(out.shape[0], self.seq_len, 2 * self.node_out_dim)
        mean = raw[..., :self.node_out_dim].reshape(out.shape[0], -1)
        log_std = self._bound_log_std(raw[..., self.node_out_dim:]).reshape(out.shape[0], -1)
        return TanhGaussian(mean, log_std.exp()), unpacked

    def _bound_log_std(self, raw):
        if self.log_std_squash:
            squashed = torch.tanh(raw + self.log_std_shift)
            return self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (squashed + 1.0)
        return raw.clamp(self.log_std_min, self.log_std_max)

    def _clip(self, unpacked):
        """Clip node and object observations, which spike on rare contact or instability steps."""
        if not self.obs_clip:
            return unpacked
        obs_nodes, obs_mask, act_mask, obs_context, obs_env, obs_cm_mask, morphology_info = unpacked
        c = self.obs_clip
        obs_env = {k: v.clamp(-c, c) if k == "object-state" else v for k, v in obs_env.items()}
        return (obs_nodes.clamp(-c, c), obs_mask, act_mask, obs_context, obs_env, obs_cm_mask, morphology_info)

    @staticmethod
    def masked_log_prob(pi, u, act_mask):
        """(B,) log pi(tanh(u)|s) summed over the valid action scalars, and (B,) their count."""
        logp = pi.log_prob_pre(u).masked_fill(act_mask, 0.0).sum(-1)
        return logp, (~act_mask).float().sum(-1)

    def q(self, unpacked, act, unimal_ids=None):
        return self.critic(self._clip(unpacked), act, unimal_ids=unimal_ids)

    @torch.no_grad()
    def act(self, obs, unimal_ids=None, deterministic=False):
        """Returns `(act, pre_act, logp)` with act = tanh(pre_act)."""
        pi, unpacked = self.policy(obs, unimal_ids)
        u = pi.dist.mean if deterministic else pi.sample_pre()
        logp, _ = self.masked_log_prob(pi, u, unpacked[2])
        return torch.tanh(u), u, logp.unsqueeze(-1)

    def forward(self, obs, act=None, return_attention=False, dropout_mask_v=None,
                dropout_mask_mu=None, unimal_ids=None, compute_val=True):
        if act is not None:
            raise NotImplementedError("ActorCriticReppo scores pre-squash samples in the trainer")
        pi, unpacked = self.policy(obs, unimal_ids)
        val = 0.
        if compute_val:
            val = self.critic(unpacked, pi.sample(), unimal_ids=unimal_ids)[0].unsqueeze(-1)
        return val, pi, None, None, 0., 0.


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

