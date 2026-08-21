"""Neural Rodrigues Operator and Rodrigues Blocks.

Implements the architecture of "Rodrigues Network for Learning Robot Actions"
(Zhang et al., ICLR 2026, arXiv:2506.02618) as a drop-in encoder for the
node-centric ManiMorph observation.

Background. Forward kinematics composes, at each joint J_j, a fixed coordinate
change T_j and a rotation R(w_j, theta_j) about the joint axis:

    P_child = P_parent (T_j R(w_j, theta_j))

Rodrigues' rotation formula makes every entry of that product a linear
combination of {1, cos theta_j, sin theta_j} whose coefficients depend only on
the articulated structure:

    P_child = P_parent (A_j + B_j cos theta_j + C_j sin theta_j)

The Neural Rodrigues Operator replaces A, B, C with learnable weights and
relaxes theta into an abstract joint feature Theta:

    F_out = F_in (W_bias + W_cos cos Theta + W_sin sin Theta)

and generalizes link features to C_L channels of 4x4 matrices and joint
features to C_J channels (paper Eqs. 6-8):

    U[i,j]   = W_bias[i,j] + sum_c ( W_cos[i,j,c] cos Theta[c]
                                     + W_sin[i,j,c] sin Theta[c] )
    F_out[j] = sum_i ( F_in[i] U[i,j] + Ubar[i,j] F_in[i] )

A Rodrigues Block is then a Rodrigues Layer (joints -> links), a Joint Layer
(links -> joints), and a Self-Attention Layer (global exchange).

Mapping onto this repo. Nodes are links; node order is base, one node per arm
joint, hand, gripper, and optionally an object node last. Joint J_j is
co-located with its child link node, so a node's own joint feature and its
parent's link feature are all the Rodrigues Layer needs. `edges` gives the tree.

Everything is dense PyTorch: MAX_LIMBS is ~11, so there is no reason to reach
for sparse ops or PyTorch Geometric.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from metamorph.config import cfg


# --------------------------------------------------------------------------- #
# Kinematic tree
# --------------------------------------------------------------------------- #
def build_parent_index(edges, obs_mask):
    """Directed parent index for every node slot.

    The GNN path builds a symmetric adjacency (see `gnn.build_adjacency_matrix`);
    the Rodrigues Layer instead needs the *directed* parent of each node, since
    the operator transports a parent link's feature into its child.

    Args:
        edges: (B, 2*MAX_JOINTS) flat edge list [child0, parent0, child1, ...].
            Padded entries use a sentinel that makes child == parent.
        obs_mask: (B, MAX_LIMBS) padding mask (True = padded/invalid).

    Returns:
        parent_index: (B, MAX_LIMBS) long. A node with no kinematic parent is
            its own parent: the tree root, the object node (which is not part of
            the arm's chain), and every padded slot.
    """
    B = edges.shape[0]
    N = cfg.MODEL.MAX_LIMBS
    device = edges.device

    self_idx = torch.arange(N, device=device).unsqueeze(0).expand(B, N)
    parent_index = self_idx.clone()

    max_edges = edges.shape[1] // 2
    for e in range(max_edges):
        child = edges[:, 2 * e]
        parent = edges[:, 2 * e + 1]

        # Same validity test as the GNN path: `child != parent` is what filters
        # the padding sentinel.
        valid = (child < N) & (parent < N) & (child != parent)

        batch_idx = torch.arange(B, device=device)[valid]
        c = child[valid].long()
        p = parent[valid].long()

        if c.numel() > 0:
            parent_index[batch_idx, c] = p

    # Padded slots have no meaningful parent.
    parent_index = torch.where(obs_mask, self_idx, parent_index)

    # The object node is a scene entity, not a link in the arm's chain. Leaving
    # it self-parented means the Rodrigues Layer passes it through untouched and
    # it couples to the robot only through the Self-Attention Layer -- the role
    # the paper's global token plays.
    if cfg.MODEL.ADD_OBJECT_NODE:
        parent_index = parent_index.clone()
        parent_index[:, N - 1] = N - 1

    return parent_index


# --------------------------------------------------------------------------- #
# Kernel banks
# --------------------------------------------------------------------------- #
class _KernelBank(nn.Module):
    """Holds (bias, cos, sin) coefficient matrices for one Rodrigues operator.

    `prefix` is the leading shape in front of the (C_L_in, C_L_out, ...) dims:
        ()      -> `shared`: one operator reused at every joint of every robot
        (L,)    -> `slot`:   one operator per node slot, shared across robots
        (R,)    -> `hn`:     a bank of R basis operators that the hypernetwork
                             mixes per node using context-dependent coefficients

    Shapes:
        bias: prefix + (C_L, C_L, 4, 4)
        cos:  prefix + (C_L, C_L, C_J, 4, 4)
        sin:  prefix + (C_L, C_L, C_J, 4, 4)
    """

    def __init__(self, prefix, c_link, c_joint, init_range, identity_bias=True):
        super().__init__()
        prefix = tuple(prefix)

        bias = torch.zeros(*prefix, c_link, c_link, 4, 4)
        if identity_bias:
            # Start the bias term at a channel-wise identity scaled by
            # 1/sqrt(C_L), so a freshly initialized operator transports the
            # parent feature through roughly unchanged. Without the scaling the
            # sum over C_L input channels inflates the transform by a factor of
            # C_L, and the residual F_child + F_trans is then dominated by the
            # transform before LayerNorm ever sees it.
            eye = torch.eye(4).expand(*prefix, c_link, 4, 4)
            idx = torch.arange(c_link)
            bias[..., idx, idx, :, :] = eye
            bias = bias / (c_link ** 0.5)
        self.bias = nn.Parameter(bias)

        self.cos = nn.Parameter(
            torch.zeros(*prefix, c_link, c_link, c_joint, 4, 4).uniform_(
                -init_range, init_range
            )
        )
        self.sin = nn.Parameter(
            torch.zeros(*prefix, c_link, c_link, c_joint, 4, 4).uniform_(
                -init_range, init_range
            )
        )


def _apply_operator(f_bias, f_cos, f_sin, bank, coeffs, mode):
    """Contract modulated parent features against a kernel bank.

    Computes `sum_i F_in[i] U[i,j]` (the left product of paper Eq. 8) for the
    three kernel-source modes without ever materializing U per (batch, node),
    which at PPO batch sizes would be several GB.

    Args:
        f_bias: (B, L, C_L, 4, 4)          parent link features
        f_cos:  (B, L, C_L, C_J, 4, 4)     parent features scaled by cos Theta
        f_sin:  (B, L, C_L, C_J, 4, 4)     parent features scaled by sin Theta
        bank: `_KernelBank`
        coeffs: (B, L, R) basis coefficients, `hn` mode only, else None
        mode: "shared" | "slot" | "hn"

    Returns:
        (B, L, C_L, 4, 4)
    """
    if mode == "shared":
        out = torch.einsum("blipq,ijqs->bljps", f_bias, bank.bias)
        out = out + torch.einsum("blicpq,ijcqs->bljps", f_cos, bank.cos)
        out = out + torch.einsum("blicpq,ijcqs->bljps", f_sin, bank.sin)
    elif mode == "slot":
        out = torch.einsum("blipq,lijqs->bljps", f_bias, bank.bias)
        out = out + torch.einsum("blicpq,lijcqs->bljps", f_cos, bank.cos)
        out = out + torch.einsum("blicpq,lijcqs->bljps", f_sin, bank.sin)
    elif mode == "hn":
        # Contract against every basis operator, then mix with the per-node
        # coefficients. The r-indexed intermediate is (B, L, R, C_L, 4, 4);
        # mixing the kernels first instead would cost C_L*C_L*(1+2*C_J)*16
        # floats per node, which is an order of magnitude worse.
        per_basis = torch.einsum("blipq,rijqs->blrjps", f_bias, bank.bias)
        per_basis = per_basis + torch.einsum(
            "blicpq,rijcqs->blrjps", f_cos, bank.cos
        )
        per_basis = per_basis + torch.einsum(
            "blicpq,rijcqs->blrjps", f_sin, bank.sin
        )
        out = torch.einsum("blrjps,blr->bljps", per_basis, coeffs)
    else:
        raise ValueError(f"Unknown Rodrigues kernel source: {mode}")

    return out


def _apply_operator_conj(f_bias, f_cos, f_sin, bank, coeffs, mode):
    """Right product `sum_i Ubar[i,j] F_in[i]` of paper Eq. 8.

    Same contraction as `_apply_operator` with the matrix factors swapped, so
    the modulated inputs are reused and cost no extra memory.
    """
    if mode == "shared":
        out = torch.einsum("ijpq,bliqs->bljps", bank.bias, f_bias)
        out = out + torch.einsum("ijcpq,blicqs->bljps", bank.cos, f_cos)
        out = out + torch.einsum("ijcpq,blicqs->bljps", bank.sin, f_sin)
    elif mode == "slot":
        out = torch.einsum("lijpq,bliqs->bljps", bank.bias, f_bias)
        out = out + torch.einsum("lijcpq,blicqs->bljps", bank.cos, f_cos)
        out = out + torch.einsum("lijcpq,blicqs->bljps", bank.sin, f_sin)
    elif mode == "hn":
        per_basis = torch.einsum("rijpq,bliqs->blrjps", bank.bias, f_bias)
        per_basis = per_basis + torch.einsum(
            "rijcpq,blicqs->blrjps", bank.cos, f_cos
        )
        per_basis = per_basis + torch.einsum(
            "rijcpq,blicqs->blrjps", bank.sin, f_sin
        )
        out = torch.einsum("blrjps,blr->bljps", per_basis, coeffs)
    else:
        raise ValueError(f"Unknown Rodrigues kernel source: {mode}")

    return out


# --------------------------------------------------------------------------- #
# The three sub-layers of a Rodrigues Block
# --------------------------------------------------------------------------- #
class RodriguesLayer(nn.Module):
    """Joints -> links (paper Eqs. 9, 10).

        F_trans_j     = Rodrigues(F_parent(j), W*_j, Theta_j)
        F_out[child]  = LayerNorm(F_in[child] + F_trans_j)

    Nodes without a kinematic parent (root, object node, padding) are passed
    through as LayerNorm(F_in).
    """

    def __init__(self, c_link, c_joint, mode, hn_rank, ctx_dim, init_range,
                 use_conjugate):
        super().__init__()
        self.c_link = c_link
        self.c_joint = c_joint
        self.mode = mode
        self.use_conjugate = use_conjugate

        if mode == "shared":
            prefix = ()
        elif mode == "slot":
            prefix = (cfg.MODEL.MAX_LIMBS,)
        elif mode == "hn":
            prefix = (hn_rank,)
        else:
            raise ValueError(f"Unknown Rodrigues kernel source: {mode}")

        self.bank = _KernelBank(prefix, c_link, c_joint, init_range)
        if use_conjugate:
            # Zero bias on the conjugate branch, so the layer starts as pure
            # right-multiplication -- exactly transform composition, the
            # FK-flavoured starting point -- and grows the left-multiplying
            # branch only if the task calls for it. With an identity on both
            # banks the layer would instead start at 2F.
            self.bank_conj = _KernelBank(
                prefix, c_link, c_joint, init_range, identity_bias=False
            )

        if mode == "hn":
            # The hypernetwork does not emit the kernels directly: a full kernel
            # set is C_L^2 * 16 * (1 + 2*C_J) numbers, so a Linear(ctx -> that)
            # would be millions of parameters per layer, duplicated across
            # mu_net and v_net. Instead it emits mixing coefficients over a
            # shared basis -- morphology context selects *which* kinematic
            # operator a joint is, out of a learned bank.
            self.hn_coeff = nn.Linear(ctx_dim, hn_rank)
            self.hn_coeff.weight.data.zero_()
            self.hn_coeff.bias.data.normal_(0.0, 1.0 / max(hn_rank, 1) ** 0.5)
            if use_conjugate:
                self.hn_coeff_conj = nn.Linear(ctx_dim, hn_rank)
                self.hn_coeff_conj.weight.data.zero_()
                self.hn_coeff_conj.bias.data.normal_(
                    0.0, 1.0 / max(hn_rank, 1) ** 0.5
                )

        self.norm = nn.LayerNorm(c_link * 16)

    def forward(self, link_feat, joint_feat, parent_index, kernel_context):
        """
        Args:
            link_feat: (B, L, C_L, 4, 4)
            joint_feat: (B, L, C_J)
            parent_index: (B, L) long
            kernel_context: (B, L, ctx_dim) or None ("hn" mode only)
        Returns:
            (B, L, C_L, 4, 4)
        """
        B, L = link_feat.shape[0], link_feat.shape[1]

        # Gather each node's parent link feature.
        gather_idx = parent_index.view(B, L, 1, 1, 1).expand_as(link_feat)
        parent_feat = torch.gather(link_feat, 1, gather_idx)

        cos_t = torch.cos(joint_feat)  # (B, L, C_J)
        sin_t = torch.sin(joint_feat)

        f_bias = parent_feat                                    # (B,L,i,4,4)
        f_cos = parent_feat.unsqueeze(3) * cos_t[:, :, None, :, None, None]
        f_sin = parent_feat.unsqueeze(3) * sin_t[:, :, None, :, None, None]

        coeffs = coeffs_conj = None
        if self.mode == "hn":
            coeffs = self.hn_coeff(kernel_context)
            if self.use_conjugate:
                coeffs_conj = self.hn_coeff_conj(kernel_context)

        trans = _apply_operator(f_bias, f_cos, f_sin, self.bank, coeffs,
                                self.mode)
        if self.use_conjugate:
            trans = trans + _apply_operator_conj(
                f_bias, f_cos, f_sin, self.bank_conj, coeffs_conj, self.mode
            )

        # Root / object / padded nodes have no transform to receive.
        is_root = (
            parent_index == torch.arange(L, device=link_feat.device).unsqueeze(0)
        )
        trans = trans.masked_fill(is_root[:, :, None, None, None], 0.0)

        out = link_feat + trans
        out = self.norm(out.reshape(B, L, -1)).reshape(B, L, self.c_link, 4, 4)
        return out


class JointLayer(nn.Module):
    """Links -> joints (paper Eq. 11).

        Theta_out_j = Linear_j(Flatten(F[child_j])) + Theta_in_j

    The transform is joint-specific in the paper. Here it follows the same
    kernel-source setting as the Rodrigues Layer, so a run is consistent about
    how much per-joint specialization it is allowed.
    """

    def __init__(self, c_link, c_joint, mode, ctx_dim):
        super().__init__()
        self.mode = mode
        self.c_joint = c_joint
        in_dim = c_link * 16

        if mode == "shared":
            self.linear = nn.Linear(in_dim, c_joint)
        elif mode == "slot":
            L = cfg.MODEL.MAX_LIMBS
            bound = in_dim ** -0.5
            self.weight = nn.Parameter(
                torch.zeros(L, in_dim, c_joint).uniform_(-bound, bound)
            )
            self.bias = nn.Parameter(torch.zeros(L, c_joint))
        elif mode == "hn":
            # Small enough to emit directly: in_dim * c_joint is ~512 numbers.
            self.hn_weight = nn.Linear(ctx_dim, in_dim * c_joint)
            self.hn_bias = nn.Linear(ctx_dim, c_joint)
            self.hn_weight.weight.data.zero_()
            self.hn_weight.bias.data.uniform_(-(in_dim ** -0.5), in_dim ** -0.5)
            self.hn_bias.weight.data.zero_()
            self.hn_bias.bias.data.zero_()
            self.in_dim = in_dim
        else:
            raise ValueError(f"Unknown Rodrigues kernel source: {mode}")

    def forward(self, link_feat, joint_feat, kernel_context):
        B, L = link_feat.shape[0], link_feat.shape[1]
        flat = link_feat.reshape(B, L, -1)

        if self.mode == "shared":
            update = self.linear(flat)
        elif self.mode == "slot":
            update = torch.einsum("bld,ldc->blc", flat, self.weight) + self.bias
        else:
            w = self.hn_weight(kernel_context).reshape(
                B, L, self.in_dim, self.c_joint
            )
            update = torch.einsum("bld,bldc->blc", flat, w)
            update = update + self.hn_bias(kernel_context)

        return joint_feat + update


class RodriguesSelfAttention(nn.Module):
    """Global exchange across links (paper Sec. 4.3).

    The Rodrigues and Joint Layers only move information between adjacent links
    and joints. This layer lets every link talk to every other one. Joint
    features are left unchanged.

    The object node doubles as the paper's global token: it participates in
    attention but not in the kinematic chain.

    Under `FIX_ATTENTION` (ModuMorph) the queries and keys come from the
    morphology context instead of from the link features, so the attention
    pattern is determined by the robot rather than by its state -- the same
    substitution `TransformerEncoderLayerResidual` makes at transformer.py:138.
    Routing it here is what keeps ModuMorph's mechanism alive when the Rodrigues
    encoder replaces the transformer; otherwise its context modules would sit in
    the graph receiving no gradient at all.
    """

    def __init__(self, c_link, attn_dim, nhead, dropout, ctx_dim=None):
        super().__init__()
        in_dim = c_link * 16
        self.c_link = c_link
        self.in_proj = nn.Linear(in_dim, attn_dim)
        self.attn = nn.MultiheadAttention(
            attn_dim, nhead, dropout=dropout, batch_first=True
        )
        self.out_proj = nn.Linear(attn_dim, in_dim)
        self.norm = nn.LayerNorm(in_dim)

        self.ctx_proj = nn.Linear(ctx_dim, attn_dim) if ctx_dim else None
        self.norm_context = nn.LayerNorm(attn_dim) if ctx_dim else None

    def forward(self, link_feat, obs_mask, fix_attention_context=None):
        B, L = link_feat.shape[0], link_feat.shape[1]
        flat = link_feat.reshape(B, L, -1)

        tokens = self.in_proj(flat)
        if self.ctx_proj is not None and fix_attention_context is not None:
            ctx = self.norm_context(self.ctx_proj(fix_attention_context))
            query = key = ctx
        else:
            query = key = tokens
        attended, _ = self.attn(
            query, key, tokens, key_padding_mask=obs_mask
        )
        out = self.norm(flat + self.out_proj(attended))
        return out.reshape(B, L, self.c_link, 4, 4)


class RodriguesBlock(nn.Module):
    """Rodrigues Layer -> Joint Layer -> Self-Attention Layer."""

    def __init__(self, c_link, c_joint, mode, hn_rank, ctx_dim, init_range,
                 use_conjugate, use_joint_layer, use_self_attention, attn_dim,
                 nhead, dropout, fix_attn_ctx_dim=None):
        super().__init__()
        self.rodrigues_layer = RodriguesLayer(
            c_link, c_joint, mode, hn_rank, ctx_dim, init_range, use_conjugate
        )
        self.use_joint_layer = use_joint_layer
        if use_joint_layer:
            self.joint_layer = JointLayer(c_link, c_joint, mode, ctx_dim)
        self.use_self_attention = use_self_attention
        if use_self_attention:
            self.self_attention = RodriguesSelfAttention(
                c_link, attn_dim, nhead, dropout, ctx_dim=fix_attn_ctx_dim
            )

    def forward(self, link_feat, joint_feat, parent_index, obs_mask,
                kernel_context, fix_attention_context=None):
        link_feat = self.rodrigues_layer(
            link_feat, joint_feat, parent_index, kernel_context
        )
        if self.use_joint_layer:
            joint_feat = self.joint_layer(link_feat, joint_feat, kernel_context)
        if self.use_self_attention:
            link_feat = self.self_attention(
                link_feat, obs_mask, fix_attention_context
            )
        return link_feat, joint_feat


class RodriNetEncoder(nn.Module):
    """Stack of Rodrigues Blocks over the node-centric observation.

    Interface mirrors `GNNEncoder` / `TransformerEncoder`: it consumes and
    produces `(L, B, d_model)` node embeddings, so it drops into
    `TransformerModel` without disturbing anything downstream.

    Link features are C_L channels of 4x4 matrices, i.e. `C_L * 16` numbers per
    node. When that equals `cfg.MODEL.LIMB_EMBED_SIZE` the conversion is a pure
    reshape (C_L = 8 with the default 128-wide embedding); otherwise a linear
    projection bridges the two.
    """

    def __init__(self, limb_obs_size, d_model, ctx_dim, fix_attn_ctx_dim=None):
        super().__init__()
        args = cfg.MODEL.TRANSFORMER

        self.c_link = args.RODRIGUES_LINK_CHANNELS
        self.c_joint = args.RODRIGUES_JOINT_CHANNELS
        self.mode = args.RODRIGUES_KERNEL_SOURCE
        self.d_model = d_model
        self.grad_checkpoint = args.RODRIGUES_GRAD_CHECKPOINT

        link_dim = self.c_link * 16
        self.link_dim = link_dim

        # Node embedding <-> link feature bridge.
        if link_dim == d_model:
            self.embed_in = None
            self.embed_out = None
        else:
            self.embed_in = nn.Linear(d_model, link_dim)
            self.embed_out = nn.Linear(link_dim, d_model)

        # Initial joint features. Paper Sec. B uses a linear map of the task
        # input, whose FK experiment feeds raw joint angles -- so that map can
        # pass theta straight through and the operator degenerates exactly to
        # classical forward kinematics.
        #
        # This repo never exposes theta. An arm node's proprioceptive vector
        # carries cos(theta) at offset 0 and sin(theta) at offset 1
        # (robosuite_wrappers.py `_define_feat_sets`), and no linear map can
        # recover theta from those two. Without the angle itself the operator
        # would only ever see cos(w0 cos theta + w1 sin theta + b), a nested
        # trigonometric function of the joint angle, and the exact-FK solution
        # would be outside the hypothesis space entirely.
        #
        # So recover the angle explicitly and hand it to the embedding alongside
        # the raw observation. Nodes that are not arm joints (base, hand,
        # gripper, object) have a different layout, but their joint feature is
        # abstract anyway -- there the extra input is just another feature.
        self.angle_from_trig = args.RODRIGUES_ANGLE_FROM_TRIG
        joint_embed_dim = limb_obs_size + (1 if self.angle_from_trig else 0)
        self.joint_embed = nn.Linear(joint_embed_dim, self.c_joint)

        # Paper Sec. B forms joint-level outputs from the joint feature
        # concatenated with its child link's feature. Each node here *is* the
        # child link of its own joint, so the final joint features are folded
        # back into the returned node embedding. Without this the last block's
        # Joint Layer would be dead weight -- its output would never be read.
        # Only meaningful when the Joint Layer updates the joint features; with
        # Rodrigues Layers alone they stay a linear function of the input and
        # reading them out would just add a dead parameter.
        self.use_joint_layer = args.RODRIGUES_JOINT_LAYER
        if self.use_joint_layer:
            self.joint_readout = nn.Linear(self.c_joint, d_model)

        attn_dim = args.RODRIGUES_ATTN_DIM if args.RODRIGUES_ATTN_DIM > 0 else d_model
        self.blocks = nn.ModuleList([
            RodriguesBlock(
                self.c_link,
                self.c_joint,
                self.mode,
                args.RODRIGUES_HN_RANK,
                ctx_dim,
                args.RODRIGUES_INIT,
                args.RODRIGUES_CONJUGATE,
                args.RODRIGUES_JOINT_LAYER,
                args.RODRIGUES_SELF_ATTENTION,
                attn_dim,
                args.NHEAD,
                args.DROPOUT,
                fix_attn_ctx_dim=fix_attn_ctx_dim,
            )
            for _ in range(args.RODRIGUES_BLOCKS)
        ])

    def extra_repr(self):
        return (
            f"c_link={self.c_link}, c_joint={self.c_joint}, "
            f"blocks={len(self.blocks)}, kernel_source={self.mode}"
        )

    def forward(self, obs_embed, obs_raw, obs_mask, parent_index,
                kernel_context=None, fix_attention_context=None):
        """
        Args:
            obs_embed: (L, B, d_model) node embedding from the usual embed path
            obs_raw: (L, B, limb_obs_size) raw per-node proprioceptive obs
            obs_mask: (B, L) padding mask (True = padded)
            parent_index: (B, L) long, from `build_parent_index`
            kernel_context: (L, B, ctx_dim) morphology context, "hn" mode only
        Returns:
            (L, B, d_model)
        """
        # (L, B, ...) -> (B, L, ...)
        x = obs_embed.permute(1, 0, 2)
        B, L = x.shape[0], x.shape[1]

        if self.embed_in is not None:
            x = self.embed_in(x)
        link_feat = x.reshape(B, L, self.c_link, 4, 4)

        raw = obs_raw.permute(1, 0, 2)
        if self.angle_from_trig:
            angle = torch.atan2(raw[..., 1:2], raw[..., 0:1])
            raw = torch.cat([raw, angle], dim=-1)
        joint_feat = self.joint_embed(raw)

        ctx = None
        if self.mode == "hn":
            if kernel_context is None:
                raise ValueError(
                    "RODRIGUES_KERNEL_SOURCE='hn' needs morphology context; "
                    "enable MODEL.TRANSFORMER.HYPERNET or USE_HN_TASK, or pick "
                    "a different kernel source."
                )
            ctx = kernel_context.permute(1, 0, 2)

        fix_ctx = (fix_attention_context.permute(1, 0, 2)
                   if fix_attention_context is not None else None)

        keep = (~obs_mask).float()[:, :, None, None, None]
        for block in self.blocks:
            if self.grad_checkpoint and self.training:
                link_feat, joint_feat = checkpoint(
                    block, link_feat, joint_feat, parent_index, obs_mask, ctx,
                    fix_ctx, use_reentrant=False,
                )
            else:
                link_feat, joint_feat = block(
                    link_feat, joint_feat, parent_index, obs_mask, ctx, fix_ctx
                )
            # Same discipline as GNNEncoder: padded slots stay zero so they
            # cannot leak into the pooled critic value or the decoder.
            link_feat = link_feat * keep

        out = link_feat.reshape(B, L, self.link_dim)
        if self.embed_out is not None:
            out = self.embed_out(out)
        if self.use_joint_layer:
            out = out + self.joint_readout(joint_feat)
        out = out * (~obs_mask).float()[:, :, None]

        return out.permute(1, 0, 2)
