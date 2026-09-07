"""Self-checks for the Rodrigues encoder.

Deliberately free of robosuite and MuJoCo: it exercises only
`metamorph/algos/ppo/rodrigues.py` against synthetic node tensors, so it runs
anywhere torch is installed and gives a fast signal that the tree wiring,
padding discipline, and gradient flow are intact before an env is ever built.

    python tools/check_rodrigues.py
"""

import torch

from metamorph.config import cfg


# The depth ladder the Nibi sweep trains. Stacking bugs -- a residual that
# stops being a residual, a padded slot that leaks once it has been written
# more than once -- only show up above one block, so the self-check has to walk
# the same ladder the cluster jobs will.
DEPTHS = (1, 2, 4, 8, 12)


def _configure(blocks):
    cfg.MODEL.MAX_LIMBS = 11
    cfg.MODEL.MAX_JOINTS = 10
    cfg.MODEL.ADD_OBJECT_NODE = True
    cfg.MODEL.LIMB_EMBED_SIZE = 128
    args = cfg.MODEL.TRANSFORMER
    args.USE_RODRIGUES = True
    args.RODRIGUES_BLOCKS = blocks
    args.NHEAD = 2
    args.DROPOUT = 0.0


def test_parent_index(build_parent_index):
    """Chain 0->1->2->3, slots 4..9 padded, slot 10 the object node."""
    L, B = cfg.MODEL.MAX_LIMBS, 4
    edges = torch.full((B, 2 * cfg.MODEL.MAX_JOINTS), float(L - 1))
    for k, (child, parent) in enumerate([(1, 0), (2, 1), (3, 2)]):
        edges[:, 2 * k] = child
        edges[:, 2 * k + 1] = parent

    obs_mask = torch.zeros(B, L, dtype=torch.bool)
    obs_mask[:, 4:10] = True

    parent_index = build_parent_index(edges, obs_mask)
    expected = [0, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10]
    assert parent_index[0].tolist() == expected, parent_index[0].tolist()
    print("parent index: root, object node, and padded slots are self-parented")
    return edges, obs_mask, parent_index


def test_encoder(RodriNetEncoder, obs_mask, parent_index):
    L, B = cfg.MODEL.MAX_LIMBS, 4
    d_model = cfg.MODEL.LIMB_EMBED_SIZE
    limb_obs_size, ctx_dim = 24, cfg.MODEL.TRANSFORMER.CONTEXT_EMBED_SIZE

    variants = [(s, True, True) for s in ["shared", "slot", "hn"]]
    # Rodrigues Layers alone: the paper's forward-kinematics network (supp. D.1).
    variants.append(("slot", False, False))

    for source, joint_layer, self_attention in variants:
        cfg.MODEL.TRANSFORMER.RODRIGUES_KERNEL_SOURCE = source
        cfg.MODEL.TRANSFORMER.RODRIGUES_JOINT_LAYER = joint_layer
        cfg.MODEL.TRANSFORMER.RODRIGUES_SELF_ATTENTION = self_attention
        encoder = RodriNetEncoder(limb_obs_size, d_model, ctx_dim)

        obs_embed = torch.randn(L, B, d_model)
        obs_raw = torch.randn(L, B, limb_obs_size)
        context = torch.randn(L, B, ctx_dim) if source == "hn" else None

        out = encoder(obs_embed, obs_raw, obs_mask, parent_index,
                      kernel_context=context)

        assert out.shape == (L, B, d_model), out.shape
        assert torch.isfinite(out).all(), "non-finite encoder output"

        # Padded slots must stay exactly zero: the critic averages over valid
        # limbs and the decoder reads every slot.
        padded = out.permute(1, 0, 2)[:, 4:10, :]
        assert padded.abs().max().item() == 0.0, padded.abs().max().item()

        # C_L * 16 == LIMB_EMBED_SIZE means the bridge is a pure reshape.
        assert encoder.embed_in is None and encoder.embed_out is None

        out.sum().backward()
        dead = [n for n, p in encoder.named_parameters() if p.grad is None]
        assert not dead, f"parameters with no gradient: {dead}"

        n_params = sum(p.numel() for p in encoder.parameters())
        label = source if joint_layer else source + ", layers only"
        print(f"  encoder[{label:>18s}]: shape OK, padding zeroed, "
              f"all {n_params:,d} params receive gradient")


def test_starts_as_transform_composition():
    """At init the operator should just pass the parent transform through.

    W_bias is a channel-wise identity scaled by 1/sqrt(C_L) and the conjugate
    branch has zero bias, so with the cos/sin terms suppressed -- the only part
    that is random at init -- the operator reduces to right-multiplication by
    identity. That is the forward-kinematics-flavoured starting point; getting
    the 1/sqrt(C_L) wrong inflates the transform by a factor of C_L and the
    residual stops being a residual.
    """
    from metamorph.algos.ppo.rodrigues import _KernelBank, _apply_operator

    c_link, c_joint = 4, 3
    bank = _KernelBank((), c_link, c_joint, 0.0)
    with torch.no_grad():
        bank.cos.zero_()
        bank.sin.zero_()

    f_in = torch.randn(5, 2, c_link, 4, 4)
    f_cos = torch.randn(5, 2, c_link, c_joint, 4, 4)
    f_sin = torch.randn(5, 2, c_link, c_joint, 4, 4)
    out = _apply_operator(f_in, f_cos, f_sin, bank, None, "shared")

    expected = f_in / (c_link ** 0.5)
    assert torch.allclose(out, expected, atol=1e-6), (out - expected).abs().max()
    print("operator at init: passes the parent transform through, scaled 1/sqrt(C_L)")


def main():
    _configure(DEPTHS[0])
    from metamorph.algos.ppo.rodrigues import (
        RodriNetEncoder,
        build_parent_index,
    )

    # Depth-independent: the tree wiring reads `edges`, not the block stack, and
    # the init-time identity is a property of a single operator.
    _, obs_mask, parent_index = test_parent_index(build_parent_index)
    test_starts_as_transform_composition()

    for blocks in DEPTHS:
        _configure(blocks)
        print(f"\nRODRIGUES_BLOCKS = {blocks}")
        test_encoder(RodriNetEncoder, obs_mask, parent_index)

    print(f"\nall Rodrigues self-checks passed at depths {list(DEPTHS)}")


if __name__ == "__main__":
    main()
