# ManiMorph Generalization Evaluation Protocol

## Scope

The post-training evaluation is split into separate suites so the resulting
claims remain identifiable:

1. **Novel object type:** zero-shot Lift evaluation with ball and cylinder
   objects. The `paper` profile also sweeps object size, density, and friction
   over ten explicit values, matching the structure of the ICRA protocol.
2. **In-family object variation:** variations of each trained task: cube size,
   density, and friction for Lift; hinge damping and friction loss for Door;
   and surface friction, path width, coverage, and path layout for Wipe.
3. **Embodiment generalization:** standard Lift, Door, and Wipe on held-out
   Sawyer, followed by controlled mass/inertia, damping, friction-loss, and
   armature changes on the five trained robots.

All evaluations cover every completed model, controller, and training seed.
The main metrics use deterministic policy actions, ten episodes per condition,
and independent seeded environment workers. Successful videos are generated in
a separate replay pass after metric collection.

Each worker contributes a fixed episode quota. Faster-ending workers continue
stepping while slower workers finish, but their extra episodes are discarded;
this prevents early termination from overrepresenting particular worker seeds.

## Profiles

- `core`: nominal novel objects, anchor points for all trained-object
  variations, Sawyer, and trained-arm dynamics.
- `paper`: ball/cylinder nominal tests plus ten-point size, density, and
  friction sweeps.
- `variation_full`: ten-point Lift, Door, and Wipe variation curves.
- `dynamics_full`: five-point trained-arm dynamics curves.
- `kinematics_smoke`: opt-in joint-anchor offset perturbations only.

The exact values are source controlled in
`configs/eval/generalization_v1.yaml`. Object and robot changes are recorded as
factors relative to the nominal MuJoCo parameters; Wipe coverage is recorded as
an absolute fraction.

## Interpretation Boundaries

- Ball/cylinder density and friction are not included explicitly in the object
  node. Those sweeps measure closed-loop robustness, not direct conditioning on
  those physical parameters.
- Door hinge damping/friction and Wipe surface friction are likewise latent to
  the policy. Geometry/path changes can be reflected through the dynamic task
  observations.
- Sawyer is the primary kinematic generalization result because it is a real,
  coherent held-out robot model.
- Robosuite 1.4.1's Sawyer `head_1` and `head_4` visual meshes require
  `inertia="shell"` under the cluster MuJoCo build. Cluster jobs apply only
  this verified two-line compatibility patch, guarded by known before/after
  SHA-256 hashes, and record the resulting asset hash in provenance.
- Joint-anchor offset scaling changes kinematics but does not coherently resize
  link meshes or inertias. It is experimental, excluded from the core profile,
  and must pass offscreen geometry/video inspection before a long run or paper
  claim.
- The ICRA text says objects were scaled to 200% of original size. This
  protocol encodes that unambiguously as a maximum scale factor of `2.0`, not a
  200% increase to `3.0`.

## Validity Requirements

- Task embedding IDs must use `sorted(set(training_tasks))`: `Door=0`,
  `Lift=1`, and `Wipe=2` for the completed 5R3T campaign.
- Checkpoint, resolved training config, observation statistics, controller,
  method, seed, evaluation code commit, protocol hash, and every perturbation
  value must be logged.
- A requested runtime perturbation must change the MuJoCo model numerically or
  the condition fails.
- Evaluation environments remain alive across episodes so a fixed seed does
  not recreate the same initial state for every episode.
- Metric jobs run before video jobs. Failed rollouts are not retained as
  "successful" videos.
