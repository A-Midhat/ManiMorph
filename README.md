# ManiMorph: Morphology-Aware Policies for Manipulation

ManiMorph is a morphology-aware reinforcement learning policy for multi-robot, multi-task manipulation, built on [ModuMorph](https://github.com/MasterXiong/ModuMorph). ModuMorph conditions a transformer policy on the robot's body. ManiMorph extends that representation to include the object the robot acts on and the task it is trying to perform.

The distinction matters even for a single arm. To lift a cube, the policy needs to relate the gripper to the cube. To open a door, it needs to relate the same gripper to a handle and produce a different motion. ManiMorph lets the arm and object interact in the transformer before actions are decoded, then uses the task to modulate those features.

## Method

- **Represent the arm as a graph.** The base, joints, hand, and gripper have distinct roles. An action mask selects which nodes issue commands: the joints and gripper in joint-space control (JNT), or the hand and gripper in operational-space control (OSC). In OSC, the hand outputs a six-dimensional pose command.
- **Represent the object as a node.** A learned projection maps object observations into the same feature space as the arm nodes. Each limb can then attend directly to the object. The comparison is *late fusion*: giving the same policy object information only at the action decoder.
- **Condition on the task with FiLM.** A task hypernetwork takes a learned task embedding and a summary of the robot's morphology. It produces a scale and offset for the transformer's output features before the node-wise action decoder. The main model averages node context; the *All Nodes* variant uses the individual node embeddings instead.

The policies are trained with Proximal Policy Optimization (PPO) in robosuite.Most of the underlying morphology-conditioned architecture is described in [Universal Morphology Control via Contextual Modulation](https://proceedings.mlr.press/v202/xiong23a.html) (Xiong, Beck, and Whiteson, ICML 2023), except for the FiLM, task-conditioning & object as part of morphology nodes.

## Robots and tasks

ManiMorph uses [robosuite](https://github.com/ARISE-Initiative/robosuite) robot models and manipulation environments. The training data are trajectories that PPO collects by interacting with these environments, rather than a fixed dataset of recorded demonstrations.

| Setting | Robot arms | Tasks |
| --- | --- | --- |
| [Manuscript experiments](configs/mr_mt_runs.yaml) | Four stock robosuite arms: Sawyer, Jaco, IIWA, Kinova3 | Lift, Door, PickPlaceCan, Wipe |
| Expanded arm comparison | Five stock training arms (Panda, UR5e, Kinova3, IIWA, Jaco) versus the same five plus four imported arms (xArm6, Z1, xArm7, WX250S) | Door, Lift, Wipe in both conditions |
| [Five-task configuration](https://github.com/A-Midhat/ManiMorph/blob/dev/manimorph-v2/configs/cluster/manimorph_obs2_5task_osc.yaml) | The linked preset uses the five stock training arms | Door, Lift, Wipe, plus **Reach** and **Push** |

The expanded roster is separate from the default `main` setup: the four imported arms require additional robot assets and adapters. Sawyer, a training arm in the manuscript, is held out of training in the expanded comparison.

**Reach and Push** are [task environments added by this project](https://github.com/A-Midhat/ManiMorph/blob/dev/manimorph-v2/metamorph/envs/robosuite_goal_tasks.py). In Reach, the end effector must come within 3 cm of a target in 3D space. In Push, a fixed tool must move a cube to within 3 cm of a tabletop target without lifting it off the table. Neither task requires a grasp. We chose them as counterparts to the tasks a gripperless Lynx arm can perform, with the goal of testing simulation-trained policies on physical hardware through [MorphBench](https://github.com/A-Midhat/ManiMorph/blob/morph_bench/metamorph/envs/wrappers/morphbench_wrappers.py) and LynxRobotics. Physical transfer is a planned evaluation, not a reported result.

## Experiments and findings

The manuscript asks three questions:

1. **Where should object information enter the policy?** In the multi-robot Lift and Door experiments, ModuMorph learned more efficiently with the object represented as a node than with object features added at the decoder (Figure 5).
2. **Does the choice of controller change which policy works best?** Yes. With OSC, ManiMorph had higher success than the adapted ModuMorph baseline on Door and Wipe, but lower success on Lift. With JNT, ManiMorph retained the Wipe advantage, while ModuMorph scored higher on Door and Lift. Both recorded zero successes on PickPlaceCan. Both policies used an object node in this comparison (Tables I and II).
3. **Does a policy trained to lift a cube generalize to other objects?** The study tests the frozen policy on balls and cylinders, varying density, friction, and scale. ManiMorph achieved nonzero success on novel geometries, but performance depended on the controller, shape, and model variant (Figures 7-10).

**Status:** The results above are from the manuscript's simulation experiments. The commands below target `main`; the [research branches](#branches) contain separate follow-up studies.

## Setup

Use a Linux Python environment with the native MuJoCo dependencies installed. The [requirements file](requirements.txt) pins PyTorch 2.2.0, robosuite 1.4.1, and both the modern and legacy MuJoCo Python bindings. Installing the Python packages alone does not install the native libraries required by `mujoco-py`.

```bash
git clone https://github.com/A-Midhat/ManiMorph.git
cd ManiMorph
python -m pip install -r requirements.txt
python -m tools.train_ppo --help
```

## Training

Train the multi-robot policy with operational-space control. The [configuration](configs/mr_mt_runs.yaml) defaults to the All Nodes variant and a 100M-step target; these overrides select the manuscript's averaged context and 60M-step target for a single run.

```bash
python -m tools.train_ppo --cfg configs/mr_mt_runs.yaml \
  MODEL.TRANSFORMER.FILM_CONTEXT_MODE avg_nodes \
  PPO.MAX_STATE_ACTION_PAIRS 6e7 \
  LOGGING.USE_WANDB False \
  OUT_DIR ./output/multirobot_osc
```

This is a full training configuration: it requests CUDA and 32 parallel environments. The command disables Weights & Biases and writes the resolved configuration and checkpoints to `./output/multirobot_osc`.

## Evaluating an unseen object

Use a familiar arm and keep the Lift task embedding fixed. This example changes the training cube to a ball without updating the policy weights:

```bash
python -m tools.obj_geom_seeded \
  --run_dir ./output/multirobot_osc \
  --checkpoint checkpoint_-1.pt \
  --morph Kinova3 \
  --base_task Lift \
  --task LiftBall \
  --controller OSC_POSE \
  --episodes 60 \
  --seed 1409
```

Use `--task LiftCylinder` for the cylinder. The [geometry evaluator](tools/obj_geom_seeded.py) also accepts scale, density, and friction overrides. Keep the checkpoint with its original `config.yaml` and matching code revision. Testing a different **arm**, rather than a different object, is a separate experiment supported by the [held-out morphology evaluator](tools/zs_morph_eval.py).

## Branches

| Branch | Focus |
| --- | --- |
| [`main`](https://github.com/A-Midhat/ManiMorph/tree/main) | Reference training code, robosuite configurations, and checkpoint evaluation. |
| [`dev/manimorph-v2`](https://github.com/A-Midhat/ManiMorph/tree/dev/manimorph-v2) | Development of PPO training, observation handling, and generalization evaluation. |
| [`attn-masking`](https://github.com/A-Midhat/ManiMorph/tree/attn-masking) | Tests which robot and object nodes can attend to one another, including connections between the end effector and the object. |
| [`add-rodriguez`](https://github.com/A-Midhat/ManiMorph/tree/add-rodriguez) | Experiments with Rodrigues rotation layers. |
| [`add-cluv`](https://github.com/A-Midhat/ManiMorph/tree/add-cluv) | Lift and Door architecture comparisons, including network depth and limb-embedding size. |
| [`ppo-plus`](https://github.com/A-Midhat/ManiMorph/tree/ppo-plus) | PPO+ experiments with action distributions and critic normalization. |
| [`validate-reppo`](https://github.com/A-Midhat/ManiMorph/tree/validate-reppo) | RePPO implementation and numerical checks against its reference implementation. |
| [`morph_bench`](https://github.com/A-Midhat/ManiMorph/tree/morph_bench) | MorphBench integration and experiments with joint-space, Cartesian, and mixed control. |
| [`reppo-morphbench`](https://github.com/A-Midhat/ManiMorph/tree/reppo-morphbench) | RePPO experiments on MorphBench. |
| [`robosuite-mixed`](https://github.com/A-Midhat/ManiMorph/tree/robosuite-mixed) | Training and evaluation of a single robosuite policy under both joint-space and operational-space control. |
