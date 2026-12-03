"""Configuration file (powered by YACS)."""

import copy
import os

from metamorph.yacs import CfgNode as CN

# Global config object
_C = CN()

# Example usage:
#   from core.config import cfg
cfg = _C

# ----------------------------------------------------------------------------#
# XML template params
# ----------------------------------------------------------------------------#
# Refer mujoco docs for what each param does

_C.XML = CN()

_C.XML.NJMAX = 1000

_C.XML.NCONMAX = 200

_C.XML.GEOM_CONDIM = 3

_C.XML.GEOM_FRICTION = [0.7, 0.1, 0.1]

_C.XML.FILTER_PARENT = "enable"

_C.XML.SHADOWCLIP = 0.5


# ----------------------------------------------------------------------------#
# Logging Options
# ----------------------------------------------------------------------------#
_C.LOGGING = CN()

_C.LOGGING.USE_WANDB = False
# change to None and write them in .yaml file
_C.LOGGING.ENTITY = None  

_C.LOGGING.PROJECT = "Modumorph-Robosuite"

# ----------------------------------------------------------------------------#
# Robosuite Env Options
# ----------------------------------------------------------------------------#

_C.ROBOSUITE = CN() 
# Either "SR" or "MR" for now its MR/SR-ST, TODO: add SR-MT
_C.ROBOSUITE.TASK_TYPE = "SR" 

# pass robosuite robot name, if using TwoArmEnv, pass a sublist, e.g. ["Sawyer", "Panda"]
_C.ROBOSUITE.TRAINING_MORPHOLOGIES = ["Panda"]

# task name, and if training on MR, we pass the same number as the number of robots
# pass ["TwoArm<Task_name>"] for TwoArmEnv
_C.ROBOSUITE.ENV_NAMES = ["Lift"]

# For TwoArmEnv, pass sublist
_C.ROBOSUITE.CONTROLLERS = ["JOINT_VELOCITY"]
# or empty list
_C.ROBOSUITE.GRIPPER_TYPES = None 
# most cases 1
_C.ROBOSUITE.GRIPPER_DIM = 1
# to handle Multi Tasking (SR-MT or MR-MT)
_C.ROBOSUITE.MAX_OBJECT_STATE_DIM = 20

# Robosuite env options (make)
_C.ROBOSUITE.ENV_ARGS = CN()

_C.ROBOSUITE.ENV_ARGS.has_renderer = False # False for training
_C.ROBOSUITE.ENV_ARGS.ignore_done =  False 
_C.ROBOSUITE.ENV_ARGS.has_offscreen_renderer = False
_C.ROBOSUITE.ENV_ARGS.use_camera_obs = False
_C.ROBOSUITE.ENV_ARGS.control_freq = 20
_C.ROBOSUITE.ENV_ARGS.hard_reset = False
_C.ROBOSUITE.ENV_ARGS.horizon = 500
_C.ROBOSUITE.ENV_ARGS.reward_shaping = True
_C.ROBOSUITE.ENV_ARGS.reward_scale = 1.0

# used for late fusion in transformer (exteroceptive observation)
_C.ROBOSUITE.EXTERO_KEYS = ["object-state"] 


# PickPlaceCan reward shaping for the release/placement phase
# Fills the gap between hover (0.7) and success (1.0) with dense signals
_C.ROBOSUITE.PICKPLACE_REWARD_SHAPING = False
_C.ROBOSUITE.PICKPLACE_DESCENT_BONUS = 0.1    # Bonus for lowering can toward bin
_C.ROBOSUITE.PICKPLACE_PROXIMITY_BONUS = 0.1  # Bonus for 3D proximity to target placement
_C.ROBOSUITE.PICKPLACE_RELEASE_BONUS = 0.15   # Bonus for releasing object near target

# PickPlaceCan observation augmentation
# Adds target bin position and can-to-target distance to object-state
_C.ROBOSUITE.PICKPLACE_OBS_TARGET = True

# PickPlaceCan curriculum learning (3-stage)
# Stage 1: Pick-and-Drop (learn that releasing is OK)
# Stage 2: PickPlace-Lenient (release within radius of target)
# Stage 3: Full PickPlaceCan (strict Robosuite success)
_C.ROBOSUITE.PICKPLACE_CURRICULUM = False
_C.ROBOSUITE.PICKPLACE_CURRICULUM_STAGE = 1      # starting stage (1, 2, or 3)
_C.ROBOSUITE.PICKPLACE_S1_THRESHOLD = 0.40       # success rate to advance from Stage 1
_C.ROBOSUITE.PICKPLACE_S2_THRESHOLD = 0.30       # success rate to advance from Stage 2
_C.ROBOSUITE.PICKPLACE_CURRICULUM_WINDOW = 20     # rolling avg window (in log periods)
_C.ROBOSUITE.PICKPLACE_CURRICULUM_MIN_ITERS = 200 # min iters before advancing
_C.ROBOSUITE.PICKPLACE_LENIENT_RADIUS = 0.15     # Stage 2: success if within this dist
_C.ROBOSUITE.PICKPLACE_DROP_HEIGHT = 0.10         # Stage 1: min lift height before release

# MorphBench (Lynx-arm morphologies, github.com/zuxinrui/MorphBench) tasks, used
# when ROBOSUITE.ENV_NAMES entries start with "MorphBench" and
# TRAINING_MORPHOLOGIES name morph yamls (e.g. "morph_001").
_C.MORPHBENCH = CN()
_C.MORPHBENCH.ROOT = "${MORPHBENCH_ROOT}"
_C.MORPHBENCH.MORPH_DIR = "models/morphbench20/morphologies"
_C.MORPHBENCH.TARGET_SAMPLING = "kinematic_sampling"
# Morphologies excluded from training, evaluated zero-shot.
_C.MORPHBENCH.HELDOUT_MORPHOLOGIES = []
# MorphBench tasks paired with every TRAINING_MORPHOLOGIES entry; several make a multi-task run.
_C.MORPHBENCH.TASKS = []
# Controllers paired with every (task, morphology); several train one mixed-control policy.
# Empty keeps ROBOSUITE.CONTROLLERS[0].
_C.MORPHBENCH.CONTROLLERS = []
# Episode start posture: "zero" (MorphBench's own reset) or "manipulable" (per-arm pose
# found by home_pose_search; needed for OSC_POSITION, whose IK is singular at zero).
_C.MORPHBENCH.HOME_POSE = "zero"
# Per-task, per-arm home poses written by tools/morphbench_home_poses.py (repo-relative).
_C.MORPHBENCH.HOME_POSES_FILE = "configs/morphbench/home_poses.json"
# Push box scales for object-generalisation evals; size scaling keeps density, so mass grows with volume.
_C.MORPHBENCH.BOX_SCALE = 1.0
_C.MORPHBENCH.BOX_DENSITY_SCALE = 1.0
_C.MORPHBENCH.BOX_FRICTION_SCALE = 1.0
# Wipe board perturbations for object-generalisation evals: friction scale, height offset (m,
# along world z) and marker count (0 keeps MorphBench's default)
_C.MORPHBENCH.BOARD_FRICTION_SCALE = 1.0
_C.MORPHBENCH.BOARD_HEIGHT_OFFSET = 0.0
_C.MORPHBENCH.NUM_MARKERS = 0
# Push reward: "mujoco" (MorphBench's MuJoCo env) or "isaac" (its IsaacLab Lynx-Push-Cube-v0 terms)
_C.MORPHBENCH.PUSH_REWARD = "mujoco"
# Reach table-collision term: "morphbench" (its soft cost, which grows with joint height up to
# 15 cm above the table), "decreasing" (the same cost falling with height) or "off" (no collision terms)
_C.MORPHBENCH.REACH_TABLE_PENALTY = "morphbench"
# Divisors for each node's context features, one row per node-type one-hot slot; empty leaves it raw
_C.MORPHBENCH.CONTEXT_SCALE = []
# If True, training fills CONTEXT_SCALE with each slot's max |feature| over the training morphologies
_C.MORPHBENCH.NORMALIZE_CONTEXT = False

_C.ROBOSUITE.OBJECTS = CN()
_C.ROBOSUITE.OBJECTS.CUBE_SCALE = 1.0 # FOR CUSTOM ENV
_C.ROBOSUITE.OBJECTS.CUBE_FRICTION = None # (Sliding, Torsional, Rolling) (0.5 to 1.2, 0.005, 0.0001)
_C.ROBOSUITE.OBJECTS.CUBE_DENSITY = None
_C.ROBOSUITE.OBJECTS.SPHERE_SCALE = 1.0
_C.ROBOSUITE.OBJECTS.SPHERE_FRICTION = None
_C.ROBOSUITE.OBJECTS.SPHERE_DENSITY = None
_C.ROBOSUITE.OBJECTS.CYLINDER_SCALE = 1.0
_C.ROBOSUITE.OBJECTS.CYLINDER_FRICTION = None
_C.ROBOSUITE.OBJECTS.CYLINDER_DENSITY = None
_C.ROBOSUITE.OBJECTS.RECT_SCALE = 1.0
_C.ROBOSUITE.OBJECTS.RECT_FRICTION = None
_C.ROBOSUITE.OBJECTS.RECT_DENSITY = None
_C.ROBOSUITE.OBJECTS.HANDLE_FRICTION = None
_C.ROBOSUITE.OBJECTS.HANDLE_DAMPING = None
# _C.ROBOSUITE.OBJECTS.HANDLE_SCALE = 1.0
# ----------------------------------------------------------------------------#
# Unimal Env Options
# ----------------------------------------------------------------------------#
_C.ENV = CN()

_C.ENV.FORWARD_REWARD_WEIGHT = 1.0

_C.ENV.AVOID_REWARD_WEIGHT = 100.0

_C.ENV.CTRL_COST_WEIGHT = 0.0

_C.ENV.HEALTHY_REWARD = 0.0

_C.ENV.STAND_REWARD_WEIGHT = 0.0

_C.ENV.STATE_RANGE = (-100.0, 100.0)

_C.ENV.Z_RANGE = (-0.1, float("inf"))

_C.ENV.ANGLE_RANGE = (-0.2, 0.2)

_C.ENV.RESET_NOISE_SCALE = 5e-3

# Healthy reward is 1 if head_pos >= STAND_HEIGHT_RATIO * head_pos in
# the xml i.e the original height of the unimal.
_C.ENV.STAND_HEIGHT_RATIO = 0.5

# List of modules to add to the env. Modules will be added in the same order
_C.ENV.MODULES = ["Floor", "Agent"]

# Agent name if you are not using unimal but want to still use the unimal env
_C.ENV.WALKER_DIR = "./unimals_100/train"

# Agent name if you are not using unimal but want to still use the unimal env
_C.ENV.WALKERS = []

# Keys to keep in SelectKeysWrapper
_C.ENV.KEYS_TO_KEEP = []

# Skip position of free joint (or x root joint) in position observation for
# translation invariance
_C.ENV.SKIP_SELF_POS = False

# Not really used by robosuite, but just to beautify the logs in wandb
# Specify task. Can be locomotion, manipulation
_C.ENV.TASK = "Robosuite-Manipulation"

# Optional wrappers to add to task. Most wrappers for a task will eventually be
# hardcoded in make_env_task func. Put wrappers which you want to experiment
# with.
_C.ENV.WRAPPERS = []

# Task sampling strategy for multi-task envs. See multi_env_wrapper.py
_C.ENV.TASK_SAMPLING = "balanced_replay_buffer"

# For envs which change on each reset e.g. vt and mvt this should be true.
# For floor env this should be false, leads to 3x speed up.
_C.ENV.NEW_SIM_ON_RESET = True

# whether to use a fixed env for each process
_C.ENV.FIX_ENV  = False

# ----------------------------------------------------------------------------#
# Terrain Options
# ----------------------------------------------------------------------------#
# Attributes for x will be called length, y width and z height
_C.TERRAIN = CN()

# Size of the "floor/0" x, y, z
_C.TERRAIN.SIZE = [25, 20, 1]

_C.TERRAIN.START_FLAT = 2

_C.TERRAIN.CENTER_FLAT = 2

# Supported types of terrain obstacles
_C.TERRAIN.TYPES = ["gap", "jump"]

# Length of flat terrain
_C.TERRAIN.FLAT_LENGTH_RANGE = [9, 15, 2]

# Shared across avoid and jump
_C.TERRAIN.WALL_LENGTH = 0.1

# Length of terrain on which there will be hfield
_C.TERRAIN.HFIELD_LENGTH_RANGE = [4, 8, 4]

# Max height in case of slope profile
_C.TERRAIN.CURVE_HEIGHT_RANGE = [0.6, 1.2, 0.1]

_C.TERRAIN.BOUNDARY_WALLS = True

# Height of individual step
_C.TERRAIN.STEP_HEIGHT = 0.2

# Length of terrain on which there will be steps
_C.TERRAIN.STEP_LENGTH_RANGE = [12, 16, 4]

_C.TERRAIN.NUM_STEPS = 8

_C.TERRAIN.RUGGED_SQUARE_CLIP_RANGE = [0.2, 0.3, 0.1]

# Max height of bumps in bowl
_C.TERRAIN.BOWL_MAX_Z = 1.3

# Angle of incline for incline task
_C.TERRAIN.INCLINE_ANGLE = 0

# Vertical distance between the bottom most point of unimal and floor
_C.TERRAIN.FLOOR_OFFSET = 0.2
# ----------------------------------------------------------------------------#
# Objects Options
# ----------------------------------------------------------------------------#
# Attributes for x will be called length, y width and z height
_C.OBJECT = CN()

# Goal position, if empty each episode will have a different goal position. Or
# you can specify the position here. Only specify the x, y position.
_C.OBJECT.GOAL_POS = []

# Same as GOAL_POS
_C.OBJECT.BOX_POS = []

# Min distance from the walls to place the object
_C.OBJECT.PLACEMENT_BUFFER_LEN = 3

_C.OBJECT.PLACEMENT_BUFFER_WIDTH = 0

# Half len of square for close placement
_C.OBJECT.CLOSE_PLACEMENT_DIST = 10

# Min distance between agent and goal for success
_C.OBJECT.SUCCESS_MARGIN = 0.5

# Side len of the box
_C.OBJECT.BOX_SIDE = 0.5

# Number of obstacles for obstacle env
_C.OBJECT.NUM_OBSTACLES = 50

# Length of the obstacle box
_C.OBJECT.OBSTACLE_LEN_RANGE = [0.5, 1, 0.1]

# Width of the obstacle box
_C.OBJECT.OBSTACLE_WIDTH_RANGE = [0.5, 1, 0.1]

# Range of distance between successive object placements for forward_placement
_C.OBJECT.FORWARD_PLACEMENT_DIST = [10, 15]

# Typpe of object to manipulate can be box or ball
_C.OBJECT.TYPE = "box"

_C.OBJECT.BALL_RADIUS = 0.15

_C.OBJECT.BOX_MASS = 1.0

# ----------------------------------------------------------------------------#
# Hfield Options
# ----------------------------------------------------------------------------#
_C.HFIELD = CN()

# For planer walker type unimals 1 otherwise 2
_C.HFIELD.DIM = 2

# Slice of hfield given to agent as obs. [behind, front, right, left] or
# [-x, +x, -y, +y]
_C.HFIELD.OBS_SIZE = [1, 4, 4, 4]

_C.HFIELD.ADAPTIVE_OBS = False

# See _cal_hfield_bounds in hfield.py
_C.HFIELD.ADAPTIVE_OBS_SIZE = [0.10, 0.50, 1.5, 5.0]

# Pad hfiled for handling agents on edges of the terrain. Padding value should
# be greater than sqrt(2) * max(HFIELD.OBS_SIZE). As when you rotate the
# the hfield obs, square diagonal should fit inside padding.
_C.HFIELD.PADDING = 10

# Number representing that the terrain has gap in hfield obs
_C.HFIELD.GAP_DEPTH = -10

# Number of divisions in 1 unit for hfield, should be a multiple of 10
_C.HFIELD.NUM_DIVS = 10

# Viz the extreme points of hfield
_C.HFIELD.VIZ = False

# ----------------------------------------------------------------------------#
# Video Options
# ----------------------------------------------------------------------------#
_C.VIDEO = CN()

# Save video
_C.VIDEO.SAVE = False

# Frame width
_C.VIDEO.WIDTH = 640

# Frame height
_C.VIDEO.HEIGHT = 360

# FPS for saving
_C.VIDEO.FPS = 30

# --------------------------------------------------------------------------- #
# PPO Options
# --------------------------------------------------------------------------- #
_C.PPO = CN()

# Discount factor for rewards
_C.PPO.GAMMA = 0.99

# Scale rewards by a separate running return std per task (info["task_name"]),
# so one task's reward magnitude cannot swamp another's in multi-task training
_C.PPO.PER_TASK_RETURN_NORM = False

# Standardise advantages separately within each task (ROBOSUITE.ENV_NAMES entry) instead of
# over the whole batch, so one task's advantage scale cannot swamp another's policy gradient
_C.PPO.PER_TASK_ADV_NORM = False

# GAE lambda parameter
_C.PPO.GAE_LAMBDA = 0.95

# Hyperparameter which roughly says how far away the new policy is allowed to
# go from the old
_C.PPO.CLIP_EPS = 0.2

# Number of epochs (K in PPO paper) of sgd on rollouts in buffer
_C.PPO.EPOCHS = 8

# Batch size for sgd (M in PPO paper)
_C.PPO.BATCH_SIZE = 5120

# Value (critic) loss term coefficient
_C.PPO.VALUE_COEF = 0.5

# If KL divergence between old and new policy exceeds KL_TARGET_COEF * 0.01
# stop updates. Default value is high so that it's not used by default.
_C.PPO.KL_TARGET_COEF = 20.0

# Clip value function
_C.PPO.USE_CLIP_VALUE_FUNC = True

# Entropy term coefficient
_C.PPO.ENTROPY_COEF = 0.0

# Task-specific entropy coefficients (overrides ENTROPY_COEF when non-empty)
# Order must match sorted(set(ROBOSUITE.ENV_NAMES)): e.g. [Door, Lift, PickPlaceCan, Wipe]
_C.PPO.TASK_ENTROPY_COEFS = []

# Symlog critic transformation (DreamerV3) for reward scale robustness
_C.PPO.USE_SYMLOG_CRITIC = False

# Max timesteps per rollout
_C.PPO.TIMESTEPS = 2560

# Number of parallel envs for collecting rollouts
_C.PPO.NUM_ENVS = 32

# Learning rate ranges from BASE_LR to MIN_LR*BASE_LR according to the LR_POLICY
_C.PPO.BASE_LR = 3e-4
_C.PPO.MIN_LR = 0.0

# Learning rate policy select from {'cos', 'lin', 'constant'}
_C.PPO.LR_POLICY = "cos"

# Start the warm up from OPTIM.BASE_LR * OPTIM.WARMUP_FACTOR
_C.PPO.WARMUP_FACTOR = 0.1

# Gradually warm up the OPTIM.BASE_LR over this number of iters
_C.PPO.WARMUP_ITERS = 5

# EPS for Adam/RMSProp
_C.PPO.EPS = 1e-5

# coefficient for weight decay (L2 regularization)
_C.PPO.WEIGHT_DECAY = 0.

# Value to clip the gradient via clip_grad_norm_
_C.PPO.MAX_GRAD_NORM = 0.5

# Total number of env.step() across all processes and all rollouts over the
# course of training
_C.PPO.MAX_STATE_ACTION_PAIRS = 1e8

# Iter here refers to 1 cycle of experience collection and policy update.
# Refer PPO paper. This is field is inferred see: calculate_max_iters()
_C.PPO.MAX_ITERS = -1

# Length of video to save while evaluating policy in num env steps. Env steps
# may not be equal to actual simulator steps. Actual simulator steps would be
# env_steps * frame_skip.
_C.PPO.VIDEO_LENGTH = 1000

# Path to load model from
_C.PPO.CHECKPOINT_PATH = ""
# Continue a run across Slurm jobs: with RESUME on, the trainer loads
# OUT_DIR/RESUME_FILE if present, writes it every RESUME_PERIOD iterations and on
# SIGTERM/SIGUSR1, and after a signal stops with exit code 3 once the file is
# written (metamorph/algos/ppo/resume.py).
_C.PPO.RESUME = False
_C.PPO.RESUME_PERIOD = 50
_C.PPO.RESUME_FILE = "resume.pt"

_C.PPO.EARLY_EXIT = False

_C.PPO.EARLY_EXIT_STATE_ACTION_PAIRS = 1e8

_C.PPO.EARLY_EXIT_MAX_ITERS = -1

# --------------------------------------------------------------------------- #
# Task sampling options
# --------------------------------------------------------------------------- #

_C.TASK_SAMPLING = CN()

_C.TASK_SAMPLING.EMA_ALPHA = 0.1

_C.TASK_SAMPLING.PROB_ALPHA = 1.0

_C.TASK_SAMPLING.AVG_TYPE = "ema"

# --------------------------------------------------------------------------- #
# Model Options
# --------------------------------------------------------------------------- #
_C.MODEL = CN()

# Type of actor critic model: ActorCritic
_C.MODEL.ACTOR_CRITIC = "ActorCritic"

_C.MODEL.LIMB_EMBED_SIZE = 128

_C.MODEL.JOINT_EMBED_SIZE = 128

# Max number of joints across all the envs
_C.MODEL.MAX_JOINTS = 9

# Max number of limbs across all the envs
_C.MODEL.MAX_LIMBS = 10

# robosuite 
_C.MODEL.MAX_LIMBS_PER_ROBOT = 9 
_C.MODEL.MAX_JOINTS_PER_ROBOT = 9


#########################
# for robosuite objects
#########################
# to add extra node called object-node
_C.MODEL.ADD_OBJECT_NODE = False 
# to add semi-time-variant pos state of the object in the ctx & HN
_C.MODEL.OBJECT_POSE_IN_CONTEXT = False 
# MT
_C.MODEL.TASK_EMBED_DIM = 0
# Late fusion: concatenate task embedding to decoder_input (for non-FiLM methods)
_C.MODEL.TASK_LATE_FUSION = False
##########################
##########################
# Fixed std value
_C.MODEL.ACTION_STD = 0.9

# Use fixed or learnable std
_C.MODEL.ACTION_STD_FIXED = True

# Use a Beta policy over [-1, 1] instead of a Gaussian. The action space is
# bounded and the wrapper clips, so a Gaussian puts mass outside the feasible
# set and is a biased estimator; a Beta has finite support (Chou et al. 2017;
# Petrazzini & Antonelo, arXiv:2111.02202). The decoder emits two concentrations
# per action scalar, so this doubles the decoder's output width.
_C.MODEL.USE_BETA_POLICY = False

# Types of proprioceptive obs to include
_C.MODEL.PROPRIOCEPTIVE_OBS_TYPES = [
    "body_xpos", "body_xvelp", "body_xvelr", "body_xquat", 
    "body_pos", "body_ipos", "body_iquat", "geom_quat", # limb model
    "body_mass", "body_shape", # limb hardware
    "qpos", "qvel", 
    "jnt_pos", # joint model
    "joint_range", "joint_axis", "gear" # joint hardware
]

_C.MODEL.CONTEXT_OBS_TYPES = [
    "body_pos", "body_ipos", "body_iquat", "geom_quat", # limb model
    "body_mass", "body_shape", # limb hardware
    "jnt_pos", # joint model
    "joint_range", "joint_axis", "gear" # joint hardware
]

# Model specific observation types to keep
_C.MODEL.OBS_TYPES = [
    "proprioceptive", "edges", "obs_padding_mask", "act_padding_mask", 
    "context", 
    "traversals", 
    'SWAT_RE', 
]

# Observations to normalize via VecNormalize
_C.MODEL.OBS_TO_NORM = ["proprioceptive"]

# Context normalization with RunningMeanStd or fixed range
_C.MODEL.BASE_CONTEXT_NORM = 'running'

# Wrappers to add specific to model
# for robosuite wrappers will be selected based on model type
_C.MODEL.WRAPPERS = []

# --------------------------------------------------------------------------- #
# Transformer Options
# --------------------------------------------------------------------------- #
# model type
_C.MODEL.TYPE = 'transformer'
# hyperparameters for MLP model
_C.MODEL.MLP = CN()
_C.MODEL.MLP.HIDDEN_DIM = 256
_C.MODEL.MLP.LAYER_NUM = 3

# hyperparameters for GNN model
_C.MODEL.GNN = CN()
_C.MODEL.GNN.TYPE = "gat"              # "gat" or "gcn"
_C.MODEL.GNN.NUM_LAYERS = 5
_C.MODEL.GNN.NHEAD = 2
_C.MODEL.GNN.HEAD_DIM = 64
_C.MODEL.GNN.DIM_FEEDFORWARD = 1024
_C.MODEL.GNN.DROPOUT = 0.0
_C.MODEL.GNN.OBJ_CONNECTIVITY = "gripper_hand"  # "gripper_hand", "all", "none"

# hyperparameters for transformers
_C.MODEL.TRANSFORMER = CN()
# For robosuite-specific
# OSC controller 6 / JNT controller 1 per node
_C.MODEL.TRANSFORMER.DECODER_OUT_DIM = 1
# Number of attention heads in TransformerEncoderLayer (nhead)
_C.MODEL.TRANSFORMER.NHEAD = 2

# TransformerEncoderLayer (dim_feedforward)
_C.MODEL.TRANSFORMER.DIM_FEEDFORWARD = 1024

# TransformerEncoderLayer (dropout)
_C.MODEL.TRANSFORMER.DROPOUT = 0.0

# Number of TransformerEncoderLayer in TransformerEncoder
_C.MODEL.TRANSFORMER.NLAYERS = 5

# Init for input embedding
_C.MODEL.TRANSFORMER.EMBED_INIT = 0.1

# Init for output decoder embodedding
_C.MODEL.TRANSFORMER.DECODER_INIT = 0.01

# init range for HN embedding
_C.MODEL.TRANSFORMER.HN_EMBED_INIT = 0.1

_C.MODEL.TRANSFORMER.DECODER_DIMS = []

_C.MODEL.TRANSFORMER.EXT_HIDDEN_DIMS = []

# Early vs late fusion of exterioceptive observation
_C.MODEL.TRANSFORMER.EXT_MIX = "none"

# Type of position embedding to use: None, learnt
_C.MODEL.TRANSFORMER.POS_EMBEDDING = "learnt"

# dropout setting
_C.MODEL.TRANSFORMER.EMBEDDING_DROPOUT = True
_C.MODEL.TRANSFORMER.CONSISTENT_DROPOUT = False

# whether to scale the embedding by sqrt(embedding_dim) before feeding into transformer
_C.MODEL.TRANSFORMER.EMBEDDING_SCALE = True

# Whether to use hypernet to generate the weights of the decoder
_C.MODEL.TRANSFORMER.HYPERNET = False
_C.MODEL.TRANSFORMER.CONTEXT_EMBED_SIZE = 128
_C.MODEL.TRANSFORMER.HN_EMBED = True
_C.MODEL.TRANSFORMER.HN_DECODER = True
_C.MODEL.TRANSFORMER.HN_CONTEXT_ENCODER = 'linear'
_C.MODEL.TRANSFORMER.HN_CONTEXT_LAYER_NUM = 1

# Task Hypernetwork (FiLM)
_C.MODEL.TRANSFORMER.USE_HN_TASK = False
 # Options: "avg_nodes", "all_nodes", "object_only"
_C.MODEL.TRANSFORMER.FILM_CONTEXT_MODE = "avg_nodes"
# whether to use context to generate fixed attention weights
_C.MODEL.TRANSFORMER.FIX_ATTENTION = False
_C.MODEL.TRANSFORMER.CONTEXT_LAYER = 3
_C.MODEL.TRANSFORMER.LINEAR_CONTEXT_LAYER = 2
_C.MODEL.TRANSFORMER.CONTEXT_ENCODER = 'linear'
# use hfield in fix attention
_C.MODEL.TRANSFORMER.HFIELD_IN_FIX_ATTENTION = False

# whether adjust attention weights based on morphology information
_C.MODEL.TRANSFORMER.USE_MORPHOLOGY_INFO_IN_ATTENTION = False
# use SWAT PE
_C.MODEL.TRANSFORMER.USE_SWAT_PE = False
# SWAT PE mode: "full" uses all 3 traversals (pre, inlcrs, postlcrs),
# "chain" uses only 2 (pre, inlcrs) since inlcrs == postlcrs for chain topologies
_C.MODEL.TRANSFORMER.SWAT_PE_MODE = "full"
_C.MODEL.TRANSFORMER.TRAVERSALS = ['pre', 'inlcrs', 'postlcrs']
# use SWAT RE
_C.MODEL.TRANSFORMER.USE_SWAT_RE = False

# test per-node embed and decode
_C.MODEL.TRANSFORMER.PER_NODE_EMBED = False
_C.MODEL.TRANSFORMER.PER_NODE_DECODER = False

# --------------------------------------------------------------------------- #
# Rodrigues Network (arXiv:2506.02618) as a ManiMorph encoder component.
# Replaces the self-attention / GNN encoder with stacked Rodrigues Blocks, a
# learnable generalization of forward kinematics. Gated like the other variant
# flags above, so MODEL.TYPE stays "transformer".
# --------------------------------------------------------------------------- #
_C.MODEL.TRANSFORMER.USE_RODRIGUES = False
# Number of Rodrigues Blocks. Paper found 12 > 6 > 24; matched to NLAYERS here
# so parameter counts stay comparable with the transformer baseline.
_C.MODEL.TRANSFORMER.RODRIGUES_BLOCKS = 5
# C_L: link feature channels, each a 4x4 matrix. C_L * 16 == LIMB_EMBED_SIZE
# (8 * 16 == 128) makes the embedding bridge a pure reshape.
_C.MODEL.TRANSFORMER.RODRIGUES_LINK_CHANNELS = 8
# C_J: joint feature channels.
_C.MODEL.TRANSFORMER.RODRIGUES_JOINT_CHANNELS = 4
# Where per-joint Rodrigues kernels come from:
#   "shared" - one operator for every joint of every robot
#   "slot"   - one operator per node slot (closest to the paper; slot k means a
#              different physical joint on Panda vs Jaco)
#   "hn"     - hypernet mixes a shared basis using per-node morphology context
_C.MODEL.TRANSFORMER.RODRIGUES_KERNEL_SOURCE = "hn"
# R: size of the shared kernel basis, "hn" mode only.
_C.MODEL.TRANSFORMER.RODRIGUES_HN_RANK = 8
# Whether to include the conjugate (right-multiply) term of paper Eq. 8.
_C.MODEL.TRANSFORMER.RODRIGUES_CONJUGATE = True
# Joint Layer inside each block. The paper's ablation (Table 11) shows removing
# it hurts despite its negligible parameter count; its FK-fitting network
# (supp. D.1) nonetheless runs Rodrigues Layers alone.
_C.MODEL.TRANSFORMER.RODRIGUES_JOINT_LAYER = True
# Self-Attention Layer inside each block. The paper's ablation found it roughly
# neutral on accuracy while holding most of the parameters, so it is switchable.
_C.MODEL.TRANSFORMER.RODRIGUES_SELF_ATTENTION = True
# Attention width inside the block; 0 means "use LIMB_EMBED_SIZE".
_C.MODEL.TRANSFORMER.RODRIGUES_ATTN_DIM = 0
# Init range for the cos/sin kernel entries (the bias term starts near identity).
_C.MODEL.TRANSFORMER.RODRIGUES_INIT = 0.01
# Recover the joint angle as atan2(sin, cos) from proprioceptive offsets 1 and 0.
# OFF by default, and it should stay off until the observation carries the angle
# itself: atan2 wraps to [-pi, pi], but UR5e has five of six joints ranged at
# +/-2pi, Jaco all seven, Sawyer two, and Panda one. On those joints the recovery
# aliases theta with theta +/- 2pi and puts a discontinuity at +/-pi, which is
# worse than not having the angle at all.
#
# The structural gap it was meant to close is real -- no linear map reaches theta
# from cos/sin, so exact forward kinematics is outside the hypothesis space --
# but the fix belongs upstream: add the raw `joint_pos` that robosuite already
# publishes next to joint_pos_cos/sin to the arm node's proprioceptive feature
# set. That changes the observation width, so it lands with the kinematic context
# features rather than silently here.
_C.MODEL.TRANSFORMER.RODRIGUES_ANGLE_FROM_TRIG = False
# Trade compute for activation memory; the operator's modulated inputs are
# C_L * C_J * 16 floats per node.
_C.MODEL.TRANSFORMER.RODRIGUES_GRAD_CHECKPOINT = False

# --------------------------------------------------------------------------- #
# Finetuning Options
# --------------------------------------------------------------------------- #
_C.MODEL.FINETUNE = CN()

# If true fine tune all the model params, if false fine tune only specific layer
_C.MODEL.FINETUNE.FULL_MODEL = False

# Name of layers to fine tune
_C.MODEL.FINETUNE.LAYER_SUBSTRING = []

# --------------------------------------------------------------------------- #
# Sampler (VecEnv) Options
# --------------------------------------------------------------------------- #
_C.VECENV = CN()

# Type of vecenv. DummyVecEnv is generally the fastest option for light weight
# envs. The fatest configuration is most likely DummyVecEnv coupled with DDP.
# Note: It is faster to have N dummyVecEnvs in DDP than having the same config
# via SubprocVecEnv.
_C.VECENV.TYPE = "SubprocVecEnv"

# Number of envs to run in series for SubprocVecEnv
_C.VECENV.IN_SERIES = 2

# --------------------------------------------------------------------------- #
# CUDNN options
# --------------------------------------------------------------------------- #
_C.CUDNN = CN()

_C.CUDNN.BENCHMARK = False
_C.CUDNN.DETERMINISTIC = True

# ----------------------------------------------------------------------------#
# Misc Options
# ----------------------------------------------------------------------------#
# Output directory
_C.OUT_DIR = "./output"

# Config destination (in OUT_DIR)
_C.CFG_DEST = "config.yaml"

# Note that non-determinism may still be present due to non-deterministic
# operator implementations in GPU operator libraries. This is the only seed
# which will effect env variations.
_C.RNG_SEED = 1

# Name of the environment used for experience collection
_C.ENV_NAME = "Robosuite-v0"

# Use GPU
_C.DEVICE = "cuda:0"

# Log destination ('stdout' or 'file')
_C.LOG_DEST = "stdout"

# Log period in iters.
_C.LOG_PERIOD = 10

# Checkpoint period in iters. Refer LOG_PERIOD for meaning of iter
_C.CHECKPOINT_PERIOD = 100

# Evaluate the policy after every EVAL_PERIOD iters
_C.EVAL_PERIOD = -1
# whether to include terminating on falling mask during evaluation
_C.TERMINATE_ON_FALL = True
# whether to use deterministic action (only used during evaluation)
_C.DETERMINISTIC = False

# Node ID for distributed runs
_C.NODE_ID = -1

# Number of nodes
_C.NUM_NODES = 1

# Unimal template path relative to the basedir
_C.UNIMAL_TEMPLATE = "./metamorph/envs/assets/unimal.xml"

# Save histogram weights
_C.SAVE_HIST_WEIGHTS = False

# Optional description for exp
_C.DESC = "Modumorph for Robosuite manipulation tasks"

# --- SPO ---
_C.PPO.USE_SPO = False
_C.PPO.SPO_EPSILON = 0.2
_C.PPO.SPO_EMA_ALPHA = 0.995

# --------------------------------------------------------------------------- #
# PPO+ options (Kallel, Holgado-Alvarez, Tosatto, D'Eramo; RLJ 2026)
# Off-policy soft Q critics, tanh-bounded actor scored from the stored
# pre-squash sample, auto-tuned max-entropy temperature. Shares PPO.GAMMA,
# PPO.EPOCHS, PPO.BATCH_SIZE, PPO.TIMESTEPS, PPO.NUM_ENVS with the PPO block.
# --------------------------------------------------------------------------- #
_C.PPO_PLUS = CN()

_C.PPO_PLUS.ENABLED = False

# Independently trained Q(s,a) critics; every critic regresses on its own target
_C.PPO_PLUS.NUM_CRITICS = 2

# Surrogate clip (reference 0.25, not PPO's 0.2)
_C.PPO_PLUS.CLIP_EPS = 0.25

# GAE lambda on the soft reward r - alpha log pi; 0 selects A = Q - alpha log pi - V
_C.PPO_PLUS.GAE_LAMBDA = 0.5

# Critic replay capacity in rollouts (TIMESTEPS * NUM_ENVS transitions each).
# The reference's 50k buffer is 10 of its 5k-step rollouts.
_C.PPO_PLUS.REPLAY_ITERS = 10

# Device for the replay ring; "" means cfg.DEVICE
_C.PPO_PLUS.REPLAY_DEVICE = ""

_C.PPO_PLUS.CRITIC_BATCH_SIZE = 1024

# Critic gradient steps per epoch. 0 = reference rule, len(replay) // CRITIC_BATCH_SIZE
_C.PPO_PLUS.CRITIC_STEPS_PER_EPOCH = 0

# Constant learning rates; the reference has no schedule
_C.PPO_PLUS.ACTOR_LR = 3e-4
_C.PPO_PLUS.CRITIC_LR = 3e-4
_C.PPO_PLUS.TEMP_LR = 3e-4

# Monte-Carlo actions per state for V(s) = E_a[mean_i Q_i(s,a) - alpha log pi]
_C.PPO_PLUS.VALUE_SAMPLES = 10

# States per forward chunk when estimating V over the whole rollout
_C.PPO_PLUS.VALUE_CHUNK = 8192

# Target entropy = -TARGET_ENTROPY_COEF * (number of valid action scalars of the sample)
_C.PPO_PLUS.TARGET_ENTROPY_COEF = 0.5

_C.PPO_PLUS.INIT_TEMPERATURE = 1.0

# >= 0 holds alpha fixed (0 removes the entropy term); < 0 auto-tunes it
_C.PPO_PLUS.FIXED_TEMPERATURE = -1.0

# Regress every critic on the ensemble minimum (the paper's "+ Min target" arm)
_C.PPO_PLUS.MIN_TARGET = False

# Clip range of the log-std
_C.PPO_PLUS.LOG_STD_MIN = -10.0
_C.PPO_PLUS.LOG_STD_MAX = 2.0

# True: the reference's state-dependent log-std head (a second decoder output
# per action scalar). False: one free log-std parameter per action scalar, as
# ManiMorph's PPO actor has. Routed through a hypernetwork-generated decoder,
# the state-dependent head collapses the std to the clamp floor within the
# first epoch (2026-10-16 timing runs), so the shared parameter is the default.
_C.PPO_PLUS.STATE_DEPENDENT_STD = False

# Global-norm clip on the actor gradient; critics and temperature are unclipped
_C.PPO_PLUS.MAX_GRAD_NORM = 0.5
_C.PPO_PLUS.CRITIC_MAX_GRAD_NORM = 0.0

# PPO-side tricks PPO+ removes (paper Table 1). All off = faithful PPO+; each
# can be turned back on for a "PPO(ours)"-style ablation arm.
_C.PPO_PLUS.ADV_NORM = False
_C.PPO_PLUS.LR_SCHEDULE = False
_C.PPO_PLUS.KL_EARLY_STOP = False
# Actor outputs a = tanh(u) with the Jacobian in the log-density (the paper's
# bounded policy). False: a = u from a plain Gaussian, clipped by the env like
# the PPO baseline; the ingredient ablation's "no action bounding" arm.
_C.PPO_PLUS.BOUND_ACTIONS = True
# LayerNorm on the critic encoders' output (transformer encoder only; the
# Rodrigues blocks are post-norm already). The arm for the unnormalized
# residual-stream hypothesis on the Q critics.
_C.PPO_PLUS.CRITIC_FINAL_NORM = False

# ----------------------------------------------------------------------------#
# REPPO (Voelcker et al., arXiv 2507.11019): on-policy pathwise actor through a
# categorical Q critic, with KL and entropy multipliers. Shares PPO.TIMESTEPS,
# PPO.NUM_ENVS, PPO.EPOCHS, PPO.BATCH_SIZE (minibatch), PPO.GAMMA and
# PPO.GAE_LAMBDA (the TD(lambda) of the Q-targets) with the PPO baseline.
# ----------------------------------------------------------------------------#
_C.REPPO = CN()
_C.REPPO.ENABLED = False
_C.REPPO.ACTOR_LR = 3e-4
_C.REPPO.CRITIC_LR = 3e-4
_C.REPPO.MAX_GRAD_NORM = 0.5
# Value support of the HL-Gauss critic; targets outside it are clamped and
# logged as reppo/target_out_of_support_frac.
_C.REPPO.V_MIN = -50.0
_C.REPPO.V_MAX = 150.0
_C.REPPO.NUM_BINS = 201
# Scale of the trainable hl_gauss(0) logit bias that starts the critic at Q = 0.
_C.REPPO.ZERO_INIT_SCALE = 40.9
# Per-node feature width of the critic transformer before the masked mean pool,
# and the hidden width of its value and prediction heads.
_C.REPPO.CRITIC_NODE_DIM = 64
_C.REPPO.CRITIC_HEAD_DIM = 256
_C.REPPO.AUX_LOSS_MULT = 1.0
# clipped | full | none
_C.REPPO.KL_MODE = "clipped"
_C.REPPO.KL_TARGET = 0.1
# mc (reference, MC_KL_SAMPLES draws) | exact (closed form)
_C.REPPO.KL_ESTIMATOR = "mc"
_C.REPPO.MC_KL_SAMPLES = 16
_C.REPPO.KL_START = 0.01
_C.REPPO.ENT_START = 0.01
# Entropy floor per sample is -ENT_TARGET_MULT * (number of valid action scalars).
_C.REPPO.ENT_TARGET_MULT = 0.5
_C.REPPO.UPDATE_ENTROPY_DUAL = True
_C.REPPO.UPDATE_KL_DUAL = True
# log-std is tanh-squashed into [LOG_STD_MIN, LOG_STD_MAX] so its gradient never vanishes;
# False falls back to a hard clamp.
_C.REPPO.LOG_STD_SQUASH = True
_C.REPPO.LOG_STD_MIN = -5.0
_C.REPPO.LOG_STD_MAX = 2.0
# Node and object observations are clipped to +-OBS_CLIP before the actor and critic; 0 disables.
_C.REPPO.OBS_CLIP = 10.0
_C.REPPO.LR_SCHEDULE = False




# How to handle mjstep exception
_C.EXIT_ON_MJ_STEP_EXCEPTION = False

_C.MIRROR_DATA_AUG = False

def dump_cfg(cfg_name=None):
    """Dumps the config to the output directory."""
    if not cfg_name:
        cfg_name = _C.CFG_DEST
    cfg_file = os.path.join(_C.OUT_DIR, cfg_name)
    with open(cfg_file, "w") as f:
        _C.dump(stream=f)


def load_cfg(out_dir, cfg_dest="config.yaml"):
    """Loads config from specified output directory."""
    cfg_file = os.path.join(out_dir, cfg_dest)
    _C.merge_from_file(cfg_file)


def get_default_cfg():
    return copy.deepcopy(cfg)

# robosuite helper function 
def get_list_cfg(cfg_):
    """TO convert the list of string to list of string"""
    if isinstance(cfg_, (list, tuple)):
        return list(cfg_)
    elif isinstance(cfg_, str):
        return [cfg_]
    elif cfg_ is None:
        return []
    else:
        print(f"Warning: {cfg_} is not a list or string")
        return []
