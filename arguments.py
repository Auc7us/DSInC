import argparse
import math
import torch


def get_args():
    parser = argparse.ArgumentParser(
        description='Multi-Agent-Semantic-Exploration')

    parser.add_argument('--seed', type=int, default=1,
                        help='random seed (default: 1)')
    parser.add_argument('--auto_gpu_config', type=int, default=0)
    parser.add_argument('--total_num_scenes', type=str, default="auto")
    parser.add_argument('--no_cuda', action='store_true', default=False,
                        help='disables CUDA training')
    parser.add_argument("--sim_gpu_id", type=int, default=0,
                        help="gpu id on which scenes are loaded")
    parser.add_argument("--sem_gpu_id", type=int, default=0,
                        help="""gpu id for semantic model,""")

    parser.add_argument('--use_sam', action='store_true', default=False,
                        help='use rednet or sam')
    parser.add_argument('--yolo', type=str, default='yolov10',
                        help='yolo type')
    parser.add_argument('--yolo_weights', type=str, default='detect/yolov10m',
                        help='yolo_weights path')
    parser.add_argument('--log_interval', type=int, default=10,
                        help="""log interval, one log per n updates
                                (default: 10) """)
    parser.add_argument('--save_interval', type=int, default=1,
                        help="""save interval""")
    parser.add_argument('-d', '--dump_location', type=str, default="./MCoCoNav_EXP/",
                        help='path to dump models and log (default: ./MCoCoNav_EXP/)')
    parser.add_argument('--exp_name', type=str, default="exp1",
                        help='experiment name (default: exp1)')
    parser.add_argument('--save_periodic', type=int, default=500000,
                        help='Model save frequency in number of updates')
    parser.add_argument('-v', '--visualize', type=int, default=0,
                        help="""1: Render the observation and
                                   the predicted semantic map,
                                2: Render the observation with semantic
                                   predictions and the predicted semantic map
                                (default: 0)""")
    parser.add_argument('--print_images', type=int, default=1,
                        help='1: save visualization as images')

    parser.add_argument('-efw', '--env_frame_width', type=int, default=640,
                        help='Frame width (default:640)')
    parser.add_argument('-efh', '--env_frame_height', type=int, default=480,
                        help='Frame height (default:480)')
    parser.add_argument('-fw', '--frame_width', type=int, default=160,
                        help='Frame width (default:160)')
    parser.add_argument('-fh', '--frame_height', type=int, default=120,
                        help='Frame height (default:120)')
    parser.add_argument('-el', '--max_episode_length', type=int, default=500,
                        help="""Maximum episode length""")
    parser.add_argument("--task_config", type=str,
                        default="tasks/multi_objectnav_hm3d_2agent.yaml",
                        help="path to config yaml containing task information")
    parser.add_argument("--split", type=str, default="train",
                        help="dataset split (train | val | val_mini) ")
    parser.add_argument('--camera_height', type=float, default=0.88,
                        help="agent camera height in metres (default:0.88)")
    parser.add_argument('--hfov', type=float, default=79.0,
                        help="horizontal field of view in degrees (default:79)")
    parser.add_argument('--pointnav_depth_hw', type=int, nargs=2, default=[224, 224],
                        metavar=('H', 'W'),
                        help="depth resolution fed to the PointNav net (default: 224 224)")
    parser.add_argument('--turn_angle', type=float, default=30,
                        help="Agent turn angle in degrees")
    parser.add_argument('--init_angle', type=float, default=0,
                        help="Agent init angle in degrees")
    parser.add_argument('--min_depth', type=float, default=0.5,
                        help="Minimum depth for depth sensor in meters")
    parser.add_argument('--max_depth', type=float, default=5.0,
                        help="Maximum depth for depth sensor in meters")
    parser.add_argument('--success_dist', type=float, default=1.0,
                        help="success distance threshold in meters")
    parser.add_argument('--goal_distance_axes', type=str, default='xy', choices=['xy', 'xz'],
                        help="axes of Habitat [x, y_up, z] positions used for habitat_success goal distance. "
                             "'xy' = legacy (x + height, ignores z); 'xz' = ground plane (intended)")
    parser.add_argument('--floor_thr', type=int, default=50,
                        help="floor threshold in cm")
    parser.add_argument('--min_d', type=float, default=1.5,
                        help="min distance to goal during training in meters")
    parser.add_argument('--max_d', type=float, default=100.0,
                        help="max distance to goal during training in meters")

    parser.add_argument('--agent', type=str, default="sem_exp")
    parser.add_argument('--num_global_steps', type=int, default=20,
                        help='number of forward steps in A2C (default: 5)')
    parser.add_argument('--num_local_steps', type=int, default=25,
                        help="""Number of steps the local policy
                                between each global step""")
    parser.add_argument('--num_sem_categories', type=int, default=16)
    parser.add_argument('--sem_pred_prob_thr', type=float, default=0.9,
                        help="Semantic prediction confidence threshold")

    parser.add_argument('--global_downscaling', type=int, default=1)
    parser.add_argument('--vision_range', type=int, default=100)
    parser.add_argument('--map_resolution', type=int, default=5)
    parser.add_argument('--du_scale', type=int, default=1)
    parser.add_argument('--map_size_cm', type=int, default=2400)
    parser.add_argument('--cat_pred_threshold', type=float, default=5.0)
    parser.add_argument('--map_pred_threshold', type=float, default=1.0)
    parser.add_argument('--exp_pred_threshold', type=float, default=1.0)
    parser.add_argument('--collision_threshold', type=float, default=0.10)

    parser.add_argument('--use_gtsem', type=int, default=0)
    parser.add_argument('--num_agents', type=int, default=2)
    parser.add_argument('--train_se_f', type=int, default=0)
    parser.add_argument('--load_se_edge', type=str, default="0",
                        help="""model path to load,
                                0 to not reload (default: 0)""")
    
    parser.add_argument('--boundary_coeff', type=int, default=4)
    parser.add_argument('--text_threshold', type=float, default=0.55)
    parser.add_argument('--prompt_type', type=str, default="scoring", 
                        choices=['deterministic', 'scoring'])
    parser.add_argument('--tag_freq', type=int, default=0)
    parser.add_argument('--random_sample', action='store_true', default=False)
    parser.add_argument('--episode_manifest', type=str, default="",
                        help='optional JSON manifest of exact (scene_id, episode_id) pairs to evaluate before sharding')
    parser.add_argument('--num_shards', type=int, default=1,
                        help='number of disjoint episode shards to split eval into')
    parser.add_argument('--shard_index', type=int, default=0,
                        help='0-based shard index for this eval process')
    parser.add_argument('--resume_episode_index', type=int, default=1,
                        help='1-based local episode index within the post-manifest, post-shard episode list to resume from')
    parser.add_argument('--comm_same_start_post_init_steps', type=int, default=15,
                        help='completed policy steps after initialization before same-start feature exchange is enabled')
    parser.add_argument('--comm_fuse_window', type=int, default=8,
                        help='observations per window (legacy schedule counts only accepted fusion observations)')
    parser.add_argument('--comm_schedule', choices=['legacy', 'fixed'], default='legacy',
                        help='legacy reproduces prior runs; fixed follows Algorithm 1 observation windows')
    parser.add_argument(
        '--comm_fusion_mode',
        choices=['legacy', 'cosine', 'mean', 'latest'],
        default='legacy',
        help=(
            'temporal packet aggregation: cosine is gated fusion, mean averages '
            'the window, and latest sends the final frame without fusion'
        ),
    )
    parser.add_argument('--comm_descriptor', choices=['blip2', 'eigenplaces'], default='blip2',
                        help='per-frame image descriptor shared/matched between agents '
                             '(blip2 = BLIP-2 image features; eigenplaces = EigenPlaces ResNet50-512 VPR '
                             'descriptor). The value map always uses the BLIP-2 text score.')
    parser.add_argument('--comm_fusion_mu', type=float, default=None,
                        help='cosine gate center, calibrated offline')
    parser.add_argument('--comm_fusion_beta', type=float, default=None,
                        help='cosine gate temperature beta_g, distinct from comm_novelty_beta')
    parser.add_argument('--no_comm', action='store_true', default=False,
                        help='disable all inter-robot communication: no descriptor delivery (100%% packet drop), '
                             'no frontier coordination / novelty gate, no same-start frontier handoff')
    parser.add_argument('--comm_found_only', choices=['on', 'off'], default='off',
                        help='ablation: deliver only category-only found-messages; no descriptors, intents, '
                             'status or views reach peers')
    parser.add_argument('--comm_packet_drop_prob', type=float, default=0.0,
                        help='independent probability of dropping each outgoing communication packet')
    parser.add_argument('--comm_redundancy_patience', type=int, default=5,
                        help='legacy suppression patience; fixed mode rejects peer-redundant sends immediately')
    parser.add_argument('--shadow_match_log', choices=['on', 'off'], default='off',
                        help='offline-only calibration log: per-step descriptor cosines '
                             '(Q-Former, ViT) vs true frontier distance; needs --gps_origin episode')
    parser.add_argument('--comm_embedding_log_dir', default='',
                        help='optional directory for raw embedding windows used in offline fusion analysis')
    parser.add_argument('--spawn_max_separation_m', type=float, default=2.0,
                        help='cap agent 2 within this many geodesic metres of agent 1; 0 keeps the '
                             'minimum-separation spawn (>=7m with relaxation tiers)')
    parser.add_argument('--spawn_min_separation_m', type=float, default=0.0,
                        help='>0: spawn agent 2 anywhere on agent 1\'s floor at a geodesic distance in '
                             '[min, spawn_max_separation_m] (robots enter from different places)')
    parser.add_argument('--comm_frontier_coordination', choices=['on', 'off', 'appearance'], default='on',
                        help="on: exchange frontier coordinates through a shared claim board (needs a shared "
                             "frame); appearance: exchange only the BLIP-2 Q-Former descriptor of the view "
                             "toward each robot's chosen frontier and yield on a descriptor match, no positions; "
                             "off: no frontier coordination")
    parser.add_argument('--comm_intent_threshold', type=float, default=0.85,
                        help='appearance mode: Q-Former cosine at which a peer intent and one of our '
                             'frontier views count as the same place')
    parser.add_argument('--comm_gate_threshold', type=float, default=None,
                        help='appearance novelty gate: cosine below which the robot counts as split '
                             'from its peers (default: --comm_intent_threshold)')
    parser.add_argument('--comm_coord_descriptor', choices=['q', 'q_pooled', 'vit_cls', 'vit_mean'],
                        default='q', help='descriptor for appearance intents; vit_* need a BLIP-2 '
                                          'server started with DSINC_ITM_EXTRA_VIT=1')
    parser.add_argument('--comm_match_mode', choices=['absolute', 'relative'], default='absolute',
                        help='appearance yield match: absolute cosine >= --comm_intent_threshold, or '
                             'relative = the most peer-like of the top candidates by --comm_match_margin')
    parser.add_argument('--comm_match_margin', type=float, default=0.1)
    parser.add_argument('--max_shard_episodes', type=int, default=0,
                        help='if > 0, run only the first N episodes of the shard (fast A/B subsets)')
    parser.add_argument('--comm_stop_veto', choices=['off', 'shadow', 'on'], default='off',
                        help='peer stop veto: before stopping, compare the best detection view with the '
                             "peer's views; veto when a near-identical peer view had no target detection. "
                             'shadow = log the decision only')
    parser.add_argument('--comm_veto_tau', type=float, default=0.9,
                        help='min cosine to a peer no-detection view for a veto')
    parser.add_argument('--comm_veto_margin', type=float, default=0.0,
                        help='required gap between the no-detection and detection peer matches')
    parser.add_argument('--comm_veto_strong_conf', type=float, default=1.01,
                        help='never veto when own max detection confidence is at least this')
    parser.add_argument('--stop_min_frames', type=int, default=0,
                        help='evidence gate (comm and no-comm): a STOP needs this many detection frames, '
                             'else the robot turns in place up to --stop_verify_steps, then releases the candidate; 0=off')
    parser.add_argument('--stop_verify_steps', type=int, default=12)
    parser.add_argument('--comm_corroborate_pos', type=float, default=2.0,
                        help='comms only: a peer view with a detection at cosine >= this satisfies the evidence gate')
    parser.add_argument('--comm_stop_arb_margin', type=int, default=0,
                        help='comms only: hold a STOP while the teammate approaches a candidate with >= this many '
                             'more detection frames (needs --comm_stop_veto on/shadow for the exchange); 0=off')
    parser.add_argument('--comm_stop_arb_steps', type=int, default=20)
    parser.add_argument('--mo_targets', type=int, default=0,
                        help='multi-object ObjectNav: targets per episode (dataset target + K-1 other '
                             'categories in the scene, all reachable on the start floor); 0=single-target')
    parser.add_argument('--mo_order', choices=['same', 'split'], default='split',
                        help='multi-object: robots walk the target list in the same order, or robot 2 in reverse')
    parser.add_argument('--mo_success_dist', type=float, default=1.0,
                        help='multi-object: a declaration within this geodesic distance of a target view point finds it')
    parser.add_argument('--mo_claim_frames', type=int, default=0,
                        help='multi-object, comms only in effect: after this many frames with a detection of a '
                             'remaining target, broadcast a claim (category only) and the teammate drops it; 0=off')
    parser.add_argument('--mo_keep_if_seen', choices=['on', 'off'], default='off',
                        help='multi-object, comms: ignore a teammate found/claim message for a target this robot '
                             'has its own sighting of; withdrawn claims (candidate rejected) are re-taken')
    parser.add_argument('--mo_on_msg', choices=['drop', 'defer'], default='drop',
                        help='multi-object, comms: on a teammate found/claim message, drop the target, or defer it '
                             '(move it behind this robot\'s other remaining targets and still search it later)')
    parser.add_argument('--mo_defer_own_sight', choices=['on', 'off'], default='off',
                        help='multi-object, defer mode: a deferred target this robot has itself seen ranks as '
                             'fresh again (own sighting outweighs a teammate\'s unverified message)')
    parser.add_argument('--mo_msg_oracle', choices=['on', 'off'], default='off',
                        help='ANALYSIS ONLY (uses the evaluator label): broadcast a found message only for '
                             'declarations within the success distance, i.e. comm with perfectly precise messages')
    parser.add_argument('--frontier_select', choices=['value', 'utility'], default='value',
                        help='utility: every decision takes the frontier with the best value + coverage - travel '
                             '(the oracle arm\'s rule; own explored area only unless comm adds more)')
    parser.add_argument('--comm_peer_seen', choices=['on', 'off'], default='off',
                        help='penalize frontiers whose own view matches a peer-broadcast place descriptor')
    parser.add_argument('--comm_peer_seen_threshold', type=float, default=0.80)
    parser.add_argument('--comm_peer_seen_beta', type=float, default=0.02)
    parser.add_argument('--comm_peer_seen_weight', type=float, default=1.0)
    parser.add_argument('--det_non_coco_threshold', type=float, default=0.3,
                        help='confidence threshold for the open-vocab detector (GROUNDING_DINO_PORT server)')
    parser.add_argument('--det_coco_threshold', type=float, default=0.65,
                        help='confidence threshold for YOLOv7 on COCO targets')
    parser.add_argument('--det_coco_route', choices=['yolo', 'open_vocab'], default='yolo',
                        help='open_vocab: send COCO targets to the open-vocab detector too (no YOLOv7)')
    parser.add_argument('--gt_perception', choices=['on', 'off'], default='off',
                        help='ANALYSIS ONLY (privileged): replace the object detector and Mobile SAM '
                             'with the simulator semantic frame (perfect detection of every visible '
                             'instance of the searched categories), as MCoCoNav GT-Seg')
    parser.add_argument('--gt_min_px', type=int, default=100,
                        help='--gt_perception: minimum visible pixels for an instance to count as detected')
    parser.add_argument('--oracle_shared_explored', choices=['on', 'off'], default='off',
                        help='ANALYSIS ONLY (privileged): each robot sees the union of its peers\' explored '
                             'areas (shared frame) and always picks the frontier with the best utility, so '
                             'frontiers in ground a teammate already covered lose their coverage gain. '
                             'Dispersion ceiling; needs --comm_frontier_coordination on')
    parser.add_argument('--oracle_map_merge', choices=['on', 'off'], default='off',
                        help='ANALYSIS ONLY (privileged): map stitching with ground-truth poses: every step '
                             'all robots get the union of their obstacle and explored maps and share one '
                             'object-detection store (value maps stay per robot); needs --gps_origin episode')
    parser.add_argument('--m3_episodes', default='',
                        help='HM3D-M3 episode file (.json.gz): run its episodes (start poses, goal sets, '
                             'reach points) on the carrier dataset written by utils/m3.py; needs --mo_targets>0')
    parser.add_argument('--m3_pursue', default='ON,TN',
                        help='HM3D-M3 goal modalities the robots search for (category name); others count as missed')
    parser.add_argument('--m3_path_budget', choices=['on', 'off'], default='on',
                        help='HM3D-M3: a robot stops once its path length reaches the episode budget_geo')
    parser.add_argument('--mo_switch_on_sight', choices=['on', 'off'], default='off',
                        help='multi-object: when the current target is unseen but another remaining target has '
                             'been seen, switch to the seen one (single-robot rule)')
    parser.add_argument('--comm_veto_max', type=int, default=2, help='max vetoes per robot per episode')
    parser.add_argument('--traj_log', choices=['on', 'off'], default='off',
                        help='offline analysis: per-step world x/z, yaw, mode, frontier target and '
                             'geodesic distance to goal for every robot (traj.csv, goals.jsonl)')
    parser.add_argument('--shard_episode_start', type=int, default=0,
                        help='skip the first N episodes of the shard (after --max_shard_episodes), so one '
                             'shard can run as disjoint halves in separate processes')
    parser.add_argument('--comm_intent_ttl', type=int, default=5,
                        help='appearance mode: steps a received peer intent stays active')
    parser.add_argument('--comm_candidate_hold', choices=['on', 'off'], default='off',
                        help='on a fallback (stall/overshoot) STOP, park at the candidate for '
                             '--comm_hold_steps while teammates keep searching; at most one robot '
                             'holds (the strongest candidate), weaker ones drop theirs and explore')
    parser.add_argument('--comm_hold_steps', type=int, default=30,
                        help='fixed length of a candidate hold, independent of team size')
    parser.add_argument('--gps_origin', choices=['per_agent', 'episode'], default=None,
                        help="per_agent: each robot's GPS/compass is relative to its own spawn pose; "
                             "episode: all robots share robot 1's start frame (leaks relative pose). "
                             "Default: episode for --comm_frontier_coordination on, per_agent otherwise")
    parser.add_argument('--comm_frontier_conflict_radius', type=float, default=2.0,
                        help='metres within which two frontiers are treated as covering the same region')
    parser.add_argument('--comm_frontier_cost_weight', type=float, default=0.1,
                        help='frontier utility penalty per metre of travel cost')
    parser.add_argument('--comm_frontier_coverage_weight', type=float, default=0.5,
                        help='weight on expected new coverage relative to target evidence in frontier utility')
    parser.add_argument('--comm_frontier_claim_ttl', type=int, default=5,
                        help='steps a robot\'s published frontier claim stays visible to peers')
    parser.add_argument('--comm_novelty_gate', choices=['on', 'off'], default='on',
                        help='hold peer novelty suppression until independent exploration is demonstrated')
    parser.add_argument('--comm_independence_progress_m', type=float, default=1.5,
                        help='metres of progress toward a distinct frontier assignment before suppression activates')
    parser.add_argument('--comm_independence_views', type=int, default=5,
                        help='observations that revealed new area under a distinct assignment before suppression activates')
    parser.add_argument('--log_grid_overlap', action='store_true',
                        help='log world-aligned two-robot explored-grid overlap every observation step')
    parser.add_argument('--grid_overlap_cell_size', type=float, default=0.1,
                        help='shared world X/Z grid resolution in meters for overlap logging')
    parser.add_argument('--comm_novelty_threshold', type=float, default=0.85,
                        help='peer-feature cosine similarity threshold above which a view is treated as non-novel')
    parser.add_argument('--comm_novelty_beta', type=float, default=0.003,
                        help='sigmoid sharpness for peer-feature novelty suppression')
    
    parser.add_argument('--tsdf_grid_size', type=float, default=0.1)
    parser.add_argument('--margin_w_ratio', type=float, default=0.25)
    parser.add_argument('--margin_h_ratio', type=float, default=0.6)

    parser.add_argument('--init_clearance', type=float, default=0.5)
    parser.add_argument('--max_step_room_size_ratio', type=int, default=3)
    parser.add_argument('--black_pixel_ratio', type=float, default=0.5)
    parser.add_argument('--min_random_init_steps', type=int, default=2)

    parser.add_argument('--base_url', type=str, default="http://127.0.0.1:31511")
    parser.add_argument('--hf_token', type=bool, default=None)
    parser.add_argument('--save_obs', type=bool, default=True)
    parser.add_argument('--save_freq', type=int, default=10)

    parser.add_argument('--use_active', type=bool, default=True)
    parser.add_argument('--use_lsv', type=bool, default=True)
    parser.add_argument('--use_gsv', type=bool, default=True)
    parser.add_argument('--gsv_T', type=float, default=0.5)
    parser.add_argument('--gsv_F', type=float, default=3.0)
    

    parser.add_argument("--cluster_threshold", type=float, default=1.0, help="Cluster threshold.")
    parser.add_argument("--num_prompt_points", type=int, default=3, help="Number of prompt points.")
    parser.add_argument("--num_max_unoccupied", type=int, default=300, help="Maximum number of unoccupied points.")
    parser.add_argument("--min_points_for_clustering", type=int, default=3, help="Minimum points for clustering.")
    parser.add_argument("--point_min_dist", type=int, default=2, help="Minimum distance between points.")
    parser.add_argument("--point_max_dist", type=int, default=10, help="Maximum distance between points.")
    parser.add_argument("--cam_offset", type=float, default=0.6, help="Camera offset.")
    parser.add_argument("--min_num_prompt_points", type=int, default=1, help="Minimum number of prompt points.")
    parser.add_argument("--circle_radius", type=int, default=18, help="Circle radius for visualization.")

    parser.add_argument("--dist_T", type=int, default=10)
    parser.add_argument("--unexplored_T", type=float, default=0.2)
    parser.add_argument("--unoccupied_T", type=float, default=2.0)
    parser.add_argument("--val_T", type=float, default=0.5)
    parser.add_argument("--val_dir_T", type=float, default=0.5)
    parser.add_argument("--max_val_check_frontier", type=int, default=3)
    parser.add_argument("--smooth_sigma", type=int, default=5)
    parser.add_argument("--eps_planner", type=int, default=1)
    parser.add_argument("--min_dist_from_cur", type=float, default=0.5)
    parser.add_argument("--max_dist_from_cur", type=float, default=3.0)
    parser.add_argument("--frontier_spacing", type=float, default=1.5)
    parser.add_argument("--frontier_min_neighbors", type=int, default=3)
    parser.add_argument("--frontier_max_neighbors", type=int, default=4)
    parser.add_argument("--max_unexplored_check_frontier", type=int, default=3)
    parser.add_argument("--max_unoccupied_check_frontier", type=int, default=1)

                                
    parser.add_argument('--lr', type=float, default=2.5e-5,
                        help='learning rate (default: 2.5e-5)')
    parser.add_argument('--global_hidden_size', type=int, default=256,
                        help='global_hidden_size')
    parser.add_argument('--eps', type=float, default=1e-5,
                        help='RL Optimizer epsilon (default: 1e-5)')
    parser.add_argument('--alpha', type=float, default=0.99,
                        help='RL Optimizer alpha (default: 0.99)')
    parser.add_argument('--gamma', type=float, default=0.99,
                        help='discount factor for rewards (default: 0.99)')
    parser.add_argument('--use_gae', action='store_true', default=False,
                        help='use generalized advantage estimation')
    parser.add_argument('--tau', type=float, default=0.95,
                        help='gae parameter (default: 0.95)')
    parser.add_argument('--entropy_coef', type=float, default=0.001,
                        help='entropy term coefficient (default: 0.01)')
    parser.add_argument('--value_loss_coef', type=float, default=0.5,
                        help='value loss coefficient (default: 0.5)')
    parser.add_argument('--max_grad_norm', type=float, default=0.5,
                        help='max norm of gradients (default: 0.5)')
    parser.add_argument('--ppo_epoch', type=int, default=4,
                        help='number of ppo epochs (default: 4)')
    parser.add_argument('--num_mini_batch', type=str, default=2,
                        help='number of batches for ppo (default: 32)')
    parser.add_argument('--clip_param', type=float, default=0.2,
                        help='ppo clip parameter (default: 0.2)')
    parser.add_argument('--use_recurrent_global', type=int, default=0,
                        help='use a recurrent global policy')
    parser.add_argument('--reward_coeff', type=float, default=0.1,
                        help="Object goal reward coefficient")
    parser.add_argument('--intrinsic_rew_coeff', type=float, default=0.05,
                        help="intrinsic exploration reward coefficient")

    parser.add_argument('--load', type=str, default="0",
                    help="""model path to load,
                            0 to not reload (default: 0)""")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error('seed must be in [0, 2**32)')
    if not math.isfinite(args.grid_overlap_cell_size) or args.grid_overlap_cell_size <= 0:
        parser.error('grid overlap cell size must be positive and finite')
    if args.comm_fuse_window < 1 or args.comm_redundancy_patience < 1:
        parser.error('communication window and redundancy patience must be positive')
    if args.gps_origin is None:
        args.gps_origin = 'episode' if args.comm_frontier_coordination == 'on' else 'per_agent'
    if args.gps_origin == 'per_agent' and args.comm_frontier_coordination == 'on' and not args.no_comm:
        parser.error('--comm_frontier_coordination on compares frontier coordinates and needs '
                     '--gps_origin episode; use appearance for per-agent frames')
    if args.comm_found_only == 'on' and args.no_comm:
        parser.error('--comm_found_only needs comm (it ablates descriptors, not found-messages)')
    if args.oracle_map_merge == 'on' and (args.no_comm or args.gps_origin != 'episode'):
        parser.error('--oracle_map_merge needs comm and --gps_origin episode')
    if args.oracle_shared_explored == 'on' and (args.no_comm or args.comm_frontier_coordination != 'on'):
        parser.error('--oracle_shared_explored needs comm and --comm_frontier_coordination on')
    if not -1.0 <= args.comm_intent_threshold <= 1.0:
        parser.error('intent threshold is a cosine and must be in [-1, 1]')
    if args.comm_hold_steps < 1:
        parser.error('hold length must be positive')
    if args.comm_intent_ttl < 1:
        parser.error('intent TTL must be positive')
    if args.comm_same_start_post_init_steps < 0:
        parser.error('same-start post-initialization communication delay must be nonnegative')
    if not math.isfinite(args.spawn_max_separation_m) or args.spawn_max_separation_m <= 0:
        parser.error('spawn separation cap must be positive and finite')
    if not math.isfinite(args.comm_frontier_conflict_radius) or args.comm_frontier_conflict_radius <= 0:
        parser.error('frontier conflict radius must be positive and finite')
    if not math.isfinite(args.comm_frontier_cost_weight) or args.comm_frontier_cost_weight < 0:
        parser.error('frontier cost weight must be nonnegative and finite')
    if not math.isfinite(args.comm_frontier_coverage_weight) or args.comm_frontier_coverage_weight < 0:
        parser.error('frontier coverage weight must be nonnegative and finite')
    if args.comm_frontier_claim_ttl < 1:
        parser.error('frontier claim TTL must be positive')
    if not math.isfinite(args.comm_independence_progress_m) or args.comm_independence_progress_m < 0:
        parser.error('independence progress threshold must be nonnegative and finite')
    if args.comm_independence_views < 0:
        parser.error('independence view count must be nonnegative')
    if args.comm_fusion_mode == 'cosine' and (
        args.comm_fusion_mu is None or args.comm_fusion_beta is None
        or not math.isfinite(args.comm_fusion_mu) or not math.isfinite(args.comm_fusion_beta)
        or args.comm_fusion_beta <= 0
    ):
        parser.error('cosine fusion requires finite --comm_fusion_mu and positive --comm_fusion_beta')
    if args.comm_fusion_mode in ('mean', 'latest') and args.comm_schedule != 'fixed':
        parser.error('mean and latest communication aggregation require --comm_schedule fixed')
    if (
        not math.isfinite(args.comm_packet_drop_prob)
        or not 0.0 <= args.comm_packet_drop_prob <= 1.0
    ):
        parser.error('communication packet drop probability must be in [0, 1]')

    args.cuda = not args.no_cuda and torch.cuda.is_available()

    return args
