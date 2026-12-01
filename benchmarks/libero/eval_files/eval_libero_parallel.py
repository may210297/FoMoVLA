"""Parallel evaluation driver for LIBERO.

Extends eval_libero.py with a task_list mode: a single client process handles
multiple (suite, task_id) pairs sequentially, sharing one ModelClient and
benchmark dict. Used by auto_eval_task_parallel.sh for per-GPU server-client
pairs where each GPU sequentially processes its assigned subset of the 40
LIBERO tasks.
"""

import dataclasses
import json
import logging
import math
import os
import pathlib
import time
from typing import Optional

import imageio
import numpy as np
import tqdm
import tyro
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

os.environ["TOKENIZERS_PARALLELISM"] = "false"
from benchmarks.libero.eval_files.model2libero_interface import ModelClient

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256  # resolution used to render training data

LIBERO_MAX_STEPS = {
    "libero_spatial": 220,  # longest training demo has 193 steps
    "libero_object": 280,  # longest training demo has 254 steps
    "libero_goal": 300,  # longest training demo has 270 steps
    "libero_10": 520,  # longest training demo has 505 steps
    "libero_90": 400,  # longest training demo has 373 steps
}


def _binarize_gripper_open(open_val: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(open_val, dtype=np.float32).reshape(-1)
    v = float(arr[0])
    bin_val = 1.0 - 2.0 * (v > 0.5)
    return np.asarray([bin_val], dtype=np.float32)


@dataclasses.dataclass
class Args:
    pretrained_path: str
    host: str = "127.0.0.1"
    port: int = 10093
    resize_size = [224, 224]

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = (
        "libero_goal"  # Task suite. Options: libero_spatial, libero_object, libero_goal, libero_10, libero_90
    )
    task_id: Optional[int] = None  # If set, only evaluate this specific task (None = all tasks)
    # Multi-task mode: "libero_10:0,libero_goal:2,libero_object:4". Overrides task_suite_name/task_id.
    task_list: Optional[str] = None
    num_steps_wait: int = 10  # Number of steps to wait for objects to stabilize in sim
    num_trials_per_task: int = 50  # Number of rollouts per task

    #################################################################################################################
    # Utils
    #################################################################################################################
    video_out_path: str = "experiments/libero/logs"  # Path to save videos (single-task mode)
    # Roots for multi-task mode. When provided together with task_list, each task writes to
    #   {video_out_root}/{suite}/task{tid}/{folder_name}/
    #   {log_root}/{suite}/task{tid}/{folder_name}.log
    video_out_root: Optional[str] = None
    log_root: Optional[str] = None

    seed: int = 7  # Random Seed (for reproducibility)



    post_process_action: bool = True

    job_name: str = "test"


def _derive_folder_name(pretrained_path: str) -> str:
    """Match eval_libero_parall.sh convention: last-3-segments joined by '_'."""
    parts = pretrained_path.rstrip("/").split("/")
    if len(parts) >= 3:
        return f"{parts[-3]}_{parts[-2]}_{parts[-1]}"
    return pathlib.Path(pretrained_path).stem or "ckpt"


def _parse_task_list(task_list_str: str) -> list[tuple[str, int]]:
    jobs: list[tuple[str, int]] = []
    for item in task_list_str.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Bad task_list item {item!r}; expected 'suite:tid'")
        suite, tid_str = item.split(":", 1)
        jobs.append((suite.strip(), int(tid_str)))
    return jobs


def _switch_file_log_handler(log_file: pathlib.Path) -> logging.FileHandler:
    """Route root-logger file output to log_file, removing previously added FileHandlers."""
    root = logging.getLogger()
    for h in list(root.handlers):
        if isinstance(h, logging.FileHandler):
            root.removeHandler(h)
            h.close()
    log_file.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_file, mode="w")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s"))
    root.addHandler(fh)
    root.setLevel(logging.INFO)
    return fh


def eval_libero(args: Args) -> None:
    logging.info(f"Arguments: {json.dumps(dataclasses.asdict(args), indent=4)}")

    # Set random seed
    np.random.seed(args.seed)

    # Build job list (suite, task_id). task_list takes precedence.
    benchmark_dict = benchmark.get_benchmark_dict()
    suite_cache: dict[str, object] = {}

    def get_suite(name: str):
        if name not in suite_cache:
            suite_cache[name] = benchmark_dict[name]()
        return suite_cache[name]

    jobs: list[tuple[str, int]] = []
    multi_task_mode = args.task_list is not None and args.task_list.strip() != ""
    if multi_task_mode:
        parsed = _parse_task_list(args.task_list)
        for suite_name, tid in parsed:
            suite = get_suite(suite_name)
            if tid < 0 or tid >= suite.n_tasks:
                raise ValueError(f"task_id {tid} out of range [0, {suite.n_tasks}) for suite {suite_name}")
            jobs.append((suite_name, tid))
        logging.info(f"Multi-task mode: {len(jobs)} tasks -> {jobs}")
    else:
        suite = get_suite(args.task_suite_name)
        if args.task_id is not None:
            if args.task_id < 0 or args.task_id >= suite.n_tasks:
                raise ValueError(f"task_id {args.task_id} out of range [0, {suite.n_tasks})")
            jobs = [(args.task_suite_name, args.task_id)]
            logging.info(f"Task suite: {args.task_suite_name} (single task: {args.task_id}/{suite.n_tasks})")
        else:
            jobs = [(args.task_suite_name, tid) for tid in range(suite.n_tasks)]
            logging.info(f"Task suite: {args.task_suite_name} ({suite.n_tasks} tasks)")

    folder_name = _derive_folder_name(args.pretrained_path) if args.pretrained_path else "ckpt"

    # Shared client
    client_model = ModelClient(
        policy_ckpt_path=args.pretrained_path,  # to get unnormalization stats
        host=args.host,
        port=args.port,
        image_size=args.resize_size,
    )

    for suite_name, task_id in jobs:
        # Per-task video path
        if multi_task_mode and args.video_out_root:
            task_video_out = str(
                pathlib.Path(args.video_out_root) / suite_name / f"task{task_id}" / folder_name
            )
        else:
            task_video_out = args.video_out_path
        pathlib.Path(task_video_out).mkdir(parents=True, exist_ok=True)

        # Per-task log file (multi-task mode only)
        fh = None
        if multi_task_mode and args.log_root:
            log_file = pathlib.Path(args.log_root) / suite_name / f"task{task_id}" / f"{folder_name}.log"
            fh = _switch_file_log_handler(log_file)
            logging.info(f"Logging to {log_file}")

        try:
            _run_one_task(
                args=args,
                task_suite_name=suite_name,
                task_id=task_id,
                task_suite=get_suite(suite_name),
                client_model=client_model,
                video_out_path=task_video_out,
            )
        finally:
            if fh is not None:
                logging.getLogger().removeHandler(fh)
                fh.close()


def _run_one_task(
    args: Args,
    task_suite_name: str,
    task_id: int,
    task_suite,
    client_model: "ModelClient",
    video_out_path: str,
) -> None:
    if task_suite_name not in LIBERO_MAX_STEPS:
        raise ValueError(f"Unknown task suite: {task_suite_name}")
    max_steps = LIBERO_MAX_STEPS[task_suite_name]

    logging.info(f"=== Starting task {task_suite_name}:{task_id} (max_steps={max_steps}) ===")

    # Start evaluation
    total_episodes, total_successes = 0, 0

    # Get task
    task = task_suite.get_task(task_id)

    # Get default LIBERO initial states
    initial_states = task_suite.get_task_init_states(task_id)

    # Initialize LIBERO environment and task description
    env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)

    # Start episodes
    task_episodes, task_successes = 0, 0
    for episode_idx in tqdm.tqdm(range(args.num_trials_per_task)):
        logging.info(f"\nTask: {task_description}")

        # Reset environment
        client_model.reset(task_description=task_description)  # Reset the client connection
        env.reset()

        # Set initial states
        obs = env.set_init_state(initial_states[episode_idx])

        # Setup
        t = 0
        replay_images = []
        full_actions = []

        logging.info(f"Starting episode {task_episodes + 1}...")
        step = 0

        while t < max_steps + args.num_steps_wait:
            # IMPORTANT: Do nothing for the first few timesteps because the simulator drops objects
            # and we need to wait for them to fall
            if t < args.num_steps_wait:
                obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                t += 1
                continue

            # IMPORTANT: rotate 180 degrees to match train preprocessing
            img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
            wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])

            # Save preprocessed image for replay video
            replay_images.append(img)

            state = np.concatenate(
                (
                    obs["robot0_eef_pos"],
                    _quat2axisangle(obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                )
            )

            observation = {  #
                "observation.primary": np.expand_dims(img, axis=0),  # (H, W, C), dtype=unit8, range(0-255)
                "observation.wrist_image": np.expand_dims(wrist_img, axis=0),  # (H, W, C)
                "observation.state": np.expand_dims(state, axis=0),
                "instruction": [str(task_description)],
            }

            # align key with model API --> two images provided here --> check training
            example_dict = {
                "image": [observation["observation.primary"][0], observation["observation.wrist_image"][0]],
                "lang": observation["instruction"][0],
            }

            start_time = time.time()

            response = client_model.step(example=example_dict, step=step)

            end_time = time.time()
            # print(f"time: {end_time - start_time}")

            # #
            raw_action = response["raw_action"]

            world_vector_delta = np.asarray(raw_action.get("world_vector"), dtype=np.float32).reshape(-1)
            rotation_delta = np.asarray(raw_action.get("rotation_delta"), dtype=np.float32).reshape(-1)
            open_gripper = np.asarray(raw_action.get("open_gripper"), dtype=np.float32).reshape(-1)
            gripper = _binarize_gripper_open(open_gripper)

            if not (world_vector_delta.size == 3 and rotation_delta.size == 3 and open_gripper.size == 1):
                logging.warning(
                    f"Unexpected action sizes: "
                    f"wv={world_vector_delta.shape}, rot={rotation_delta.shape}, grip={gripper.shape}. "
                    f"Falling back to LIBERO_DUMMY_ACTION."
                )
                raise ValueError(
                    f"Invalid action sizes: world_vector={world_vector_delta.shape}, "
                    f"rotation_delta={rotation_delta.shape}, gripper={gripper.shape}"
                )
            else:
                delta_action = np.concatenate([world_vector_delta, rotation_delta, gripper], axis=0)

            full_actions.append(delta_action)

            # see ../robosuite/controllers/controller_factory.py
            obs, reward, done, info = env.step(delta_action.tolist())
            if done:
                task_successes += 1
                total_successes += 1
                break
            t += 1
            step += 1

        task_episodes += 1
        total_episodes += 1

        # Save a replay video of the episode
        suffix = "success" if done else "failure"
        task_segment = task_description.replace(" ", "_")
        imageio.mimwrite(
            pathlib.Path(video_out_path) / f"rollout_{task_segment}_episode{episode_idx}_{suffix}.mp4",
            [np.asarray(x) for x in replay_images],
            fps=10,
        )

        full_actions = np.stack(full_actions)

        # Log current results
        logging.info(f"Success: {done}")
        logging.info(f"# episodes completed so far: {total_episodes}")
        logging.info(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)")

    # Log final results
    logging.info(f"Current task success rate: {float(task_successes) / float(task_episodes)}")
    logging.info(f"Current total success rate: {float(total_successes) / float(total_episodes)}")

    logging.info(f"Total success rate: {float(total_successes) / float(total_episodes)}")
    logging.info(f"Total episodes: {total_episodes}")


def _get_libero_env(task, resolution, seed):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {
        "bddl_file_name": task_bddl_file,
        "camera_heights": resolution,
        "camera_widths": resolution,
    }
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description


def _quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def start_debugpy_once():
    import debugpy

    if getattr(start_debugpy_once, "_started", False):
        return
    debugpy.listen(("0.0.0.0", 10092))
    print("🔍 Waiting for VSCode attach on 0.0.0.0:10092 ...")
    debugpy.wait_for_client()
    start_debugpy_once._started = True


if __name__ == "__main__":
    if os.getenv("DEBUG", False):
        start_debugpy_once()
    tyro.cli(eval_libero)
