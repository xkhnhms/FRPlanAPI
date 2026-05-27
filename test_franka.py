#!/usr/bin/env python3

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR.parent))

import numpy as np

from FRPlanAPI.core.common.status import ok
from FRPlanAPI.core.math.distance import position_distance, rotation_distance_transform
from FRPlanAPI.core.planning.motion_plan import MotionPlanOptions, MotionPlanResult
from FRPlanAPI.trajectory.joint_path_utils import max_consecutive_joint_step
from FRPlanAPI.trajectory.toppra_backend import toppra_available, toppra_import_error
from FRPlanAPI.utils.motion_utils import (
    FkReport,
    IkReport,
    RobotUrdfSpec,
    bridge_joint_path_rad,
    build_sparse_segment_path_rad,
    check_timed_path_kinematics,
    check_uniform_sample_kinematics,
    compute_forward_kinematics_report,
    compute_inverse_kinematics_report,
    concatenate_servo_rad_segments,
    load_solver_from_spec,
    plan_to_cartesian_pose,
    plan_toppra_servo_rad,
    pose_xyz_rpy_deg_to_transform,
    print_joints_deg,
    print_plan_path_joints_deg,
    print_pose6d_target,
    print_servo_tail_kinematics,
    print_servo_waypoints_deg,
    visualize_joint_path_smoothness,
    waypoints_for_servo_controller,
)

SEGMENT_MAX_RAW_ITERS = 200
SPARSE_SCLERP_MAX_POINTS = 40
BRIDGE_NUM_POINTS = 50


def compute_forward_kinematics(
    solver,
    joint_deg: Sequence[float],
) -> FkReport:
    """正解计算：关节角 (deg) -> TCP 位姿 [x,y,z,rx,ry,rz] (m, deg)。"""
    return compute_forward_kinematics_report(solver, joint_deg)


def compute_inverse_kinematics(
    solver,
    joint_start_deg: Sequence[float],
    target_pose_m_deg: Sequence[float],
    *,
    plan_opt: MotionPlanOptions | None = None,
) -> IkReport:
    """逆解计算：起点关节 (deg)、目标位姿 (m, deg) -> 关节解与 FK 验证位姿。"""
    return compute_inverse_kinematics_report(
        solver,
        joint_start_deg,
        target_pose_m_deg,
        opt=plan_opt,
    )


@dataclass
class SimpleToppraConfig:
    """运行参数（供段内 helper 使用）。"""

    pos_tol: float
    rot_tol: float
    visualize: bool = False
    check_vel_acc_smooth: bool = True
    path_strategy: str = "auto"
    servo_control_cycle: float = 0.02
    servo_v_max: float | None = None
    servo_a_max: float | None = None
    servo_raw_max_points: int = 500

    @property
    def plan_opt(self) -> MotionPlanOptions:
        return MotionPlanOptions(
            max_iters=20000, # 15000
            pos_tol=self.pos_tol,
            rot_tol=self.rot_tol,
            beta=0.6,
            tau=0.01,
        )

    @property
    def v_max(self) -> float:
        return self.servo_v_max if self.servo_v_max is not None else 1.5

    @property
    def a_max(self) -> float:
        return self.servo_a_max if self.servo_a_max is not None else 3.0


class _Runner:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0

    def check(self, cond: bool, msg: str) -> None:
        if cond:
            print(f"  [PASS] {msg}")
            self.passed += 1
        else:
            print(f"  [FAIL] {msg}")
            self.failed += 1


def _build_sparse_path(
    strategy: str,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    raw_positions: Sequence[np.ndarray],
    sclerp_iters: int,
) -> tuple[List[np.ndarray], str]:
    if strategy == "joint_bridge":
        return bridge_joint_path_rad(q_start, q_goal, BRIDGE_NUM_POINTS), "joint_bridge"
    if strategy == "sparse_sclerp":
        return build_sparse_segment_path_rad(
            q_start,
            q_goal,
            raw_positions,
            sclerp_iters=0,
            max_iters_use_sclerp=999999,
            max_sclerp_sparse=SPARSE_SCLERP_MAX_POINTS,
            bridge_num_points=BRIDGE_NUM_POINTS,
        )
    return build_sparse_segment_path_rad(
        q_start,
        q_goal,
        raw_positions,
        sclerp_iters=sclerp_iters,
        max_iters_use_sclerp=SEGMENT_MAX_RAW_ITERS,
        max_sclerp_sparse=SPARSE_SCLERP_MAX_POINTS,
        bridge_num_points=BRIDGE_NUM_POINTS,
    )


def _plan_segment(
    solver,
    cfg: SimpleToppraConfig,
    q_start_rad: np.ndarray,
    target_pose6d: list[float],
    plan: MotionPlanResult,
) -> tuple[List[np.ndarray], np.ndarray, List[np.ndarray], str, str, float] | None:
    if not ok(plan.status) or len(plan.path.positions) < 2:
        return None

    q_goal = plan.path.positions[-1]
    raw = list(plan.path.positions)
    sparse, path_kind = _build_sparse_path(
        cfg.path_strategy, q_start_rad, q_goal, raw, plan.iters
    )
    st, servo_rad, total_t, backend, _traj = plan_toppra_servo_rad(
        solver,
        sparse,
        control_cycle=cfg.servo_control_cycle,
        v_max=cfg.v_max,
        a_max=cfg.a_max,
        max_servo_points=cfg.servo_raw_max_points,
        force_toppra=True,
    )
    if not ok(st) or len(servo_rad) < 2:
        return None

    return servo_rad, q_goal.copy(), sparse, path_kind, backend, total_t


def _motion_plan_segment(
    solver,
    cfg: SimpleToppraConfig,
    q_start_rad: np.ndarray,
    target_pose6d: list[float],
) -> MotionPlanResult | None:
    """笛卡尔目标 运动规划"""
    plan = plan_to_cartesian_pose(
        solver,
        q_start_rad,
        target_pose6d,
        cfg.plan_opt,
    )
    if not ok(plan.status) or len(plan.path.positions) < 2:
        return None
    return plan


def _servo_rad_to_controller_deg(servo_rad: Sequence[np.ndarray]) -> List[List[float]]:
    wps = [[float(v) for v in np.rad2deg(q)] for q in servo_rad]
    return waypoints_for_servo_controller(wps, degrees=True)


def _run_segment(
    runner: _Runner,
    solver,
    cfg: SimpleToppraConfig,
    q_start_rad: np.ndarray,
    target_pose6d: list[float],
    target_idx: int,
) -> tuple[List[np.ndarray], np.ndarray] | None:
    label = f"target[{target_idx}]"
    print(f"\n--- {label} ({cfg.path_strategy}) ---")
    print_pose6d_target("目标笛卡尔", target_pose6d)

    g_tgt = pose_xyz_rpy_deg_to_transform(target_pose6d)
    plan = _motion_plan_segment(solver, cfg, q_start_rad, target_pose6d)
    runner.check(plan is not None and ok(plan.status), f"{label}: motion_plan")
    if plan is None:
        return None
    runner.check(
        len(plan.path.positions) >= 2,
        f"{label}: path has >= 2 waypoints ({len(plan.path.positions)})",
    )

    q_end = plan.path.positions[-1]
    st_fk, g_end = solver.forward_kinematics(q_end)
    runner.check(ok(st_fk), f"{label}: FK at plan end")
    if ok(st_fk):
        pos_err = position_distance(g_end, g_tgt)
        rot_err = rotation_distance_transform(g_end, g_tgt)
        runner.check(pos_err < cfg.pos_tol, f"{label}: pos_err={pos_err:.6f} < {cfg.pos_tol}")
        runner.check(rot_err < cfg.rot_tol, f"{label}: rot_err={rot_err:.6f} < {cfg.rot_tol}")

    print_joints_deg(f"{label} motion_plan 末点关节角", q_end)
    print(f"{label} ScLERP iters={plan.iters}")
    print_plan_path_joints_deg(
        f"{label} motion_plan 路径",
        plan.path.positions,
        list(solver.model.joint_names),
        max_print=20,
    )

    result = _plan_segment(solver, cfg, q_start_rad, target_pose6d, plan)
    if result is None:
        return None

    servo_rad, q_goal, sparse, path_kind, backend, total_t = result
    runner.check(True, f"{label}: ({backend})")
    print(
        f"{label} 稀疏: kind={path_kind}, "
        f"{len(servo_rad)} 点, T≈{total_t:.3f}s"
    )

    st_fk, g_end = solver.forward_kinematics(servo_rad[-1])
    if ok(st_fk):
        pos_err = position_distance(g_end, g_tgt)
        rot_err = rotation_distance_transform(g_end, g_tgt)
        runner.check(pos_err < cfg.pos_tol, f"{label} servo end pos_err={pos_err:.6f}")
        runner.check(rot_err < cfg.rot_tol, f"{label} servo end rot_err={rot_err:.6f}")
    else:
        runner.check(False, f"{label} servo end FK")

    max_step, at = max_consecutive_joint_step(servo_rad, degrees=True)
    step_lim_deg = np.rad2deg(cfg.v_max * cfg.servo_control_cycle) * 1.2
    runner.check(
        max_step <= step_lim_deg * 3.0,
        f"{label}: max adjacent step {max_step:.3f} deg @ {at}",
    )

    if cfg.check_vel_acc_smooth:
        timed_ok, max_qd, max_qdd = check_timed_path_kinematics(
            solver,
            sparse,
            sample_dt=cfg.servo_control_cycle,
            v_max=cfg.v_max,
            a_max=cfg.a_max,
            margin=1.05,
            backend="top",
        )
        runner.check(
            timed_ok,
            f"{label} timed |qd|_max={max_qd:.3f}, |qdd|_max={max_qdd:.3f}",
        )

        uni_ok, u_qd, u_qdd = check_uniform_sample_kinematics(
            servo_rad,
            cfg.servo_control_cycle,
            cfg.v_max,
            cfg.a_max,
            margin=1.05,
        )
        if uni_ok:
            runner.check(True, f"{label} uniform FD within limits")
        else:
            runner.check(False, f"{label} FD |qd|_max={u_qd:.3f}, |qdd|_max={u_qdd:.3f}")

    if cfg.visualize:
        _st, _s, _t, _b, traj = plan_toppra_servo_rad(
            solver,
            sparse,
            control_cycle=cfg.servo_control_cycle,
            v_max=cfg.v_max,
            a_max=cfg.a_max,
            force_toppra=True,
        )
        visualize_joint_path_smoothness(
            solver,
            servo_rad,
            list(solver.model.joint_names),
            label=f"{label} ",
            sample_dt=cfg.servo_control_cycle,
            v_max=cfg.v_max,
            a_max=cfg.a_max,
            timed_traj=traj,
            waypoint_caption=f" ({len(servo_rad)} pts, {path_kind})",
            time_backend_label=f" ({backend})",
            block=True,
        )
        runner.check(True, f"{label} visualization")

    return servo_rad, q_goal


if __name__ == "__main__":
    '''
        # 起始拍照点时机械臂的位姿 [x,y,z,rx,ry,rz] unit: m, angle
        "placePose2": [-0.147614, 0.717078, 0.381952, 176.531248, -0.353508, -88.209103],
        "placePoseJoint2": [75.481, 42.296, 38.468, -72.365, -22.317, 107.132, 155.804],

        # 放置点的机械臂位姿 [x,y,z,rx,ry,rz] unit: m, angle
        "placePose": [0.430188, 0.164319, 0.384813, -179.361429, -1.44603, 93.691127],
        "placePoseJoint": [-54.901, -36.824, 69.993, -136.255, 40.159, 114.935, -147.972],

        "placePosex": [0.406184, 0.259091, 0.423865, -179.85173, 1.481119, -90.286131],
        "placePoseJointx": [10.754, -11.688, 20.821, -132.239, 6.274, 122.04, 73.201],
        
        # 物体提起到的位置点 [x,y,z,rx,ry,rz] unit: m, angle
        "liftPose": [0.122588, 0.571193, 0.481236, 176.440032, -0.919864, -88.163794],
        "liftPoseJoint": [40.686, 6.331, 38.468, -104.416, -0.71, 107.71, 122.447],
    '''
    # ========== 配置（与 test_franka_robot_main 一致；仅仿真） ==========
    INIT_JOINT_DEG = [75.481, 42.296, 38.468, -72.365, -22.317, 107.132, 155.804]

    # [x, y, z, rx, ry, rz]：位置 m，姿态 deg
    TARGET_POSES = [
        [0.430188, 0.164319, 0.384813, -179.361429, -1.44603, 93.691127],
        [0.406184, 0.259091, 0.423865, -179.85173, 1.481119, -90.286131],
        [0.122588, 0.571193, 0.481236, 176.440032, -0.919864, -88.163794],
    ]

    POS_TOL = 5e-4
    ROT_TOL = 1e-4
    VISUALIZE = False
    CHECK_VEL_ACC_SMOOTH = True
    PATH_STRATEGY = "auto"
    SERVO_CONTROL_CYCLE = 0.02

    # Franka URDF 路径（tests 目录下 description 包）
    FRANKA_DESCRIPTION = _TESTS_DIR / "franka_description"
    FRANKA_URDF_DIR = FRANKA_DESCRIPTION / "urdf"
    FRANKA_URDF_FR3 = FRANKA_URDF_DIR / "fr3.urdf"
    ROBOT_BASE_LINK = "fr3_link0"
    ROBOT_TIP_LINK = "fr3_link7"

    FRANKA_FR3 = RobotUrdfSpec(
        name="fr3",
        description_dir=FRANKA_DESCRIPTION,
        urdf_dir=FRANKA_URDF_DIR,
        urdf_file="fr3.urdf",
        base_link=ROBOT_BASE_LINK,
        tip_link=ROBOT_TIP_LINK,
    )

    # ========== 主程序 ==========
    print(
        f"  urdf={FRANKA_URDF_FR3}\n"
        f"  base_link={ROBOT_BASE_LINK}, tip_link={ROBOT_TIP_LINK}"
    )
    exit_code = 0

    if not toppra_available():
        raise SystemExit(1)

    if not TARGET_POSES:
        print("  [FAIL] TARGET_POSES 为空")
        raise SystemExit(1)

    cfg = SimpleToppraConfig(
        pos_tol=POS_TOL,
        rot_tol=ROT_TOL,
        visualize=VISUALIZE,
        check_vel_acc_smooth=CHECK_VEL_ACC_SMOOTH,
        path_strategy=PATH_STRATEGY,
        servo_control_cycle=SERVO_CONTROL_CYCLE,
    )

    solver, _lr = load_solver_from_spec(FRANKA_FR3)
    runner = _Runner()
    runner.check(solver.model.dof == 7, "URDF dof=7")

    q_start = np.deg2rad(np.asarray(INIT_JOINT_DEG, dtype=np.float64))
    print_joints_deg("起点关节角", q_start)
    print(
        f"配置: POS_TOL={POS_TOL}, ROT_TOL={ROT_TOL}, "
        f"visualize={VISUALIZE}, check_smooth={CHECK_VEL_ACC_SMOOTH}"
    )
    print(
        f"限速: v_max={cfg.v_max} rad/s, a_max={cfg.a_max} rad/s², "
        f"strategy={PATH_STRATEGY}"
    )

    print("\n--- 正运动学 (m, deg) ---")
    fk_result = compute_forward_kinematics(solver, INIT_JOINT_DEG)
    runner.check(fk_result.success, "FK @ INIT_JOINT_DEG")
    if fk_result.success:
        print_joints_deg("正解输入关节角", np.deg2rad(fk_result.joint_deg))
        print_pose6d_target("正解 TCP", fk_result.pose_m_deg)
    elif fk_result.message:
        print(f"       FK 失败: {fk_result.message}")

    print("\n--- 逆运动学 (m, deg) ---")
    for i, pose in enumerate(TARGET_POSES):
        print(f"\n--- target[{i}] ---")
        print_pose6d_target("目标笛卡尔", pose)
        ik_result = compute_inverse_kinematics(
            solver,
            INIT_JOINT_DEG,
            pose,
            plan_opt=cfg.plan_opt,
        )
        runner.check(ik_result.success, f"IK target[{i}]")
        if ik_result.success:
            runner.check(
                ik_result.position_error_m < cfg.pos_tol,
                f"IK target[{i}] pos_err={ik_result.position_error_m:.6f} m",
            )
            runner.check(
                ik_result.rotation_error < cfg.rot_tol,
                f"IK target[{i}] rot_err={ik_result.rotation_error:.6f}",
            )
            print_joints_deg("逆解关节角", np.deg2rad(ik_result.joint_solution_deg))
            print_pose6d_target("逆解 FK 验证", ik_result.achieved_pose_m_deg)
            print(f"       iters={ik_result.iters}")
        elif ik_result.message:
            print(f"       IK 失败: {ik_result.message}")

    segment_servos: List[List[np.ndarray]] = []
    q_curr = q_start.copy()

    for i, pose in enumerate(TARGET_POSES):
        seg = _run_segment(runner, solver, cfg, q_curr, pose, i)
        if seg is None:
            continue
        segment_servos.append(seg[0])
        q_curr = seg[1]

    if not segment_servos:
        print("\n" + "=" * 50)
        print(f"合计: {runner.passed} 通过, {runner.failed} 失败")
        print("无可用轨迹")
        raise SystemExit(1)

    merged_rad, segment_ends = concatenate_servo_rad_segments(
        segment_servos,
        q_anchor=q_start,
    )

    print_servo_tail_kinematics(
        merged_rad,
        SERVO_CONTROL_CYCLE,
        label="串联(规划后,末段)",
    )

    servo_wps_deg = _servo_rad_to_controller_deg(merged_rad)
    total_t = (len(servo_wps_deg) - 1) * SERVO_CONTROL_CYCLE
    print(
        f"\n== 串联轨迹 (关节角, deg) =="
        f"\n总点数 {len(servo_wps_deg)}, T≈{total_t:.3f}s, 段末下标 {segment_ends}"
    )
    print_servo_waypoints_deg(
        "串联路点 (抽样)",
        servo_wps_deg,
        list(solver.model.joint_names),
        max_print=12,
    )

    print("\n" + "=" * 50)
    print(f"合计: {runner.passed} 通过, {runner.failed} 失败")

    if runner.failed:
        print("存在失败项")
        exit_code = 1
    else:
        print("全部通过")

    raise SystemExit(exit_code)
