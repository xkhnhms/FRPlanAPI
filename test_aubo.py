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
from FRPlanAPI.core.kinematics.inverse_kinematics import solve_inverse_kinematics
from FRPlanAPI.core.math.distance import position_distance, rotation_distance_transform
from FRPlanAPI.core.planning.motion_plan import MotionPlanOptions,MotionPlanResult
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
    finalize_servo_rad_for_robot,
    load_solver_from_spec,
    plan_toppra_servo_rad,
    pose_xyz_rpy_deg_to_transform,
    print_joints_deg,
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
    run_real_robot: bool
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
            max_iters=12000,
            pos_tol=self.pos_tol,
            rot_tol=self.rot_tol,
            beta=0.7,
            tau=0.01,
        )

    @property
    def v_max(self) -> float:
        if self.servo_v_max is not None:
            return self.servo_v_max
        return 0.35 if self.run_real_robot else 0.6

    @property
    def a_max(self) -> float:
        if self.servo_a_max is not None:
            return self.servo_a_max
        return 0.70 if self.run_real_robot else 1.2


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
) -> tuple[List[np.ndarray], np.ndarray, List[np.ndarray], str, str, float] | None:
    g_tgt = pose_xyz_rpy_deg_to_transform(target_pose6d)
    ik = solve_inverse_kinematics(
        solver,
        q_start_rad,
        g_tgt,
        opt=cfg.plan_opt,
        keep_plan=True,
    )
    if not ok(ik.status) or ik.q_solution.size != solver.model.dof:
        return None

    raw = list(ik.plan.path.positions) if ik.plan else [q_start_rad, ik.q_solution]
    sparse, path_kind = _build_sparse_path(
        cfg.path_strategy, q_start_rad, ik.q_solution, raw, ik.iters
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

    return servo_rad, ik.q_solution.copy(), sparse, path_kind, backend, total_t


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
    ik = solve_inverse_kinematics(
        solver,
        q_start_rad,
        g_tgt,
        opt=cfg.plan_opt,
        keep_plan=True,
    )
    runner.check(ok(ik.status), f"{label}: IK")
    runner.check(ik.q_solution.size == solver.model.dof, f"{label}: q_solution size")
    runner.check(
        ik.position_error < cfg.pos_tol,
        f"{label}: pos_err={ik.position_error:.6f} < {cfg.pos_tol}",
    )
    runner.check(
        ik.rotation_error < cfg.rot_tol,
        f"{label}: rot_err={ik.rotation_error:.6f} < {cfg.rot_tol}",
    )
    if not ok(ik.status):
        return None
    print_joints_deg(f"{label} IK 关节角", ik.q_solution)
    print(f"{label}  iters={ik.iters}")

    result = _plan_segment(solver, cfg, q_start_rad, target_pose6d)
    if result is None:
        runner.check(False, f"{label}: ")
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
            backend="toppra",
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
        "homePose": [0.006219003130980189, -0.39757270615087265, 0.5599120108393485, 178.03474356469798, 0.03564292742256733, 90.81348963666778],
        "homePoseJoint": [-59.49914913366338, 33.3641707920792, 128.20790289256198, 5.715578589108912, 91.71441831683167, -60.165686881188115],

        # 放置点的机械臂位姿 [x,y,z,rx,ry,rz] unit: m, angle
        "placePose": [0.006224921836183054, -0.35052873270728474, 0.42861010406136263, -179.73753950270856, -0.008855750469527622, 178.7941583784951],
        "placePoseJoint": [-54.204285272277225, 37.57766089108911, 142.33522727272728, 14.824798886138614, 89.87685643564357, -142.88838180693068],

        # 物体提起到的位置点 [x,y,z,rx,ry,rz] unit: m, angle
        "liftPose": [0.003641100163481745, -0.7581416378073874, 0.49947188144919213, 178.03706504666417, 0.03524930951384048, 90.8135200896591],
        "liftPoseJoint": [-74.761989480198, -6.057008044554456, 104.77640754132233, 21.22439665841584, 91.79726175742573, -75.43401918316832],

        # 物体提起到的位置点 [x,y,z,rx,ry,rz] unit: m, angle
        "seliftPose": [-0.029283816476313437, -0.9177811781852399, 0.7450731361542327, 178.49596535643977, -2.361663213860385, 105.8169482496486],
        "seliftPoseJoint": [-79.45939047029704, -18.208152846534652, 65.44272985537191, -8.971766707920793, 91.1490563118812, -95.09057858910892],


    '''
    # ========== 配置（直接修改此处） ==========
    INIT_JOINT_DEG = [
        -59.49914913366338,
        33.3641707920792,
        128.20790289256198,
        5.715578589108912,
        91.71441831683167,
        -60.165686881188115,
    ]

    # [x, y, z, rx, ry, rz]：位置 m，姿态 deg
    TARGET_POSES = [
        [
            0.003641100163481745,
            -0.7581416378073874,
            0.49947188144919213,
            178.03706504666417,
            0.03524930951384048,
            90.8135200896591,
        ],
        [
            -0.09017923678087533,
            -0.9258611995964894,
            0.44830137360721817,
            -167.67497848186798,
            -1.8473139695136984,
            27.200702153573033,
        ],
        [
            -0.09713551126364738,
            -0.9054365195710466,
            0.35065690232358804,
            -167.67497848186798,
            -1.8473139695136984,
            27.200702153573033,
        ],
    ]

    POS_TOL = 5e-4
    ROT_TOL = 1e-4
    VISUALIZE = False
    CHECK_VEL_ACC_SMOOTH = True
    RUN_REAL_ROBOT = False
    PATH_STRATEGY = "auto"
    SERVO_CONTROL_CYCLE = 0.02

    ROBOT_MOVEJ_ACC = 0.3
    ROBOT_MOVEJ_SPEED = 0.3
    REAL_ROBOT_IP = "10.109.40.63"

    TAIL_STRETCH_POINTS = 15
    TAIL_STRETCH_REPEAT = 2
    TAIL_HOLD_CYCLES = 40

    # Aubo URDF 路径
    AUBO_DESCRIPTION = _TESTS_DIR / "aubo_description"
    AUBO_URDF_DIR = AUBO_DESCRIPTION / "urdf"
    AUBO_URDF_AUBO_I10H = AUBO_URDF_DIR / "aubo_i10H.urdf"
    ROBOT_BASE_LINK = "base_link"
    ROBOT_TIP_LINK = "wrist3_Link"

    AUBO_I10H = RobotUrdfSpec(
        name="aubo_i10H",
        description_dir=AUBO_DESCRIPTION,
        urdf_dir=AUBO_URDF_DIR,
        urdf_file="aubo_i10H.urdf",
        base_link=ROBOT_BASE_LINK,
        tip_link=ROBOT_TIP_LINK,
    )

    # ========== 主程序 ==========
    exit_code = 0

    if not toppra_available():
        raise SystemExit(1)

    if not TARGET_POSES:
        print("  [FAIL] TARGET_POSES 为空")
        raise SystemExit(1)

    cfg = SimpleToppraConfig(
        pos_tol=POS_TOL,
        rot_tol=ROT_TOL,
        run_real_robot=RUN_REAL_ROBOT,
        visualize=VISUALIZE,
        check_vel_acc_smooth=CHECK_VEL_ACC_SMOOTH,
        path_strategy=PATH_STRATEGY,
        servo_control_cycle=SERVO_CONTROL_CYCLE,
    )

    solver, _lr = load_solver_from_spec(AUBO_I10H)
    runner = _Runner()
    runner.check(solver.model.dof == 6, "URDF dof=6")

    q_start = np.deg2rad(np.asarray(INIT_JOINT_DEG, dtype=np.float64))
    print_joints_deg("起点关节角", q_start)
    print(
        f"配置: POS_TOL={POS_TOL}, ROT_TOL={ROT_TOL}, "
        f"visualize={VISUALIZE}, check_smooth={CHECK_VEL_ACC_SMOOTH}, "
        f"run_robot={RUN_REAL_ROBOT}"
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
        print("无可下发轨迹")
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

    if RUN_REAL_ROBOT:
        n_before = len(merged_rad)
        merged_rad = finalize_servo_rad_for_robot(
            merged_rad,
            tail_stretch_points=TAIL_STRETCH_POINTS,
            tail_stretch_repeat=TAIL_STRETCH_REPEAT,
            tail_hold_cycles=TAIL_HOLD_CYCLES,
        )
        print(
            f"真机末段处理: {n_before} -> {len(merged_rad)} 点 "
            f"(stretch {TAIL_STRETCH_POINTS}x{TAIL_STRETCH_REPEAT}, hold {TAIL_HOLD_CYCLES})"
        )
        print_servo_tail_kinematics(
            merged_rad,
            SERVO_CONTROL_CYCLE,
            label="串联(真机下发,末段)",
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

    if RUN_REAL_ROBOT:
        if runner.failed:
            print("跳过真机: 校验未全部通过")
        elif not servo_wps_deg:
            print("跳过真机: 路点为空")
        else:
            print(
                f"真机执行: ip={REAL_ROBOT_IP}, "
                f"moveJ acc={ROBOT_MOVEJ_ACC} speed={ROBOT_MOVEJ_SPEED}, "
                f"servo {len(servo_wps_deg)} 点"
            )
            try:
                from FRMotionAPI.robots.AUBO import AuboRobot
            except ImportError as e:
                print(f"       跳过真机: 无法导入 FRMotionAPI ({e})")
            else:
                ref = list(INIT_JOINT_DEG)
                robot = AuboRobot(REAL_ROBOT_IP)
                robot.example_movej_angle(
                    ref.copy(), acc=ROBOT_MOVEJ_ACC, speed=ROBOT_MOVEJ_SPEED
                )
                wps = [list(p) for p in servo_wps_deg]
                wps[0] = ref.copy()
                robot.exampleServoj2(np.array(wps), is_angle=True)
                print(f"       真机 已下发 {len(wps)} 点")
    else:
        print("RUN_REAL_ROBOT=False，跳过真机")

    if runner.failed:
        print("存在失败项")
        exit_code = 1
    else:
        print("全部通过")

    raise SystemExit(exit_code)
