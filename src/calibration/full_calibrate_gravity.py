#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline full calibration from multi-pose CSV.

Identifies long-term gravity parameters:
  mass_kg, com_sensor_m, force zero, torque zero.

Recommended use:
  1) collect_gravity_calibration_data.py
  2) full_calibrate_gravity.py _csv:=/path/to/data.csv
  3) quick_zero.py before each daily experiment
"""
import os
import sys

# 确保 rosrun/roslaunch 启动时也能找到同目录下的 gc_utils.py
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
    
import math
import argparse
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

from gc_utils import load_yaml, save_yaml, vec_to_xyz, rot_z, matrix_for_r_cross_F

G = 9.81


def rotation_from_row(row):
    return R.from_quat([row['qx'], row['qy'], row['qz'], row['qw']]).as_matrix()


def g_in_sensor(row, pose_frame, alpha_deg=63.7, alpha_sign=1, force_sign=1):
    """Return model gravity vector in sensor coordinates, including force_sign."""
    g_base = np.array([0.0, 0.0, -G])
    R_pose_to_base = rotation_from_row(row)

    if pose_frame == 'sensor_link':
        # CSV quaternion is sensor -> base. base gravity -> sensor uses transpose.
        g_sensor = R_pose_to_base.T.dot(g_base)
    elif pose_frame == 'tool0':
        # CSV quaternion is tool0 -> base. base gravity -> tool0 -> sensor.
        g_tool = R_pose_to_base.T.dot(g_base)
        R_s2t = rot_z(alpha_sign * math.radians(alpha_deg))
        g_sensor = R_s2t.T.dot(g_tool)
    else:
        raise ValueError('pose_frame must be sensor_link or tool0')

    return force_sign * g_sensor


def fit_force(df, pose_frame, alpha_deg, alpha_sign, force_sign):
    n = len(df)
    A = np.zeros((3 * n, 4))
    B = np.zeros((3 * n, 1))
    g_list = []
    for i, row in df.iterrows():
        g = g_in_sensor(row, pose_frame, alpha_deg, alpha_sign, force_sign)
        g_list.append(g)
        F = np.array([row['Fx'], row['Fy'], row['Fz']], dtype=float)
        A[3*i:3*i+3, 0] = g
        A[3*i:3*i+3, 1:4] = np.eye(3)
        B[3*i:3*i+3, 0] = F
    X, *_ = np.linalg.lstsq(A, B, rcond=None)
    pred = A.dot(X).reshape(n, 3)
    residuals = B.reshape(n, 3) - pred
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    return float(X[0, 0]), X[1:4, 0], np.asarray(g_list), residuals, rmse


def fit_torque(df, mass, g_list):
    n = len(df)
    A = np.zeros((3 * n, 6))
    B = np.zeros((3 * n, 1))
    for i, row in df.iterrows():
        F_gravity = mass * g_list[i]
        A[3*i:3*i+3, 0:3] = matrix_for_r_cross_F(F_gravity)
        A[3*i:3*i+3, 3:6] = np.eye(3)
        B[3*i:3*i+3, 0] = [row['Tx'], row['Ty'], row['Tz']]
    X, *_ = np.linalg.lstsq(A, B, rcond=None)
    pred = A.dot(X).reshape(n, 3)
    residuals = B.reshape(n, 3) - pred
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    return X[0:3, 0], X[3:6, 0], residuals, rmse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default=None, help='Calibration CSV path')
    parser.add_argument('--config', default=os.path.expanduser('~/assistive_feeding_ws/src/gravity_compensation_manager/config/gravity_params.yaml'))
    parser.add_argument('--pose-frame', default=None, choices=['sensor_link', 'tool0'])
    parser.add_argument('--expected-mass', type=float, default=None)
    parser.add_argument('--save', action='store_true', help='Write result into config yaml')
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    csv_path = args.csv or cfg.get('calibration', {}).get('output_csv')
    pose_frame = args.pose_frame or cfg.get('calibration', {}).get('pose_frame', 'sensor_link')
    alpha_deg = float(cfg.get('mount', {}).get('alpha_deg', 63.7))
    expected_mass = args.expected_mass
    if expected_mass is None:
        expected_mass = float(cfg.get('model', {}).get('mass_kg', 1.15))

    df = pd.read_csv(csv_path)
    required = ['qx', 'qy', 'qz', 'qw', 'Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError('CSV missing columns: %s' % missing)
    df = df.reset_index(drop=True)

    candidates = []
    alpha_signs = [1] if pose_frame == 'sensor_link' else [1, -1]
    for force_sign in [1, -1]:
        for alpha_sign in alpha_signs:
            mass, fbias, glist, fres, frmse = fit_force(df, pose_frame, alpha_deg, alpha_sign, force_sign)
            # Prefer low RMSE, positive mass, and closeness to expected mass.
            penalty = 0.0
            if mass <= 0:
                penalty += 1000.0
            penalty += 0.25 * abs(mass - expected_mass) * G
            score = frmse + penalty
            candidates.append((score, force_sign, alpha_sign, mass, fbias, glist, fres, frmse))

    candidates.sort(key=lambda x: x[0])
    print('\n' + '=' * 90)
    print('Force-model candidates')
    print('=' * 90)
    for rank, item in enumerate(candidates, 1):
        score, force_sign, alpha_sign, mass, fbias, glist, fres, frmse = item
        print('[%d] force_sign=%+d alpha_sign=%+d mass=%.5f kg F_bias=[%.5f %.5f %.5f] RMSE=%.5f N score=%.5f' %
              (rank, force_sign, alpha_sign, mass, fbias[0], fbias[1], fbias[2], frmse, score))

    best = candidates[0]
    _, force_sign, alpha_sign, mass, fbias, glist, fres, frmse = best
    com, tbias, tres, trmse = fit_torque(df, mass, glist)

    print('\n' + '=' * 90)
    print('Selected calibration result')
    print('=' * 90)
    print('pose_frame       : %s' % pose_frame)
    print('force_sign       : %+d' % force_sign)
    print('alpha_sign       : %+d' % alpha_sign)
    print('mass_kg          : %.8f' % mass)
    print('com_sensor_m     : [%.8f, %.8f, %.8f]' % (com[0], com[1], com[2]))
    print('force_zero_N     : [%.8f, %.8f, %.8f]' % (fbias[0], fbias[1], fbias[2]))
    print('torque_zero_Nm   : [%.8f, %.8f, %.8f]' % (tbias[0], tbias[1], tbias[2]))
    print('force_RMSE_N     : %.6f' % frmse)
    print('torque_RMSE_Nm   : %.6f' % trmse)
    print('=' * 90)

    if frmse > 2.0:
        print('\nWARNING: force RMSE is > 2 N. Check data quality, coordinate frame, force sign, or whether the load changed.')

    if args.save:
        cfg.setdefault('model', {})['mass_kg'] = float(mass)
        cfg['model']['com_sensor_m'] = vec_to_xyz(com)
        cfg.setdefault('zero', {})['force_sensor_N'] = vec_to_xyz(fbias)
        cfg['zero']['torque_sensor_Nm'] = vec_to_xyz(tbias)
        cfg.setdefault('calibration_result', {})['pose_frame'] = pose_frame
        cfg['calibration_result']['force_sign'] = int(force_sign)
        cfg['calibration_result']['alpha_sign'] = int(alpha_sign)
        cfg['calibration_result']['force_rmse_N'] = float(frmse)
        cfg['calibration_result']['torque_rmse_Nm'] = float(trmse)
        save_yaml(args.config, cfg)
        print('Saved to:', args.config)
    else:
        print('\nNot saved. Re-run with --save after checking the result.')


if __name__ == '__main__':
    main()
