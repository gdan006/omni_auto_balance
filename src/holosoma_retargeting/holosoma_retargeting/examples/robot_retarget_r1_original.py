"""R1 model adapter and fixed landmarks; retarget math stays in frozen Omni."""
import hashlib
import json
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import mujoco
import numpy as np
import tyro
import yourdfpy
from holosoma_retargeting.config_types.retargeting import RetargetingConfig
from holosoma_retargeting.examples import robot_retarget as runner
from holosoma_retargeting.src.r1_original_omni import R1OriginalOmniStage

@dataclass
class R1OriginalConfig(RetargetingConfig):
    robot: str = 'r1'
    task_type: str = 'robot_only'
    data_format: str = 'lafan'
    task_name: str = 'dance1_subject1'
    data_path: Path = Path('demo_data/lafan')
    frames: int | None = None
    check_only: bool = False


def prepare(cfg):
    if (cfg.robot, cfg.task_type, cfg.data_format) != ('r1', 'robot_only', 'lafan'):
        raise ValueError('Use R1 robot_only LAFAN motion')
    if cfg.resume_retargeted is not None or cfg.augmentation or cfg.retargeter.balance.enable:
        raise ValueError('Run fresh Omni without balance, resume or augmentation')
    if cfg.retargeter.smooth_weight != .2:
        raise ValueError('Keep original smooth_weight=0.2')
    robot = replace(cfg.robot_config, robot_type='r1', robot_urdf_file='models/r1/r1_26dof_omni.urdf')
    motion = replace(cfg.motion_data_config, robot_type='r1', data_format='lafan')
    cfg = replace(cfg, robot_config=robot, motion_data_config=motion)
    constants = runner.create_task_constants(robot, motion, cfg.task_config, 'robot_only')
    model = mujoco.MjModel.from_xml_path(robot.ROBOT_URDF_FILE.replace('.urdf', '.xml'))
    urdf = yourdfpy.URDF.load(robot.ROBOT_URDF_FILE, load_meshes=False)
    joints = [model.joint(i).name for i in range(1, model.njnt)]
    if model.nq != 33 or model.nv != 32 or model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError('Expected R1 free root and 26 one-DOF joints')
    if joints != urdf.actuated_joint_names:
        raise ValueError('URDF/XML actuated joint order differs')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for link in set(constants.JOINTS_MAPPING.values()) | set(constants.FOOT_STICKING_LINKS):
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, link) < 0 or link not in urdf.link_map:
            raise ValueError(f'Missing shared URDF/XML landmark: {link}')
        np.testing.assert_allclose(data.xpos[model.body(link).id], urdf.get_transform(link)[:3, 3], atol=1e-6)
    return cfg, dict(joint_names=joints, mapping=constants.JOINTS_MAPPING,
                     foot_sticking_links=constants.FOOT_STICKING_LINKS)


def run(cfg):
    cfg, audit = prepare(cfg)
    path = cfg.data_path / f'{cfg.task_name}.npy'
    source = np.load(path, allow_pickle=False)
    count = len(source) if cfg.frames is None else cfg.frames
    if source.ndim != 3 or source.shape[1:] != (22, 3) or not 5 <= count <= len(source):
        raise ValueError('Expected LAFAN (T,22,3) and 5 <= frames <= T')
    if not np.isfinite(source[:count]).all():
        raise ValueError('Source contains nonfinite values')
    dest = cfg.save_dir or Path('demo_results/r1/omni_original_fixed') / f'{cfg.task_name}_f0_n{count}'
    audit.update(frames=count, source=str(path.resolve()),
                 source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                 solver_sha256=hashlib.sha256(Path(__file__).resolve().parents[1].joinpath('src/omni_g1_frozen.py').read_bytes()).hexdigest(),
                 smooth_weight=.2, source_offset_calibration=False, heel_height_cost=False,
                 additional_initial_fit=False, balance=False)
    print(json.dumps(audit, indent=2), flush=True)
    if cfg.check_only:
        return
    audit['model_sha256'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in (Path(cfg.robot_config.ROBOT_URDF_FILE),
                                       Path(cfg.robot_config.ROBOT_URDF_FILE).with_suffix('.xml'))}
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'r1_omni_audit.json').write_text(json.dumps(audit, indent=2))
    factory = runner.InteractionMeshRetargeter
    try:
        runner.InteractionMeshRetargeter = R1OriginalOmniStage
        with tempfile.TemporaryDirectory(prefix='r1-omni-') as temporary:
            np.save(Path(temporary) / f'{cfg.task_name}.npy', source[:count])
            runner.main(replace(cfg, data_path=Path(temporary), save_dir=dest))
    finally:
        runner.InteractionMeshRetargeter = factory

if __name__ == '__main__':
    run(tyro.cli(R1OriginalConfig))
