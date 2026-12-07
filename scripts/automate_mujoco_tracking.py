"""Automate the original MuJoCo + ONNX deployment preparation and tracking flow."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def simulation_worker(args):
    sys.path.insert(0, str(ROOT / 'src/holosoma'))
    import mujoco
    from holosoma.config_types.run_sim import RunSimConfig
    from holosoma.utils.config_registry import parse_config
    from holosoma.utils.sim_utils import DirectSimulation
    from holosoma.run_sim import run_simulation
    from deployment_tracking_metrics import DeploymentRecorder
    import signal

    def stop_worker(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop_worker)
    recorders = []

    original_initialize = DirectSimulation.initialize

    def initialize(direct):
        original_initialize(direct)
        simulator = direct.simulator
        original_step = simulator.simulate_at_each_physics_step
        last_command = None
        last_publish = 0.
        recorder = DeploymentRecorder(simulator, args.reference, args.session)
        recorders.append(recorder)

        def step():
            nonlocal last_command, last_publish
            request = read_json(args.session / 'sim_command.json')
            if request and request['id'] != last_command:
                action = request['action']
                if action == 'lower':
                    for _ in range(args.lower_steps):
                        simulator._key_callback(56)  # Same command as key 8.
                elif action == 'release':
                    if simulator.virtual_gantry.enabled:
                        simulator._key_callback(57)  # Same command as key 9.
                elif action == 'reset':
                    # Native MuJoCo Backspace resets MjData, not a task's reference pose.
                    mujoco.mj_resetData(simulator.root_model, simulator.root_data)
                    mujoco.mj_forward(simulator.root_model, simulator.root_data)
                    simulator.refresh_sim_tensors()
                elif action == 'record_start':
                    recorder.start(request['trial'])
                elif action == 'record_stop':
                    recorder.finish(reached_end=True)
                else:
                    raise ValueError(f'Unknown simulator command: {action}')
                last_command = request['id']
                write_json(args.session / 'sim_ack.json', request)
            original_step()
            mujoco.mj_kinematics(simulator.root_model, simulator.root_data)
            recorder.sample(read_json(args.session / 'policy_state.json'), time.time())
            now = time.monotonic()
            if now - last_publish >= .05:
                write_json(args.session / 'sim_state.json', dict(
                    ready=True, time=float(simulator.root_data.time)))
                last_publish = now

        simulator.simulate_at_each_physics_step = step
        if not args.viewer:
            # DirectSimulation calls render periodically even in headless mode.
            simulator.render = lambda *a, **kw: None

    DirectSimulation.initialize = initialize
    cfg = parse_config(RunSimConfig, args=[
        'robot:g1-29dof', '--training.headless', str(not args.viewer),
        '--training.seed', str(args.seed)])
    try:
        run_simulation(cfg)
    finally:
        for recorder in recorders:
            if recorder.trial is not None:
                recorder.finish(reached_end=False)


def policy_worker(args):
    sys.path.insert(0, str(ROOT / 'src/holosoma_inference'))
    from holosoma_inference.config.config_values.inference import get_annotated_inference_config
    from holosoma_inference.utils.config_registry import parse_config
    from holosoma_inference.policies.wbt import WholeBodyTrackingPolicy

    class AutomatedPolicy(WholeBodyTrackingPolicy):
        def __init__(self, config):
            self._automation_command = None
            self._automation_publish = 0.
            self._automation_trial = None
            self._automation_completed_trial = None
            super().__init__(config)

        def _start_tracking_immediately(self):
            self._automation_completed_trial = None
            self._handle_start_policy()
            self._handle_start_motion_clip()

        def policy_action(self):
            request = read_json(args.session / 'policy_command.json')
            if request and request['id'] != self._automation_command:
                actions = {'hold': self._handle_stop_policy,
                           'start_policy': self._handle_start_policy,
                           'start_tracking': self._handle_start_motion_clip,
                           'start_tracking_now': self._start_tracking_immediately}
                if 'trial' in request:
                    self._automation_trial = request['trial']
                actions[request['action']]()
                self._automation_command = request['id']
                write_json(args.session / 'policy_ack.json', request)
            commanded_frame = int(self.curr_motion_timestep)
            super().policy_action()
            if self.curr_motion_timestep >= args.frames - 1:
                # The native policy resets its frame to zero on the next tick.
                # Latch completion until the next explicitly started trial.
                self._automation_completed_trial = self._automation_trial
            now = time.monotonic()
            if now - self._automation_publish >= .01:
                write_json(args.session / 'policy_state.json', dict(
                    ready=True, frame=int(self.curr_motion_timestep),
                    command_frame=commanded_frame, trial=self._automation_trial,
                    reference_end_reached=(self._automation_trial is not None
                                           and self._automation_completed_trial == self._automation_trial),
                    sample_wall_time=time.time(), tracking=bool(self.motion_clip_progressing)))
                self._automation_publish = now

    config = parse_config(get_annotated_inference_config, args=[
        'inference:g1-29dof-wbt', '--task.model-path', str(args.model),
        '--task.no-use-joystick', '--task.use-sim-time', '--task.rl-rate', '50',
        '--task.interface', 'lo', '--task.skip-stiff-prompt',
        '--task.motion-end-timestep', str(args.frames - 1)])
    AutomatedPolicy(config).run()


def orchestrate(args):
    import datetime
    models = {
        'omni': ROOT / 'src/holosoma/holosoma/omni/model_23999.onnx',
        'current_pipeline': ROOT / 'src/holosoma/holosoma/current_pipeline/model_23998.onnx',
    }
    model = args.model or models[args.method]
    if not model.is_file():
        raise FileNotFoundError(model)
    reference = args.reference or ROOT / 'converted_results/dance1_subject1_3945' / (
        'omni_original/dance1_subject1.npz' if args.method == 'omni'
        else 'current_pipeline/dance1_subject1currentpipeline.npz')
    if not reference.is_file():
        raise FileNotFoundError(reference)
    session = args.session or ROOT / 'eval_results/automated_deployment_tracking' / (
        args.method + '_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    session.mkdir(parents=True, exist_ok=False)
    children, streams, events = [], [], []

    def launch(worker, environment):
        command = [
            'python', '-u', str(Path(__file__).resolve()), '--worker', worker,
            '--session', str(session), '--model', str(model), '--seed', str(args.seed),
            '--frames', str(args.frames), '--lower-steps', str(args.lower_steps),
            '--reference', str(reference),
        ]
        if args.viewer:
            command.append('--viewer')
        setup = 'source_mujoco_setup.sh' if worker == 'sim' else 'source_inference_setup.sh'
        shell = (f'export CONDA_ENV_NAME={shlex.quote(environment)}; '
                 f'source scripts/{setup}; exec ' + shlex.join(command))
        stream = (session / f'{worker}.log').open('w')
        streams.append(stream)
        children.append(subprocess.Popen(['bash', '-c', shell], cwd=ROOT, stdin=subprocess.DEVNULL,
                                         stdout=stream, stderr=subprocess.STDOUT))

    def wait_for(predicate, timeout=120.):
        deadline = time.monotonic() + timeout
        while not predicate():
            for process in children:
                if process.poll() is not None:
                    raise RuntimeError(f'Worker exited with {process.returncode}; inspect logs in {session}')
            if time.monotonic() > deadline:
                raise TimeoutError(f'Automation timed out; inspect logs in {session}')
            time.sleep(.05)

    def event(stage, trial):
        value = dict(stage=stage, trial=trial, wall_time=time.time(),
                     simulation_time=read_json(session / 'sim_state.json').get('time'))
        events.append(value)
        write_json(session / 'events.json', events)
        print(f'Trial {trial}: {stage}', flush=True)

    def command(worker, action, **fields):
        request = dict(id=time.monotonic_ns(), action=action, **fields)
        write_json(session / f'{worker}_command.json', request)
        wait_for(lambda: read_json(session / f'{worker}_ack.json').get('id') == request['id'])

    def settle(seconds):
        start = read_json(session / 'sim_state.json')['time']
        wait_for(lambda: read_json(session / 'sim_state.json').get('time', 0.) >= start + seconds,
                 timeout=max(30., seconds * 10))

    write_json(session / 'protocol.json', dict(
        method=args.method, model=str(model), trials=args.trials, seed=args.seed,
        frames=args.frames, lower_steps=args.lower_steps, settle_seconds=args.settle_seconds,
        start_tracking_immediately_after_reset=True,
        reference=str(reference),
        note='Original ONNX deployment preparation with 50 Hz state/torque/tracking recording. Diagnostic thresholds do not auto-reset. No training reward scoring.'))
    print(f'Logs and tracking-start timestamps: {session}', flush=True)
    try:
        launch('sim', 'hsmujoco')
        wait_for(lambda: read_json(session / 'sim_state.json').get('ready'))
        launch('policy', 'hsinference')
        wait_for(lambda: read_json(session / 'policy_state.json').get('ready'))
        command('policy', 'hold')
        settle(args.settle_seconds)
        command('sim', 'lower')
        settle(args.settle_seconds)
        command('sim', 'release')
        for trial in range(1, args.trials + 1):
            command('policy', 'hold')
            command('sim', 'reset')
            event('robot_reset', trial)
            command('sim', 'record_start', trial=trial)
            command('policy', 'start_tracking_now', trial=trial)
            event('tracking_started', trial)
            wait_for(lambda: (read_json(session / 'policy_state.json').get('trial') == trial
                              and read_json(session / 'policy_state.json').get('reference_end_reached', False)),
                     timeout=args.frames / 50 * 4 + 30)
            event('reference_end_reached', trial)
            command('policy', 'hold')
            command('sim', 'record_stop')
        command('policy', 'hold')
    finally:
        for process in reversed(children):
            process.terminate()
        for process in children:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for stream in streams:
            stream.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', nargs='?', choices=['omni', 'current_pipeline'], default='current_pipeline')
    parser.add_argument('--worker', choices=['sim', 'policy'])
    parser.add_argument('--session', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--trials', type=int, default=1)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--frames', type=int, default=6574)
    parser.add_argument('--lower-steps', type=int, default=10)
    parser.add_argument('--settle-seconds', type=float, default=10.)
    parser.add_argument('--viewer', action='store_true')
    args = parser.parse_args()
    if args.trials < 1 or args.frames < 2 or args.lower_steps < 0 or args.settle_seconds < 0:
        parser.error('Invalid trial count, frame count or preparation duration')
    if args.worker:
        if args.session is None or args.model is None or args.reference is None:
            parser.error('Worker requires --session, --model and --reference')
        (simulation_worker if args.worker == 'sim' else policy_worker)(args)
    else:
        orchestrate(args)


if __name__ == '__main__':
    main()
