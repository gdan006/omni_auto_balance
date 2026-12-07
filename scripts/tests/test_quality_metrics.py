import json
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from quality_metrics import reference_quality, utility
from aggregate_quality import aggregate

ROOT=Path(__file__).resolve().parents[2]

class QualityTests(unittest.TestCase):
    def test_derivative_does_not_cross_reset(self):
        derivative=utility('hardware_metrics').derivative
        values=np.array([[0.],[1.],[100.],[101.],[102.]])
        starts=np.array([True,False,True,False,False])
        a=derivative(values,starts,.5)
        self.assertTrue(np.isnan(a[0,0]) and np.isnan(a[2,0]))
        np.testing.assert_array_equal(a[[1,3,4],0],[2.,2.,2.])
        jerk=derivative(a,starts,.5)
        self.assertTrue(np.isnan(jerk[1,0]) and np.isnan(jerk[3,0]))

    def test_stationary_reference_has_zero_jerk_and_no_invented_support(self):
        import mujoco
        xml=ROOT/'src/holosoma_retargeting/holosoma_retargeting/models/g1/g1_29dof.xml'
        m=mujoco.MjModel.from_xml_path(str(xml))
        q=np.repeat(m.qpos0[None],5,axis=0);q[:,2]=2.
        names=[m.joint(i).name for i in range(1,m.njnt)]
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'motion.npz';np.savez(p,joint_pos=q,joint_names=names,fps=[50])
            r=reference_quality(p,xml,Path(folder)/'report')
            self.assertEqual(r['joint_jerk_rms_rad_s3'],0.)
            self.assertEqual(r['estimated_flight_fraction'],1.)
            self.assertIsNone(r['com_outside_estimated_hull_fraction'])

    def test_paired_prefix_uses_earlier_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for method,reset in [('omni',[False,True,False]),('current_pipeline',[False,False,False])]:
                p=root/method/'seed_01';p.mkdir(parents=True)
                (p/'quality_summary.json').write_text(json.dumps({'tracking':{'error':1.}}))
                (p/'stability_summary.json').write_text(json.dumps({'overall':{'slip':0.}}))
                (p/'summary.json').write_text(json.dumps({'resets':int(sum(reset))}))
                metrics={k:np.array([1.,2.,100.]) for k in ['joint_rmse_rad','aligned_body_mpjpe_m','max_ankle_z_error_m','max_wrist_z_error_m']}
                np.savez(p/'tracking.npz',**metrics,reset=reset,dt=.02)
            aggregate(root)
            import csv
            with (root/'quality_matched_prefix.csv').open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),2)
            self.assertTrue(all(int(r['samples'])==2 and float(r['joint_rmse_rad'])==1.5 for r in rows))

if __name__=='__main__':unittest.main()
