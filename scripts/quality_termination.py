"""Record BadTrackingZOnly subconditions without changing its returned reset mask."""
from holosoma.managers.termination.terms.wbt import BadTrackingZOnly

class RecordedBadTrackingZOnly(BadTrackingZOnly):
    def __call__(self, env, **kwargs):
        result=super().__call__(env,**kwargs)
        c=env.command_manager.get_state('motion_command')
        flags=dict(reference_height=bool(self.bad_ref_pos(c)[0]),
                   reference_orientation=bool(self.bad_ref_ori(c)[0]),
                   tracked_body_height=bool(self.bad_motion_body_pos(c)[0]))
        errors=(c.body_pos_relative_w[0,self.bad_motion_body_pos_body_indexes,2]
                -c.robot_body_pos_w[0,self.bad_motion_body_pos_body_indexes,2]).abs().detach().cpu().tolist()
        env._quality_termination_detail=dict(subconditions_recorded=True,
            reference_frame=int(c.time_steps[0]),triggered_conditions=[k for k,v in flags.items() if v],
            reference_z_error_m=float((c.ref_pos_w[0,2]-c.robot_ref_pos_w[0,2]).abs()),
            body_z_errors_m=dict(zip(self.bad_motion_body_pos_body_names,errors)),
            violating_bodies=[name for name,error in zip(self.bad_motion_body_pos_body_names,errors)
                              if error>self.bad_motion_body_pos_threshold])
        return result
