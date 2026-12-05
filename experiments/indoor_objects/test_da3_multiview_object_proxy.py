import unittest
import json
import tempfile
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.indoor_static.da3_geometry import _validate_prediction
from experiments.indoor_objects import da3_multiview_object_proxy as proxy
from experiments.indoor_objects.da3_multiview_object_proxy import _infer, _positive_cells, _project_static_voxel


class MultiviewObjectProxyTests(unittest.TestCase):
    def fixture(self, translated=False):
        n,h,w=3,40,40
        depth=np.full((n,h,w),1.0)
        depth[:,5:35,5:35] = np.broadcast_to(1.7 + .01*np.arange(w)[None,5:35], (n,30,30))
        k=np.broadcast_to(np.array([[40.,0,20],[0,40,20],[0,0,1.]]),(n,3,3)).copy()
        ext=np.zeros((n,3,4)); ext[:,:,:3]=np.eye(3)
        # w2c translation makes camera centers move in shared coordinates.
        if translated: ext[:,0,3]=[0.,-.15,-.30]
        pred=_validate_prediction(depth,k,ext)
        mask=np.zeros((n,h,w),bool); mask[:,5:35,5:35]=True
        return pred,mask

    def supported_overlap_voxel(self,pred,mask):
        plane=np.array([0.,1.,0.,1.6]); size=.1
        proxy=_infer(mask,pred,plane,set(),size,1.,set(),True)
        dims=np.asarray(proxy['dimensions_m']); center=np.asarray(proxy['center_world_m'])
        normal=plane[:3]/np.linalg.norm(plane[:3]); offset=plane[3]/np.linalg.norm(plane[:3])
        axis_x=np.array([1.,0.,0.]); axis_x-=normal*(axis_x@normal); axis_x/=np.linalg.norm(axis_x)
        axis_z=np.cross(axis_x,normal); axis_z/=np.linalg.norm(axis_z); origin=-offset*normal
        fx=_positive_cells(center[0]-dims[0]/2,center[0]+dims[0]/2,size)
        fz=_positive_cells(center[2]-dims[2]/2,center[2]+dims[2]/2,size)
        fh=_positive_cells(0.,dims[1],size)
        for voxel in sorted((x,z,h) for x in fx for z in fz for h in fh):
            evidence=_project_static_voxel(voxel,pred,1.,size,origin,axis_x,normal,axis_z,mask,.15)
            if evidence['depth_agreement_frames']>=3:
                return voxel,evidence
        self.fail('fixture has no depth-supported projected object voxel')

    def test_positive_cells_preserve_face_touch_semantics(self):
        self.assertEqual(_positive_cells(.1,.2,.1),(1,))
        self.assertEqual(_positive_cells(.1,.3,.1),(1,2))

    def test_translated_cameras_are_transformed_in_one_shared_batch(self):
        pred,mask=self.fixture(True)
        floor={(x,z) for x in range(-20,21) for z in range(-20,21)}
        result=_infer(mask,pred,np.array([0.,1.,0.,1.6]),set(),.1,1.,floor,True)
        self.assertEqual(result['supporting_frames'],3)
        self.assertEqual(len(result['center_world_m']),3)
        self.assertEqual(len(result['per_frame_depth_samples']), 3)
        self.assertIn(result['mobility_reason'], {'supported_clearance_and_explicit_static_exclusion',
                                                   'incomplete_observed_floor_coverage',
                                                   'uncertain_support_or_static_geometry_overlap'})

    def test_static_positive_volume_overlap_and_floor_gaps_abstain(self):
        pred,mask=self.fixture()
        floor={(x,z) for x in range(-20,21) for z in range(-20,21)}
        clear=_infer(mask,pred,np.array([0.,1.,0.,1.6]),set(),.1,1.,floor,True)
        cells_x=_positive_cells(clear['center_world_m'][0]-clear['dimensions_m'][0]/2,
                                clear['center_world_m'][0]+clear['dimensions_m'][0]/2,.1)
        cells_z=_positive_cells(clear['center_world_m'][2]-clear['dimensions_m'][2]/2,
                                clear['center_world_m'][2]+clear['dimensions_m'][2]/2,.1)
        blocked=_infer(mask,pred,np.array([0.,1.,0.,1.6]),{(cells_x[0],cells_z[0],0)},.1,1.,floor,True)
        self.assertFalse(blocked['movable'])
        gap=_infer(mask,pred,np.array([0.,1.,0.,1.6]),set(),.1,1.,set(),True)
        self.assertFalse(gap['movable'])
        self.assertEqual(gap['mobility_reason'],'incomplete_observed_floor_coverage')

    def test_insufficient_multiview_evidence_abstains(self):
        pred,mask=self.fixture(); mask[1:]=False
        result=_infer(mask,pred,np.array([0.,1.,0.,0.]),set(),.1,1.,set(),True)
        self.assertFalse(result['movable'])
        self.assertEqual(result['mobility_reason'],'insufficient_multiview_depth_support')

    def test_occluded_object_support_does_not_change_player_floor(self):
        pred,mask=self.fixture()
        floor={(x,z) for x in range(-30,31) for z in range(-30,31)}
        clear=_infer(mask,pred,np.array([0.,1.,0.,.5]),set(),.1,1.,floor,True)
        cx,_,cz=clear['center_world_m'];sx,_,sz=clear['dimensions_m']
        xs=_positive_cells(cx-sx/2,cx+sx/2,.1)
        zs=_positive_cells(cz-sz/2,cz+sz/2,.1)
        occluded={(x,z) for x in xs[::2] for z in zs}
        observed=floor-occluded
        before=set(observed)
        result=_infer(mask,pred,np.array([0.,1.,0.,.5]),set(),.1,1.,observed,True)
        self.assertTrue(result['movable'])
        self.assertEqual(result['support_mode'],'inferred_object_only_from_floor_ring_and_contact')
        self.assertTrue(result['inferred_object_support_cells_xz'])
        self.assertEqual(observed,before)
        # A missing outer side is not treated as an occluded interior footprint.
        no_far_side=observed-{(x,max(zs)+1) for x in xs}
        blocked=_infer(mask,pred,np.array([0.,1.,0.,.5]),set(),.1,1.,no_far_side,True)
        self.assertFalse(blocked['movable'])
        self.assertEqual(blocked['support_mode'],'unsupported')

    def test_compact_depth_supported_residual_is_removed_from_static_overlap(self):
        pred,mask=self.fixture(); floor={(x,z) for x in range(-20,21) for z in range(-20,21)}
        voxel,_=self.supported_overlap_voxel(pred,mask)
        result=_infer(mask,pred,np.array([0.,1.,0.,1.6]),{voxel},.1,1.,floor,True)
        self.assertEqual(result['residual_object_voxels_xzh'],[list(voxel)])
        self.assertEqual(result['ignored_static_voxels_xzh'],[])
        self.assertFalse(result['static_overlap_evidence']['ignored_voxels'])
        self.assertEqual(result['static_overlap_evidence']['reclassified_voxels'][0]['depth_agreement_frames'],3)

    def test_architecture_connected_overlap_is_preserved(self):
        pred,mask=self.fixture(); floor={(x,z) for x in range(-20,21) for z in range(-20,21)}
        voxel,_=self.supported_overlap_voxel(pred,mask)
        wall={(voxel[0],voxel[1],h) for h in range(voxel[2]-10,voxel[2]+6)}
        result=_infer(mask,pred,np.array([0.,1.,0.,1.6]),wall,.1,1.,floor,True)
        self.assertIn(list(voxel),result['ignored_static_voxels_xzh'])
        evidence=next(row for row in result['static_overlap_evidence']['ignored_voxels']
                      if row['voxel_xzh']==list(voxel))
        self.assertEqual(evidence['ignored_reason'],'architecture_connected_component')
        self.assertFalse(result['movable'])

    def test_mask_hit_with_depth_mismatch_is_ignored(self):
        pred,mask=self.fixture()
        depth=pred.depth.copy()
        voxel,evidence=self.supported_overlap_voxel(pred,mask)
        for row in evidence['frame_evidence']:
            depth[row['frame_index'],row['pixel_xy'][1],row['pixel_xy'][0]]=3.0
        pred=SimpleNamespace(depth=depth,intrinsics=pred.intrinsics,extrinsics=pred.extrinsics)
        floor={(x,z) for x in range(-20,21) for z in range(-20,21)}
        result=_infer(mask,pred,np.array([0.,1.,0.,1.6]),{voxel},.1,1.,floor,True)
        self.assertEqual(result['residual_object_voxels_xzh'],[])
        evidence=result['static_overlap_evidence']['ignored_voxels'][0]
        self.assertEqual(evidence['selected_mask_frames'],3)
        self.assertEqual(evidence['depth_agreement_frames'],0)
        self.assertEqual(evidence['ignored_reason'],'insufficient_multiview_mask_depth_evidence')

    def test_checker_detects_tampered_voxel_evidence(self):
        expected={'schema':proxy.SCHEMA,'proxy':{'ignored_static_voxels_xzh':[[1,2,3]],
                  'static_overlap_evidence':{'depth_agreement_frames':3}}}
        with tempfile.TemporaryDirectory() as tmp:
            artifact=Path(tmp)/'proxy.json'
            tampered=json.loads(json.dumps(expected)); tampered['proxy']['static_overlap_evidence']['depth_agreement_frames']=4
            artifact.write_text(json.dumps(tampered))
            with patch.object(proxy,'build',return_value=expected):
                result=proxy.check(artifact,'assoc','proposals','rgb','da3','scene')
        self.assertEqual(result['status'],'failed')
        self.assertFalse(result['checks']['recomputed'])


if __name__=='__main__': unittest.main()
