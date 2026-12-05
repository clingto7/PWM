import unittest
from types import SimpleNamespace
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'indoor_static'))
from da3_geometry import _validate_prediction
from da3_multiview_object_proxy import _infer, _positive_cells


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


if __name__=='__main__': unittest.main()
