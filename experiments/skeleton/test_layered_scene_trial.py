"""Checks for the offline layered outdoor-scene trial."""
import unittest

import numpy as np

from layered_scene_trial import (choose_collision_limit, choose_ground_masks, connected_road_mesh,
                                 padded_backdrop, sampled_mesh,
                                 extend_road_with_adjacent_proposal,
                                 fill_subject_road_occlusion)


class LayeredSceneTrialTest(unittest.TestCase):
    def test_ground_proposals_cover_core_without_absorbing_subject(self):
        core = np.zeros((20,20),bool)
        core[10:20,:] = True
        subject = np.zeros_like(core)
        subject[12:18,7:13] = True
        core[subject] = False
        left = np.zeros_like(core); left[10:20,:10] = True
        right = np.zeros_like(core); right[10:20,10:] = True
        left[subject] = False; right[subject] = False
        object_mask = subject.copy()
        selected, indices = choose_ground_masks(
            {1:left,2:right,3:object_mask},subject,core)
        self.assertEqual(set(indices),{1,2})
        self.assertTrue(np.all(selected[11]))
        self.assertFalse(np.any(selected & subject))

    def test_image_lattice_keeps_distant_surface_connected(self):
        row,col=np.indices((8,8))
        points=np.stack((col.astype(float),row.astype(float)*8,np.zeros((8,8))),axis=-1)
        vertices,_,faces=sampled_mesh(points,np.ones((8,8),bool),2)
        connected=connected_road_mesh(vertices,faces,(3,0))
        self.assertEqual(connected['forward_from_subject_m'],56)
        self.assertGreater(connected['area_m2'],300)

    def test_image_mesh_faces_camera(self):
        row,col=np.indices((4,4))
        ground=np.stack((col.astype(float),10-row.astype(float),
                         np.zeros((4,4))),axis=-1)
        vertices,_,faces=sampled_mesh(ground,np.ones((4,4),bool),1)
        normal=np.cross(vertices[faces[0,1]]-vertices[faces[0,0]],
                        vertices[faces[0,2]]-vertices[faces[0,0]])
        self.assertGreater(normal[2],0)
        backdrop=np.stack((col.astype(float),np.full((4,4),10.),
                           -row.astype(float)),axis=-1)
        vertices,_,faces=sampled_mesh(backdrop,np.ones((4,4),bool),1)
        normal=np.cross(vertices[faces[0,1]]-vertices[faces[0,0]],
                        vertices[faces[0,2]]-vertices[faces[0,0]])
        self.assertLess(normal[1],0)

    def test_subject_hole_is_filled_only_in_visual_backdrop(self):
        image=np.tile(np.arange(10,dtype=np.uint8)[None,:,None],(4,1,3))
        subject=np.zeros((4,10),bool);subject[1:3,3:7]=True
        filled,padding=padded_backdrop(image,subject,.2)
        self.assertEqual(padding,2)
        self.assertEqual(filled.shape,(4,14,3))
        self.assertTrue(np.all(filled[:,0]==filled[:,2]))
        self.assertTrue(np.all(filled[:,13]==filled[:,11]))
        self.assertGreater(int(filled[1,5,0]),2)
        self.assertLess(int(filled[1,5,0]),7)

    def test_visual_road_fills_subject_only_when_road_surrounds_it(self):
        road=np.zeros((3,12),bool)
        road[0,1:11]=True;road[0,4:8]=False
        road[1,1:4]=True
        subject=np.zeros_like(road);subject[0:2,4:8]=True
        filled=fill_subject_road_occlusion(road,subject)
        self.assertTrue(filled[0,5])
        self.assertFalse(filled[1,5])
        self.assertTrue(np.array_equal(road[1],filled[1]))

    def test_collision_limit_stops_at_depth_disagreement(self):
        bands = [
            {'ray_depth_m':[0,20], 'pixels':1000,
             'plane_residual_p90_m':.04, 'depth_ratio_error_p90':.02},
            {'ray_depth_m':[20,40], 'pixels':500,
             'plane_residual_p90_m':.3, 'depth_ratio_error_p90':.18},
            {'ray_depth_m':[40,60], 'pixels':200,
             'plane_residual_p90_m':.7, 'depth_ratio_error_p90':.4},
        ]
        self.assertEqual(choose_collision_limit(bands),40)

    def test_adjacent_far_road_bridges_narrow_segmentation_seam(self):
        near=np.zeros((40,80),bool); near[24:,5:75]=True
        far=np.zeros_like(near); far[13:21,22:48]=True
        tree=np.zeros_like(near); tree[:12,18:50]=True
        depth=np.full(near.shape,4.); depth[far]=22.; depth[tree]=30.
        joined,index=extend_road_with_adjacent_proposal(
            near,{2:far,3:tree},[1],np.zeros_like(near),depth)
        self.assertEqual(index,2)
        self.assertTrue(joined[22,30])
        self.assertFalse(joined[22,10])
        self.assertFalse(joined[10,30])


if __name__=='__main__':
    unittest.main()
