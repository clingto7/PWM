import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.indoor_static.panorama_rotation_audit import fit_rotation, audit_six_views, SCHEMA


class PanoramaRotationTests(unittest.TestCase):
    def test_synthetic_rotation_recovers_calibrated_rotation(self):
        rng = np.random.default_rng(7)
        k = np.array([[700.,0,320],[0,700,240],[0,0,1.]])
        angle = .18
        r = np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]])
        rays = rng.normal(size=(100,3)); rays[:,2] += 5
        target_rays = rays @ r.T
        def pix(q):
            h=q @ k.T; return h[:,:2]/h[:,2,None]
        result=fit_rotation(pix(rays),pix(target_rays),k)
        self.assertEqual(result['status'],'accepted',result)
        self.assertTrue(np.allclose(result['rotation_source_to_target'],r,atol=.015))

    def test_degenerate_and_low_correspondence_abstain(self):
        k=np.eye(3); p=np.zeros((20,2))
        r=fit_rotation(p,p,k)
        self.assertEqual(r['status'],'abstained')
        p=np.arange(12,dtype=float).reshape(6,2)
        self.assertEqual(fit_rotation(p,p,k)['reason'],'insufficient_matches')

    def test_sparse_consensus_does_not_certify_repeated_texture(self):
        rng = np.random.default_rng(12)
        k = np.array([[160., 0, 160.], [0, 160., 120.], [0, 0, 1.]])
        good = rng.uniform([50, 40], [260, 200], size=(20, 2))
        bad_source = rng.uniform([0, 0], [320, 240], size=(60, 2))
        bad_target = rng.uniform([0, 0], [320, 240], size=(60, 2))
        result = fit_rotation(np.vstack((good, bad_source)),
                              np.vstack((good, bad_target)), k)
        self.assertEqual(result['status'], 'abstained', result)

    def test_localized_matches_do_not_certify_rotation(self):
        rng = np.random.default_rng(16)
        k = np.array([[160., 0, 160.], [0, 160., 120.], [0, 0, 1.]])
        points = rng.uniform([145, 105], [155, 115], size=(24, 2))
        result = fit_rotation(points, points, k)
        self.assertEqual(result['reason'], 'localized_inlier_geometry', result)

    def test_six_view_bound_and_da3_independent_lineage(self):
        with self.assertRaisesRegex(ValueError,'exactly six'):
            audit_six_views([np.zeros((16,16,3),np.uint8)]*5,np.eye(3))
        # Source-level lineage guard: no Doom diagnostic or engine-truth API
        # may be wired into this RGB audit.
        source=Path(__file__).with_name('panorama_rotation_audit.py').read_text()
        self.assertNotIn('engine_truth',source)
        self.assertNotIn('doom_diagnostic',source)
        self.assertEqual(SCHEMA,'pwm.six-view-rgb-rotation-audit.v1')


if __name__=='__main__': unittest.main()
