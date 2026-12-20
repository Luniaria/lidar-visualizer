"""Controlled comparison guarantees identical graph topology and valid partitions."""
import unittest
import numpy as np

from clustering.core import ClusterInput
from clustering.flic import flic_cluster
from clustering.scan_ablation import scan_ablation_cluster, scan_graph_edges
from clustering.vilarino import weighted_edges, segment_weighted_graph


def sample():
    # Use rays with strictly increasing range and physical point-to-point distances.
    xyz = np.array([[1.,0.,0.], [1.3,0.,0.], [1.7,0.,0.], [2.2,0.,0.], [2.4,0.,0.]])
    return ClusterInput(xyz=xyz, rows=np.zeros(5,dtype=int), columns=np.arange(5),
                        scan_shape=(1,6), intensity=None,
                        reflectivity=np.array([100.,101.,102.,800.,805.]))


class ScanAblationTests(unittest.TestCase):
    def test_shared_edge_set(self):
        d=sample()
        edges, weights=scan_graph_edges(d)
        alt, _=weighted_edges(d, graph='scan4', radiometric='reflectivity',
                              radiometric_scale=0.01, wx=1, wy=1, wz=1, wr=1)
        np.testing.assert_array_equal(edges, alt)
        np.testing.assert_allclose(weights, [.09,.16,.25,.04], rtol=0, atol=1e-12)

    def test_adaptive_geometry_matches_original_fh(self):
        d=sample()
        e,w=scan_graph_edges(d)
        for K in (.02,.05,.2,.5,2.0):
            actual=scan_ablation_cluster(d,variant='A',calibration=K)
            expected=segment_weighted_graph(len(d.xyz),e,w,calibration=K)
            np.testing.assert_array_equal(actual==actual[:,None],expected==expected[:,None])

    def test_adaptive_reflectivity_zero_scale_equals_geometry(self):
        d=sample()
        A=scan_ablation_cluster(d,variant='A',calibration=.5)
        B=scan_ablation_cluster(d,variant='B',calibration=.5,reflectivity_scale=0)
        np.testing.assert_array_equal(A[:,None]==A,B[:,None]==B)

    def test_fixed_geometry_same_as_flic_no_maps(self):
        d=sample()
        for dist in (.21,.36,.52,.82):
            C=scan_ablation_cluster(d,variant='C',distance_m=dist)
            F=flic_cluster(d,distance_m=dist,map_connections=0)
            np.testing.assert_array_equal(C[:,None]==C,F[:,None]==F)

    def test_fixed_reflectivity_same_as_flic_no_maps(self):
        d=sample()
        for dist in (.35,.8):
            for t in (2.,10.,1000.):
                D=scan_ablation_cluster(d,variant='D',distance_m=dist,reflectivity_threshold=t)
                F=flic_cluster(d,distance_m=dist,map_connections=0,reflectivity_threshold=t)
                np.testing.assert_array_equal(D[:,None]==D,F[:,None]==F)

    def test_large_reflectivity_jump_affects_both_radiometric_variants(self):
        d=sample()
        a=scan_ablation_cluster(d,variant='A',calibration=5)
        b=scan_ablation_cluster(d,variant='B',calibration=5,reflectivity_scale=.1)
        self.assertEqual(len(np.unique(a)),1)
        self.assertGreater(len(np.unique(b)),1)
        c=scan_ablation_cluster(d,variant='C',distance_m=.6)
        D=scan_ablation_cluster(d,variant='D',distance_m=.6,reflectivity_threshold=10)
        self.assertEqual(len(np.unique(c)),1)
        self.assertGreater(len(np.unique(D)),1)

    def test_all_measurements_retained_and_no_cross_gap(self):
        d=sample()
        for v in 'ABCD':
            result=scan_ablation_cluster(d,variant=v)
            self.assertEqual(result.shape,(5,))
            self.assertTrue(np.issubdtype(result.dtype,np.integer))
            self.assertTrue(np.all(result>=0))
        gap = ClusterInput(d.xyz, d.rows, np.array([0,1,3,4,5]),
                           (1,6), d.intensity, d.reflectivity)
        e,w=scan_graph_edges(gap)
        self.assertNotIn((1,2), set(map(tuple,e)))
        self.assertEqual(len(e), 3)

    def test_radiometry_required_for_b_and_d(self):
        d=sample()
        d=ClusterInput(d.xyz,d.rows,d.columns,d.scan_shape,None,None)
        for v in 'BD':
            with self.assertRaises(ValueError):
                scan_ablation_cluster(d,variant=v)

if __name__=='__main__':
    unittest.main()
