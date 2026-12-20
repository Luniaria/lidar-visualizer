"""Regression checks for 2017 graph merging, interlacing, and adaptations."""
import unittest
import numpy as np

from clustering.core import ClusterInput, run_cluster
from clustering.vilarino import segment_weighted_graph, vilarino_cluster, weighted_edges


def scan(xyz, rows=None, cols=None, shape=(1, 10),
         intensity=None, reflectivity=None):
    xyz = np.asarray(xyz, dtype=float)
    n = len(xyz)
    return ClusterInput(
        xyz=xyz,
        rows=np.arange(n) if rows is None else np.asarray(rows),
        columns=np.arange(n) if cols is None else np.asarray(cols),
        scan_shape=shape,
        intensity=np.asarray(intensity, dtype=float) if intensity is not None else None,
        reflectivity=np.asarray(reflectivity, dtype=float) if reflectivity is not None else None,
    )


class VilariñoTests(unittest.TestCase):
    def test_weighted_squared_euclidean_and_symmetry(self):
        d = scan([[0, 0, 0], [2, 0, 0]], rows=[0, 0], cols=[0, 1], shape=(1, 2),
                 intensity=[0, 4])
        edges, weight = weighted_edges(d, neighbors=1, wx=0.5, wy=0.5,
                                       wz=1, wr=.1, radiometric_scale=.5)
        np.testing.assert_array_equal(edges, [[0, 1]])
        self.assertAlmostEqual(weight[0], 0.5 * 4 + .1 * 4)

    def test_merging_uses_internal_mst_max_and_size(self):
        # 0--1 (w=1) and 1--2 (w=1.5), K=2.5.
        # First accepted, second accepted only with internal edge w=1.
        e = np.array([[0, 1], [1, 2]], dtype=int)
        weights = np.array([1., 1.5])
        out = segment_weighted_graph(3, e, weights, calibration=2.5)
        self.assertEqual(len(np.unique(out)), 1)
        # At K=1.8 the second edge fails: singleton bound 1.8,
        # component bound 1 + 1.8/2 = 1.9 (still accepted) -- check
        # K=1.1 instead: second edge exceeds singleton bound.
        out2 = segment_weighted_graph(3, e, weights, calibration=1.1)
        self.assertEqual(out2[0], out2[1])
        self.assertNotEqual(out2[1], out2[2])

    def test_strict_threshold_and_singletons_retained(self):
        e = np.array([[0, 1]])
        w = np.array([1.0])
        np.testing.assert_array_equal(segment_weighted_graph(3, e, w, calibration=1), [0, 1, 2])
        out = segment_weighted_graph(3, e, w, calibration=1.01)
        self.assertEqual(out[0], out[1])
        self.assertNotEqual(out[1], out[2])

    def test_piecewise_calibration_follows_edge_mean_and_xi(self):
        # Mean = 5.5; K=10 for low-weight edge, K=5 for high-weight.
        e = np.array([[0, 1], [2, 3]])
        w = np.array([1.0, 10.0])
        labels = segment_weighted_graph(4, e, w, calibration=10,
                                       offset_model='paper_piecewise', xi=20000)
        self.assertEqual(labels[0], labels[1])
        self.assertNotEqual(labels[2], labels[3])
        # xi 1 cuts the offset by factor ten once two vertices are merged.
        e = np.array([[0, 1], [1, 2]])
        w = np.array([1.0, 1.5])
        low = segment_weighted_graph(3, e, w, calibration=2.0,
                                      offset_model='paper_piecewise', xi=1)
        high = segment_weighted_graph(3, e, w, calibration=2.0,
                                       offset_model='size')
        self.assertEqual(len(np.unique(low)), 2)
        self.assertEqual(len(np.unique(high)), 1)

    def test_interlaced_partition_intersection(self):
        edges = np.array([[0, 1], [1, 2], [2, 3]])
        w = np.array([1.0, 2.0, 3.0])
        single = segment_weighted_graph(4, edges, w, calibration=10,
                                        interlaced_parts=1)
        inter = segment_weighted_graph(4, edges, w, calibration=10,
                                       interlaced_parts=2)
        self.assertEqual(len(np.unique(single)), 1)
        self.assertEqual(len(np.unique(inter)), 4)
        self.assertEqual(len(segment_weighted_graph(0, np.empty((0,2), dtype=int),
                                                    np.empty(0))), 0)

    def test_scan_neighbours_do_not_jump_empty_cells(self):
        d = scan([[1, 0, 0], [1.2, 0, 0]], rows=[0, 0],
                 cols=[0, 2], shape=(1, 3), reflectivity=[900, 901])
        edges, _ = weighted_edges(d, graph='scan4', radiometric='reflectivity')
        self.assertEqual(len(edges), 0)
        edges, _ = weighted_edges(d, graph='knn4d', radiometric='reflectivity',
                                  neighbors=1)
        np.testing.assert_array_equal(edges, [[0, 1]])

    def test_original_and_adapted_features_distinct(self):
        d = scan([[1, 0, 0], [1.1, 0, 0]], rows=[0, 0], cols=[0, 1],
                 shape=(1,2), intensity=[5, 5], reflectivity=[100, 1000])
        e0, w0 = weighted_edges(d, graph='knn4d', neighbors=1,
                                radiometric='intensity')
        e1, w1 = weighted_edges(d, graph='knn4d', neighbors=1,
                                radiometric='reflectivity')
        np.testing.assert_array_equal(e0, e1)
        self.assertGreater(w1[0], w0[0])
        self.assertEqual(len(np.unique(vilarino_cluster(d, graph='knn4d', neighbors=1,
                             radiometric='intensity', calibration=1))), 1)
        self.assertEqual(len(np.unique(vilarino_cluster(d, graph='knn4d', neighbors=1,
                             radiometric='reflectivity', calibration=1))), 2)

    def test_against_independent_small_graph_reference(self):
        rng = np.random.default_rng(72)
        n = 12
        edgelist = np.array([(i, j) for i in range(n) for j in range(i+1, n) if rng.random() < .4])
        weights = np.arange(1, len(edgelist)+1, dtype=float) / 4.0
        rng.shuffle(weights)
        order = np.lexsort((edgelist[:,1], edgelist[:,0], weights))
        sorted_edges, sorted_weights = edgelist[order], weights[order]

        def reference(p, calibration, piecewise):
            parts = []
            for phase in range(p):
                groups = [{i} for i in range(n)]
                internals = [0.0 for _ in range(n)]
                for idx in range(phase, len(sorted_edges), p):
                    a, b = sorted_edges[idx]
                    w = sorted_weights[idx]
                    i = next(i for i,g in enumerate(groups) if a in g)
                    j = next(i for i,g in enumerate(groups) if b in g)
                    if i == j:
                        continue
                    k = (calibration if not piecewise or w < sorted_weights.mean()
                         else calibration / 2.)
                    off_i = k/len(groups[i])/(10 if piecewise and len(groups[i]) > 3 else 1)
                    off_j = k/len(groups[j])/(10 if piecewise and len(groups[j]) > 3 else 1)
                    if w >= min(internals[i]+off_i, internals[j]+off_j):
                        continue
                    groups[i] |= groups[j]
                    internals[i] = max(internals[i], internals[j], w)
                    del groups[j]
                    del internals[j]
                assignment = np.array([next(j for j,g in enumerate(groups) if i in g)
                                       for i in range(n)])
                parts.append(assignment)
            expected = np.column_stack(parts)
            return np.unique(expected, axis=0, return_inverse=True)[1]

        for model in ('size', 'paper_piecewise'):
            for p in (1, 2, 4):
                actual = segment_weighted_graph(n, edgelist, weights,
                    calibration=3., offset_model=model, xi=3, interlaced_parts=p)
                expected = reference(p, 3., model=='paper_piecewise')
                np.testing.assert_array_equal(actual[:,None]==actual[None,:],
                                              expected[:,None]==expected[None,:])

    def test_validation_and_output(self):
        d = scan([[1,0,0], [2,0,0]], rows=[0,0], cols=[0,1],
                 shape=(1,2), intensity=[0,0])
        result = run_cluster(d, lambda frame: vilarino_cluster(frame, neighbors=1))
        self.assertEqual(len(result.labels), 2)
        with self.assertRaises(ValueError):
            vilarino_cluster(d, radiometric='reflectivity')
        with self.assertRaises(ValueError):
            vilarino_cluster(d, neighbors=0)
        with self.assertRaises(ValueError):
            segment_weighted_graph(2, np.array([[0, 2]]), np.array([.1]))


if __name__ == '__main__':
    unittest.main()
