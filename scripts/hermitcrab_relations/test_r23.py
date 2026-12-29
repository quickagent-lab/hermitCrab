import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from r23_lab import BIN, compact, extract, features, numpy_query, rust_query
from r23_audit import summarize


class TestSlots(unittest.TestCase):
    def test_missing_slot(self):
        v = extract(['12345670']*3, ['01234567',None,'01234567'])
        np.testing.assert_array_equal(v['B'][1], np.zeros(64))
        self.assertFalse(np.array_equal(v['A'][0], v['B'][0]))
        for name in v:
            np.testing.assert_array_equal(v[name][0], v[name][2])
        np.testing.assert_array_equal(v['C'], np.c_[v['A'],v['B']])

    def test_ordered(self):
        a, b = np.zeros((2,1,64))
        a[0,1], b[0,8] = 1, 1
        v = features(a, b, None)['D']
        self.assertEqual((v[0,128], v[0,201]), (1,1))
        self.assertEqual(v[0,192], 0)

    def test_standalone(self):
        rng = np.random.default_rng(9)
        a, b = rng.normal(size=(2,128,64))
        blob = compact(a,b,rng.normal(size=(128,128)))
        self.assertEqual(len(blob), 147976)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'toy.r23h'
            path.write_bytes(blob)
            q = rust_query(path, a[:3], b[:3])
            np.testing.assert_allclose(q, numpy_query(blob,a[:3],b[:3]), atol=1e-6)
            np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-6)

    def test_truncation(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'bad.r23h'
            path.write_bytes(b'R23H0001')
            p = subprocess.run([BIN, '--head-only', path], input=b'', capture_output=True)
            self.assertNotEqual(p.returncode,0)

    def test_gate_stop(self):
        scores = {k:np.ones((3,3,8)) for k in ('A','B','C','D','Q','linear','compact','native')}
        scores['compact'][:,0,0] = scores['compact'][:,1,1] = 5
        report = summarize(scores, np.array([[0,1]]*3))
        self.assertEqual(report['gates'], [False,True,False])
        self.assertEqual(report['confirmed'],0)
