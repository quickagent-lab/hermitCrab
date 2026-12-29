import unittest
from collections import Counter
from pathlib import Path
import numpy as np
from route_memory import merge, avoid, route_table, nearest, stable


class RouteTests(unittest.TestCase):
    def test_distinct_evidence_and_revision(self):
        s,g,p = {},Counter(),{}
        k = (1,5)
        for j in range(2):
            v = {k:Counter(seen=100,bad=100)}
            merge(s,g,p,(v,set(),{}),str(j))
            self.assertEqual(avoid(s[k]),j==1)
        v = {k:Counter(seen=8,bad=6,good=1)}
        merge(s,g,p,(v,set(),{}),'success')
        self.assertFalse(avoid(s[k]))

    def test_return_requires_forward_path(self):
        def row(bad):
            return dict(fail=['a','b'] if bad else [],useful=[] if bad else ['c'],neutral=0)
        stats = {(0,0):row(True),(2,3):row(False)}
        p = {(0,1):(1,np.ones(64),1),(1,2):(1,np.ones(64),2),(2,3):(3,np.ones(64),3)}
        g = Counter({(2,3,3):2,(2,4,4):2,(2,2,1):2,(1,1,0):2})
        self.assertEqual(route_table(stats,g,p)[0],{})
        g.update({(0,1,1):2,(1,2,2):2})
        routes,follow = route_table(stats,g,p)
        self.assertEqual(routes[0][:4],(1,2,2,1))
        self.assertEqual(follow[1][:2],(2,1))
        # A successful local alternative supersedes the detour.
        stats[0,6] = row(False)
        p[0,6] = (2,np.ones(64),-1)
        self.assertEqual(route_table(stats,g,p)[0][0][:4],(1,-1,0,6))

    def test_abstain_on_unknown_or_fleeting_view(self):
        z = np.eye(3,dtype='f')
        ids = nearest(z[[0,2,1,1,1]],z[:2])
        self.assertEqual(ids.tolist(),[0,-1,1,1,1])
        self.assertEqual(stable(ids).tolist(),[-1,-1,-1,-1,1])


if __name__=='__main__':
    unittest.main()
