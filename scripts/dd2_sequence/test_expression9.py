import tempfile
import unittest
from pathlib import Path
import torch
from expression9 import Expressions, gates, frozen, K, ROOT
from phrases9 import strings, fit_dictionary, reduce_once, pack_paths, bilateral


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.net = frozen()

    def setUp(self):
        torch.manual_seed(903)
        self.x = torch.rand(24,K,64)
        self.a = torch.rand(24,16)
        self.x[:,1] = self.x[:,0]
        self.mask = torch.ones(24,K,dtype=torch.bool)
        self.mask[7:10,:2] = False

    def test_order_and_context(self):
        self.x[1,2] = self.x[1,0]
        self.x[:2,3] = self.x[:2,0].flip(0)
        g = Expressions(self.x,self.mask)
        self.assertEqual(int(g.roots[1,0]),int(g.roots[1,1]))
        self.assertNotEqual(int(g.roots[1,0]),int(g.roots[1,2]))
        self.assertNotEqual(int(g.roots[1,0]),int(g.roots[1,3]))
        self.assertEqual(len(g.path(int(g.roots[-1,0]))),21)
        self.assertEqual(int(g.roots[9,0]),int(g.roots[6,0]))

    def test_revision_isolation(self):
        g = Expressions(self.x,self.mask)
        g.run(self.net,self.a)
        snapshot = g.states.clone()
        leaf = g.pairs[int(g.roots[6,2])][1]
        ids,values,links = g.revise(6,0,leaf)
        changed = self.x.clone()
        changed[6,0] = changed[6,2]
        full = Expressions(changed,self.mask)
        full.run(self.net,self.a)
        torch.testing.assert_close(full.states[full.roots[:,0]],values)
        self.assertTrue(torch.equal(snapshot,g.states))
        self.assertEqual(int(ids[6]),int(ids[9]))
        self.assertEqual(len(links),15)
        with self.assertRaises(ValueError):
            g.revise(8,0,leaf)

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'expr.pt'
            g = Expressions(self.x,gates(self.net,self.x))
            g.save(path,self.x,self.a,'fixture')
            restored,data = Expressions.load(path,self.net)
            self.assertTrue(torch.equal(g.run(self.net,self.a),restored.run(self.net,data['action'])))
            data['links'][1,0] = 1
            torch.save(data,path)
            with self.assertRaises(ValueError):
                Expressions.load(path,self.net)

    def test_cache_and_causality(self):
        active = gates(self.net,self.x)
        g = Expressions(self.x,active)
        pred = g.run(self.net,self.a)
        ref = Expressions(self.x,active,False).run(self.net,self.a)
        torch.testing.assert_close(pred,ref,rtol=0,atol=1e-5)
        self.x[14:] = 0
        other = Expressions(self.x,gates(self.net,self.x))
        torch.testing.assert_close(pred[:14],other.run(self.net,self.a)[:14],rtol=0,atol=1e-5)

    def test_nested_macros(self):
        g = Expressions(self.x[:2].repeat(12,1,1),self.mask)
        ids = {r.tobytes():i for i,r in enumerate(g.leaves.numpy())}
        rules = fit_dictionary(strings(g))
        book = dict(symbols=ids,stages=rules,weights=torch.load(ROOT/'macros.pt',weights_only=True)['weights'])
        self.assertLess(sum(map(len,pack_paths(g,book))),g.work)
        self.assertEqual(reduce_once([1,0],{(0,1):-1}),[1,0])

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'prefix.pt'
            mask = gates(self.net,self.x)
            g = Expressions(self.x[:9],mask[:9])
            g.run(self.net,self.a[:9])
            g.checkpoint(self.x[:9],self.a[:9],path,'fixture')
            inputs = (self.x[9:],self.a[9:])
            pred,roots,links,m = Expressions.resume(path,self.net,'fixture',*inputs)
            ref = self.net(self.x[None],self.a[None])[0][0,9:]
            torch.testing.assert_close(pred,ref,atol=1e-5,rtol=0)
            self.assertTrue(torch.equal(mask[9:],m))
            self.assertLess(int(roots.max()),len(g.links)+len(links))
            self.assertTrue(all(p<i+len(g.links) for i,(p,_) in enumerate(links)))
            with self.assertRaises(ValueError):
                Expressions.resume(path,self.net,'different',*inputs)

    def test_similarity_never_merges(self):
        g = Expressions(self.x,self.mask)
        before = g.run(self.net,self.a)
        bilateral(g)
        self.assertTrue(torch.equal(before,g.run(self.net,self.a)))


if __name__=='__main__':
    unittest.main()
