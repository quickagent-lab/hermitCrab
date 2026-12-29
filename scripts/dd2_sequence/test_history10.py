import unittest
import torch
from history10 import Selector, sequential, rebuild, compose, SPAN
from factor10 import frozen, K, T, prepare, forward


class HistoryContract(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(87)
        torch.set_num_threads(1)
        self.net = frozen()
        self.s = Selector()
        self.x = torch.rand(5,T,K,64)
        self.x[:,:,::3] = 0
        self.a = torch.rand(5,T,16)
        self.ops = prepare(self.net,self.x,True)

    def decide(self,mode):
        return sequential(self.net,self.s,self.x,self.a,self.ops,mode)

    def test_future_cannot_change_decision(self):
        pred,route = self.decide('learned')
        self.x[2,1:] = 0
        self.x[3:] = 0
        self.a[2,1:] = 0
        self.a[3:] = 0
        self.ops = prepare(self.net,self.x,True)
        new,choice = self.decide('learned')
        torch.testing.assert_close(new.flatten(0,1)[:17],pred.flatten(0,1)[:17])
        self.assertTrue(torch.equal(route[:2],choice[:2]))

    def test_unbroken_parity(self):
        ops = prepare(self.net,self.x,False)
        actual = forward(self.net,ops,self.a,False)
        flat = self.x.flatten(0,1)[None]
        ref,m,_ = self.net(flat,self.a.flatten(0,1)[None])
        self.assertTrue(torch.equal(m[0],ops[0].flatten(0,1)))
        torch.testing.assert_close(actual,ref.reshape_as(actual),rtol=0,atol=1e-4)

    def test_paired_refresh(self):
        # Random video activates all neighborhoods. Include a truly still interval.
        self.x[2:4] = self.x[1,-1].clone()
        self.ops = prepare(self.net,self.x,True)
        mask = prepare(self.net,self.x,False)[0]
        self.assertTrue(self.ops[0][:,0].all())
        self.assertTrue(torch.equal(mask[:,1:],self.ops[0][:,1:]))
        self.assertLess(int(mask.sum()),int(self.ops[0].sum()))

    def test_forced_routes(self):
        for mode in ('clear','keep'):
            ref = forward(self.net,self.ops,self.a,mode=='clear')
            torch.testing.assert_close(self.decide(mode)[0],ref)

    def test_ordered_rebuild(self):
        mask,lv,right = [v[0] for v in self.ops]
        expected = torch.zeros_like(lv[0])
        for t in range(T-SPAN,T):
            ids = mask[t]
            expected[ids] = compose(expected[ids],lv[t,ids],right[t,ids])
        torch.testing.assert_close(rebuild((mask,lv,right)),expected)
        self.assertFalse(torch.equal(expected,rebuild((mask.flip(0),lv.flip(0),right.flip(0)))))

    def test_disabled_choices(self):
        self.assertFalse((self.decide('no_replay')[1]==2).any())
        self.assertFalse((self.decide('no_keep')[1]==1).any())

    def test_signed_contrast(self):
        before,ids = self.decide('learned')
        self.x = 1-self.x
        self.ops = prepare(self.net,self.x,True)
        after,other = self.decide('learned')
        torch.testing.assert_close(before,after,rtol=0,atol=1e-4)
        self.assertTrue(torch.equal(ids,other))


if __name__=='__main__':
    unittest.main()
