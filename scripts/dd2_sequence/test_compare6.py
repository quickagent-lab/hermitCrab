import unittest
import torch
from compare6 import BACK,FWD,OFFSETS,K,Compare,align,move,patches,target


class Registration(unittest.TestCase):
    def test_shift_recovery(self):
        torch.manual_seed(0)
        z = torch.nn.functional.normalize(torch.randn(len(OFFSETS),K,32),dim=-1)
        shifts = torch.arange(len(OFFSETS))
        got,q = align(z,move(z,FWD))
        self.assertTrue(torch.equal(got,shifts))
        self.assertTrue(torch.equal(q,z))

    def test_patch_order(self):
        x = torch.zeros(1,3,96,128)
        x[:,:,8:16,16:24] = 255
        p = patches(x)
        self.assertEqual(p[:,18].min(),1)
        self.assertEqual(p.sum(),3*64)
        self.assertEqual(move(move(p,FWD[5:6]),BACK[5:6]).sum(),3*64)

    def test_inverted_shifted_scene(self):
        torch.manual_seed(4)
        net = Compare()
        x = torch.rand(2,K,3,64)
        p = net.history(net.encode(x))
        q = net.history(net.encode(move(1-x,FWD[:2])))
        torch.testing.assert_close(p,q,atol=1e-6,rtol=1e-5)

    def test_action_swap(self):
        wait = torch.zeros(2,3,3,96,128,dtype=torch.uint8)
        arms = torch.stack((wait,255-wait),1)
        y = target(wait,arms)
        torch.testing.assert_close(y[:,0],torch.zeros(2,3))
        torch.testing.assert_close(y[:,1],torch.ones(2,3))
        self.assertTrue(torch.equal(target(wait,arms.flip(1)),y.flip(1)))


if __name__=='__main__':
    unittest.main()
