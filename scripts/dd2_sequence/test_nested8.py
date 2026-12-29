import unittest
import torch
from nested8 import Nested, K, T, neighbors, augment


class Contract(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(202)
        self.x = torch.rand(3,T,K,64)
        self.a = torch.rand(3,T,16)
        self.net = Nested().eval()

    def test_causal(self):
        x,a = self.x.clone(),self.a.clone()
        x[:,4:] = 0
        a[:,4:] = 0
        for before,after in zip(self.net(self.x,self.a),self.net(x,a)):
            torch.testing.assert_close(before[:,:4],after[:,:4],rtol=0,atol=0)

    def test_silent_sites_really_skip_encoding(self):
        calls = []
        self.net.encode.register_forward_pre_hook(lambda m,args: calls.append(args[0].numel()//64))
        with torch.no_grad():
            self.net.wake[-1].weight.zero_()
            self.net.wake[-1].bias.fill_(-5)
        sparse,used,_ = self.net(self.x,self.a)
        self.assertEqual(sum(calls),len(self.x)*K)
        self.assertEqual(int(used.sum()),sum(calls))
        masked = self.net(self.x,self.a,'masked')[0]
        torch.testing.assert_close(sparse,masked)

    def test_mixed_masks(self):
        x = self.x.clone()
        x[:,:,::2] = 0
        with torch.no_grad():
            for p in self.net.wake.parameters():
                p.zero_()
            self.net.wake[0].weight[0,0] = 1
            self.net.wake[-1].weight[0,0] = 1
            self.net.wake[-1].bias.fill_(-1)
        out,m,_ = self.net(x,self.a)
        self.assertTrue(m[:,1:].any() and not m[:,1:].all())
        torch.testing.assert_close(out,self.net(x,self.a,'masked')[0])

    def test_single_independent(self):
        pred = self.net(self.x,self.a,'single')[0]
        last = self.net(self.x[:,-1:],self.a[:,-1:],'single')[0]
        torch.testing.assert_close(pred[:,-1:],last)

    def test_no_wrapped_neighbors(self):
        z = torch.zeros(1,K)
        z[0,7] = 1
        self.assertEqual(float(neighbors(z)[0,8]),0)

    def test_color_inversion(self):
        torch.testing.assert_close(self.net(self.x,self.a)[0],self.net(1-self.x,self.a)[0])


if __name__=='__main__':
    unittest.main()
