import unittest
import torch
from track_cache import tracks, CENTERS, windows
from track7 import Track, Effect, appearance, base
from audit_track7 import win, motion


class TestShortTracks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        torch.set_num_threads(2)

    def test_stationary_not_scored(self):
        x = torch.randint(256,(1,3,96,128),dtype=torch.uint8)
        self.assertIsNone(tracks([x,x,x]))

    def test_translation_and_order(self):
        x = torch.randint(256,(1,3,96,128),dtype=torch.uint8)
        tiles,ids,_ = tracks([x,x.roll(4,-1),x.roll(8,-1)])
        self.assertGreater(len(ids),450)
        self.assertGreater(int(motion(ids).sum()),450)
        self.assertTrue((ids[:,2:]<len(CENTERS)).all())
        self.assertTrue((ids[:,2:].sort(1).values.diff(dim=1)>0).all())
        self.assertTrue((tiles[:,0]==tiles[:,2]).flatten(1).all(1).sum()>450)
        self.assertEqual(windows(x).shape,(1,21,29,3,16,16))

    def test_candidates_and_ties(self):
        x = torch.randn(5,10,128)
        net = Track()
        y = net(x)
        x[:,2:] = x[:,2:].flip(1)
        torch.testing.assert_close(net(x),y.flip(-1))
        self.assertFalse(win(torch.ones(5,8),torch.zeros(5,dtype=torch.long)).any())

    def test_inversion(self):
        x = torch.randint(256,(16,3,16,16),dtype=torch.uint8)
        n = base()
        torch.testing.assert_close(appearance(n,x,False),appearance(n,255-x,False),atol=2e-6,rtol=1e-5)

    def test_swapping_actions_swaps_maps(self):
        head = Effect()
        z,old = torch.randn(2,3,128,12,16)
        buttons = torch.randn(3,2,16)
        torch.testing.assert_close(head(z,old,buttons).flip(1),head(z,old,buttons.flip(1)))


if __name__=='__main__':
    unittest.main()
