"""Small CPU checks, independent of a ROM. Point DD2_RUN at a resume directory."""
import unittest
import numpy as np
import torch
from sense import Sense, recurrence, targets
from train_sense import intent


class TestSense(unittest.TestCase):
    def test_online_prefix_and_decay(self):
        torch.manual_seed(47)
        net = Sense()
        with torch.no_grad():
            net.project[2].bias.fill_(.1)
        frames = np.zeros((80,768),dtype='u1')
        frames[48:] = np.arange(1,33,dtype='u1')[:,None]*5
        h = torch.randn(80,64)
        a = torch.randn(80,16)
        repeated = recurrence(frames)
        self.assertFalse(repeated[:4].any())
        mem = net.memory(h,a,repeated)
        offset = net(h,mem)
        self.assertTrue((offset[0]==0).all() and (offset[-1]==0).all())
        self.assertGreater(float(mem[47,-1]),.9)
        self.assertGreater(float(offset[47].detach().norm()),0)
        self.assertLessEqual(float(offset.detach().abs().max()),.055)
        # Current action and all future observations cannot reach today's slot.
        a[30:] *= -1
        frames[31:] = 0
        other = net.memory(h,a,recurrence(frames))
        self.assertTrue(torch.equal(mem[:31],other[:31]))
        self.assertFalse(torch.equal(mem[31],other[31]))

    def test_windows_and_terminal(self):
        t = np.zeros((180,88),dtype='f')
        t[:,82] = 8
        t[:,86] = 1
        signals = np.zeros((180,3),'f')
        signals[47,0] = 1
        signals[70,2] = 1
        signals[75,0] = 1
        y,valid = targets(t,signals,np.zeros(181))
        self.assertEqual(y[40,:,0].tolist(),[0.,1.,1.])
        self.assertEqual(y[60,:,1].tolist(),[0.,1.,1.])
        self.assertFalse(y[60,:,0].any())
        self.assertFalse(valid[-1].any())
        t[46,86] = 0
        _,valid = targets(t,signals,np.zeros(181))
        self.assertFalse(valid[40].any())

    def test_unsuccessful_repetition_is_not_free(self):
        y = torch.tensor([[[0.,0.,1.],[1.,0.,1.],[0.,0.,0.]]])
        self.assertEqual(intent(y,torch.ones(1,3)).tolist(),[[-1.,1.,0.]])


if __name__ == '__main__':
    unittest.main()
