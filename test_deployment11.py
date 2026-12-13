import unittest
import numpy as np
from deployment11 import suggest,infer11

class TestServices(unittest.TestCase):
    def test_vote(self):
        full=(np.array(['a','b','c','d','e','f','g']), np.array(['350','50','80','20','500','150','700']),None,
              np.array([[v]*4 for v in (.2,.17,.4,.7,.8,.6,.51)]))
        old=dict.fromkeys('abcdefg','NONE')
        old['d']='15'
        score=np.array([.5,.9,.49,.95,.8,np.nan,.8])
        out=suggest(full,[0,1,2,3,5],score,old)['confirm_add']
        self.assertEqual(out,{**old,'a':'350'})
        self.assertEqual(old['a'],'NONE')

    def test_labels_rejected(self):
        with self.assertRaises(ValueError):
            infer11({},dict(a=dict(target='NONE')),None,None,{})

    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError):
            infer11({'x':dict(payload='[]')},{'y':dict(payload='[]')},None,None,{})
