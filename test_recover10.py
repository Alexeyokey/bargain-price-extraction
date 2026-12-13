import json
import unittest
from unittest.mock import patch
import numpy as np
from recover10 import run,restore
from deployment10 import reconcile

class RecoveryTests(unittest.TestCase):
    def setUp(self):
        cats=['Services','Goods','Realty','Transport','Services','Goods']
        self.rows={str(i):dict(vertical=c,payload=json.dumps([dict(side=True,text='2000'),dict(side=False,text='1100')])) for i,c in enumerate(cats)}
        scores=np.array([[.03,.59,.59,.03],[.2,.2,.2,.9],[.1,.1,.1,.99],[.3,.3,.3,.95],[.03,.59,.59,.03],[.95,.1,.1,.1]])
        self.data=(np.array(list(self.rows)),np.array(['1100']*6),np.array([1100]*6),scores)
        self.old=dict.fromkeys(self.rows,'NONE')
        self.recipe=dict(Services=['trees',0],Goods=['neural',0],Transport=['neural',0])

    def test_restore(self):
        with patch('recover10.adjust',side_effect=lambda r,d:np.zeros(len(d[0]))):
            out=run(self.rows,self.data,self.old,None,self.recipe)
        self.assertEqual(list(out),list(self.rows))
        self.assertEqual(list(out.values()),['1100','1100','NONE','1100','1100','NONE'])
        self.assertEqual(set(self.old.values()),{'NONE'})

    def test_two_vetoes(self):
        x={**self.old,'0':'1100'}
        y={**self.old,'2':'1100'}
        result=reconcile(self.rows,self.data,None,x,y,self.recipe)
        self.assertEqual(result['0'],'NONE')
        self.assertEqual(result['2'],'1100')

    def test_empty(self):
        self.assertEqual(run({},tuple(x[:0] for x in self.data),{},None,self.recipe),{})
        self.assertEqual(run(self.rows,self.data,self.old,None,{}),self.old)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            restore(self.rows,self.data,self.old,None,'bad')
        with self.assertRaises(ValueError):
            restore({**self.rows,'1':dict(self.rows['1'],target='1100')},self.data,self.old,None,'trees')
if __name__=='__main__':unittest.main()
