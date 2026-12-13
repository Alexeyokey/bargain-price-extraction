import json
import unittest
from unittest.mock import patch
import numpy as np
import lease9,million9,solve_v9,offers9
from guard import check_rows

def row(text,seller='',category='Realty'):
    return {'vertical':category,'payload':json.dumps([{'side':True,'text':seller},{'side':False,'text':text}])}

class TestGrammar(unittest.TestCase):
    def test_period_backoff(self):
        rows={str(i):dict(row(f'{i} руб/мес.'),target=f'{i} руб/мес') for i in range(10,15)}
        rows.update({str(i):dict(row(f'{i} в месяц'),target=str(i)) for i in range(15,20)})
        model=lease9.fit(rows)
        held={'a':row('Предлагаю 30 000 руб/мес.'),'b':row('Предлагаю 30 000 в месяц')}
        out=lease9.apply(model,held,{'a':'30 000 руб','b':'30 000'})
        self.assertEqual(out,{'a':'30 000 руб/мес','b':'30 000'})
        check_rows(held,out)

    def test_split(self):
        rows={'a':row('3м 500 могу предложить'),'b':row('Дам 2 <skip> млн'), 'c':row('Спасибо','Дам 1 млн 200')}
        data=(['a','a','b'],['3','500','2'],[3,500,2],np.zeros((3,4)))
        old=dict.fromkeys(rows,'NONE')
        out=million9.apply(rows,data,old)
        self.assertEqual(out,{'a':'3м 500','b':'NONE','c':'NONE'})
        self.assertEqual(old,dict.fromkeys(rows,'NONE'))
        check_rows(rows,out)

    def test_service_agreement(self):
        x={'a':row('1500','', 'Services'),'b':row('2000','','Services'),'c':row('3000','','Services')}
        data=(np.array(list('abc')),np.array(['1500','2000','3000']),np.array([1500,2000,3000]),np.ones((3,4)))
        old=dict(a='NONE',b='NONE',c='3000')
        y={'quantity':dict.fromkeys(x,'NONE'),'special40-bid':dict(a='1500',b='2000',c='3000')}
        z={'estimate':dict(a='1500',b='NONE',c='3000')}
        with patch.object(solve_v9,'features',return_value={}),patch.object(solve_v9,'decide',return_value=y),patch.object(offers9,'apply',return_value=z):
            out=solve_v9.service_fix(x,data,old,None)
        self.assertEqual(out,dict(a='1500',b='NONE',c='NONE'))
        self.assertEqual(old,dict(a='NONE',b='NONE',c='3000'))

    def test_service_seeds(self):
        x=(np.array(['a','b','a']),np.array(['100','100','500']),np.array([100,100,500]),np.zeros((3,4)))
        rows={'a':row('100 500',category='Services'),'b':row('100')}
        with patch.object(solve_v9,'load',return_value=(*x[:3],np.ones((3,4)))):
            cfg=dict(turns=False,dual='services')
            with self.assertRaises(ValueError):solve_v9.inputs(x,cfg)
            p=solve_v9.inputs(x,cfg,rows)[3]
            np.testing.assert_array_equal(p[:,3],[.5,0,.5])
            self.assertFalse(x[3].any())

    def test_seed_mismatch(self):
        data=(np.array(['id']),np.array(['100']),np.array([100]),np.ones((1,4)))
        with patch.object(solve_v9,'load',return_value=(np.array(['another']),*data[1:])):
            with self.assertRaises(ValueError):
                solve_v9.inputs(data,dict(turns=False,dual=True))

if __name__=='__main__':unittest.main()
