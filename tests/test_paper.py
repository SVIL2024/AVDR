import tempfile
from verify import check_integrals, csv_rows, NAMES
import unittest
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

from avdr.model import GAIN, K, decision, smooth
from tools.detection_ci import metric_by_draw
from verify import trial_flags, roster, checked, vector_scores
from weights import grid


class PaperChecks(unittest.TestCase):
    def test_tied_bootstrap(self):
        x=np.array([.8,.7,.8,.8,.7,.6])
        y=np.array([1,0,1,0,1,0],bool)
        groups=np.repeat(np.arange(3),2)
        w=np.array([[1,1,1],[2,0,1],[0,2,1]])
        for ap,func in [(True,average_precision_score),(False,roc_auc_score)]:
            want=[100*func(y,x,sample_weight=row[groups]) for row in w]
            np.testing.assert_allclose(metric_by_draw(x,y,groups,w,ap),want)

    def test_unequal_negative_groups(self):
        from verify import false_alarm_summary
        kinds = np.repeat([0, 1, 2], [450, 420, 140])
        rates = false_alarm_summary(kinds, [8, 35])
        self.assertEqual([round(rates[k]['percent'], 2) for k in
                          ('ordinary', 'mismatch', 'pooled')], [1.78, 8.33, 4.94])
        self.assertEqual(rates['pooled']['total'], 870)
        self.assertEqual(rates['pooled']['hits'], 43)
        with self.assertRaises(ValueError):
            false_alarm_summary(np.array([0, 2]), [1, 0])

    def test_score_boundaries(self):
        p=np.array([.1,.1,.9,.9])
        q=vector_scores(dict(lagovad=p,temporal_off=p,fixed_clap=p,temporal=p,
                             snippet_offsets=np.array([0,2,4])))
        for a in q.values():
            np.testing.assert_allclose(a,p)
        self.assertAlmostEqual(GAIN['gain'],K)

    def test_wrong_query_removes_credit(self):
        idx=np.array([0,0,0,0,1,1,1])
        roles=np.array([2,1,1,1,0,0,0])
        roster(idx,roles,np.array(list('abcdabc')))
        loc=np.full((7,3),-1)
        loc[0,0]=loc[1,0]=0
        flags=trial_flags(idx,roles,loc[:,0]>=0,loc,[np.array([True])]*7)
        self.assertTrue(flags[0,3])
        self.assertFalse(flags[0,4])
        loc[0,0]=1
        with self.assertRaises(ValueError):
            trial_flags(idx,roles,loc[:,0]>=0,loc,[np.array([True])]*7)

    def test_budget_summary(self):
        for split in ('xd','msad','ucf'):
            results={}
            for row in csv_rows('alarm_metrics'):
                if row['split']!=split:
                    continue
                budget='/'.join(format(float(row[k]),'g') for k in ('budget_normal','budget_mismatch'))
                results.setdefault(budget,{})[row['method']]=[int(row[k+'_hits']) for k in NAMES]
                totals=[int(row[k+'_total']) for k in NAMES[:3]]
            kinds=np.repeat([0,1,2],totals)
            self.assertEqual(len(check_integrals(split,results,kinds)),10)

    def test_file_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            (d/'target').mkdir()
            (d/'target/xd_point_predictions.npz').write_bytes(b'bad')
            with self.assertRaises(ValueError):
                checked(d,'target/xd_point_predictions.npz')
            v=np.ones((7,512),np.float32)
            np.save(d/'x.npy',v)
            def write(first):
                np.savez(d/'a.npz',video_id='a',audio_valid=np.ones(7,bool),
                         audio_features=v,audio_stream_count=1,frame_indices=first+8*np.arange(7))
            write(4)
            self.assertEqual(int(grid(d/'x.npy',d/'a.npz','a',7,True)[2].sum()),7)
            write(5)
            with self.assertRaises(ValueError):
                grid(d/'x.npy',d/'a.npz','a',7,True)
