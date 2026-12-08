import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from inspection.browser import action
from inspection.data import fixtures,prepare,read
from inspection.evaluation import evaluate,rate
from inspection.models import route,train
from inspection.runtime import Station

class InspectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.home=Path(cls.tmp.name)
        cls.root=cls.home/'images'
        fixtures(cls.root)
        cls.m=prepare(cls.home/'manifest.json',cls.root,'synthetic')
        cls.active=train(cls.home,cls.m,'baseline')
        cls.shadow=train(cls.home,cls.m,'patchcore')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.db=self.home/(self._testMethodName+'.sqlite')
        self.s=Station(self.home,self.db)
        self.s.configure('set',self.active,self.shadow)
        self.addCleanup(self.s.db.close)

    def test_retry_release_and_verdict_survive_restart(self):
        self.s.replay('run')
        before=self.s.list('run')
        pending=next(r for r in before if r['decision']!='pass')
        self.assertEqual(len(before),48)
        self.assertTrue(all(r['shadow_decision'] for r in before))
        action(self.s,dict(action='verdict',run='run',item=pending['item'],value='good'))
        action(self.s,dict(action='promote'))
        self.assertEqual(self.s.release()['active'],self.shadow)
        self.assertEqual(self.s.replay('run'),0)
        self.s.replay('next',1)
        self.assertEqual(self.s.list('next')[0]['active'],self.shadow)
        action(self.s,dict(action='rollback'))
        with self.assertRaises(ValueError): self.s.verdict('run',pending['item'],'defective')
        other=Station(self.home,self.db)
        try:
            self.assertEqual(other.release()['active'],self.active)
            persisted=other.list('run')
            self.assertEqual(persisted[0]['active'],self.active)
            self.assertEqual(next(r for r in persisted if r['item']==pending['item'])['verdict'],'good')
        finally: other.db.close()

    def test_failed_input_and_failed_shadow(self):
        row=self.s.rows[0]
        self.s.inspect('damaged',dict(row,sha='wrong'))
        result=self.s.list('damaged')[0]
        self.assertEqual(result['decision'],'review')
        self.assertIsNone(result['score'])
        # Force candidate inference to fail on an image the active model passes.
        shadow=self.s.model(self.shadow)
        with patch.object(shadow,'score',side_effect=RuntimeError('candidate failed')):
            self.s.replay('shadow failure')
        rows=self.s.list('shadow failure')
        passed=next(r for r in rows if r['decision']=='pass')
        self.assertEqual(passed['shadow_reason'],'candidate failed')
        with self.assertRaises(ValueError): self.s.verdict('shadow failure',passed['item'],'good')
        with patch.object(self.s.model(self.active),'score',side_effect=RuntimeError('active failed')):
            self.s.inspect('active failure',row)
        self.assertEqual(self.s.list('active failure')[0]['decision'],'review')

    def test_boundaries_ties_and_uncertainty(self):
        self.assertEqual([route(s,[2,4]) for s in [1,2,3,4,5]],['pass','pass','review','review','priority review'])
        self.assertEqual(route(4,[4,4]),'pass')
        self.assertIsNone(rate(0,0)['rate'])
        self.assertLess(rate(6,6)['ci95'][0],.9)

    def test_report_and_immutable_calibration(self):
        meta=self.home/'bundles'/self.active/'bundle.json'
        before=meta.read_bytes()
        report=evaluate(self.home,[self.active,self.shadow])
        self.assertEqual(before,meta.read_bytes())
        self.assertEqual(report['kind'],'synthetic')
        self.assertEqual(report['metrics'][self.active]['all']['recall']['total'],12)
        self.assertIn('data:image/png;base64,',(self.home/'reports/viewer.html').read_text())
        self.assertEqual(self.s.list(self.active),[])

    def test_duplicate_and_missing_mask(self):
        extra=self.root/'validation/good/duplicate.png'
        extra.write_bytes(next((self.root/'train/good').glob('*.png')).read_bytes())
        try:
            with self.assertRaisesRegex(ValueError,'Duplicate'): prepare(self.home/'check',self.root)
        finally: extra.unlink()
        mask=next((self.root/'test_public/ground_truth/bad').glob('*.png'))
        hidden=mask.with_suffix('.hidden')
        mask.rename(hidden)
        try:
            with self.assertRaisesRegex(ValueError,'Missing ground truth'): prepare(self.home/'check',self.root)
        finally: hidden.rename(mask)
