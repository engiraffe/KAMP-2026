"""End-to-end synthetic input contract for independent analysis and the CLI."""
import hashlib
import importlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

from kamp_anomaly import process_interpretation
from kamp_anomaly.paths import ROOT


def csv(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data).to_csv(path, index=False)


def snapshot(paths):
    return {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


class PipelineTest(unittest.TestCase):
    def test_imports_do_not_run_pipeline(self):
        for script in (ROOT / "src/kamp_anomaly").glob("*.py"):
            importlib.import_module(f"kamp_anomaly.{script.stem}")

    def test_resume_reports_missing_manifest_and_prerequisite(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            env = {**os.environ, "KAMP_DATA_DIR": str(root), "KAMP_OUTPUT_DIR": str(root / "out")}
            cmd = [sys.executable, str(ROOT / "run_all.py"), "--from", "model_comparison"]
            missing = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, encoding="utf-8")
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("baseline_manifest.csv", missing.stderr)
            (root / "baseline_manifest.csv").touch()
            missing = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, encoding="utf-8")
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("preprocessed_data.csv", missing.stderr)

    def test_read_only_analysis_and_source_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            self.run_fixture(Path(folder))

    def run_fixture(self, root):
        import json

        artifacts = root / "outputs"
        output = root / "analysis"
        data = root / "data"
        status=[]
        for source, seg, label in [('normal','N0000',0), ('abnormal','A0001',1)]:
            for i in range(6):
                status.append(dict(source=source,segment_id=seg,source_row=i,pos_in_seg=9+i,seg_len=30,
                   label=label, eval_set=('TEST' if i<2 else ('OOF' if i<5 else np.nan)),
                   eval_status='not_evaluable' if i==5 else 'evaluated',
                   final_alarm=(1 if source=='abnormal' and i<2 else (1 if i==0 else 0)),
                   alarm_level=('경보' if (source=='abnormal' and i<2) or i==0 else ('주의' if source == 'normal' and i == 1 else '정상'))))
        for row in status:
            if row['eval_status']=='not_evaluable':
                row['final_alarm']=np.nan
                row['alarm_level']=np.nan
        # TEST 4 and OOF 6, one unassessed for each source
        test=[r for r in status if r['eval_set']=='TEST']
        for r in test:
            r['A_alarm']=int(r['final_alarm'])
            r['B_alarm']=int(r['final_alarm'])
            r['A_prob']=.9 if r['final_alarm'] else .1
            r['B_normal_pct']=99 if r['final_alarm'] else 10
        results=artifacts/'modeling'
        csv(results/'alarm_policy/test_predictions_final.csv',test)
        cfg={'A':{'model':'RandomForest','features':'F4_+H1잔차','threshold':.3},
             'B':{'model':'Mahalanobis','features':'F4_+H1잔차','threshold':140},
             'k':1,'final_rule':'A·B 모두 이상이면 즉시 경보'}
        (results/'alarm_policy/final_config.json').write_text(json.dumps(cfg,ensure_ascii=False), encoding='utf-8')
        csv(results/'alarm_policy/rows_final_status.csv',status)
        oo=[r for r in status if r['eval_set']=='OOF']
        csv(results/'oof_predictions_a.csv',[{**r,'alarm':int(r['final_alarm'])} for r in oo])
        csv(results/'oof_predictions_b.csv',[{**r,'alarm':int(r['final_alarm'])} for r in oo])
        csv(results/'alarm_policy/importance_family.csv',[dict(group='전류 크기',PR_AUC_drop_mean=.08)])
        csv(results/'alarm_policy/importance_feature.csv',[dict(group='cur_crest',PR_AUC_drop_mean=.006)])
        csv(results/'alarm_policy/ablation_table.csv',[dict(framework='A',model='RMS-IQR',features='F0_RMS',CV_PR_AUC=.55,TEST_F1=.76,TEST_Recall=.70,TEST_FalseAlarm=.006)])
        csv(results/'alarm_policy/policy_comparison.csv',
          [dict(eval_set=e,rule='A·B 모두(경보)',k=k,Recall=1.0 if k==1 else .9,F1=.98 if k==1 else .90,
                FalseAlarmRate=.002 if k==1 else .001, AbnSegDetectRate=1.0,NormSegFalseAlarmRate=.03)
           for e in ['OOF','TEST'] for k in [1,2]])
        csv(results/'error_analysis/comparison/common_reason_thresholds.csv',
            [{'metric':k,'value':v} for k,v in dict(H1_AI0_Q99=.05,H1_AI1_Q99=.05,H2_Q01=-.1,H2_Q99=.1,CURRENT_Q01=50,CURRENT_Q99=200).items()])
        csv(results/'error_analysis/comparison/common_cycle_context_by_segment.csv',
            [dict(source='abnormal',segment_id='A0001',cycle_context_available=True,cycle_timing_break=True,cycle_shape_break=True,
                  cycle_current_break=False,cycle_response_break=True)])
        raw=[]; man=[]
        for r in status:
            raw.append({k:r[k] for k in ['source','segment_id','source_row','seg_len']} | {'elapsed_sec':float(3650 if r['source']=='normal' else 10)})
            man.append({k:r[k] for k in ['source','segment_id','source_row']} |
                       dict(RMS_Detected=bool(r['source']=='abnormal'),H1_Residual_AI0=.08 if r['source']=='abnormal' else .01,
                            H1_Residual_AI1=.08 if r['source']=='abnormal' else .01,H2_ND=.02,H3_Current_Amplitude=99))
        csv(artifacts/'preprocessing/preprocessed_data.csv',raw)
        csv(root/'data/baseline_manifest.csv',man)

        # Tamper with a temporary copy so the repository's own modules remain untouched.
        copied = root / "checkout"
        shutil.copytree(ROOT / "src", copied / "src", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(ROOT / "configs", copied / "configs")
        model_module = copied / "src/kamp_anomaly/model_comparison.py"
        watched = [p for folder in (artifacts, data, copied) for p in folder.rglob("*") if p.is_file()]
        before = snapshot(watched)
        env = {**os.environ, "KAMP_DATA_DIR": str(data), "KAMP_OUTPUT_DIR": str(artifacts),
               "PYTHONPATH": str(copied / "src"), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
        cmd = [sys.executable, "-m", "kamp_anomaly.independent_analysis", "--output", str(output)]
        result = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(before, snapshot(watched))
        performance = pd.read_csv(output / "interpretation/condition_performance.csv")
        self.assertEqual(set(performance.eval_set), {"OOF", "TEST"})
        self.assertEqual(((performance.condition == "ALL") & (performance.eval_set == "TEST")).sum(), 1)
        decision = pd.read_csv(output / "decisions/operational_decision_all_rows.csv")
        self.assertEqual(len(decision), len(status))
        self.assertEqual(set(decision.operational_state), {"정상", "주의", "경보", "평가불가"})
        self.assertEqual(decision.operational_state.eq("경보").sum(), 3)
        self.assertFalse({"label", "source", "segment_id"} & set(decision))
        self.assertEqual(len(pd.read_csv(output / "decisions/policy_tradeoff_readonly.csv")), 4)

        blocked = subprocess.run(cmd[:-1] + [str(results)], cwd=root, env=env, capture_output=True, text=True, encoding="utf-8")
        self.assertNotEqual(blocked.returncode, 0)
        self.assertIn("protected path", blocked.stderr)
        self.assertEqual(before, snapshot(watched))

        model_module.write_bytes(model_module.read_bytes() + b"\n# tampered\n")
        blocked = subprocess.run(cmd[:-1] + [str(root / "tampered_outputs")], cwd=root, env=env, capture_output=True, text=True, encoding="utf-8")
        self.assertNotEqual(blocked.returncode, 0)
        self.assertIn("Model source hash mismatch", blocked.stderr)
        self.assertFalse((root / "tampered_outputs").exists())
