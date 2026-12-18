"""Prevent method-key collisions or cross-process reuse in the publication table."""
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import pandas as pd
from cf_mimo.evaluation.step1 import write_json
from scripts.measure import tables_tcom_paper_final as tables


class PaperExportTest(TestCase):
    def test_method_labels_and_batch_mapping(self):
        self.assertEqual(len(set(tables.MAIN)),18)
        self.assertEqual(len(set(tables.EXTRA)),12)
        self.assertFalse(set(tables.MAIN) & set(tables.EXTRA))
        self.assertEqual(len(set(tables.NAMES.values())),18)
        self.assertEqual(len(tables.BATCH),8)
        self.assertEqual(tables.BATCH["L10_K30"],"ska30")
        self.assertNotIn("global_rzf",tables.BATCH)
        self.assertNotIn("rzf",tables.BATCH)
        for depth in tables.LAYERS:
            self.assertEqual(tables.NAMES[f"L{depth}_K30"],f"SKA-DGU (L={depth})")

    def test_reject_mixed_pid_core_or_samples(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(tables,"ROOT",Path(folder)):
            root=Path(folder)/"timing"
            write_json(root/"protocol.json",dict(pid=123,logical_cpu=6,run_id="single",batch=1,
                       warmup_id=0,omp=1,mkl=1,torch_threads=1,interop=1))
            rows=[dict(pid=123,logical_cpu=6,run_id="single",key=key,device=device,sample_id=i,
                       ms=1+i,abs_wsr_diff=0)
                  for device,keys in (("cpu",tables.MAIN+tables.EXTRA),("cuda",tables.MAIN[2:]))
                  for key in keys for i in range(20)]
            raw=pd.DataFrame(rows)
            raw.to_csv(root/"samples.csv",index=False)
            _,computed=tables.timings()
            self.assertEqual(computed.loc[("L10_K30","cuda"),"median"],10.5)
            for field,bad in (("pid",456),("logical_cpu",2),("sample_id",1)):
                with self.subTest(field=field):
                    changed=raw.copy()
                    changed.loc[0,field]=bad
                    changed.to_csv(root/"samples.csv",index=False)
                    with self.assertRaises(AssertionError):
                        tables.timings()
