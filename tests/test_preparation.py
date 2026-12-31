import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
from preparation import protocol, audio
from prepare import stage_file

class FakeEncoder:
    batch=2
    def encode(self,windows):
        a=np.zeros((len(windows),512),np.float32)
        a[:,0]=1
        return a

class PreparationChecks(unittest.TestCase):
    def test_geometry(self):
        samples=np.full(48000*3,.1,np.float32)
        t=np.array([-.1,0.,.5,1.,2.,3.])
        r=audio.align(samples,0.,t,FakeEncoder())
        self.assertEqual(r["audio_valid"].tolist(),[False,True,True,True,True,False])
        self.assertTrue(np.all(r["audio_features"][~r["audio_valid"]]==0))
        self.assertTrue(np.all(r["audio_features"][r["audio_valid"],0]==1))
        zero=audio.align(np.zeros_like(samples),0.,t,FakeEncoder())
        self.assertFalse(zero["audio_valid"].any())
        self.assertFalse(audio.align(None,np.nan,t,FakeEncoder())["audio_valid"].any())
    def test_label_grid(self):
        y=protocol.label_grid([[.2,.5],[.8,1.1],[.4,.4]],10)
        self.assertEqual(np.flatnonzero(y).tolist(),[2,3,4,8,9])
        with self.assertRaises(ValueError):protocol.label_grid([[-.1,.2]],10)
    def test_manifest_reference_totals(self):
        r=protocol.ROSTER
        for split,n,eligible,roles in [('xd',800,797,[900,1359,453]),('msad',240,66,[360,357,119]),('ucf',290,45,[450,420,140])]:
            m=r[split]
            self.assertEqual(len(m["lengths"]),n)
            self.assertEqual(len(m["eligible"]),eligible)
            self.assertEqual(np.bincount([x[2] for x in m["requests"]]).tolist(),roles)
            self.assertEqual(len(set((x[0],x[1]) for x in m["requests"])),len(m["requests"]))
    def test_ucf_unverified_grid(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            v=root/"v.npy";p=root/"v.mp4"
            np.save(v,np.ones((8,512),np.float32))
            job=audio.Trial("ucf","some/v.mp4","Normal",p,v)
            with patch.object(audio,"stream_info",return_value=({},1)),patch.object(audio,"dev_grid",return_value=(np.array([],int),np.array([]),"visual_only_unverified_grid","grid mismatch")):
                info=audio.extract(job,root,FakeEncoder())
            with np.load(root/info["output_npz"]) as z:
                self.assertEqual(info["status"],"visual_only")
                self.assertEqual(info["valid_audio_points"],0)
                self.assertTrue(np.array_equal(z["frame_indices"],4+8*np.arange(8)))
                self.assertFalse(z["audio_valid"].any())
                self.assertFalse(z["audio_features"].any())
    def test_safe_stage(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);a=p/"a";b=p/"b";c=p/"c"
            a.write_text("a");c.write_text("c");stage_file(a,b)
            self.assertEqual(b.read_text(),"a")
            stage_file(a,b)
            with self.assertRaises(ValueError):stage_file(c,b)
            self.assertEqual(b.read_text(),"a")
    def test_hash_dtype_shape(self):
        a=np.arange(4,dtype=np.int32)
        self.assertNotEqual(protocol.array_sha(a),protocol.array_sha(a.reshape(2,2)))
        self.assertNotEqual(protocol.array_sha(a),protocol.array_sha(a.astype(np.int64)))
