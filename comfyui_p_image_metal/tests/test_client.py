import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location("client",Path(__file__).resolve().parents[1]/"client.py")
client=importlib.util.module_from_spec(spec)
spec.loader.exec_module(client)

class ClientTests(unittest.TestCase):
    def test_manifest_seed_order_and_paths(self):
        entries=client.manifest(Path("/tmp/render"),"雪",768,1024,2**64-2,2)
        self.assertEqual([e["seed"] for e in entries],[2**64-2,2**64-1])
        self.assertEqual([e["output"] for e in entries],["/tmp/render/0.png","/tmp/render/1.png"])
    def test_input_bounds(self):
        client.validate("雪","q4-fast",768,1024,0,1)
        for args in [("","q4-fast",768,1024,0,1),("x","unknown",768,1024,0,1),
                     ("x","q4-fast",767,1024,0,1),("x","q4-fast",8192,8192,0,1),
                     ("x","q4-fast",768,1024,2**64-1,2),("x","q4-fast",2048,2048,0,8)]:
            with self.assertRaises(ValueError):
                client.validate(*args)
    def test_model_path_and_environment(self):
        with patch.dict("os.environ",{"P_IMAGE_MODEL_DIR":"/tmp/models","P_IMAGE_RESIDENT_BLOCKS":"50"}):
            self.assertEqual(client.model_dir(""),Path("/tmp/models").resolve())
            self.assertEqual(client.model_dir("/tmp/other"),Path("/tmp/other").resolve())
            self.assertNotIn("P_IMAGE_RESIDENT_BLOCKS",client.child_env())
    def test_sharded_model_cache_signature(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);exe=root/"binary";exe.write_bytes(b"x")
            cp=root/"dit-q4";cp.mkdir()
            for name in ("config.json","quant_config.json","a.safetensors","b.safetensors"):
                (cp/name).write_bytes(b"x")
            index=cp/"model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map":{"a":"a.safetensors","b":"b.safetensors","c":"a.safetensors"}}))
            with patch.object(client,"binary",return_value=exe):
                before=client.model_signatures(str(root),"q4-fast")
                self.assertEqual(len(before),6)
                file=cp/"b.safetensors";temp=cp/"replace"
                temp.write_bytes(b"y");os.utime(temp,ns=(before[-1][2],before[-1][2]));temp.replace(file)
                self.assertNotEqual(before,client.model_signatures(str(root),"q4-fast"))
                index.write_text(json.dumps({"weight_map":{"x":"../outside.safetensors"}}))
                with self.assertRaises(ValueError):client.model_signatures(str(root),"q4-fast")
    def test_progress_and_error(self):
        with tempfile.TemporaryDirectory() as d:
            log=Path(d)/"log";events=[]
            client.run([sys.executable,"-c","import time;print('denoise 1/8: 0.1s',flush=True);time.sleep(.5)"],log,lambda:None,lambda x,y:events.append(x),8)
            self.assertIn(1,events);self.assertEqual(events[-1],8)
            with self.assertRaisesRegex(RuntimeError,"specific error"):
                client.run([sys.executable,"-c","import sys;print('specific error');sys.exit(1)"],log,lambda:None,lambda *_:None,8)
    def test_interrupt(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);marker=root/"late";ready=root/"ready"
            def interrupt():
                if ready.exists(): raise InterruptedError()
            script="import pathlib,sys,time;pathlib.Path(sys.argv[1]).touch();time.sleep(1);pathlib.Path(sys.argv[2]).touch()"
            with self.assertRaises(InterruptedError):
                client.run([sys.executable,"-c",script,str(ready),str(marker)],root/"log",interrupt,lambda *_:None,8)
            time.sleep(1.1)
            self.assertFalse(marker.exists())

if __name__=="__main__":unittest.main()
