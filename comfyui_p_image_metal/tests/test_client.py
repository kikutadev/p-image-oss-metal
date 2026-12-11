import importlib.util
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
