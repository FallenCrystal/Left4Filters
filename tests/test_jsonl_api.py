import base64
import http.client
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from deploy import jsonl_api, l4filter, server

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = REPO_ROOT / "deploy"


def _make_png_bytes(color: str = "#c0c4c8") -> bytes:
    buf = io.BytesIO()
    with Image.new("RGB", (64, 64), color) as img:
        img.save(buf, format="PNG")
    return buf.getvalue()


class FakeClassifier:
    def __init__(self) -> None:
        self.config = {"model_name": "Left4FiltersModel", "version": "1.1.0"}
        self.vision_provider = "CPUExecutionProvider"
        self.calls: list[dict] = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("image") == "missing.png":
            raise FileNotFoundError("missing.png")
        return {
            "prob": 0.125,
            "gore_prob": 0.05,
            "nsfw_prob": 0.025,
            "corpse_prob": 0.0,
            "corpse_pile_prob": 0.0,
            **({"evidence": []} if kwargs.get("explain") else {}),
        }


class JsonlApiUnitTests(unittest.TestCase):
    def test_ready_health_predict_errors_and_shutdown(self):
        clf = FakeClassifier()
        png_bytes = _make_png_bytes()
        png_b64 = base64.b64encode(png_bytes).decode("ascii")
        lines = [
            "",
            "   ",
            json.dumps({"id": "h1", "op": "health"}),
            json.dumps({"id": 0, "title": "Safe Addon", "tags": ["UI"], "explain": True}),
            json.dumps({"id": "b64", "op": "predict", "image_base64": png_b64, "texts": ["extra"]}),
            json.dumps({"id": "path", "image": "cover.png", "images": ["g1.png", "g2.png"]}),
            "not valid json",
            "[1, 2, 3]",
            '{"id": "nan", "title": NaN}',
            json.dumps({"id": "bad_op", "op": "unknown"}),
            json.dumps({"id": "both", "image": "a.png", "image_base64": png_b64}),
            json.dumps({"id": "both_list", "images": ["a.png"], "images_base64": [png_b64]}),
            json.dumps({"id": "bad_tags", "tags": "Textures"}),
            json.dumps({"id": "missing", "image": "missing.png"}),
            json.dumps({"id": "bye", "op": "shutdown"}),
            json.dumps({"id": "after_bye", "op": "health"}),
        ]
        stdin = io.StringIO("\n".join(lines) + "\n")
        stdout = io.StringIO()

        jsonl_api.serve_jsonl(clf, stdin=stdin, stdout=stdout)

        responses = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual(responses[0], {
            "event": "ready",
            "model": "Left4FiltersModel",
            "version": "1.1.0",
            "vision_provider": "CPUExecutionProvider",
        })
        self.assertEqual(responses[1], {
            "status": "ok",
            "model": "Left4FiltersModel",
            "version": "1.1.0",
            "vision_provider": "CPUExecutionProvider",
            "id": "h1",
        })
        self.assertEqual(responses[2]["id"], 0)
        self.assertEqual(responses[2]["prob"], 0.125)
        self.assertEqual(responses[2]["evidence"], [])
        self.assertEqual(responses[3]["id"], "b64")
        self.assertEqual(clf.calls[1]["image"], png_bytes)
        self.assertEqual(clf.calls[1]["texts"], ["extra"])
        self.assertEqual(responses[4]["id"], "path")
        self.assertEqual(clf.calls[2]["image"], "cover.png")
        self.assertEqual(clf.calls[2]["images"], ["g1.png", "g2.png"])
        self.assertIn("error", responses[5])
        self.assertNotIn("id", responses[5])
        self.assertEqual(responses[6]["error"], "request must be a JSON object")
        self.assertIn("Invalid JSON constant", responses[7]["error"])
        self.assertIn("unknown op", responses[8]["error"])
        self.assertEqual(responses[8]["id"], "bad_op")
        self.assertIn("at most one of image and image_base64", responses[9]["error"])
        self.assertEqual(responses[9]["id"], "both")
        self.assertIn("at most one of images and images_base64", responses[10]["error"])
        self.assertEqual(responses[10]["id"], "both_list")
        self.assertEqual(responses[11]["error"], "tags must be an array of strings")
        self.assertEqual(responses[11]["id"], "bad_tags")
        self.assertEqual(responses[12]["error"], "missing.png")
        self.assertEqual(responses[12]["id"], "missing")
        self.assertEqual(responses[13], {"status": "shutting_down", "id": "bye"})
        self.assertEqual(len(responses), 14)

    def test_invalid_utf8_line_recovers_and_omits_id_when_unset(self):
        clf = FakeClassifier()
        raw_input = b"\xff\xfe\n" + json.dumps({"title": "ok"}).encode("utf-8") + b"\n"
        stdin = io.TextIOWrapper(io.BytesIO(raw_input), encoding="utf-8", errors="strict")
        stdout = io.StringIO()

        jsonl_api.serve_jsonl(clf, stdin=stdin, stdout=stdout)

        responses = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual(len(responses), 3)
        self.assertEqual(responses[0]["event"], "ready")
        self.assertIn("error", responses[1])
        self.assertNotIn("id", responses[1])
        self.assertEqual(responses[2]["prob"], 0.125)
        self.assertNotIn("id", responses[2])

    def test_memory_stream_redirects_python_stdout_to_stderr(self):
        class PrintingClassifier(FakeClassifier):
            def predict(self, **kwargs):
                print("stray non-api stdout print")
                return super().predict(**kwargs)

        clf = PrintingClassifier()
        fake_stdout = io.StringIO()
        fake_stderr = io.StringIO()
        stdin = io.StringIO(json.dumps({"id": 1, "title": "hi"}) + "\n")
        with patch.object(sys, "stdout", fake_stdout), patch.object(sys, "stderr", fake_stderr):
            jsonl_api.serve_jsonl(clf, stdin=stdin)

        lines = [json.loads(line) for line in fake_stdout.getvalue().splitlines()]
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0]["event"], "ready")
        self.assertEqual(lines[1]["id"], 1)
        self.assertIn("stray non-api stdout print", fake_stderr.getvalue())

    def test_parse_predict_request_http_rejects_local_paths(self):
        with self.assertRaisesRegex(ValueError, "local image paths are not supported over HTTP"):
            jsonl_api.parse_predict_request({"image": "/etc/passwd"}, allow_paths=False)
        with self.assertRaisesRegex(ValueError, "local image paths are not supported over HTTP"):
            jsonl_api.parse_predict_request({"images": ["a.png"]}, allow_paths=False)
        parsed = jsonl_api.parse_predict_request({"image": None, "images": [], "title": "ok"}, allow_paths=False)
        self.assertEqual(parsed["title"], "ok")
        self.assertIsNone(parsed["image"])
        self.assertIsNone(parsed["images"])


class JsonlSubprocessTests(unittest.TestCase):
    def test_interactive_stdio_pipeline_and_timing_logs_go_to_stderr(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "cover.png"
            png_bytes = _make_png_bytes("#d8dee4")
            img_path.write_bytes(png_bytes)
            png_b64 = base64.b64encode(png_bytes).decode("ascii")

            env = os.environ.copy()
            env["LEFT4FILTERS_TIMING_LOG"] = "-"
            proc = subprocess.Popen(
                [sys.executable, str(DEPLOY_DIR / "l4filter.py"), "--stdio", "--threads", "1"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                env=env,
            )
            try:
                assert proc.stdout is not None and proc.stdin is not None and proc.stderr is not None
                ready_line = proc.stdout.readline()
                ready = json.loads(ready_line)
                self.assertEqual(ready["event"], "ready")
                self.assertEqual(ready["model"], "Left4FiltersModel")
                self.assertEqual(ready["vision_provider"], "CPUExecutionProvider")

                proc.stdin.write(json.dumps({"id": "h", "op": "health"}) + "\n")
                proc.stdin.flush()
                health = json.loads(proc.stdout.readline())
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["id"], "h")

                proc.stdin.write(json.dumps({
                    "id": 1,
                    "title": "[NSFW] Swimsuit Mod",
                    "tags": ["Survivors"],
                    "image": str(img_path),
                    "explain": True,
                }) + "\n")
                proc.stdin.flush()
                pred_path = json.loads(proc.stdout.readline())
                self.assertEqual(pred_path["id"], 1)
                self.assertIn("prob", pred_path)
                self.assertIn("evidence", pred_path)

                proc.stdin.write(json.dumps({
                    "id": 2,
                    "title": "[NSFW] Swimsuit Mod",
                    "tags": ["Survivors"],
                    "image_base64": png_b64,
                    "explain": True,
                }) + "\n")
                proc.stdin.flush()
                pred_b64 = json.loads(proc.stdout.readline())
                self.assertEqual(pred_b64["id"], 2)
                self.assertEqual(pred_b64["prob"], pred_path["prob"])

                proc.stdin.write(json.dumps({"id": "done", "op": "shutdown"}) + "\n")
                proc.stdin.flush()
                shutdown_res = json.loads(proc.stdout.readline())
                self.assertEqual(shutdown_res, {"status": "shutting_down", "id": "done"})

                rest_out, stderr_text = proc.communicate(timeout=15)
                self.assertEqual(proc.returncode, 0)
                self.assertEqual(rest_out, "")
                self.assertIn("Model ready provider=CPUExecutionProvider", stderr_text)
                self.assertIn("Vision feature cache hit images=1", stderr_text)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.communicate()

    def test_fd1_and_python_stdout_leaks_are_redirected_to_stderr(self):
        script = "\n".join([
            "import json, os, sys",
            f"sys.path.insert(0, {str(DEPLOY_DIR)!r})",
            "from jsonl_api import api_stdout_channel, serve_jsonl",
            "class LeakyClf:",
            "    config = {'model_name': 'Left4FiltersModel', 'version': '1.1.0'}",
            "    vision_provider = 'CPUExecutionProvider'",
            "    def predict(self, **kwargs):",
            "        print('python-print-leak')",
            "        os.write(1, b'native-fd1-leak\\n')",
            "        return {'prob': 0.1, 'gore_prob': 0.0, 'nsfw_prob': 0.0, 'corpse_prob': 0.0, 'corpse_pile_prob': 0.0}",
            "with api_stdout_channel() as api_out:",
            "    print('startup-python-leak')",
            "    os.write(1, b'startup-fd1-leak\\n')",
            "    serve_jsonl(LeakyClf(), stdout=api_out)",
        ])
        proc = subprocess.run(
            [sys.executable, "-c", script],
            input=json.dumps({"id": "x", "title": "safe"}) + "\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        out_lines = [json.loads(line) for line in proc.stdout.splitlines()]
        self.assertEqual(len(out_lines), 2)
        self.assertEqual(out_lines[0]["event"], "ready")
        self.assertEqual(out_lines[1]["id"], "x")
        self.assertIn("startup-python-leak", proc.stderr)
        self.assertIn("startup-fd1-leak", proc.stderr)
        self.assertIn("python-print-leak", proc.stderr)
        self.assertIn("native-fd1-leak", proc.stderr)

    def test_jsonl_alias_and_startup_errors_keep_stdout_clean(self):
        res = subprocess.run(
            [sys.executable, str(DEPLOY_DIR / "l4filter.py"), "--jsonl", "--threads", "1"],
            input=json.dumps({"id": 7, "op": "health"}) + "\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        out = [json.loads(line) for line in res.stdout.splitlines()]
        self.assertEqual(out[0]["event"], "ready")
        self.assertEqual(out[1]["id"], 7)
        self.assertEqual(out[1]["status"], "ok")

        bad_args = subprocess.run(
            [sys.executable, str(DEPLOY_DIR / "l4filter.py"), "--stdio", "--prob-only"],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertNotEqual(bad_args.returncode, 0)
        self.assertEqual(bad_args.stdout, "")
        self.assertIn("cannot be combined", bad_args.stderr)

        bad_model = subprocess.run(
            [sys.executable, str(DEPLOY_DIR / "l4filter.py"), "--stdio", "--model-dir", "/nonexistent/l4f"],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertNotEqual(bad_model.returncode, 0)
        self.assertEqual(bad_model.stdout, "")
        self.assertNotEqual(bad_model.stderr, "")

    def test_oneshot_cli_isolates_timing_logs_to_stderr(self):
        env = os.environ.copy()
        env["LEFT4FILTERS_TIMING_LOG"] = "-"
        res = subprocess.run(
            [sys.executable, str(DEPLOY_DIR / "l4filter.py"), "--threads", "1", "--title", "Safe HUD Mod"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            check=True,
        )
        payload = json.loads(res.stdout)
        self.assertIn("prob", payload)
        self.assertIn("Model ready provider=CPUExecutionProvider", res.stderr)

    def test_http_server_routes_banner_and_non_api_output_to_stderr(self):
        proc = subprocess.Popen(
            [sys.executable, str(DEPLOY_DIR / "server.py"), "--host", "127.0.0.1", "--port", "0", "--threads", "1"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        try:
            assert proc.stderr is not None
            banner = ""
            for _ in range(50):
                line = proc.stderr.readline()
                if "listening on http://" in line:
                    banner = line
                    break
            self.assertIn("Left4FiltersModel HTTP server listening on http://127.0.0.1:", banner)
            addr = banner.split("http://", 1)[1].split(" ", 1)[0]
            host, port_str = addr.split(":")
            conn = http.client.HTTPConnection(host, int(port_str), timeout=5)
            try:
                conn.request("GET", "/health")
                health_resp = conn.getresponse()
                self.assertEqual(health_resp.status, 200)
                self.assertEqual(json.loads(health_resp.read().decode("utf-8"))["status"], "ok")

                conn.request(
                    "POST",
                    "/predict",
                    body=json.dumps({"title": "Safe HUD", "tags": ["UI"]}),
                    headers={"Content-Type": "application/json"},
                )
                pred_resp = conn.getresponse()
                self.assertEqual(pred_resp.status, 200)
                self.assertIn("prob", json.loads(pred_resp.read().decode("utf-8")))

                conn.request(
                    "POST",
                    "/predict",
                    body=json.dumps({"image": "/etc/passwd"}),
                    headers={"Content-Type": "application/json"},
                )
                bad_resp = conn.getresponse()
                self.assertEqual(bad_resp.status, 400)
                self.assertIn("local image paths", json.loads(bad_resp.read().decode("utf-8"))["error"])
            finally:
                conn.close()
        finally:
            proc.terminate()
            stdout_text, _ = proc.communicate(timeout=10)
            self.assertEqual(stdout_text, "")

    def test_standalone_jsonl_api_script_and_c_locale_utf8(self):
        env = os.environ.copy()
        env["LC_ALL"] = "C"
        env["LANG"] = "C"
        payload = json.dumps({"id": "zh", "title": "红字界面字体 Mod", "tags": ["UI"]}, ensure_ascii=False)
        res = subprocess.run(
            [sys.executable, str(DEPLOY_DIR / "jsonl_api.py"), "--threads", "1"],
            input=(payload + "\n").encode("utf-8"),
            capture_output=True,
            env=env,
            check=True,
        )
        lines = [json.loads(line) for line in res.stdout.decode("utf-8").splitlines()]
        self.assertEqual(lines[0]["event"], "ready")
        self.assertEqual(lines[1]["id"], "zh")
        self.assertIn("prob", lines[1])

    def test_module_invocation_and_broken_pipe_exit(self):
        res = subprocess.run(
            [sys.executable, "-m", "deploy.l4filter", "--stdio", "--threads", "1"],
            input=json.dumps({"id": "mod", "op": "health"}) + "\n",
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        lines = [json.loads(line) for line in res.stdout.splitlines()]
        self.assertEqual(lines[0]["event"], "ready")
        self.assertEqual(lines[1]["id"], "mod")

        class BrokenStdout:
            def write(self, _text: str) -> int:
                raise BrokenPipeError("broken pipe")

            def flush(self) -> None:
                pass

        clf = FakeClassifier()
        jsonl_api.serve_jsonl(clf, stdin=io.StringIO("{}\n"), stdout=BrokenStdout())

    def test_reentrant_stdout_isolation_preserves_outer_api_channel(self):
        fake_stdout = io.StringIO()
        fake_stderr = io.StringIO()
        with patch.object(sys, "stdout", fake_stdout), patch.object(sys, "stderr", fake_stderr):
            with jsonl_api.api_stdout_channel() as outer_out:
                with jsonl_api.redirect_stdout_to_stderr():
                    print("inner-non-api")
                with jsonl_api.api_stdout_channel() as inner_out:
                    self.assertIs(inner_out, outer_out)
                    jsonl_api.write_api_line(inner_out, '{"ok":true}')
        self.assertEqual(fake_stdout.getvalue(), '{"ok":true}\n')
        self.assertIn("inner-non-api", fake_stderr.getvalue())

