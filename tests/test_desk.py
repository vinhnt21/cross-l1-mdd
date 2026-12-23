"""Review tool: input checks, label storage, rate updates and request origin, without the neural model."""
import io
import json
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "demo"), str(ROOT / "tests")]
import server  # noqa: E402
from engine import Recogniser  # noqa: E402
from test_synthetic import SPOKEN, TEXT, synth_logp  # noqa: E402


class SyntheticModel:
    """Stands in for the neural network only; alignment and scoring are the real code."""
    ratio = 320

    def class_logprobs(self, wav):
        return synth_logp(SPOKEN), None


def wav_bytes(seconds=4.0, level=.1, fmt="WAV"):
    x = level * np.sin(np.arange(int(16000 * seconds)) * .1)
    f = io.BytesIO()
    sf.write(f, x, 16000, format=fmt)
    return f.getvalue()


def call(base, path, data=None, method=None, headers=None):
    req = urllib.request.Request(base + path, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req) as r:
            b = r.read()
            return r.status, json.loads(b) if "json" in r.headers["Content-Type"] else b
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_desk():
    with tempfile.TemporaryDirectory() as d:
        rec = Recogniser("synthetic")
        rec.model = SyntheticModel()
        desk = server.Desk(d, rec)
        srv = ThreadingHTTPServer(("127.0.0.1", 0), None)
        port = srv.server_address[1]
        srv.RequestHandlerClass = server.handler(desk, port)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{port}"
        add = lambda text, data, learner="An": call(base, "/api/recordings?" + urllib.parse.urlencode({"learner": learner, "text": text}), data, "POST")
        try:
            # input errors keep their reason and store nothing
            assert add("", wav_bytes()) == (400, {"error": "no_words", "detail": ""})
            assert add("The zzqx runs", wav_bytes())[1] == {"error": "unknown_words", "detail": "zzqx"}
            assert add(TEXT, wav_bytes(), " ")[1]["error"] == "no_learner"
            assert add(TEXT, b"not audio")[1]["error"] == "bad_audio"
            assert add(TEXT, b"")[1]["error"] == "bad_audio"
            assert add(TEXT, wav_bytes(.1))[1]["error"] == "audio_too_short"
            assert add(TEXT, wav_bytes(31))[1]["error"] == "audio_too_long"
            assert add(TEXT, wav_bytes(level=0))[1]["error"] == "silent"
            assert call(base, "/api/recordings")[1] == []

            code, r = add(TEXT, wav_bytes(), "=An")
            assert code == 200
            x = call(base, f"/api/recordings/{r['id']}")[1]
            flagged = {f"{p['word']}:{p['phone']}" for p in x["items"] if p["rank"]}
            assert "think:TH" in flagged, flagged
            i_s = next(i for i, p in enumerate(x["items"]) if p["word"] == "writes" and p["phone"] == "S")
            i_th = next(i for i, p in enumerate(x["items"]) if p["word"] == "think" and p["phone"] == "TH")
            labels = {str(i_s): {"label": "D"}, str(i_th): {"label": "S", "heard": "T"}}

            # checking only the flagged phones must not touch the class rates
            url = f"/api/recordings/{r['id']}/review"
            assert call(base, url, json.dumps({"mode": "flagged", "labels": labels}).encode(), "POST")[0] == 200
            assert call(base, "/api/summary")[1]["phones"] == []
            y = call(base, url, json.dumps({"mode": "full", "labels": labels}).encode(), "POST")[1]
            assert sum(p["label"] != "C" for p in y["items"]) == 2 and y["items"][i_th]["heard"] == "T"
            s = call(base, "/api/summary")[1]
            th = next(p for p in s["phones"] if p["phone"] == "TH")
            assert (th["n"], th["errors"]) == (1, 1)
            assert s["missed"] == sum(k not in flagged for k in ("writes:S", "think:TH"))
            assert abs(th["now"] - (20 * th["start"] + 1) / 21) < 1e-12
            # a recording's own labels are left out when it is scored again
            assert [p["rank"] for p in y["items"]] == [p["rank"] for p in x["items"]]
            # invalid labels are refused
            for bad in ({"0": {"label": "X"}}, {"0": {"label": "S", "heard": "QQ"}}, {"999": {"label": "C"}}, {"a": {"label": "C"}}, []):
                assert call(base, url, json.dumps({"mode": "full", "labels": bad}).encode(), "POST")[0] == 400, bad
            assert call(base, url, b"{", "POST")[0] == 400
            csv_text = call(base, "/api/export.csv")[1].decode("utf-8-sig")
            assert "'=An" in csv_text and ",D,," in csv_text

            # other origins and host names are refused
            assert call(base, "/api/recordings", headers={"Origin": "http://evil.example"})[0] == 403
            assert call(base, "/api/recordings", headers={"Host": "evil.example"})[0] == 403
            assert call(base, "/../model.json")[0] == 404

            # browser recordings (webm, mp4) are accepted
            for ext, codec in (("webm", "libopus"), ("mp4", "aac")):
                f = Path(d) / f"a.{ext}"
                subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-c:a", codec, "-strict", "-2", str(f)], input=wav_bytes(), check=True)
                assert add(TEXT, f.read_bytes())[0] == 200, ext
            assert call(base, f"/api/recordings/{r['id']}/audio")[0] == 200
            assert call(base, f"/api/recordings/{r['id']}", method="DELETE")[0] == 200
            assert call(base, f"/api/recordings/{r['id']}")[0] == 404 and not (Path(d) / "audio" / f"{r['id']}.wav").exists()
            assert call(base, "/api/summary")[1]["phones"] == []
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    test_desk()
    print("OK")
