"""Pronunciation review tool: a local web app for teachers.

    python demo/server.py [--port 8765] [--data DIR] [--model NAME_OR_PATH] [--device cpu|mps|cuda]

Recordings and labels stay in the data folder. The server only listens on 127.0.0.1 and sends nothing out.
"""
import argparse
import csv
import io
import json
import os
import re
import sqlite3
import threading
import time
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import soundfile as sf

from engine import HERE, SR, Decision, InputError, Recogniser, decode_audio

SCHEMA = """
CREATE TABLE IF NOT EXISTS recording(id INTEGER PRIMARY KEY, learner TEXT NOT NULL, text TEXT NOT NULL, duration REAL,
  created REAL, seconds REAL, reviewed TEXT);           -- reviewed: NULL, 'flagged' (only flagged phones checked) or 'full'
CREATE TABLE IF NOT EXISTS phone(recording INTEGER REFERENCES recording(id) ON DELETE CASCADE, i INTEGER, word_index INTEGER,
  word TEXT, pos INTEGER, phone TEXT, start REAL, end REAL, gop REAL, fd INTEGER, tol INTEGER, guess TEXT,
  shown INTEGER,                                          -- was the phone flagged when the review was saved
  label TEXT, heard TEXT, PRIMARY KEY(recording, i));     -- label: NULL, 'C', 'S' (substituted) or 'D' (deleted)
"""
PHONES = ("AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH").split()
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8"}
MAX_BODY = 30 * 1024 * 1024


class Desk:
    def __init__(self, data, recogniser):
        self.audio = Path(data) / "audio"
        self.audio.mkdir(parents=True, exist_ok=True)
        self.db_path = Path(data) / "desk.db"
        self.rec, self.dec, self.lock = recogniser, Decision(), threading.Lock()
        with closing(self.db()) as c, c:
            c.executescript(SCHEMA)

    def db(self):
        c = sqlite3.connect(self.db_path, timeout=20)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys=ON")
        return c

    @staticmethod
    def counts(c, exclude=None):
        """Only fully reviewed recordings move the rates: phones nobody checked must not count as correct."""
        q = """SELECT p.phone, COUNT(*) n, SUM(p.label<>'C') e FROM phone p JOIN recording r ON r.id=p.recording
               WHERE r.reviewed='full' AND r.id IS NOT ? GROUP BY p.phone"""
        return {r["phone"]: (r["n"], r["e"]) for r in c.execute(q, (exclude,))}

    def add(self, learner, text, data):
        learner, text = learner.strip()[:80], re.sub(r"\s+", " ", text).strip()
        if not learner:
            raise InputError("no_learner")
        self.rec.check_text(text)
        wav = decode_audio(data)
        with self.lock:  # one recording at a time on the model
            t = time.perf_counter()
            phones = self.rec.score(wav, text)
            took = time.perf_counter() - t
        with closing(self.db()) as c, c:
            rid = c.execute("INSERT INTO recording(learner,text,duration,created,seconds) VALUES(?,?,?,?,?)",
                            (learner, text, len(wav) / SR, time.time(), took)).lastrowid
            c.executemany("INSERT INTO phone(recording,i,word_index,word,pos,phone,start,end,gop,fd,tol,guess) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                          [(rid, i, *(p[k] for k in ("word_index", "word", "pos", "phone", "start", "end", "gop", "fd", "tol", "guess")))
                           for i, p in enumerate(phones)])
            sf.write(self.audio / f"{rid}.wav", np.clip(wav, -1, 1), SR, subtype="PCM_16")
        return rid

    def flags(self, phones, counts):
        """Indices of the phones above the threshold, most suspicious first, and all margins."""
        m = [self.dec.margin(p, counts) for p in phones]
        return [i for i in sorted(range(len(m)), key=lambda i: -m[i]) if m[i] > 0], m

    def recordings(self):
        with closing(self.db()) as c:
            cnt, out = self.counts(c), []
            by = {}
            for p in c.execute("SELECT * FROM phone ORDER BY recording,i"):
                by.setdefault(p["recording"], []).append(dict(p))
            for r in c.execute("SELECT * FROM recording ORDER BY id DESC"):
                ph = by.get(r["id"], [])
                fl, _ = self.flags(ph, cnt)
                out.append({**dict(r), "flags": len(fl), "phones": len(ph), "errors": sum(p["label"] in ("S", "D") for p in ph)})
            return out

    def recording(self, rid):
        with closing(self.db()) as c:
            r = c.execute("SELECT * FROM recording WHERE id=?", (rid,)).fetchone()
            if r is None:
                return None
            ph = [dict(p) for p in c.execute("SELECT * FROM phone WHERE recording=? ORDER BY i", (rid,))]
            fl, m = self.flags(ph, self.counts(c, rid))
            order = {i: k + 1 for k, i in enumerate(fl)}
            for i, p in enumerate(ph):
                p["rank"] = order.get(i, 0)
            return {**dict(r), "items": ph}

    def review(self, rid, body):
        mode, labels, limit = body.get("mode"), body.get("labels"), body.get("limit", 999)
        if mode not in ("flagged", "full") or not isinstance(labels, dict) or not isinstance(limit, int):
            raise InputError("bad_request")
        cur = self.recording(rid)
        if cur is None:
            return None
        n, rows = len(cur["items"]), []
        for i, p in enumerate(cur["items"]):
            v = labels.get(str(i))
            if v is None:
                lab, heard = ("C", p["phone"]) if mode == "full" else (None, None)
            else:
                lab, heard = v.get("label"), v.get("heard") or ""
                if lab not in ("C", "S", "D") or (lab == "S" and heard not in PHONES):
                    raise InputError("bad_request")
                heard = p["phone"] if lab == "C" else "" if lab == "D" else heard
            rows.append((lab, heard, int(0 < p["rank"] <= limit), rid, i))
        if any(not k.isdigit() or int(k) >= n for k in labels):
            raise InputError("bad_request")
        with closing(self.db()) as c, c:
            c.executemany("UPDATE phone SET label=?,heard=?,shown=? WHERE recording=? AND i=?", rows)
            c.execute("UPDATE recording SET reviewed=? WHERE id=?", (mode, rid))
        return self.recording(rid)

    def delete(self, rid):
        with closing(self.db()) as c, c:
            c.execute("DELETE FROM recording WHERE id=?", (rid,))
        (self.audio / f"{rid}.wav").unlink(missing_ok=True)

    def summary(self):
        with closing(self.db()) as c:
            cnt = self.counts(c)
            rows = [dict(r) for r in c.execute("""SELECT p.phone,p.word,p.pos,p.label,p.heard,p.shown,r.learner,r.reviewed,r.id FROM phone p
                                                  JOIN recording r ON r.id=p.recording WHERE p.label IS NOT NULL""")]
        ph = {}
        for r in rows:
            if r["reviewed"] == "full":
                ph.setdefault(r["phone"], {"heard": {}, "words": {}})
                if r["label"] != "C":
                    d = ph[r["phone"]]
                    d["heard"][r["heard"]] = d["heard"].get(r["heard"], 0) + 1
                    d["words"][r["word"].lower()] = d["words"].get(r["word"].lower(), 0) + 1
        top = lambda d: sorted(d.items(), key=lambda x: -x[1])[:3]
        phones = [dict(phone=p, n=cnt[p][0], errors=cnt[p][1], start=self.dec.r0.get(p, self.dec.default), now=self.dec.rate(p, cnt),
                       heard=top(d["heard"]), words=top(d["words"])) for p, d in ph.items()]
        learners = {}
        for r in rows:
            if r["reviewed"] == "full":
                a = learners.setdefault(r["learner"], dict(learner=r["learner"], recs=set(), n=0, errors=0, by={}))
                a["recs"].add(r["id"])
                a["n"] += 1
                if r["label"] != "C":
                    a["errors"] += 1
                    a["by"][r["phone"]] = a["by"].get(r["phone"], 0) + 1
        for a in learners.values():
            a["recs"], a["by"] = len(a["recs"]), top(a["by"])
        shown = [r for r in rows if r["shown"]]
        return dict(phones=sorted(phones, key=lambda p: -p["errors"]), learners=sorted(learners.values(), key=lambda a: a["learner"]),
                    checked=len(shown), agreed=sum(r["label"] != "C" for r in shown),
                    missed=sum(r["label"] != "C" and not r["shown"] and r["reviewed"] == "full" for r in rows))

    def export(self):
        f = io.StringIO()
        w = csv.writer(f)
        w.writerow(["recording", "learner", "text", "review", "word_index", "word", "phone_pos", "phone", "label", "heard", "start_s", "end_s", "flagged"])
        safe = lambda s: "'" + s if s[:1] in "=+-@\t" else s  # spreadsheets must not run learner text as a formula
        with closing(self.db()) as c:
            for r in c.execute("SELECT r.id,r.learner,r.text,r.reviewed,p.* FROM phone p JOIN recording r ON r.id=p.recording WHERE p.label IS NOT NULL ORDER BY r.id,p.i"):
                w.writerow([r["id"], safe(r["learner"]), safe(r["text"]), r["reviewed"], r["word_index"], r["word"], r["pos"], r["phone"],
                            r["label"], r["heard"], r["start"], r["end"], r["shown"]])
        return "\ufeff" + f.getvalue()


def handler(desk, port):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def out(self, body, code=200, ctype="application/json", extra=()):
            if not isinstance(body, bytes):
                body = (body if isinstance(body, str) else json.dumps(body)).encode()
            self.send_response(code)
            for k, v in (("Content-Type", ctype), ("Content-Length", len(body)), ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"),
                         ("Content-Security-Policy", "default-src 'self'; media-src 'self' blob:; frame-ancestors 'none'"), *extra):
                self.send_header(k, str(v))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def handle_any(self):
            u = urlparse(self.path)
            origin = self.headers.get("Origin")
            # other web pages must not reach the desk, neither by name rebinding nor by cross-site requests
            if self.headers.get("Host") not in hosts or (origin and urlparse(origin).netloc not in hosts):
                self.close_connection = True
                return self.out({"error": "forbidden"}, 403)
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n > MAX_BODY:
                    self.close_connection = True
                    return self.out({"error": "file_too_large"}, 413)
                self.route(self.command, u.path, parse_qs(u.query), self.rfile.read(n) if n else b"")
            except InputError as e:
                self.out({"error": e.code, "detail": e.detail}, 400)
            except (ValueError, AttributeError, UnicodeDecodeError):
                self.out({"error": "bad_request"}, 400)
            except BrokenPipeError:
                pass
            except Exception as e:  # keep serving, and tell the page
                print("error:", type(e).__name__, e, flush=True)
                self.out({"error": "server"}, 500)

        do_GET = do_POST = do_DELETE = handle_any

        def route(self, method, path, q, body):
            m = re.fullmatch(r"/api/recordings/(\d+)(/audio|/review)?", path)
            if method == "GET" and path in ("/", "/app.js", "/style.css"):
                f = HERE / "static" / ("index.html" if path == "/" else path[1:])
                return self.out(f.read_bytes(), ctype=TYPES[f.suffix])
            if path == "/api/recordings" and method == "GET":
                return self.out(desk.recordings())
            if path == "/api/recordings" and method == "POST":
                return self.out({"id": desk.add(q.get("learner", [""])[0], q.get("text", [""])[0], body)})
            if m and method == "GET" and m[2] is None:
                r = desk.recording(int(m[1]))
                return self.out(r) if r else self.out({"error": "not_found"}, 404)
            if m and method == "GET" and m[2] == "/audio":
                f = desk.audio / f"{int(m[1])}.wav"
                return self.out(f.read_bytes(), ctype="audio/wav") if f.exists() else self.out({"error": "not_found"}, 404)
            if m and method == "POST" and m[2] == "/review":
                r = desk.review(int(m[1]), json.loads(body))
                return self.out(r) if r else self.out({"error": "not_found"}, 404)
            if m and method == "DELETE" and m[2] is None:
                desk.delete(int(m[1]))
                return self.out({"ok": True})
            if method == "GET" and path == "/api/summary":
                return self.out(desk.summary())
            if method == "GET" and path == "/api/export.csv":
                return self.out(desk.export(), ctype="text/csv; charset=utf-8", extra=[("Content-Disposition", 'attachment; filename="review-labels.csv"')])
            self.out({"error": "not_found"}, 404)

    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--model", default=os.environ.get("MDD_BASE_MODEL", "facebook/wav2vec2-xlsr-53-espeak-cv-ft"))
    ap.add_argument("--device")
    a = ap.parse_args()
    desk = Desk(a.data, Recogniser(a.model, a.device))
    print("loading the recogniser ...", flush=True)
    desk.rec.load()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), handler(desk, a.port))
    print(f"ready on http://127.0.0.1:{a.port} ({desk.rec.device})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
