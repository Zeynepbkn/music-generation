"""Serve a blind listening page and write its answers straight into the project folder.

The page (src/eval/pitch_change_validation.py PAGE) posts its CSV to /kaydet after every answer and once on load, so
answers kept in the browser reach the disk without the download button. Only /kaydet accepts writes, only to --out,
and by default only from this computer (--bind 127.0.0.1); pass --bind 0.0.0.0 to rate from a phone on the same network.

Run: python src/eval/listening_server.py --page experiments/<name>/dinleme/sayfa --out experiments/<name>/dinleme/melodi_<listener>.csv"""
import argparse
import functools
import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

MAX_BYTES = 1 << 20
HEADERS = ("id,melody,drums,noise",  # src/eval/pitch_change_validation.py pages
           "id,group,track_id,rating",  # src/data/make_listening_set.py pages (data screening)
           "id,original,processed",  # src/eval/make_quality_listening.py page (source vs pipeline quality)
           "id,choice",  # src/eval/vocoder_comparison.py page (Griffin-Lim vs vocoder, blind A/B)
           "id,melodi,kalite,stil",  # experiments/hazir_model_pilotu/kod/dinleme_sayfasi.py page (3 ratings per clip)
           "id,kalite,stil",  # experiments/hazir_model_pilotu/kod/tani_sayfa.py page (diagnostic, 2 ratings)
           "id,melodi,kalite",  # experiments/acik_ortuk_karsilastirma/kod/dinleme_sayfasi.py page (melody, then quality)
           "id,melodi")  # src/eval/coarse_level_test.py page (1-5 melody rating per clip)


def handler(page, out):
    class Handler(SimpleHTTPRequestHandler):
        def do_POST(self):
            if self.path.rstrip("/") != "/kaydet":
                self.send_error(404)
                return
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= MAX_BYTES:
                self.send_error(413)
                return
            text = self.rfile.read(size).decode("utf-8")
            header = next((h for h in HEADERS if text.startswith(h)), None)
            if not header:
                self.send_error(400, "not a ratings CSV")
                return
            tmp = out + ".tmp"
            with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
                f.write(text if text.endswith("\n") else text + "\n")
            os.replace(tmp, out)
            column = header.split(",").index("rating") if "rating" in header else 1
            answered = sum(1 for line in text.splitlines()[1:] if line.split(",")[column] != '""')
            self.log_message("saved %s (%d rows answered)", out, answered)
            self.send_response(204)
            self.end_headers()

    return functools.partial(Handler, directory=page)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--page", required=True, help="folder holding index.html and audio/")
    p.add_argument("--out", required=True, help="CSV the answers are written to")
    p.add_argument("--port", type=int, default=8602)
    p.add_argument("--bind", default="127.0.0.1")
    args = p.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    server = ThreadingHTTPServer((args.bind, args.port), handler(os.path.abspath(args.page), os.path.abspath(args.out)))
    print(f"http://localhost:{args.port}/  answers -> {args.out}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
