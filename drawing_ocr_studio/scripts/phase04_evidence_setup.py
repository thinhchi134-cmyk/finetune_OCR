"""Create the TEST-ONLY synthetic evidence project on the Phase 04 evidence
server (default http://127.0.0.1:8092, a COPY of the real workspace).

Everything created here is synthetic and clearly named; no production
annotation is touched. Mirrors the ready_project fixture flow over HTTP:

  img1 (evidence_a.png)  geometry-COMPLETE: reviewed ann "D1-100",
                         reviewed-text-without-transcription ann (DET
                         placeholder demo), one rejected, one ignored.
  img2 (evidence_b.png)  geometry-INCOMPLETE: reviewed ann "PILE-2026"
                         (REC-eligible from incomplete drawing) + a proposed
                         ann with unsupported char "Ø600" (dictionary
                         compatibility demo; blocks geometry confirmation).
  img3 (evidence_c.png)  geometry-COMPLETE: reviewed ann "ABC-1".

Writes the created ids to .opencode/tmp/phase04_evidence_ids.json for the
UI capture script.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import httpx
from PIL import Image, ImageDraw

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8092"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / ".opencode" / "tmp" / "phase04_evidence_ids.json"


def make_img(w=320, h=160, color=(255, 255, 255), rects=()) -> bytes:
    img = Image.new("RGB", (w, h), color)
    d = ImageDraw.Draw(img)
    for r in rects:
        d.rectangle(r, outline=(0, 0, 0), width=2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def main() -> None:
    c = httpx.Client(base_url=BASE, timeout=120)
    r = c.post("/api/projects", json={
        "name": "PHASE04-EVIDENCE-TEST-ONLY",
        "description": "Synthetic TEST-ONLY data for Phase 04 evidence. Safe to delete.",
    })
    r.raise_for_status()
    pid = r.json()["id"]
    print("project:", pid)

    def upload(name: str, data: bytes):
        rr = c.post(f"/api/projects/{pid}/images", params={"category": "evidence"},
                    files=[("files", (name, data, "image/png"))])
        rr.raise_for_status()
        return rr.json()[0]

    img1 = upload("evidence_a.png", make_img(rects=[(20, 20, 140, 50), (30, 90, 200, 120)]))
    img2 = upload("evidence_b.png", make_img(color=(210, 210, 210), rects=[(40, 30, 180, 70)]))
    img3 = upload("evidence_c.png", make_img(color=(150, 150, 150), rects=[(20, 20, 100, 60)]))

    def ann(image_id: str, polygon, transcription: str = ""):
        rr = c.post(f"/api/images/{image_id}/annotations",
                    json={"polygon": polygon, "transcription": transcription})
        rr.raise_for_status()
        return rr.json()

    def review(ann_id: str, action: str, **kw):
        rr = c.post(f"/api/annotations/{ann_id}/review",
                    json={"action": action, **kw})
        rr.raise_for_status()
        return rr.json()

    ids: dict = {"pid": pid, "img1": img1["id"], "img2": img2["id"], "img3": img3["id"]}

    # ---- img1: geometry-complete, mixed annotation states
    a1 = ann(img1["id"], [[20, 20], [140, 20], [140, 50], [20, 50]], "D1-100")
    review(a1["annotation_id"], "set_presence", text_presence="text")
    review(a1["annotation_id"], "accept_geometry")
    review(a1["annotation_id"], "set_transcription", transcription="D1-100")

    a2 = ann(img1["id"], [[30, 90], [200, 90], [200, 120], [30, 120]])
    review(a2["annotation_id"], "set_presence", text_presence="text")
    review(a2["annotation_id"], "accept_geometry")  # no transcription → DET placeholder

    a3 = ann(img1["id"], [[60, 20], [120, 20], [120, 40], [60, 40]], "X")
    review(a3["annotation_id"], "set_presence", text_presence="text")
    review(a3["annotation_id"], "accept_geometry")
    review(a3["annotation_id"], "reject_geometry")

    a4 = ann(img1["id"], [[25, 25], [45, 25], [45, 40], [25, 40]], "IGN")
    review(a4["annotation_id"], "set_presence", text_presence="text")
    review(a4["annotation_id"], "ignore")

    rr = c.post(f"/api/images/{img1['id']}/complete-review",
                json={"confirm_geometry": True})
    rr.raise_for_status()

    # ---- img2: geometry-INCOMPLETE (REC crops allowed from incomplete)
    b1 = ann(img2["id"], [[40, 30], [180, 30], [180, 70], [40, 70]], "PILE-2026")
    review(b1["annotation_id"], "set_presence", text_presence="text")
    review(b1["annotation_id"], "accept_geometry")
    review(b1["annotation_id"], "set_transcription", transcription="PILE-2026")

    b2 = ann(img2["id"], [[50, 80], [150, 80], [150, 110], [50, 110]], "Ø600")
    # left PROPOSED on purpose: blocks geometry confirmation + unsupported Ø

    # ---- img3: geometry-complete
    c1 = ann(img3["id"], [[20, 20], [100, 20], [100, 60], [20, 60]], "ABC-1")
    review(c1["annotation_id"], "set_presence", text_presence="text")
    review(c1["annotation_id"], "accept_geometry")
    review(c1["annotation_id"], "set_transcription", transcription="ABC-1")
    rr = c.post(f"/api/images/{img3['id']}/complete-review",
                json={"confirm_geometry": True})
    rr.raise_for_status()

    ids.update(a1=a1["annotation_id"], a2=a2["annotation_id"], a3=a3["annotation_id"],
               a4=a4["annotation_id"], b1=b1["annotation_id"], b2=b2["annotation_id"],
               c1=c1["annotation_id"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(ids, indent=2), encoding="utf-8")
    print("saved:", OUT)
    print(json.dumps(ids, indent=2))


if __name__ == "__main__":
    main()