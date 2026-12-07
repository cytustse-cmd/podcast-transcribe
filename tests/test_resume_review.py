import json
import subprocess
import sys

from make_review import load_segments, make_blocks
from transcribe_fast import last_segment_end


def write(path, recs, tail=""):
    with open(path, "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        fh.write(tail)


def seg(a, b, text="好", lp=-0.2, **kw):
    return dict(start=a, end=b, text=text, avg_logprob=lp, no_speech=0.0, **kw)


def test_last_segment_end_ignores_partial_line(tmp_path):
    p = tmp_path / "segments.jsonl"
    assert last_segment_end(str(p)) is None
    write(p, [seg(0, 3), seg(3, 7.5)], tail='{"start": 7.5, "en')
    assert last_segment_end(str(p)) == 7.5


def test_load_segments_drops_resume_overlap(tmp_path):
    p = tmp_path / "segments.jsonl"
    write(p, [seg(0, 3, "一"), seg(3, 6, "二"), seg(5.2, 6.0, "重"), seg(6, 9, "三")])
    assert [s["text"] for s in load_segments(str(p))] == ["一", "二", "三"]


def test_make_blocks():
    segs = [seg(i * 10, i * 10 + 10, str(i)) for i in range(6)]
    blocks = make_blocks(segs, 25)
    assert [b[2] for b in blocks] == ["012", "345"]


def test_make_review_cli(tmp_path):
    p = tmp_path / "segments.jsonl"
    write(p, [seg(0, 3, "正常"), seg(3, 6, "存疑", lp=-0.9), seg(6, 9, "有数字5", review=True)])
    r = subprocess.run([sys.executable, "make_review.py", str(p)], capture_output=True, text=True,
                       cwd=__import__("conftest").ROOT)
    assert r.returncode == 0, r.stderr
    review = (tmp_path / "review.md").read_text(encoding="utf-8")
    assert "存疑" in review and "有数字5" in review and "正常" not in review
    assert (tmp_path / "blocks.txt").exists()


def test_trim_partial_line(tmp_path):
    from transcribe_fast import trim_partial_line
    p = tmp_path / "segments.jsonl"
    write(p, [seg(0, 3)], tail='{"start": 3, "en')
    trim_partial_line(str(p))
    assert p.read_text(encoding="utf-8").endswith("}\n")
    before = p.read_bytes()
    trim_partial_line(str(p))
    assert p.read_bytes() == before


def test_trim_keeps_complete_line_without_newline(tmp_path):
    from transcribe_fast import last_segment_end, trim_partial_line
    p = tmp_path / "segments.jsonl"
    write(p, [seg(0, 3)], tail=json.dumps(seg(3, 6)))
    trim_partial_line(str(p))
    assert last_segment_end(str(p)) == 6
    assert p.read_text(encoding="utf-8").count("\n") == 2
