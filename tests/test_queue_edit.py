"""Renaming, reordering and retrying queued songs.

Run: .venv/bin/python -m unittest discover -s tests -t . -v
"""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from karaokelive import cli
from karaokelive.prerender import PrerenderWorker
from karaokelive.setlist import MAX_NAME_CHARS, Setlist
from tests.test_panel_transpose import _call, _PanelBase


class _Queue(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.path = self.dir / "setlist.json"
        self.queue = Setlist(path=self.path)

    def add(self, *names: str) -> list[str]:
        return [self.queue.add(f"/music/{name}.mp3").id for name in names]

    def titles(self, queue: Setlist | None = None) -> list[str]:
        return [item.title for item in (queue or self.queue).items()]


class DetailsTests(_Queue):
    def test_title_and_artist_are_tidied_and_kept(self):
        item_id, = self.add("track01")
        self.queue.set_details(item_id, title="  ฝน \n แรก\t ", artist=" วงน้ำ ")
        saved = Setlist(path=self.path).get(item_id)
        self.assertEqual((saved.title, saved.artist), ("ฝน แรก", "วงน้ำ"))

    def test_what_is_not_given_is_left_and_what_is_emptied_goes_back(self):
        item_id, = self.add("track01")
        self.queue.set_details(item_id, title="เพลง", artist="วง")
        self.queue.set_details(item_id, artist="วงใหม่")
        self.assertEqual(self.queue.get(item_id).title, "เพลง")
        self.queue.set_details(item_id, title=" ", artist="")
        item = self.queue.get(item_id)
        self.assertEqual((item.title, item.artist), ("track01", None))

    def test_joined_emoji_survive_and_control_characters_do_not(self):
        item_id, = self.add("a")
        family = "\U0001F469‍\U0001F467"
        self.queue.set_details(item_id, title=f"x\x00y\x1b {family}")
        self.assertEqual(self.queue.get(item_id).title, f"xy {family}")

    def test_bad_names_change_nothing(self):
        item_id, = self.add("a")
        for bad in ("x" * (MAX_NAME_CHARS + 1), 5, ["x"], "\ud800"):
            with self.subTest(repr(bad)[:20]):
                with self.assertRaises(ValueError) as caught:
                    self.queue.set_details(item_id, artist=bad)
                self.assertRegex(str(caught.exception), "[ก-๙]")
        self.assertIsNone(Setlist(path=self.path).get(item_id).artist)
        with self.assertRaises(KeyError):
            self.queue.set_details("nope", title="x")

    def test_a_queue_written_by_0_2_opens(self):
        old = [{"id": "0123abcd", "title": "เพลงเก่า", "source": "/m/a.mp3",
                "status": "ready", "instrumental": "/m/a-inst.wav",
                "stems": None, "bpm": 90.0, "error": None, "added_at": 1.0,
                "duration_s": 100.0, "transpose": -2, "auto_fit": False,
                "key": "A", "mode": "minor", "song_low": 50.0,
                "song_high": 70.0}]
        self.path.write_text(json.dumps(old), encoding="utf-8")
        queue = Setlist(path=self.path)
        self.assertIsNone(queue.load_error)
        item = queue.get("0123abcd")
        self.assertEqual((item.title, item.artist, item.transpose),
                         ("เพลงเก่า", None, -2))

    def test_a_hand_edited_artist_that_is_not_text_is_ignored(self):
        self.path.write_text(json.dumps([
            {"id": "1", "title": "a", "source": "/a", "artist": 7},
            {"id": "2", "title": "b", "source": "/b", "artist": ""}]))
        self.assertEqual([i.artist for i in Setlist(path=self.path).items()],
                         [None, None])


class OrderTests(_Queue):
    def test_moving_before_and_after_is_saved(self):
        a, b, c, d = self.add("a", "b", "c", "d")
        self.queue.move(d, before=b)
        self.assertEqual(self.titles(), ["a", "d", "b", "c"])
        self.queue.move(a, after=c)
        self.assertEqual(self.titles(Setlist(path=self.path)),
                         ["d", "b", "c", "a"])

    def test_bad_moves_change_nothing(self):
        a, b = self.add("a", "b")
        for kwargs in ({}, {"before": b, "after": b}, {"after": a}):
            with self.subTest(kwargs), self.assertRaises(ValueError):
                self.queue.move(a, **kwargs)
        for args, kwargs in ((("nope",), {"after": a}),
                             ((a,), {"before": "nope"})):
            with self.assertRaises(KeyError):
                self.queue.move(*args, **kwargs)
        self.assertEqual(self.titles(), ["a", "b"])

    def test_songs_are_separated_in_the_order_of_the_queue(self):
        a, b, c = self.add("a", "b", "c")
        self.queue.move(c, before=a)
        self.assertEqual(self.queue.next_pending().id, c)
        done: list[str] = []
        worker = PrerenderWorker(
            self.queue, self.dir, poll_s=0.02,
            separator=lambda source, _out: done.append(Path(source).stem) or "x")
        worker.start()
        self.addCleanup(worker.stop)
        for _ in range(500):
            if len(done) == 3:
                break
            worker.join(0.02)
        self.assertEqual(done, ["c", "a", "b"])


class RetryTests(_Queue):
    def test_a_failed_song_waits_again_where_it_was(self):
        a, b, c = self.add("a", "b", "c")
        self.queue.set_details(b, title="ชื่อ", artist="วง")
        self.queue.set_transpose(b, -3)
        self.queue.set_status(b, "failed", error="boom")
        self.queue.retry(b)
        item = Setlist(path=self.path).items()[1]
        self.assertEqual(
            (item.id, item.status, item.error, item.title, item.artist,
             item.transpose), (b, "pending", None, "ชื่อ", "วง", -3))

    def test_only_a_failed_song_can_be_retried(self):
        a, = self.add("a")
        with self.assertRaises(ValueError):
            self.queue.retry(a)
        with self.assertRaises(KeyError):
            self.queue.retry("nope")


class PanelEditTests(_PanelBase):
    def setUp(self):
        super().setUp()
        self.a, _ = self.ready_song("first")
        self.b, _ = self.ready_song("second")
        self.start_panel()

    def rows(self) -> list[dict]:
        return _call(self.base, "/api/queue")[1]["items"]

    def post(self, path: str, body: dict) -> tuple[int, dict]:
        return _call(self.base, path, body)

    def test_a_new_name_shows_on_the_row_and_on_the_playing_song(self):
        self.assertIsNone(self.rows()[0]["artist"])
        self.assertEqual(self.post("/api/queue/play", {"id": self.a})[0], 200)
        status, body = self.post("/api/queue/edit", {
            "id": self.a, "title": "ชื่อใหม่", "artist": "ศิลปิน"})
        self.assertEqual(status, 200, body)
        self.assertEqual((body["item"]["title"], body["item"]["artist"]),
                         ("ชื่อใหม่", "ศิลปิน"))
        self.assertEqual(self.rows()[0]["artist"], "ศิลปิน")
        now = self.panel.snapshot()["now_playing"]
        self.assertEqual((now["title"], now["artist"]), ("ชื่อใหม่", "ศิลปิน"))
        self.post("/api/queue/edit", {"id": self.b, "title": "อื่น"})
        self.assertEqual(self.panel.snapshot()["now_playing"]["title"],
                         "ชื่อใหม่")

    def test_bad_edits_are_refused_in_thai(self):
        for body, want in (({"id": self.a}, 400),
                           ({"id": self.a, "title": 3}, 400),
                           ({"id": self.a, "artist": "x" * 500}, 400),
                           ({"title": "x"}, 400),
                           ({"id": "nope", "title": "x"}, 404)):
            with self.subTest(body=str(body)[:60]):
                status, reply = self.post("/api/queue/edit", body)
                self.assertEqual(status, want, reply)
                self.assertRegex(reply["error"], "[ก-๙]")
        self.assertEqual(self.rows()[0]["title"], "first")

    def test_moving_a_song(self):
        status, body = self.post("/api/queue/move",
                                 {"id": self.b, "before": self.a})
        self.assertEqual(status, 200, body)
        self.assertEqual([r["id"] for r in body["items"]], [self.b, self.a])
        self.assertEqual([r["id"] for r in self.rows()], [self.b, self.a])
        for body, want in (({"id": self.a}, 400),
                           ({"id": self.a, "after": self.a}, 400),
                           ({"id": self.a, "after": 4}, 400),
                           ({"id": self.a, "after": self.b,
                             "before": self.b}, 400),
                           ({"id": self.a, "after": "nope"}, 404),
                           ({"id": "nope", "after": self.a}, 404)):
            with self.subTest(body=body):
                status, reply = self.post("/api/queue/move", body)
                self.assertEqual(status, want, reply)
                self.assertRegex(reply["error"], "[ก-๙]")
        self.assertEqual([r["id"] for r in self.rows()], [self.b, self.a])

    def test_retrying_keeps_the_song_in_place(self):
        self.setlist.set_status(self.a, "failed", error="boom")
        source = Path(self.setlist.get(self.a).source)
        kept = source.read_bytes()
        source.unlink()
        status, reply = self.post("/api/queue/retry", {"id": self.a})
        self.assertEqual(status, 400, reply)
        self.assertEqual([r["id"] for r in self.rows()], [self.a, self.b])
        source.write_bytes(kept)
        status, reply = self.post("/api/queue/retry", {"id": self.a})
        self.assertEqual(status, 200, reply)
        self.assertEqual((reply["item"]["status"], reply["item"]["error"]),
                         ("pending", None))
        self.assertEqual([r["id"] for r in self.rows()], [self.a, self.b])
        self.assertEqual(self.post("/api/queue/retry", {"id": self.b})[0], 409)
        self.assertEqual(self.post("/api/queue/retry", {"id": "no"})[0], 404)


class ListTests(_Queue):
    def test_queue_list_shows_the_artist(self):
        item_id, = self.add("song")
        self.queue.set_details(item_id, artist="วงน้ำ")
        out = io.StringIO()
        with mock.patch("karaokelive.setlist.default_state_dir",
                        return_value=self.dir), \
                contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["queue", "list"]), 0)
        self.assertIn("song — วงน้ำ", out.getvalue())


if __name__ == "__main__":
    unittest.main()
