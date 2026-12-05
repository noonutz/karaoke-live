"""Other web pages must not read or command the panel (CSRF, DNS rebinding).

Run: .venv/bin/python -m unittest discover -s tests -t . -v
"""
from __future__ import annotations

import contextlib
import http.client
import io
import json
import unittest
from unittest import mock

from karaokelive import cli
from karaokelive.setlist import Setlist
from karaokelive.ui import ControlPanel
from tests.test_panel_transpose import _PanelBase

GETS = ("/", "/overlay", "/fonts/OFL.txt", "/api/state", "/api/devices",
        "/api/queue", "/api/events", "/nope")


class _Raw(_PanelBase):
    """Requests with exactly the headers a test names, nothing added."""

    def setUp(self):
        super().setUp()
        self.start_panel()
        self.port = self.panel.bound_port
        self.here = f"127.0.0.1:{self.port}"

    def raw(self, method: str, path: str, headers: dict, body: bytes = b""):
        connection = http.client.HTTPConnection("127.0.0.1", self.port,
                                                timeout=10)
        self.addCleanup(connection.close)
        connection.putrequest(method, path, skip_host=True,
                              skip_accept_encoding=True)
        for name, value in headers.items():
            connection.putheader(name, value)
        if method == "POST":
            connection.putheader("Content-Length", str(len(body)))
        connection.endheaders(body or None)
        response = connection.getresponse()
        if response.getheader("Content-Type", "").startswith("text/event-stream"):
            data = response.fp.readline()  # the stream never ends
        else:
            data = response.read()
        return response, data

    def post(self, path: str, body: dict | None = None, **headers):
        sent = {"Host": self.here, "Content-Type": "application/json"}
        sent.update({k.replace("_", "-"): v for k, v in headers.items()})
        sent = {k: v for k, v in sent.items() if v is not None}
        return self.raw("POST", path, sent, json.dumps(body or {}).encode())


class HostTests(_Raw):
    def test_a_foreign_host_name_reads_nothing(self):
        song = self.dir / "private-folder" / "song.mp3"
        song.parent.mkdir()
        song.write_bytes(b"x")
        self.setlist.add(str(song))
        for path in GETS:
            with self.subTest(path):
                response, data = self.raw(
                    "GET", path, {"Host": f"evil.example:{self.port}"})
                self.assertEqual(response.status, 403)
                self.assertNotIn(b"private-folder", data)
                self.assertIn("ปฏิเสธคำขอ", data.decode("utf-8"))

    def test_a_foreign_host_name_commands_nothing(self):
        response, _ = self.post("/api/start", Host=f"evil.example:{self.port}")
        self.assertEqual(response.status, 403)
        self.assertFalse(self.panel.snapshot()["running"])

    def test_the_names_of_this_computer_work(self):
        for host in (self.here, f"localhost:{self.port}",
                     f"LocalHost:{self.port}", f"[::1]:{self.port}"):
            with self.subTest(host):
                response, _ = self.raw("GET", "/api/state", {"Host": host})
                self.assertEqual(response.status, 200)

    def test_the_port_must_be_the_panels_and_a_host_must_be_named(self):
        for headers in ({}, {"Host": "127.0.0.1"}, {"Host": "localhost:1"},
                        {"Host": f"127.0.0.1:{self.port}@evil.example"},
                        {"Host": f"127.0.0.1.evil.example:{self.port}"},
                        {"Host": ""}):
            with self.subTest(headers):
                response, _ = self.raw("GET", "/api/state", headers)
                self.assertEqual(response.status, 403)

    def test_numbers_are_only_taken_once_the_panel_faces_the_network(self):
        lan = f"192.168.1.5:{self.port}"
        response, _ = self.raw("GET", "/api/state", {"Host": lan})
        self.assertEqual(response.status, 403)
        # as `--host 0.0.0.0` does; binding it here would open this machine
        self.panel.host = "0.0.0.0"
        for host in (lan, f"[fd00::5]:{self.port}", self.here):
            with self.subTest(host):
                response, _ = self.raw("GET", "/api/state", {"Host": host})
                self.assertEqual(response.status, 200)
        response, _ = self.post("/api/stop", Host=lan, Origin=f"http://{lan}")
        self.assertEqual(response.status, 200)
        response, _ = self.raw("GET", "/api/state",
                               {"Host": f"studio.local:{self.port}"})
        self.assertEqual(response.status, 403)


class NameOptionTests(unittest.TestCase):
    def panel(self, **kwargs) -> ControlPanel:
        panel = ControlPanel(port=8765, demo=True,
                             setlist=Setlist(path=self.folder + "/q.json"),
                             **kwargs)
        self.addCleanup(panel.shutdown)
        return panel

    def setUp(self):
        import tempfile
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = tmp.name

    def test_other_names_have_to_be_listed(self):
        plain = self.panel(host="0.0.0.0")
        self.assertFalse(plain.allows_host("studio.local:8765"))
        listed = self.panel(host="0.0.0.0",
                            allow_hosts=["Studio.local", "http://nas:8765/"])
        for host in ("studio.local:8765", "STUDIO.LOCAL.:8765", "nas:8765"):
            self.assertTrue(listed.allows_host(host), host)
        self.assertFalse(listed.allows_host("studio.local:9000"))
        self.assertFalse(listed.allows_host("other.local:8765"))

    def test_a_name_given_as_the_bind_address_is_taken(self):
        panel = self.panel(host="studio.local")
        self.assertTrue(panel.allows_host("studio.local:8765"))
        self.assertFalse(panel.allows_host("other.local:8765"))

    def test_port_80_may_be_left_out(self):
        panel = ControlPanel(port=80, demo=True,
                             setlist=Setlist(path=self.folder + "/q.json"))
        self.addCleanup(panel.shutdown)
        self.assertTrue(panel.allows_host("localhost"))

    def test_the_command_takes_the_option_more_than_once(self):
        args = cli.build_parser().parse_args(
            ["ui", "--host", "0.0.0.0", "--allow-host", "studio.local",
             "--allow-host", "nas"])
        self.assertEqual(args.allow_host, ["studio.local", "nas"])
        with mock.patch("karaokelive.ui.ControlPanel") as made, \
                contextlib.redirect_stdout(io.StringIO()) as said:
            made.return_value.serve_forever.side_effect = KeyboardInterrupt
            made.return_value.rendering_shifts = False
            self.assertEqual(cli.cmd_ui(args), 0)
        self.assertEqual(made.call_args.kwargs["allow_hosts"],
                         ["studio.local", "nas"])
        self.assertIn("--allow-host", said.getvalue())


class OriginTests(_Raw):
    def test_commands_from_other_pages_change_nothing(self):
        for origin in ("http://evil.example", "null", "",
                       f"http://127.0.0.1:{self.port + 1}",
                       f"https://{self.here}",
                       f"http://localhost:{self.port}",  # not the Host asked
                       f"http://{self.here}.evil.example"):
            with self.subTest(origin):
                response, _ = self.post("/api/start", Origin=origin)
                self.assertEqual(response.status, 403)
                self.assertFalse(self.panel.snapshot()["running"])

    def test_other_pages_cannot_open_the_event_stream(self):
        for path in ("/api/events", "/api/queue"):
            response, _ = self.raw("GET", path, {
                "Host": self.here, "Origin": "http://evil.example"})
            self.assertEqual(response.status, 403)

    def test_the_panels_own_page_still_works(self):
        response, _ = self.post("/api/start", Origin=f"http://{self.here}")
        self.assertEqual(response.status, 200)
        self.assertTrue(self.panel.snapshot()["running"])
        response, data = self.raw("GET", "/api/events", {
            "Host": self.here, "Origin": f"http://{self.here}"})
        self.assertEqual(response.status, 200)
        self.assertTrue(data.startswith(b"data: "))


class ContentTypeTests(_Raw):
    def test_a_form_or_plain_text_post_changes_nothing(self):
        for kind in ("text/plain", "application/x-www-form-urlencoded",
                     "multipart/form-data; boundary=x", "application/jsonx",
                     None):
            with self.subTest(kind):
                response, data = self.post("/api/start", Content_Type=kind)
                self.assertEqual(response.status, 415)
                self.assertIn("application/json", json.loads(data)["error"])
                self.assertFalse(self.panel.snapshot()["running"])

    def test_json_with_a_charset_is_taken(self):
        response, _ = self.post("/api/start",
                                Content_Type="Application/JSON; charset=utf-8")
        self.assertEqual(response.status, 200)

    def test_nothing_invites_another_origin(self):
        response, _ = self.raw("OPTIONS", "/api/start", {
            "Host": self.here, "Origin": "http://evil.example",
            "Access-Control-Request-Method": "POST"})
        self.assertGreaterEqual(response.status, 400)
        answers = [response, self.post("/api/stop")[0],
                   self.raw("GET", "/api/state", {"Host": self.here})[0]]
        for answer in answers:
            names = [name.lower() for name, _ in answer.getheaders()]
            self.assertEqual(
                [n for n in names if n.startswith("access-control-")], [])


if __name__ == "__main__":
    unittest.main()
