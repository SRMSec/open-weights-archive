"""Tests that need no internet: a small local server plays the part of the real ones."""

import hashlib
import http.server
import io
import os
import re
import socketserver
import sys
import tarfile
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import openweights as ow  # noqa: E402

DATA = os.urandom(3 * 1024 * 1024 + 17)
SHA = hashlib.sha256(DATA).hexdigest()


class Handler(http.server.BaseHTTPRequestHandler):
    seen = []
    drops = 0

    def log_message(self, *args):
        pass

    def do_GET(self):
        cls = type(self)
        cls.seen.append((self.path, dict(self.headers)))
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", f"http://localhost:{self.server.server_port}/file")
            self.end_headers()
            return
        if self.path == "/missing":
            self.send_error(404)
            return
        start = 0
        wanted = re.match(r"bytes=(\d+)-", self.headers.get("Range", ""))
        if wanted and self.path != "/no-range":
            start = int(wanted.group(1))
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(DATA) - 1}/{len(DATA)}")
        else:
            self.send_response(200)
        body = DATA[start:]
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if cls.drops > 0:                       # cut the connection halfway
            cls.drops -= 1
            body = body[:len(body) // 2]
        self.wfile.write(body)
        self.close_connection = True


class Server(http.server.ThreadingHTTPServer):
    def server_bind(self):                      # the original looks up the host name, which can be slow
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        for patch in (mock.patch.dict(os.environ, {"OPENWEIGHTS_HOME": str(self.root / "home"), "HF_TOKEN": ""}),
                      mock.patch.object(ow.time, "sleep"), mock.patch("builtins.print")):
            patch.start()
            self.addCleanup(patch.stop)
        ow.set_language("en")
        self.config = ow.Config()
        self.config.override = {"folder": str(self.root / "archive"), "keep_free_gb": 0}


class DownloadTests(Base):
    def setUp(self):
        super().setUp()
        Handler.seen, Handler.drops = [], 0
        self.server = Server(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        patch = mock.patch.object(ow, "SOURCES", (*ow.SOURCES, self.url))
        patch.start()
        self.addCleanup(patch.stop)
        self.target = self.root / "archive" / "models" / "a" / "b" / "file.gguf"

    def item(self, path="/file", sha=SHA, size=len(DATA)):
        return {"path": "models/a/b/file.gguf", "size": size, "sha256": sha, "url": self.url + path}

    def test_download_and_skip_when_complete(self):
        self.assertTrue(ow.download([self.item()], self.config, ask=False))
        self.assertEqual(self.target.read_bytes(), DATA)
        requests = len(Handler.seen)
        self.assertTrue(ow.download([self.item()], self.config, ask=False))
        self.assertEqual(len(Handler.seen), requests)

    def test_resume_partial_file(self):
        self.target.parent.mkdir(parents=True)
        ow.part_path(self.target).write_bytes(DATA[:1000])
        self.assertTrue(ow.download([self.item()], self.config, ask=False))
        self.assertEqual(Handler.seen[0][1]["Range"], "bytes=1000-")
        self.assertEqual(self.target.read_bytes(), DATA)

    def test_speed_limit(self):
        now = [0.0]
        with mock.patch.object(ow.time, "monotonic", lambda: now[0]), \
                mock.patch.object(ow.time, "sleep", side_effect=lambda s: now.__setitem__(0, now[0] + s)):
            progress = ow.Progress(50e6, 1, limit=5)
            progress.start(1, "x", 50e6, 0)
            for _ in range(20):
                progress.advance(1e6)
            self.assertAlmostEqual(now[0], 4)
            now[0] += 100                            # a pause is not made up for later
            for _ in range(5):
                progress.advance(1e6)
            self.assertAlmostEqual(now[0], 105)

    def test_server_without_range_support(self):
        self.target.parent.mkdir(parents=True)
        ow.part_path(self.target).write_bytes(DATA[:1000])
        self.assertTrue(ow.download([self.item("/no-range")], self.config, ask=False))
        self.assertEqual(self.target.read_bytes(), DATA)

    def test_dropped_connections_are_resumed(self):
        Handler.drops = 3
        self.assertTrue(ow.download([self.item()], self.config, ask=False))
        self.assertEqual(self.target.read_bytes(), DATA)
        self.assertEqual(len(Handler.seen), 4)

    def test_wrong_checksum_is_discarded_and_stays_pending(self):
        self.assertFalse(ow.download([self.item(sha="0" * 64)], self.config, ask=False))
        self.assertFalse(self.target.exists())
        self.assertFalse(ow.part_path(self.target).exists())
        self.assertEqual(len(ow.Library(self.config.folder).pending()), 1)

    def test_missing_file_is_not_retried(self):
        self.assertFalse(ow.download([self.item("/missing")], self.config, ask=False))
        self.assertEqual(len(Handler.seen), 1)

    def test_partial_of_another_version_is_discarded(self):
        ow.Library(self.config.folder).add([self.item(sha="1" * 64)])
        self.target.parent.mkdir(parents=True)
        ow.part_path(self.target).write_bytes(b"old" * 100)
        self.assertTrue(ow.download([self.item()], self.config, ask=False))
        self.assertEqual(self.target.read_bytes(), DATA)

    def test_local_write_error_is_not_retried(self):
        ow.part_path(self.target).mkdir(parents=True)
        self.assertFalse(ow.download([self.item(size=10 ** 7)], self.config, ask=False))
        self.assertEqual(Handler.seen, [])

    def test_deleted_files_are_not_pending(self):
        ow.download([self.item()], self.config, ask=False)
        self.target.unlink()
        self.assertEqual(ow.Library(self.config.folder).pending(), [])

    def test_small_files_are_checked_with_their_git_hash(self):
        good = hashlib.sha1(b"blob %d\0" % len(DATA) + DATA).hexdigest()
        self.assertFalse(ow.download([{**self.item(sha=None), "git": "0" * 40}], self.config, ask=False))
        self.assertTrue(ow.download([{**self.item(sha=None), "git": good}], self.config, ask=False))
        self.assertEqual(ow.Library(self.config.folder).files["models/a/b/file.gguf"]["sha256"], SHA)

    def test_second_copy_repairs_damage(self):
        ow.download([self.item()], self.config, ask=False, models={"m@Q4": record("m", ["models/a/b/file.gguf"])})
        second = self.root / "second"
        self.assertTrue(ow.sync(self.config.folder, second, self.config, ask=False))
        self.assertEqual(list(ow.Library(second).models), ["m@Q4"])
        self.target.write_bytes(b"x" + DATA[1:])
        self.assertFalse(ow.verify(self.config))
        self.assertTrue(ow.sync(second, self.config.folder, self.config, ask=False))
        self.assertEqual(self.target.read_bytes(), DATA)
        self.assertTrue(ow.verify(self.config))

    def test_damaged_source_is_not_copied(self):
        ow.download([self.item()], self.config, ask=False)
        self.target.write_bytes(b"x" + DATA[1:])
        self.assertFalse(ow.sync(self.config.folder, self.root / "second", self.config, ask=False))
        self.assertFalse((self.root / "second" / "models" / "a" / "b" / "file.gguf").exists())

    def two_files(self):
        """An archive with a model made of two parts."""
        items = [self.item(), {**self.item(), "path": "models/a/b/two.gguf"}]
        files = [i["path"] for i in items]
        self.assertTrue(ow.download(items, self.config, ask=False, models={"m": record("m", files)}))
        return self.target, self.target.with_name("two.gguf")

    def test_incomplete_copy_is_never_reported_as_good(self):
        _, two = self.two_files()
        two.write_bytes(b"x" + DATA[1:])
        self.assertFalse(ow.verify(self.config))
        second = self.root / "second"
        self.assertFalse(ow.sync(self.config.folder, second, self.config, ask=False))
        self.config.override["folder"] = str(second)
        self.assertFalse(ow.verify(self.config))
        with self.assertRaises(ow.AppError):
            ow.usable_models(ow.Library(second))
        self.assertNotIn("two.gguf", (second / ow.INDEX).read_text(encoding="utf-8"))

    def test_interrupted_copy_knows_what_it_lacks(self):
        self.two_files()
        second, real, calls = self.root / "second", ow.copy_file, []

        def interrupted(*args):
            calls.append(1)
            if len(calls) == 2:
                raise KeyboardInterrupt
            return real(*args)
        with mock.patch.object(ow, "copy_file", interrupted):
            self.assertFalse(ow.sync(self.config.folder, second, self.config, ask=False))
        self.assertEqual(len(ow.Library(second).pending()), 1)
        self.assertTrue(ow.sync(self.config.folder, second, self.config, ask=False))
        self.config.override["folder"] = str(second)
        self.assertTrue(ow.verify(self.config))

    def test_files_missing_from_the_record_are_noticed(self):
        self.two_files()
        library = ow.Library(self.config.folder)
        del library.files["models/a/b/two.gguf"]
        library.save()
        self.assertFalse(ow.verify(self.config))

    def test_unreadable_file_does_not_stop_the_check(self):
        one, two = self.two_files()
        real = ow.hash_file

        def broken(path, digest):
            if path == one:
                raise OSError("bad sector")
            return real(path, digest)
        two.write_bytes(b"x" + DATA[1:])
        with mock.patch.object(ow, "hash_file", broken):
            self.assertFalse(ow.verify(self.config))
        self.assertEqual(len(ow.Library(self.config.folder).pending()), 2)

    def test_a_file_that_can_be_read_again_is_good_again(self):
        self.two_files()
        with mock.patch.object(ow, "hash_file", side_effect=OSError("loose cable")):
            self.assertFalse(ow.verify(self.config))
        self.assertEqual(len(ow.Library(self.config.folder).pending()), 2)
        self.assertTrue(ow.verify(self.config))
        self.assertEqual(len(ow.usable_models(ow.Library(self.config.folder))), 1)

    def test_invalid_entries_are_kept_and_reported(self):
        self.two_files()
        path = self.config.folder / ow.MANIFEST
        data = ow.read_json(path, {})
        data["files"]["models/a/b/two.gguf"]["url"] = "https://example.com/x"
        data["models"]["other"] = {"name": "x"}
        ow.write_json(path, data)
        ow.Library(self.config.folder).save()
        ow.write_index(ow.Library(self.config.folder))
        self.assertEqual(ow.Library(self.config.folder).ignored, 2)
        self.assertFalse(ow.verify(self.config))
        self.assertFalse(ow.sync(self.config.folder, self.root / "second", self.config, ask=False))

    def test_failed_restore_leaves_a_partial_download_alone(self):
        self.two_files()
        second = self.root / "second"
        ow.sync(self.config.folder, second, self.config, ask=False)
        self.target.unlink()
        ow.part_path(self.target).write_bytes(DATA[:1000])
        (second / "models" / "a" / "b" / "file.gguf").write_bytes(b"x" + DATA[1:])
        self.assertFalse(ow.sync(second, self.config.folder, self.config, ask=False))
        self.assertEqual(ow.part_path(self.target).read_bytes(), DATA[:1000])

    def test_damaged_record_uses_the_backup_and_is_never_overwritten(self):
        self.two_files()
        library = ow.Library(self.config.folder)
        library.path.write_text("")
        again = ow.Library(self.config.folder)
        self.assertEqual(again.files, library.files)
        self.assertEqual(again.pending(), [])
        library.backup.write_text("{")
        for action in (lambda: ow.verify(self.config), lambda: ow.download([self.item()], self.config, ask=False)):
            with self.assertRaises(ow.AppError):
                action()
        self.assertEqual(library.path.read_text(), "")

    def test_verify_fails_without_an_archive(self):
        with self.assertRaises(ow.AppError):
            ow.verify(self.config)

    def test_archived_files_are_never_overwritten(self):
        ow.download([self.item()], self.config, ask=False)
        changed = self.item(sha="1" * 64)
        self.assertTrue(ow.download([changed], self.config, ask=False))
        self.assertEqual(self.target.read_bytes(), DATA)
        self.assertTrue(ow.verify(self.config))

    def test_copies_with_different_versions_are_not_mixed(self):
        self.two_files()
        second = self.root / "second"
        ow.sync(self.config.folder, second, self.config, ask=False)
        library = ow.Library(second)
        library.files["models/a/b/two.gguf"]["sha256"] = "2" * 64
        library.save()
        self.target.with_name("two.gguf").unlink()
        self.assertFalse(ow.sync(second, self.config.folder, self.config, ask=False))
        self.assertFalse(self.target.with_name("two.gguf").exists())

    def test_only_one_instance_at_a_time(self):
        with ow.lock(self.config.folder):
            ow._locked.clear()                 # as another process would see it
            with self.assertRaises(ow.AppError):
                ow.download([self.item()], self.config, ask=False)
        self.assertTrue(ow.download([self.item()], self.config, ask=False))

    def test_large_files_are_refused_on_fat32(self):
        with mock.patch.object(ow, "is_fat", return_value=True), mock.patch.object(ow, "free_bytes", return_value=1e13):
            with self.assertRaises(ow.AppError):
                ow.download([self.item(size=5 * 10 ** 9)], self.config, ask=False)
        self.assertEqual(Handler.seen, [])

    def renew(self, sha=None, budget=None, published=True, start=True, **settings):
        if start:
            self.two_files()
            library = ow.Library(self.config.folder)
            library.models["m"]["role"] = ["r_tier", {"n": 8}]
            library.save()
        self.config.override.update(settings)
        new = {**(self.item(sha=sha) if sha else self.item()), "path": "models/n/n/new.gguf"}
        pick = {"key": "new", "record": {**record("new", [new["path"]]), "role": ["r_tier", {"n": 8}]}, "items": [new],
                "size": len(DATA)}
        pairs = [(pick, "m")] if "m" in ow.Library(self.config.folder).models else []
        with mock.patch.object(ow, "plan", return_value=[pick]), mock.patch.object(ow, "superseded", return_value=pairs), \
                mock.patch.object(ow, "still_published", return_value=published):
            good = ow.renew(self.config, budget or 2 * len(DATA), ask=False)
        return good, sorted(ow.Library(self.config.folder).models)

    def test_renew_replaces_when_the_space_is_full(self):
        self.assertEqual(self.renew(), (True, ["new"]))
        self.assertFalse(self.target.exists())

    def test_renew_adds_without_deleting_when_there_is_space(self):
        self.assertEqual(self.renew(budget=1e12), (True, ["m", "new"]))

    def test_renew_keeps_what_can_no_longer_be_downloaded(self):
        self.assertEqual(self.renew(published=False), (True, ["m"]))

    def test_renew_that_fails_is_finished_later(self):
        self.assertEqual(self.renew(sha="0" * 64), (False, ["m", "new"]))
        self.assertTrue(self.target.exists())
        library = ow.Library(self.config.folder)
        library.files["models/n/n/new.gguf"]["sha256"] = self.item()["sha256"]
        library.save()
        self.assertTrue(ow.resume(self.config, ask=False))
        self.assertEqual(self.renew(published=False, start=False), (True, ["m", "new"]))      # withdrawn meanwhile
        library = ow.Library(self.config.folder)
        library.models["new"]["replaces"] = "m"
        library.save()
        self.assertEqual(self.renew(start=False), (True, ["new"]))

    def test_still_published_needs_the_same_files_open_to_anyone(self):
        self.two_files()
        library = ow.Library(self.config.folder)
        for item in library.files.values():
            item["sha256"] = self.item()["sha256"]
        tree, info = [{"path": "file.gguf", "lfs": {"oid": self.item()["sha256"]}}], {"gated": False}

        def check(info=info, tree=tree):
            with mock.patch.object(ow, "fresh_json", lambda url: tree if "/tree/" in url else info):
                return ow.still_published(library.models["m"], library)
        self.assertTrue(check())
        self.assertFalse(check(info={"gated": "manual"}))
        self.assertFalse(check(info={"disabled": True}))
        self.assertFalse(check(tree=[]))
        with mock.patch.object(ow, "fresh_json", side_effect=ow.HttpError("limit", 429, limited=True)):
            self.assertFalse(ow.still_published(library.models["m"], library))

    def test_scripts_are_not_downgraded(self):
        target = self.root / "copy.py"
        for text, replaced in (('VERSION = "99.0.0"\n', False), ('VERSION = "0.9.0"\n', True), ("", True)):
            target.write_text(text)
            ow.install_script(target)
            self.assertEqual(target.read_text(encoding="utf-8") != text, replaced)

    def test_automatic_run_leaves_its_result(self):
        self.two_files()
        with mock.patch.dict(os.environ, {"OPENWEIGHTS_HOME": str(self.root / "home")}):
            ow.write_json(ow.auto_path("auto.json"), {"folder": "x"})
            texts = []
            patch = mock.patch.object(ow, "notify", lambda config, text: texts.append(text))
            patch.start()
            self.addCleanup(patch.stop)
            with mock.patch.object(ow, "update", side_effect=ow.AppError("no internet")):
                self.assertFalse(ow.auto_run(self.config))
            self.assertIn("no internet", "".join(str(c) for c in print.call_args_list))
            self.assertTrue(ow.auto_path("auto.log").exists())
            self.assertFalse(ow.auto_state()["ok"])
            with mock.patch.object(ow, "update", side_effect=KeyError("bug")), mock.patch.object(ow.traceback, "print_exc"):
                self.assertFalse(ow.auto_run(self.config))
            self.assertFalse(ow.auto_state()["ok"])
            self.assertEqual(texts, [ow.t("note_failed")] * 2)

            def update(config, ask):
                library = ow.Library(config.folder)
                library.models["m"]["online"] = False
                library.save()
                return True
            for _ in range(2):                       # it is said once, not every week
                with mock.patch.object(ow, "update", update):
                    self.assertTrue(ow.auto_run(self.config))
            self.assertEqual(texts[2:], [ow.t("note_gone", n="m")])
            self.assertTrue(ow.auto_state()["ok"])

    def test_archive_explains_itself(self):
        name = "<script>x</script>"
        ow.download([self.item()], self.config, ask=False, models={"m@Q4": record(name, ["models/a/b/file.gguf"])})
        page = (self.config.folder / ow.INDEX).read_text(encoding="utf-8")
        self.assertNotIn("<script>", page)
        self.assertIn("models/a/b/file.gguf", page)
        self.assertNotIn(str(self.root), page)          # it must keep working in another place
        self.assertEqual((self.config.folder / "SHA256SUMS").read_text(), f"{SHA}  models/a/b/file.gguf\n")
        copy = self.config.folder / "openweights.py"
        with mock.patch.object(ow, "__file__", str(copy)):
            self.assertEqual(ow.Config().folder, self.config.folder)

    def test_delete_keeps_shared_files(self):
        ow.download([self.item()], self.config, ask=False,
                    models={"a": record("a", ["models/a/b/file.gguf"]), "b": record("b", ["models/a/b/file.gguf"])})
        library = ow.Library(self.config.folder)
        library.delete(["a"])
        self.assertTrue(self.target.exists())
        library.delete(["b"])
        self.assertFalse(self.target.exists())
        self.assertEqual(ow.Library(self.config.folder).files, {})

    def test_not_enough_space(self):
        with self.assertRaises(ow.AppError):
            ow.download([self.item(size=10 ** 18)], self.config, ask=False)
        self.assertEqual(Handler.seen, [])

    def test_verify_detects_damage(self):
        ow.download([self.item()], self.config, ask=False)
        self.assertTrue(ow.verify(self.config))
        self.target.write_bytes(b"x" + DATA[1:])
        self.assertFalse(ow.verify(self.config))
        self.assertFalse(ow.verify(self.config))        # still reported the second time
        self.assertTrue(ow.resume(self.config, ask=False))
        self.assertEqual(self.target.read_bytes(), DATA)

    def test_token_is_not_sent_to_another_host(self):
        request = urllib.request.Request(self.url + "/redirect", headers={"Authorization": "Bearer secret"})
        ow.OPENER.open(request).read()
        self.assertIn("Authorization", Handler.seen[0][1])
        self.assertNotIn("Authorization", Handler.seen[1][1])

    def test_token_only_goes_to_hugging_face(self):
        with mock.patch.dict(os.environ, {"HF_TOKEN": "secret"}):
            ow.open_url(self.url + "/file").read()
        self.assertNotIn("Authorization", Handler.seen[0][1])


def record(name, files):
    return {"name": name, "repo": "org/" + name, "kind": "chat", "version": "Q4", "license": "mit", "family": name,
            "lab": "org", "memory": 10, "role": ["r_manual", {}], "main": files[0], "vision": None, "files": files}


def candidate(name, lab, size, downloads=10 ** 6):
    """A model as the catalog returns it, with a single version."""
    model = ow.to_model({"id": f"{lab}/{name}", "downloads": downloads, "gguf": {"total": size / 0.6}})
    tree = [entry(f"{name}-Q4_K_M.gguf", int(size), name), {"type": "file", "path": "LICENSE", "size": 5, "oid": "a" * 40}]
    model["variants"], model["mmproj"] = ow.parse_variants(tree)
    model["files"], model["choice"] = ow.to_files(tree), model["variants"][0]
    return model


def entry(path, size, sha="x"):
    return {"type": "file", "path": path, "size": size, "lfs": {"oid": sha}}


class CatalogTests(Base):
    TREE = [
        entry("Q4_K_M/M-Q4_K_M-00001-of-00002.gguf", 20e9), entry("Q4_K_M/M-Q4_K_M-00002-of-00002.gguf", 10e9),
        entry("engram/M-engram-Q4.gguf_file", 10e9), entry("M-UD-Q5_K_XL.gguf", 28e9), entry("M-Q2_K.gguf", 12e9),
        entry("M-Q8_0-00001-of-00002.gguf", 30e9), entry("MTP/mtp-M-Q8_0.gguf", 2e9),
        entry("dflash-M-Q4_K_M.gguf", 1e9), entry("mmproj-BF16.gguf", 1e9), entry("mmproj-F16.gguf", 1e9),
        {"type": "file", "path": "README.md", "size": 5},
    ]

    def test_versions(self):
        variants, vision = ow.parse_variants(self.TREE)
        self.assertEqual([v["label"] for v in variants], ["Q2_K", "UD-Q5_K_XL", "Q4_K_M"])   # Q8_0 is incomplete
        split = variants[-1]
        self.assertEqual((split["size"], split["memory"]), (30e9, 20e9))      # the table stays on disk
        self.assertEqual(vision["path"], "mmproj-F16.gguf")

    def test_choice_depends_on_memory(self):
        variants, _ = ow.parse_variants(self.TREE)
        pick = lambda budget, quality="balanced": ow.pick_variant(variants, budget, quality, 30e9)  # noqa: E731
        self.assertEqual(pick(29e9)["label"], "UD-Q5_K_XL")
        self.assertEqual(pick(29e9, "compact")["label"], "Q4_K_M")
        self.assertEqual(pick(21e9)["label"], "Q4_K_M")
        self.assertIsNone(pick(15e9))                                          # Q2 is never recommended

    def test_quant_names(self):
        for name, bits in {"m-UD-IQ3_XXS": 3, "m.Q4_K_M": 4, "bge-q8_0": 8, "m-BF16": 16, "m-MXFP4": 4}.items():
            self.assertEqual(ow.quant_bits(ow.QUANT.search(name).group(1).upper()), bits, name)

    def test_lora_and_repeated_labels(self):
        tree = [entry("A-Q4_K_M.gguf", 5e9), entry("b-Q8-distill-q4_k_m.gguf", 6e9), entry("A-lora-F16.gguf", 1e8)]
        self.assertEqual([(v["label"], v["bits"]) for v in ow.parse_variants(tree)[0]],
                         [("Q4_K_M", 4), ("b-Q8-distill-q4_k_m", 4)])

    def test_long_names_are_never_cut(self):
        name = "publisher/a-very-long-model-name-26B-A4B-it-GGUF"
        model = {**ow.to_model({"id": name}), "name": name, "mmproj": None,
                 "choice": {"label": "Q4_K_M", "size": 1, "memory": 1}}
        with mock.patch.dict(os.environ, {"COLUMNS": "60"}):
            ow.print_models([model], self.config, 32)
        self.assertIn(name, "".join(str(c) for c in print.call_args_list))

    def test_pinned_repository_without_gguf_is_skipped(self):
        self.config.override["pinned"] = ["org/plain"]
        plain = {**ow.to_model({"id": "org/plain"}), "variants": [], "mmproj": None}
        with mock.patch.object(ow, "list_models", return_value=[]), mock.patch.object(ow, "get_model", return_value=plain):
            self.assertEqual(ow.recommend(self.config, 32), [])

    def test_repository_names(self):
        self.assertEqual(ow.check_repo("hf.co/org/model?x=1"), "org/model")
        self.assertEqual(ow.check_repo("https://huggingface.co/org/model-GGUF/tree/main"), "org/model-GGUF")
        for bad in ("model", "../x/y", "a/../b", "a/b/c", "a/b?x=1", ""):
            with self.assertRaises(ow.AppError, msg=bad):
                ow.check_repo(bad)


class QualityTests(Base):
    def models(self, *names, downloads=10 ** 6):
        return [ow.to_model({"id": f"unsloth/{n.split('/')[1]}-GGUF", "downloads": downloads, "tags": [f"base_model:quantized:{n}"],
                             "gguf": {"total": 9 * 10 ** 9}}) for n in names]

    def rate(self, models, chat=None, coding=None, reported=None, everything=None, **values):
        boards = {"chat": chat or {}, "code": coding or {}}
        with mock.patch.object(ow, "arena_board", lambda kind, refresh=False: {ow.name_key(k): v for k, v in boards[kind].items()}), \
                mock.patch.object(ow, "reported_results", lambda lab, refresh=False: reported or {}), \
                ow.concurrent.futures.ThreadPoolExecutor(2) as pool:
            ow.rate(models, everything or models, pool, **values)
        return [m["rated"] for m in models]

    def test_names(self):
        for one, other in (("Gemma 4 26B A4B", "gemma-4-26B-A4B-it"), ("GLM-5.3 (Max)", "GLM-5.3"),
                           ("DeepSeek-V4.1-Flash-20261214 (Max)", "DeepSeek-V4.1-Flash-1214"),
                           ("Qwen3-30B-A3B-Instruct (2507)", "Qwen3-30B-A3B-Instruct-2507")):
            self.assertEqual(ow.name_key(one), ow.name_key(other))
        for one, other in (("DeepSeek-V4-Flash", "DeepSeek-V4-Flash-0731"), ("GLM-4.7-Flash", "GLM-4.7-Flash-REAP-23B-A3B"),
                           ("Qwen3.5-27B", "Qwen3.5-9B"), ("DeepSeek-V4-Pro Preview (High)", "DeepSeek-V4-Pro")):
            self.assertNotEqual(ow.name_key(one), ow.name_key(other))

    def test_arena_counts_more_than_what_authors_say(self):
        models = self.models("a/voted-9B", "b/boaster-9B", "c/other-9B", "d/another-9B", "e/unknown-9B")
        reported = {f"{lab}/{name}-9b": {"cais/hle": value, "idavidrein/gpqa": value, "tiger-lab/mmlu-pro": value}
                    for lab, name, value in (("b", "boaster", 100), ("c", "other", 20), ("d", "another", 10))}
        voted, boaster, other, another, unknown = self.rate(models, {"voted 9B": 1450, **{f"x{n}": 1300 + n for n in range(20)}}, reported=reported)
        self.assertTrue(voted > boaster > unknown > another)
        self.assertEqual(unknown, 0.5)
        self.assertEqual([ow.quality_text(m) for m in models], ["1450", "author", "author", "author", "-"])

    def test_a_name_without_size_is_used_only_if_there_is_one_size(self):
        small, large = self.models("a/glimmer-9B", "a/glimmer-30B")
        self.rate([small], {"Glimmer": 1450, "x": 1200}, everything=[small, large])
        self.assertIsNone(small["arena"])
        self.rate([large], {"Glimmer": 1450, "x": 1200}, everything=[large])
        self.assertEqual(large["arena"], ("chat", 1450))

    def test_code_board_leads_for_code(self):
        models = self.models("a/one-9B", "a/two-9B")
        boards = {"chat": {"one-9B": 1500, "two-9B": 1200}, "coding": {"one-9B": 1200, "two-9B": 1500}}
        one, two = self.rate(models, **boards)
        self.assertGreater(one, two)
        one, two = self.rate(models, **boards, code=True)
        self.assertGreater(two, one)

    def board(self, *answers):
        with mock.patch.object(ow, "_boards", {}), mock.patch.object(ow, "_unread", set()) as unread, \
                mock.patch.object(ow, "fetch_json", side_effect=answers) as fetch:
            return ow.arena_board("chat"), ow.arena_board("code") if unread else None, bool(unread), fetch.call_count

    def test_unreadable_sites_are_not_an_error(self):
        def page(total, *rows, **more):
            return {"num_rows_total": total, "rows": [{"row": {"model_name": n, "rating": r}} for n, r in rows], **more}
        self.assertEqual(self.board(page(2, ("a", 1500)), page(2, ("b", 1400))), ({"a": 1500, "b": 1400}, None, False, 2))
        for answers in ([ow.HttpError("x")], [page(2, ("a", 1)), ow.HttpError("x")], [{"error": "x"}], [[]], [page(2, ("a", 1)), page(2)],
                        [page(1, ("a", 1), partial=True)], [page(float("inf"), ("a", 1))], [page(10 ** 9, ("a", 1))]):
            # Half a leaderboard would mislead, and a site that has just failed is not asked again.
            self.assertEqual(self.board(*answers), ({}, {}, True, len(answers)))
        odd = [(None, 1), (7, 1), ("a", None), ("b", 1e6), ("c", float("nan")), ("d", float("inf")), ("e", 10 ** 400), ("f", 1300)]
        self.assertEqual(self.board(page(len(odd), *odd))[0], {"f": 1300})
        for answers, failed in ((ow.HttpError("x"), True), ([{"error": "x"}], True), ([[{"id": "a/b", "evalResults": [{"error": "x"}]}]], False)):
            with mock.patch.object(ow, "_unread", set()) as unread, mock.patch.object(ow, "fetch_json", side_effect=answers):
                self.assertFalse(any(ow.reported_results("a").values()))
                self.assertEqual(bool(unread), failed)

    def test_absurd_benchmarks_are_ignored(self):
        def results(value):
            return [{"id": "a/b", "evalResults": [{"data": {"dataset": {"id": "cais/hle"}, "value": value}}]}]
        for value in (1e6, -1e6, 10 ** 400, float("nan"), float("inf"), "90", True, None, 0.7):
            with mock.patch.object(ow, "fetch_json", return_value=results(value)):
                self.assertEqual(ow.reported_results("a"), {"a/b": {}}, value)
        with mock.patch.object(ow, "fetch_json", return_value=results(62.5)):
            self.assertEqual(ow.reported_results("a"), {"a/b": {"cais/hle": 62.5}})

    def test_nothing_is_replaced_if_a_source_of_quality_failed(self):
        with mock.patch.object(ow, "plan", return_value=[]), mock.patch.object(ow, "superseded", return_value=[]) as superseded:
            for unread, prefer, calls in (({"arena"}, "quality", 0), ({"qwen"}, "quality", 0), ({"qwen"}, "popularity", 1), (set(), "quality", 2)):
                self.config.override["prefer"] = prefer
                with mock.patch.object(ow, "_unread", unread):
                    ow.renew(self.config, 1e12, ask=False)
                self.assertEqual(superseded.call_count, calls)


class PlanTests(Base):
    MODELS = {8: [("small", "a", 5e9), ("small-b", "b", 5e9)], 16: [("medium", "a", 10e9)],
              32: [("large", "a", 20e9), ("large-b", "b", 20e9), ("rare", "c", 20e9, 5)], 64: [("super-coder", "c", 45e9)]}

    def plan(self, budget, **settings):
        self.config.override.update({"memory_gb": 32, **settings})

        def recommend(config, gb, kind="chat", *args, **kwargs):
            if kind != "chat":
                return [candidate(kind, "e", 1e9)]
            name = kwargs.get("name")
            # Like the real one with many models: code ones only appear if they are asked for.
            return [candidate(*m) for m in self.MODELS.get(gb, []) if bool(name) == bool(ow.CODE.search(m[0]))]
        app = {"path": "software/llamacpp/b1/x.zip", "size": 10 ** 8, "sha256": "y", "url": "https://x/x.zip", "systems": ["linux-x64"]}
        with mock.patch.object(ow, "recommend", recommend), mock.patch.object(ow, "app_items", lambda a, systems, refresh=False: [app] if a["id"] == "llamacpp" else []):
            return ow.plan(self.config, budget, ow.Library(self.config.folder))

    def test_helpers_of_image_generators_are_not_chat_models(self):
        raw = {"id": "unsloth/x-9B-GGUF", "downloads": 10 ** 6, "pipeline_tag": "image-text-to-text", "tags": ["gguf"],
               "createdAt": ow.datetime.now(ow.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z"),
               "gguf": {"total": 9 * 10 ** 9, "chat_template": "x", "context_length": 8192}}
        self.assertTrue(ow._wanted(ow.to_model(raw), "chat", self.config, 20e9))
        raw["tags"].append("text-to-image")
        self.assertFalse(ow._wanted(ow.to_model(raw), "chat", self.config, 20e9))

    def test_focus(self):
        roles = {p["record"]["role"][1].get("n") for p in self.plan(500e9, focus="mine") if p["record"]}
        self.assertEqual(roles - {None}, {8, 16, 32})
        for memory, sizes in ((32, [8, 16, 32]), (24, [8, 16, 24]), (36, [8, 16, 32]), (4, [4])):
            self.config.override.update(focus="mine", memory_gb=memory)
            self.assertEqual(ow.tier_sizes(self.config), sizes)

    def test_code_focus_is_not_filled_with_general_models(self):
        picks = [p["record"] for p in self.plan(5e12, focus="code", memory_gb=16) if p["record"] and p["record"]["kind"] == "chat"]
        self.assertTrue(any(r["role"][0] == "r_code_n" for r in picks))
        self.assertTrue(all(r["role"][0] == "r_code_n" or r["role"][1]["n"] <= 16 for r in picks), picks)

    def test_code_focus_does_not_grow_with_every_update(self):
        library = ow.Library(self.config.folder)
        first = self.plan(5e12, focus="code")
        library.models = {p["key"]: p["record"] for p in first if p["record"]}
        library.files = {i["path"]: {"url": ow.HF + "/x", **i, "sha256": "1" * 64, "done": True} for p in first if p["record"]
                         for i in p["items"]}
        library.save()
        self.assertEqual(len(ow.Library(self.config.folder).models), len(library.models))
        self.assertEqual([n for n in self.names(self.plan(5e12, focus="code")) if n != "software"], [])

    def test_notifications_can_be_turned_off_and_never_fail(self):
        with mock.patch.object(ow.subprocess, "run", side_effect=OSError) as run:
            ow.notify(self.config, "x")
            self.config.override["notify"] = False
            ow.notify(self.config, "x")
        self.assertEqual(run.call_count, 1)

    def test_every_setting_is_in_the_menu(self):
        self.assertEqual(sorted(k for _, group in ow.GROUPS for k in group), sorted(ow.DEFAULTS))

    def names(self, picks):
        return [p["record"]["name"] if p["record"] else "software" for p in picks]

    def test_collection_fits_and_covers_every_use(self):
        for budget in (7e9, 30e9, 60e9, 500e9):
            picks = self.plan(budget)
            self.assertLessEqual(sum(p["size"] for p in picks), budget)
            self.assertEqual(self.names(picks)[-1], "software")
        self.assertEqual(self.plan(5e8), [])
        names = self.names(picks)
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue({"small", "embeddings", "speech", "large", "super-coder"} <= set(names), names)
        self.assertNotIn("rare", names)                    # hardly anyone uses it
        self.assertTrue(all(any(i["path"].endswith("LICENSE") for i in p["items"]) for p in picks[:-1]))

    def test_what_this_computer_can_run_goes_first(self):
        self.assertIn("large", self.names(self.plan(50e9)))

    def apps(self, picks):
        return [p["app"] for p in picks if not p["record"]]

    def test_three_ways_to_keep_software(self):
        def items(app, system, refresh=False):
            return [ow.app_item(app, "v1", f"{system}.zip", 10 ** 8, ow.HF + "/x", "1" * 64)] if system in app["assets"] else []

        def picks(mode, budget=500e9, originals=False):
            self.config.override.update(software=mode, systems=["linux-x64"], originals=originals)
            wanted = {"gguf", "code"} | ({"original"} if originals else set())
            with mock.patch.object(ow, "find_app", items):
                return self.apps(ow.software_picks(self.config, budget, wanted))
        self.assertEqual(picks("none"), [])
        self.assertEqual(picks("needed"), ["llamacpp", "jan", "llamafile", "pi", "opencode"])
        self.assertTrue({"ollama", "lmstudio", "nvidia", "llamacpp-cuda"} <= set(picks("all")))
        self.assertNotIn("vllm", picks("all"))                       # it would have nothing to run
        self.assertIn("vllm", picks("needed", originals=True))
        self.assertEqual(picks("all", budget=1e9)[0], "llamacpp")
        self.assertLess(len(picks("all", budget=1e9)), 4)            # the space is mostly for models

    def test_one_failing_page_does_not_stop_the_plan(self):
        def items(app, system, refresh=False):
            if app["id"] == "jan":
                raise ow.AppError("changed")
            return [ow.app_item(app, "v1", f"{system}.zip", 1, ow.HF + "/x")] if system in app["assets"] else []
        self.config.override["systems"] = ["linux-x64"]
        with mock.patch.object(ow, "find_app", items):
            self.assertEqual(self.apps(ow.software_picks(self.config, 1e12, {"gguf"})), ["llamacpp", "llamafile"])

    def test_package_lists(self):
        def block(name, host="https://files.pythonhosted.org/p"):
            return (f'[[packages]]\nname = "{name}"\nversion = "1.2"\nwheels = [{{ url = "{host}/{name}-1.2%2Bcu-any.whl", '
                    f'upload-time = 2026-01-01T00:00:00Z, size = 7, hashes = {{ sha256 = "{"a" * 64}" }} }}]\n')
        app = ow.APPS["vllm"]
        found = ow.parse_lock(app, "linux-x64", 'lock-version = "1.0"\n' + block("numpy") + block("vllm"))
        self.assertEqual([i["path"] for i in found], [f"software/vllm/1.2/linux-x64/{n}-1.2+cu-any.whl" for n in ("numpy", "vllm")])
        self.assertEqual((found[0]["size"], found[0]["sha256"]), (7, "a" * 64))
        for bad in (block("numpy"), block("vllm", "https://example.com"), block("vllm") + '[[packages]]\nname = "x"\n'):
            with self.assertRaises(ow.AppError):
                ow.parse_lock(app, "linux-x64", bad)

    def software(self, library, app, version, *systems, done=True):
        item = {**ow.app_item(ow.APPS[app], version, f"{systems[0]}.bin", 3, ow.HF + "/x", "1" * 64), "systems": list(systems)}
        target = library.folder / item["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"abc")
        library.files[item["path"]] = {**item, "done": done}
        return item

    def versions(self, library):
        return sorted("/".join(p.split("/")[2:]) for p in library.files)

    def test_old_software_is_pruned_but_the_previous_version_stays(self):
        library = ow.Library(self.config.folder)
        for version in ("v0.8.8", "v0.8.10"):
            self.software(library, "jan", version, "linux-x64")
        ow.prune_software(library, [self.software(library, "jan", "v0.9.0", "linux-x64", done=False)], 1e9)
        self.assertEqual(len(library.files), 3)                      # the new one is not complete yet
        newest = self.software(library, "jan", "v0.9.0", "linux-x64")
        ow.prune_software(library, [newest], 1e9)
        self.assertEqual(self.versions(library), ["v0.8.10/linux-x64.bin", "v0.9.0/linux-x64.bin"])
        self.assertFalse((library.folder / "software/jan/v0.8.8/linux-x64.bin").exists())
        ow.prune_software(library, [newest], 5)                      # no room for two versions
        self.assertEqual(self.versions(library), ["v0.9.0/linux-x64.bin"])

    def test_pruning_looks_at_each_system_on_its_own(self):
        library = ow.Library(self.config.folder)
        linux = self.software(library, "nvidia", "620", "linux-x64")
        self.software(library, "nvidia", "610", "windows-x64")
        windows = self.software(library, "nvidia", "621", "windows-x64")
        self.software(library, "jan", "v1", "darwin-arm64", "darwin-x64")       # for another computer
        self.software(library, "jan", "v1", "linux-x64")
        jan = self.software(library, "jan", "v2", "linux-x64")
        legacy = self.software(library, "ollama", "v1", "linux-x64")
        library.files[legacy["path"]].pop("systems")                 # recorded by version 1.0
        ow.prune_software(library, [linux, windows, jan, self.software(library, "ollama", "v3", "linux-x64")], 1)
        self.assertEqual(self.versions(library), ["620/linux-x64.bin", "621/windows-x64.bin", "v1/darwin-arm64.bin",
                                                  "v1/linux-x64.bin", "v2/linux-x64.bin", "v3/linux-x64.bin"])
        self.assertIn("software/ollama/v1/linux-x64.bin", library.files)

    def test_what_was_left_out_is_not_proposed_again(self):
        library = ow.Library(self.config.folder)
        library.declined = {"large", "llamacpp"}
        library.save()
        names = self.names(self.plan(500e9))
        self.assertNotIn("large", names)
        self.assertNotIn("software", names)

    def test_a_dry_run_changes_nothing(self):
        library = ow.Library(self.config.folder)
        self.software(library, "jan", "v1", "linux-x64")
        library.current = [self.software(library, "jan", "v2", "linux-x64")]
        library.save()
        before = {p: p.read_bytes() for p in library.folder.rglob("*") if p.is_file()}

        def plan(config, budget, given, refresh=False):
            given.current = library.current
            return []
        with mock.patch.object(ow, "plan", plan):
            ow.create(self.config, 5, ask=False, dry_run=True)
            self.assertEqual({p: p.read_bytes() for p in library.folder.rglob("*") if p.is_file()}, before)
            ow.create(self.config, 5, ask=False)
        self.assertEqual(self.versions(ow.Library(self.config.folder)), ["v2/linux-x64.bin"])

    def test_leaving_out_everything_is_remembered(self):
        library = ow.Library(self.config.folder)
        self.software(library, "jan", "v1", "linux-x64")
        library.save()
        model = candidate("m", "org", 5)
        pick = {**ow.make_pick(model, model["choice"], self.config), "size": 5}
        for answer, expected in (("q", set()), ("1", {pick["record"]["family"]})):
            with mock.patch.object(ow, "plan", return_value=[pick]), mock.patch("builtins.input", return_value=answer):
                ow.create(self.config, 1e9)
            self.assertEqual(ow.Library(self.config.folder).declined, expected)

    def test_deleting_one_version_of_an_app_does_not_leave_it_out(self):
        library = ow.Library(self.config.folder)
        for version in ("v1", "v2"):
            self.software(library, "jan", version, "linux-x64")
        library.save()
        for expected in (set(), {"jan"}):
            with mock.patch("builtins.input", side_effect=["1", "y"]):
                ow.menu_archive(self.config)
            self.assertEqual(ow.Library(self.config.folder).declined, expected)

    def test_a_pin_wins_over_having_left_it_out(self):
        model = candidate("large", "a", 20)
        library = ow.Library(self.config.folder)
        library.declined = {model["family"]}
        library.save()
        with mock.patch.object(ow, "get_model", return_value=model), mock.patch.object(ow, "choose", return_value=model["choice"]):
            self.assertIn("large", self.names(self.plan(500e9, pinned=["a/large"])))

    def test_one_bad_pin_does_not_unprotect_the_others(self):
        with mock.patch.dict(os.environ, {"OPENWEIGHTS_HOME": str(self.root / "pins")}):
            ow.write_json(ow.app_dir("config") / "config.json", {"pinned": ["org/old", "nonsense"]})
            self.assertEqual(ow.Config()["pinned"], ["org/old"])

    def test_a_damaged_systems_field_only_stops_pruning(self):
        library = ow.Library(self.config.folder)
        item = self.software(library, "jan", "v1", "linux-x64")
        library.files[item["path"]]["systems"] = 7
        library.save()
        library = ow.Library(self.config.folder)
        ow.prune_software(library, [self.software(library, "jan", "v2", "linux-x64")], 1)
        self.assertEqual(len(library.files), 2)

    def test_pins_are_normalized(self):
        self.assertEqual(ow.parse_setting("pinned", "https://huggingface.co/org/old/tree/main"), ["org/old"])
        with self.assertRaises(ow.AppError):
            ow.parse_setting("pinned", "nonsense")

    def test_a_full_archive_still_gets_new_software(self):
        old = {"path": "software/llamacpp/b0/x.zip", "size": 10 ** 8, "sha256": "1" * 64, "url": ow.HF + "/x", "done": True}
        with mock.patch.object(ow.Library, "size", return_value=int(50e9)), \
                mock.patch.object(ow.Library, "_read", return_value={"files": {old["path"]: old}, "models": {}}):
            picks = self.plan(50e9)
        self.assertEqual(self.apps(picks), ["llamacpp"])
        self.assertEqual(self.names(picks), ["software"])

    def test_only_superseded_models_are_replaced(self):
        def pick(name, created, n=8, role="r_tier"):
            model = {**candidate(name, "org", 5), "created": created}
            return ow.make_pick(model, model["choice"], self.config, role, n=n)
        library = ow.Library(self.config.folder)
        for name, change in (("old", {}), ("withdrawn", {"online": False}), ("by-hand", {"role": ["r_manual", {}]}),
                             ("recent", {"created": "2026-11-01"}), ("other-size", {"role": ["r_tier", {"n": 16}]}), ("good", {})):
            made = pick(name, "2026-01-01")
            library.models[name] = {**made["record"], "online": True, **change}
        ideal = [pick("good", "2026-01-01"), pick("new", "2026-12-01"), pick("newer", "2026-12-02")]
        self.assertEqual([(p["record"]["name"], k) for p, k in ow.superseded(library, ideal, self.config)], [("new", "old")])
        self.config.override["pinned"] = ["ORG/Old"]
        self.assertEqual(ow.superseded(library, ideal, self.config), [])

    def test_new_revisions_are_kept_beside_the_old_one(self):
        def pick(sha, weights):
            model = candidate("m", "org", 5)
            model["sha"] = sha
            for f in model["choice"]["files"]:
                f["sha256"] = weights * 64
            return ow.make_pick(model, model["choice"], self.config)
        library = ow.Library(self.config.folder)
        first = pick("a" * 40, "1")
        library.files = {i["path"]: {**i, "done": True} for i in first["items"]}
        library.models = {first["key"]: first["record"]}
        self.assertEqual(ow.place([first], library), [first])
        new = ow.place([pick("b" * 40, "2")], library)[0]
        self.assertEqual(new["record"]["main"], "models/org/m/rev-bbbbbbbb/m-Q4_K_M.gguf")
        self.assertEqual(new["key"], "org/m@Q4_K_M@rev-bbbbbbbb")
        self.assertEqual(new["record"]["files"], [i["path"] for i in new["items"]])
        self.assertIn("models/org/m/LICENSE", new["record"]["files"])      # it did not change
        self.assertEqual(ow.version_name(new["record"]), "Q4_K_M rev-bbbbbbbb")
        library.files.update({i["path"]: {**i, "done": True} for i in new["items"]})
        again = ow.place([pick("c" * 40, "2")], library)[0]                  # same weights in a later revision
        self.assertEqual(again["record"]["files"], new["record"]["files"])

    def test_archived_models_are_not_proposed_again(self):
        library = ow.Library(self.config.folder)
        library.models = {"x": record("small", ["models/f"])}
        library.files = {"models/f": {"path": "models/f", "size": 5, "sha256": None, "url": ow.HF + "/x", "done": True}}
        library.save()
        self.assertNotIn("small", self.names(self.plan(500e9)))

    def test_withdrawn_models_are_reported(self):
        library = ow.Library(self.config.folder)
        library.models = {"x": record("gone", ["f"]), "y": record("here", ["g"])}

        def fetch(url, *args, **kwargs):
            if "gone" in url:
                raise ow.HttpError("no", 401)
            return {}
        with mock.patch.object(ow, "fresh_json", fetch):
            self.assertEqual(ow.check_online(library), ["gone"])
        with mock.patch.object(ow, "fresh_json", side_effect=ow.HttpError("offline")):
            with self.assertRaises(ow.AppError):            # no connection is not the same as withdrawn
                ow.check_online(library)

    def test_sizes(self):
        for text, size in {"500": 500e9, "500 GB": 500e9, "1,5tb": 1.5e12, "2 T": 2e12, "500MB": 5e8, "5 m": 5e6}.items():
            self.assertEqual(ow.parse_size(text), size)
        for bad in ("", "0", "x", "-5", "5 KB"):
            self.assertIsNone(ow.parse_size(bad), bad)


class FetchTests(Base):
    asked = 0

    def fetch(self, *answers):
        self.asked += 1                 # a new address each time, so that the cache does not answer
        answers = [io.BytesIO(a) if isinstance(a, bytes) else a for a in answers]
        with mock.patch.object(ow, "open_url", side_effect=answers) as opened:
            try:
                return ow.fetch(f"https://x.test/{self.asked}", refresh=True), opened.call_count
            except ow.HttpError as error:
                return error.code, opened.call_count

    def test_brief_failures_are_retried(self):
        def broken(code):
            return ow.urllib.error.HTTPError("https://x.test", code, "", {}, io.BytesIO())
        with mock.patch.object(ow, "_reached", set()), mock.patch.object(ow, "_refreshed", set()):
            self.assertEqual(self.fetch(OSError()), (0, 1))                          # no connection: say it now
            self.assertEqual(self.fetch(b"a"), ("a", 1))
            self.assertEqual(self.fetch(OSError(), broken(502), b"b"), ("b", 3))
            self.assertEqual(self.fetch(broken(404)), (404, 1))
            self.assertEqual(self.fetch(broken(429)), (429, 1))
            self.assertEqual(self.fetch(OSError(), OSError(), OSError()), (0, 3))
            self.assertEqual(self.fetch(OSError()), (0, 1))

    def test_an_old_answer_is_enough_for_what_is_optional(self):
        def ask(*answers):
            with mock.patch.object(ow, "_refreshed", set()), mock.patch.object(ow, "open_url", side_effect=answers) as opened:
                return ow.fetch("https://y.test/", refresh=True, optional=True), opened.call_count
        self.assertEqual(ask(OSError(), io.BytesIO(b"a")), ("a", 2))
        self.assertEqual(ask(OSError(), OSError()), ("a", 2))


class EngineTests(Base):
    def test_damaged_engine_is_refused_even_if_already_unpacked(self):
        archive = self.pack("llama/llama-server" + (".exe" if os.name == "nt" else ""))
        library = ow.Library(self.config.folder)
        path = "software/llamacpp/b1/llama-b1-bin-macos-arm64.tar.gz"
        target = library.folder / path
        target.parent.mkdir(parents=True)
        target.write_bytes(archive.read_bytes())
        library.files = {path: {"path": path, "size": target.stat().st_size, "url": ow.HF + "/x", "done": True,
                                "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}}
        with mock.patch.object(ow, "system_key", return_value="darwin-arm64"):
            self.assertTrue(ow.find_engine(library).exists())
            target.write_bytes(b"x" * target.stat().st_size)
            with self.assertRaises(ow.AppError):
                ow.find_engine(library)

    def pack(self, name, link=None):
        path = self.root / "x.tar.gz"
        with tarfile.open(path, "w:gz") as tar:
            info = tarfile.TarInfo(name)
            if link:
                info.type, info.linkname = tarfile.SYMTYPE, link
            tar.addfile(info)
        return path

    def test_unpack(self):
        ow.unpack(self.pack("llama/llama-server"), self.root / "out")
        self.assertTrue((self.root / "out" / "llama" / "llama-server").exists())

    def test_unsafe_archives_are_refused(self):
        for name, link in (("../x", None), ("/x", None), ("a/x", "../../etc"), ("a/x", "/etc/passwd")):
            with self.assertRaises(ow.AppError, msg=name):
                ow.unpack(self.pack(name, link), self.root / "out")


class LocalTests(Base):
    def test_unsafe_paths(self):
        self.assertEqual(ow.safe_path("/r", "a/b.gguf"), Path("/r/a/b.gguf"))
        for bad in ("../x", "a/../../x", "/etc/passwd", "a\\b", "C:/x", "a//b", "a/\x1b[2J", "a/$(x)", "a/`x`"):
            with self.assertRaises(ow.AppError, msg=bad):
                ow.safe_path("/r", bad)

    def test_selection(self):
        self.assertEqual(ow.parse_selection("1 3, 5-7 3", 8), [1, 3, 5, 6, 7])
        for bad in ("0", "9", "x", "3-1", "", "1-99999999999"):
            self.assertIsNone(ow.parse_selection(bad, 8), bad)

    def test_settings(self):
        self.config.set("publishers", "one, two")
        self.config.set("vision", "no")
        again = ow.Config()
        self.assertEqual(again["publishers"], ["one", "two"])
        self.assertIs(again["vision"], False)
        for key, value in (("memory_gb", "lots"), ("quality", "best"), ("results", "0"), ("vision", "maybe")):
            with self.assertRaises(ow.AppError):
                self.config.set(key, value)

    def test_lists_can_be_emptied_except_publishers(self):
        self.config.set("exclude", "-")
        self.assertEqual(self.config["exclude"], [])
        with self.assertRaises(ow.AppError):
            self.config.set("publishers", "-")

    def test_enter_keeps_a_setting(self):
        number = str(list(ow.DEFAULTS).index("publishers") + 1)
        with mock.patch("builtins.input", side_effect=[number, "", ""]):
            ow.menu_settings(self.config)
        self.assertEqual(self.config["publishers"], ow.DEFAULTS["publishers"])

    def test_menu_survives_an_unusable_folder(self):
        library = ow.Library(self.config.folder)
        ow.write_json(library.path, {"files": {"../x": {}, "a": {"size": 1}, "b": 3}, "models": {"m": 1}, "budget": "x"})
        self.assertEqual(ow.Library(library.folder).ignored, 4)
        with mock.patch.object(ow.shutil, "disk_usage", side_effect=OSError), \
                mock.patch("builtins.input", side_effect=["²", "0"]):
            ow.menu(self.config)

    def test_damaged_config_is_ignored(self):
        self.config.path.parent.mkdir(parents=True, exist_ok=True)
        self.config.path.write_text('{"results": "abc", "quality": "high", "other": 1}', encoding="utf-8")
        self.assertEqual((ow.Config()["results"], ow.Config()["quality"]), (8, "high"))

    def test_every_text_has_the_same_placeholders(self):
        for key, (english, spanish) in ow.TEXT.items():
            fields = [sorted(re.findall(r"{(\w+)}", x)) for x in (english, spanish)]
            self.assertEqual(*fields, key)
        for key in ow.DEFAULTS:
            self.assertIn("s_" + key, ow.TEXT)


if __name__ == "__main__":
    unittest.main()
