import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from inspect_ai.tool import ToolDef, ToolError, mcp_connection, tool

from benchmarks.gaia_mcp import run
from benchmarks.gaia_mcp import skills


class GaiaMCPTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.env = patch.dict(os.environ, {
            "WORKER_ROOT": str(run.ROOT), "XDG_RUNTIME_DIR": self.directory.name,
            "BENCHMARK_GAIA_MCP_CONFIG": str(run.ROOT / "benchmarks/gaia_mcp/servers.json"),
            "BENCHMARK_GAIA_MCP_SERVERS": "bash,python,browser",
            "BENCHMARK_GAIA_MCP_SKILLS": "",
        })
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_explicit_selection_replaces_defaults_and_keeps_order(self):
        with patch.dict(os.environ, {"BENCHMARK_GAIA_MCP_SERVERS": "fetch, markitdown"}):
            sources = run.selected_tools(120)
        self.assertEqual([source.server._name for source in sources], ["fetch", "markitdown"])
        with patch.dict(os.environ, {"BENCHMARK_GAIA_MCP_SERVERS": ""}):
            self.assertEqual(run.selected_tools(120), [])
        self.assertEqual([source.server._name for source in run.selected_tools(120)], ["bash", "python", "browser"])

    def test_http_and_credentials_are_expanded_without_changing_json(self):
        config = Path(self.directory.name) / "servers.json"
        config.write_text(json.dumps({"remote": {"url": "https://tools.example/mcp", "headers": {"Authorization": "Bearer ${MCP_TEST_TOKEN}"}}}))
        with patch.dict(os.environ, {"BENCHMARK_GAIA_MCP_CONFIG": str(config),
                                   "BENCHMARK_GAIA_MCP_SERVERS": "remote", "MCP_TEST_TOKEN": 'a"b\\c'}), \
             patch.object(run, "mcp_server_http") as factory:
            run.selected_tools(17)
        self.assertEqual(factory.call_args.kwargs["headers"], {"Authorization": 'Bearer a"b\\c'})
        self.assertEqual(factory.call_args.kwargs["sse_read_timeout"], 17)

    def test_independent_benchmarks_keep_identical_initial_prompt(self):
        from benchmarks.gaia import run as gaia
        tasks = [SimpleNamespace(dataset=[]) for _ in range(2)]
        with patch.object(gaia, "upstream_gaia", return_value=tasks[0]), \
             patch.object(run, "upstream_gaia", return_value=tasks[1]), \
             patch.object(gaia, "react") as react, \
             patch.object(run, "react") as mcp_react, \
             patch.object(gaia, "selected_tools", return_value=[]), \
             patch.object(run, "selected_tools", return_value=["mcp"]), \
             patch.dict(os.environ, {"WORKER_TOOL_SANDBOX": "local"}):
            gaia._gaia("2023_all")
            original = react.call_args.kwargs["prompt"]
            run.gaia()
            self.assertEqual(original, mcp_react.call_args.kwargs["prompt"])
            self.assertEqual(mcp_react.call_args.kwargs["tools"], ["mcp"])

    def test_each_benchmark_imports_without_its_neighbor(self):
        import shutil
        import subprocess
        import sys
        for name in ("gaia", "gaia_mcp"):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "benchmarks").mkdir()
                (root / "benchmarks/__init__.py").touch()
                shutil.copytree(run.ROOT / "benchmarks" / name, root / "benchmarks" / name,
                                ignore=shutil.ignore_patterns("__pycache__"))
                subprocess.run([sys.executable, "-c", f"import benchmarks.{name}.run"], cwd=root,
                               env=os.environ | {"PYTHONPATH": str(root)}, check=True, capture_output=True, timeout=30)

    def test_ready_install_does_not_download_again(self):
        with patch.object(run, "ROOT", Path(self.directory.name)), patch.object(run.subprocess, "run") as command, \
             patch.object(run.venv.EnvBuilder, "create"):
            run.install()
            self.assertEqual(command.call_count, 4)
            command.reset_mock()
            run.install()
            command.assert_not_called()


class GaiaMCPAsyncTest(unittest.IsolatedAsyncioTestCase):
    async def test_timeout_preserves_tool_schema_and_is_visible_to_model(self):
        @tool
        def slow():
            async def execute(command: str) -> str:
                """Execute a command.

                Args:
                    command: Command to execute.
                """
                await asyncio.sleep(10)
                return command
            return execute

        original = slow()
        server = SimpleNamespace(tools=AsyncMock(return_value=[original]))
        wrapped = (await run.TimedServer(server, .01).tools())[0]
        self.assertEqual(ToolDef(wrapped).parameters, ToolDef(original).parameters)
        self.assertEqual(ToolDef(wrapped).description, ToolDef(original).description)
        with self.assertRaisesRegex(ToolError, "timed out"):
            await wrapped(command="sleep")

    async def test_real_stdio_bash_and_python_share_files_but_not_job_state(self):
        # Проверяем настоящий MCP-протокол и два независимых окружения jobs без модели.
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "WORKER_ROOT": str(run.ROOT), "XDG_RUNTIME_DIR": directory,
            "BENCHMARK_GAIA_MCP_CONFIG": str(run.ROOT / "benchmarks/gaia_mcp/servers.json"),
            "BENCHMARK_GAIA_MCP_SERVERS": "bash,python",
            "BENCHMARK_GAIA_MCP_SKILLS": "",
        }):
            sources = run.selected_tools(10)
            async with mcp_connection(sources):
                bash = (await sources[0].tools())[0]
                python = (await sources[1].tools())[0]
                await bash(command="printf 42 > answer.txt; [[ -f answer.txt ]] && printf bash-ok")
                response = await python(code="print(open('answer.txt').read()); previous_job = 123")
                self.assertIn("42", str(response))
                with self.assertRaisesRegex(ToolError, "code 7"):
                    await bash(command="exit 7")
            sources = run.selected_tools(10)
            async with mcp_connection(sources):
                python = (await sources[1].tools())[0]
                response = await python(code="print('previous_job' in globals())")
                self.assertIn("False", str(response))

    async def test_inspect_records_mcp_calls_skill_and_attached_file(self):
        from inspect_ai import Task, eval_async
        from inspect_ai.dataset import Sample
        from inspect_ai.model import ChatMessageAssistant, ModelOutput, get_model
        from inspect_ai.scorer import includes
        from inspect_ai.tool import ToolCall

        # Модель управляется тестом, но Inspect, MCP-процессы, файлы и skill работают настоящие.
        with tempfile.TemporaryDirectory() as directory, patch.object(skills, "ROOT", Path(directory)), \
             patch.dict(os.environ, {
                 "WORKER_ROOT": str(run.ROOT), "XDG_RUNTIME_DIR": directory,
                 "WORKER_TOOL_SANDBOX": "local", "WORKER_TOOL_TIMEOUT": "10",
                 "BENCHMARK_GAIA_MCP_MAX_CONSECUTIVE_REPEATS": "5",
                 "INSPECT_LOG_DIR": str(Path(directory) / "inspect-logs"),
                 "BENCHMARK_GAIA_MCP_CONFIG": str(run.ROOT / "benchmarks/gaia_mcp/servers.json"),
                 "BENCHMARK_GAIA_MCP_SERVERS": "bash,python", "BENCHMARK_GAIA_MCP_SKILLS": "guide",
             }):
            root = Path(directory)
            guide = root / "_state/cache/gaia_mcp/skills/guide"
            guide.mkdir(parents=True)
            (guide / "SKILL.md").write_text("---\nname: guide\ndescription: Test instructions\n---\nRead reference.md.\n")
            (guide / "reference.md").write_text("Keep supporting files beside SKILL.md.")
            attachment = root / "attachment.txt"
            attachment.write_text("42")

            def build_task(**kwargs):
                return Task(dataset=[Sample(input="Read /shared_files/input.txt", target="42",
                                            files={"/shared_files/input.txt": str(attachment)})],
                            solver=kwargs["solver"], sandbox="local", scorer=includes())

            with patch("benchmarks.gaia_mcp.run.upstream_gaia", side_effect=build_task):
                task = run.gaia(code_timeout=10)
            calls = [("skill", {"command": "guide"}),
                     ("execute_command", {"command": "cat input.txt > transferred.txt"}),
                     ("execute_python", {"code": "print(open('transferred.txt').read())"}),
                     ("submit", {"answer": "42"})]
            outputs = [ModelOutput.from_message(ChatMessageAssistant(content="", tool_calls=[
                ToolCall(id=str(i), function=name, arguments=arguments)])) for i, (name, arguments) in enumerate(calls)]
            logs = await eval_async(task, model=get_model("mockllm/model", custom_outputs=outputs),
                                    log_dir=str(root / "inspect-logs"))
            events = [event for event in logs[0].samples[0].events if event.event == "tool"]
            self.assertEqual(logs[0].status, "success")
            self.assertTrue(all(event.error is None for event in events))
            self.assertEqual((root / "shared_files/transferred.txt").read_text(), "42")
            self.assertTrue((root / "shared_files/skills/guide/reference.md").is_file())
            self.assertIn("42", str(events[2].result))
            self.assertEqual(json.loads((root / "benchmark.json").read_text())["score"], 1)
            self.assertEqual(len(json.loads((root / "calls.json").read_text())), 4)


class SkillTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.root_patch = patch.object(skills, "ROOT", self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)
        self.url = "https://github.com/example/skills/tree/main/folder-with-another-name"

    def clone(self, command, **kwargs):
        if command[1] != "clone":
            return
        folder = Path(command[-1]) / "folder-with-another-name"
        folder.mkdir(parents=True)
        (folder / "SKILL.md").write_text("---\nname: short-name\ndescription: Test skill\n---\nRead reference.md.\n")
        (folder / "reference.md").write_text("Extra file outside standard subdirectories")
        (folder / "scripts").mkdir()
        (folder / "scripts/example.py").write_text("print(42)")

    def test_installer_uses_metadata_name_and_cached_url_without_network(self):
        with patch.object(skills.subprocess, "run", side_effect=self.clone) as command:
            self.assertEqual(skills.install_skill(self.url), "short-name")
            self.assertEqual(command.call_count, 2)
            command.reset_mock()
            self.assertEqual(skills.install_skill(self.url), "short-name")
            command.assert_not_called()
        installed = self.root / "_state/cache/gaia_mcp/skills/short-name"
        self.assertTrue((installed / "reference.md").is_file())
        self.assertEqual(skills.read_skills([installed])[0].name, "short-name")

    def test_missing_cached_directory_is_installed_again(self):
        import shutil
        with patch.object(skills.subprocess, "run", side_effect=self.clone) as command:
            skills.install_skill(self.url)
            shutil.rmtree(self.root / "_state/cache/gaia_mcp/skills/short-name")
            command.reset_mock()
            self.assertEqual(skills.install_skill(self.url), "short-name")
            self.assertEqual(command.call_count, 2)

    def test_selection_accepts_url_and_preserves_root_resources(self):
        with patch.object(skills.subprocess, "run", side_effect=self.clone), \
             patch.dict(os.environ, {"BENCHMARK_GAIA_MCP_SKILLS": self.url, "XDG_RUNTIME_DIR": str(self.root / "job")}):
            tools = skills.selected_skills()
            self.assertEqual(os.environ["BENCHMARK_GAIA_MCP_SKILLS"], "short-name")
            self.assertIn("short-name", ToolDef(tools[0]).description)
        self.assertTrue((self.root / "job/shared_files/skills/short-name/reference.md").is_file())
        with patch.dict(os.environ, {"BENCHMARK_GAIA_MCP_SKILLS": ""}):
            self.assertEqual(skills.selected_skills(), [])

    def test_install_failure_does_not_leave_a_cached_skill(self):
        import subprocess
        with patch.object(skills.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "git")):
            with self.assertRaises(subprocess.CalledProcessError):
                skills.install_skill(self.url)
        self.assertFalse((self.root / "_state/cache/gaia_mcp/skills/sources.json").exists())

    def test_inspect_rejects_directory_name_different_from_metadata(self):
        folder = self.root / "wrong-name"
        folder.mkdir()
        (folder / "SKILL.md").write_text("---\nname: correct-name\ndescription: Test\n---\nInstructions\n")
        with self.assertRaisesRegex(Exception, "does not match directory name"):
            skills.read_skills([folder])


if __name__ == "__main__":
    unittest.main()
