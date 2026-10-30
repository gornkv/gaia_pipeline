import fcntl
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlparse

import yaml
from inspect_ai.tool import read_skills, skill

ROOT = Path(__file__).resolve().parents[2]


def install_skill(url: str) -> str:
    address = urlparse(url)
    parts = address.path.strip("/").split("/")
    if (address.scheme != "https" or address.hostname != "github.com" or len(parts) < 2
            or (len(parts) > 2 and (len(parts) < 4 or parts[2] != "tree"))):
        raise ValueError("Expected https://github.com/owner/repository/tree/branch/skill-directory")
    owner, repository = parts[:2]
    ref = unquote(parts[3]) if len(parts) > 2 else None
    relative = unquote("/".join(parts[4:])) if len(parts) > 4 else "."
    url = address._replace(query="", fragment="").geturl().rstrip("/")
    cache = ROOT / "_state/cache/gaia_mcp/skills"
    runtime = ROOT / "_state/runtime/gaia_mcp/skills"
    runtime.mkdir(parents=True, exist_ok=True)
    with (runtime / "install.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cache.mkdir(parents=True, exist_ok=True)
        index = cache / "sources.json"
        sources = json.loads(index.read_text()) if index.exists() else {}
        if url in sources and (cache / sources[url]).is_dir():
            return sources[url]
        log = ROOT / "_state/logs/install/skills.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as temporary, log.open("a") as output:
            checkout = Path(temporary) / "repository"
            subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", *(["--branch", ref] if ref else []),
                            f"https://github.com/{owner}/{repository}.git", str(checkout)],
                           check=True, stdout=output, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            subprocess.run(["git", "-C", str(checkout), "sparse-checkout", "set", "--", relative],
                           check=True, stdout=output, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            source = checkout / relative
            # Ссылка из чужого репозитория не должна читать файлы вне загруженной папки.
            for path in [source, *source.rglob("*")]:
                if not path.resolve().is_relative_to(checkout.resolve()):
                    raise ValueError(f"Skill contains a path outside its repository: {path}")
            frontmatter = yaml.safe_load((source / "SKILL.md").read_text().split("---", 2)[1])
            name = frontmatter["name"]
            if not isinstance(name, str) or Path(name).name != name or name in (".", ".."):
                raise ValueError("Invalid skill name")
            staged = Path(temporary) / "staged" / name
            shutil.copytree(source, staged)
            read_skills([staged])
            destination = cache / name
            if destination.exists():
                raise FileExistsError(f"Skill already installed from another source: {name}")
            sources[url] = name
            temporary_index = index.with_suffix(".tmp")
            temporary_index.write_text(json.dumps(sources, indent=2) + "\n")
            temporary_index.replace(index)
            staged.rename(destination)
            return name


def selected_skills():
    names = [install_skill(value.strip()) if value.strip().startswith("https://") else value.strip()
             for value in os.environ["BENCHMARK_GAIA_MCP_SKILLS"].split(",") if value.strip()]
    os.environ["BENCHMARK_GAIA_MCP_SKILLS"] = ",".join(names)
    if not names:
        return []
    workspace = Path(os.environ["XDG_RUNTIME_DIR"]) / "shared_files/skills"
    paths = []
    for name in names:
        source = ROOT / "_state/cache/gaia_mcp/skills" / name
        destination = workspace / name
        # Inspect копирует только scripts/references/assets; сохраняем также файлы рядом с SKILL.md.
        shutil.copytree(source, destination, dirs_exist_ok=True)
        paths.append(destination)
    return [skill(paths, dir=str(workspace))]
