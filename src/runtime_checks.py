"""
Runtime dependency checks for local PyFlink execution.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import os
from pathlib import Path
import sys


MIN_SUPPORTED_JAVA = 11


class RuntimeDependencyError(RuntimeError):
    """Raised when a required local runtime dependency is missing."""


def activate_current_python() -> str:
    """Ensure subprocesses resolve `python` to the active interpreter."""
    python_executable = Path(sys.executable)
    python_bin = str(python_executable.parent)

    current_path = os.environ.get("PATH", "")
    path_parts = current_path.split(os.pathsep) if current_path else []
    if python_bin not in path_parts:
        os.environ["PATH"] = os.pathsep.join([python_bin, *path_parts]) if path_parts else python_bin

    os.environ.setdefault("PYFLINK_CLIENT_EXECUTABLE", str(python_executable))
    return str(python_executable)


def configure_pyflink_python(config, project_root: str | None = None) -> str:
    """Apply a consistent Python runtime config to a PyFlink Configuration."""
    python_executable = activate_current_python()
    python_root = project_root or os.getcwd()
    existing_pythonpath = os.environ.get("PYTHONPATH", "")
    pythonpath_parts = [part for part in existing_pythonpath.split(os.pathsep) if part]
    if python_root not in pythonpath_parts:
        os.environ["PYTHONPATH"] = (
            os.pathsep.join([python_root, *pythonpath_parts])
            if pythonpath_parts else python_root
        )
    config.set_string("python.executable", python_executable)
    # Flush Python operators record-by-record so bounded local runs can
    # propagate side outputs promptly enough for downstream timers to fire.
    config.set_string("python.fn-execution.bundle.size", "1")
    return python_executable


def _candidate_java_installations():
    path_java = shutil.which("java")
    if path_java is not None:
        yield path_java, os.environ.get("JAVA_HOME")

    for prefix in (
        "/opt/homebrew/opt/openjdk@11",
        "/usr/local/opt/openjdk@11",
        "/opt/homebrew/opt/openjdk@17",
        "/usr/local/opt/openjdk@17",
        "/opt/homebrew/opt/openjdk",
        "/usr/local/opt/openjdk",
        "/opt/homebrew/opt/openjdk@21",
        "/usr/local/opt/openjdk@21",
    ):
        java_cmd = Path(prefix) / "bin" / "java"
        java_home = Path(prefix) / "libexec" / "openjdk.jdk" / "Contents" / "Home"
        if java_cmd.exists():
            yield str(java_cmd), str(java_home) if java_home.exists() else None


def _parse_java_major_version(version_output: str) -> int | None:
    match = re.search(r'version "(?P<version>[^"]+)"', version_output)
    if match is None:
        return None

    version = match.group("version")
    if version.startswith("1."):
        parts = version.split(".")
        if len(parts) > 1 and parts[1].isdigit():
            return int(parts[1])
        return None

    major = version.split(".", 1)[0]
    return int(major) if major.isdigit() else None


def get_java_major_version(java_cmd: str = "java") -> int | None:
    """Return the Java major version visible on PATH, or None if unavailable."""
    if shutil.which(java_cmd) is None:
        return None

    try:
        proc = subprocess.run(
            [java_cmd, "-version"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None

    output = "\n".join(part for part in (proc.stderr, proc.stdout) if part).strip()
    if not output:
        return None
    return _parse_java_major_version(output)


def activate_compatible_java(min_major: int = MIN_SUPPORTED_JAVA) -> bool:
    """Prefer a compatible Homebrew JDK when PATH resolves to an older Java."""
    for java_cmd, java_home in _candidate_java_installations():
        major = get_java_major_version(java_cmd)
        if major is None or major < min_major:
            continue

        java_bin = str(Path(java_cmd).parent)
        current_path = os.environ.get("PATH", "")
        path_parts = current_path.split(os.pathsep) if current_path else []
        if java_bin not in path_parts:
            os.environ["PATH"] = os.pathsep.join([java_bin, *path_parts]) if path_parts else java_bin
        if java_home:
            os.environ["JAVA_HOME"] = java_home
        return True

    return False


def is_java_compatible(min_major: int = MIN_SUPPORTED_JAVA) -> bool:
    activate_current_python()
    activate_compatible_java(min_major=min_major)
    major = get_java_major_version()
    return major is not None and major >= min_major


def java_requirement_message(min_major: int = MIN_SUPPORTED_JAVA) -> str:
    activate_current_python()
    activate_compatible_java(min_major=min_major)
    major = get_java_major_version()
    if major is None:
        return (
            f"Java {min_major}+ is required by PyFlink. "
            "Install a compatible JDK and ensure `java -version` points to it."
        )

    return (
        f"Java {min_major}+ is required by PyFlink, but `java -version` "
        f"currently resolves to Java {major}. Install or activate a newer JDK."
    )


def require_java_compatible(min_major: int = MIN_SUPPORTED_JAVA) -> None:
    activate_current_python()
    activate_compatible_java(min_major=min_major)
    if not is_java_compatible(min_major=min_major):
        raise RuntimeDependencyError(java_requirement_message(min_major=min_major))
