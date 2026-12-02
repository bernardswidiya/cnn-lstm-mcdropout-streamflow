"""Shared download helpers. Files become visible only after validation."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.parse import urlencode

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import RAW


def download_earthdata(path, url, params):
    if params:
        url = f"{url}?{urlencode(params, safe='/:')}"
    command = ["curl", "--disable", "--netrc", "--location", "--fail", "--silent",
               "--show-error", "--globoff", "--connect-timeout", "30", "--max-time", "180"]
    cookies = Path.home() / ".urs_cookies"
    command.extend(["--cookie", str(cookies) if cookies.is_file() else ""])
    subprocess.run([*command, "--output", str(path), url], check=True)


def proxy_settings():
    return requests.utils.get_environ_proxies("https://example.org")


def download(path, url, check, *, params=None, earthdata=False, attempts=5):
    if path.is_file() and valid(path, check):
        return True

    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    with requests.Session() as session:
        session.trust_env = False
        for attempt in range(attempts):
            try:
                if earthdata:
                    download_earthdata(temp, url, params)
                else:
                    with session.get(url, params=params, proxies=proxy_settings(),
                                     timeout=(30, 180), stream=True) as response:
                        if response.status_code in (401, 403):
                            raise PermissionError(f"HTTP {response.status_code} for {url}")
                        response.raise_for_status()
                        with temp.open("wb") as stream:
                            for chunk in response.iter_content(1024 * 1024):
                                stream.write(chunk)
                check(temp)
                temp.replace(path)
                return True
            except (requests.RequestException, subprocess.CalledProcessError, OSError, ValueError, KeyError, IndexError,
                    StopIteration, AssertionError) as error:
                temp.unlink(missing_ok=True)
                if isinstance(error, PermissionError) or attempt == attempts - 1:
                    raise
                time.sleep(min(2 ** (attempt + 1), 30))


def valid(path, check):
    try:
        check(path)
    except (OSError, ValueError, KeyError, IndexError, StopIteration, AssertionError):
        return False
    return True


def publish_csv(table, path, **kwargs):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    table.to_csv(temp, **kwargs)
    temp.replace(path)


def seed(relative, source, check):
    base = os.environ.get("STREAMFLOW_RAW_SEED")
    path = RAW / relative
    if base and not path.exists():
        original = Path(base) / source
        if original.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(path.name + ".part")
            shutil.copyfile(original, temp)
            if valid(temp, check):
                temp.replace(path)
            else:
                temp.unlink()
    return path
