"""Download only the public files we need (sparse git clones). Run once per update."""
from __future__ import annotations
import os, subprocess
from data import RAW

GIT = "https://github.com/{}.git"
RACE = ["/*/Race/*.json", "/*/Qualifying/session_laptimes.json", "/LICENSE"]
REPOS = {
    "TracingInsights/2026": RACE,
    **{f"TracingInsights/{y}": ["/*/Race/session_laptimes.json", "/*/Race/session_info.json", "/*/Qualifying/session_laptimes.json", "/LICENSE"] for y in range(2022, 2026)},
    "bacinger/f1-circuits": ["/f1-circuits.geojson", "/LICENSE.md"],
    "f1db/f1db": ["/src/data/seasons/2026/", "/src/data/seasons/2027/", "/LICENSE"],
}


def git(folder, *args, stdin=None):
    return subprocess.run(["git", "-C", str(folder), *args], input=stdin, text=True, check=True, capture_output=True).stdout


def checkout(folder, patterns):
    git(folder, "sparse-checkout", "set", "--no-cone", "--stdin", stdin="\n".join(patterns) + "\n")
    git(folder, "checkout", "-q", "HEAD")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    os.environ["GIT_TERMINAL_PROMPT"] = "0"
    for repo, patterns in REPOS.items():
        folder = RAW / repo.replace("/", "_")
        if not folder.exists():
            subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--no-checkout", GIT.format(repo), str(folder)], check=True)
        checkout(folder, patterns)
        if repo.endswith("2026"):
            # all race telemetry, one event at a time: about 27,000 laps
            for event in sorted(p.parts[-3] for p in folder.glob("*/Race/session_laptimes.json")):
                patterns = patterns + [f"/{event}/Race/*/*_tel.json"]
                checkout(folder, patterns)
        print("ready:", repo)


if __name__ == "__main__":
    main()
