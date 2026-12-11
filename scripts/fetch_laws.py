"""Download the law texts from the legalize-kr mirror of law.go.kr into data/laws/.

Korean statutes are not protected by copyright (저작권법 제7조), so the files are committed:
the eval then always runs against the same version. Re-run to update, then re-check eval answers.
"""

import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/legalize-kr/legalize-kr/main/kr/"
LAWS = {
    "lsa.md": "근로기준법/법률(법률).md",
    "lsa_decree.md": "근로기준법/시행령.md",
    "rbp.md": "근로자퇴직급여보장법/법률.md",
    "rbp_decree.md": "근로자퇴직급여보장법/시행령.md",
}
OUT = Path(__file__).resolve().parent.parent / "data" / "laws"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, path in LAWS.items():
        url = BASE + urllib.parse.quote(path)
        with urllib.request.urlopen(url, timeout=30) as resp:
            (OUT / name).write_bytes(resp.read())
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
