import argparse
import json
import sys
from dataclasses import dataclass
from os import fstat, stat_result
from pathlib import Path
from time import sleep
from zipfile import BadZipFile, ZipFile

COMPETITION = "https://taylor-geospatial-neural-earth-fields-competition.hf.space"
COMPETITION_PAGE = (
    "https://huggingface.co/spaces/taylor-geospatial/neural-earth-fields-competition"
)


@dataclass(frozen=True)
class Submission:
    path: Path
    stat: stat_result

    def check_archive(self, archive):
        current = fstat(archive.fileno())
        fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns")
        if any(
            getattr(current, field) != getattr(self.stat, field) for field in fields
        ):
            raise SystemExit("The selected ZIP changed. Reopen the submission picker.")

    def summary(self):
        details = f"ZIP {self.stat.st_size / 1_000_000:,.3f} MB"
        try:
            scores = json.loads(self.path.with_name("scores.json").read_text())
            if scores.get("submission_bytes", self.stat.st_size) != self.stat.st_size:
                return f"{details} | Saved scores are for a different ZIP size"
            heldout = f"{scores['interpolator_accuracy']:.2%}"
            mistakes = f"{scores['train_errors']:,}"
            overfitter = f"{scores['overfitter_score_estimate']:,.3f}"
        except (OSError, ValueError, AttributeError, KeyError, TypeError):
            return f"{details} | No saved local scores"
        summary = (
            f"{details} | Held-out {heldout} | Train mistakes {mistakes}"
            f" | Overfitter estimate {overfitter}"
        )
        verification = scores.get("onnx_verification")
        if isinstance(verification, dict) and verification.get("passed") is False:
            summary += " | ONNX verification failed"
        return summary


def main(argv, *, default_output):
    parser = argparse.ArgumentParser(
        prog="python -m experiments submissions",
        description="Browse local submission ZIPs and optionally upload one.",
    )
    parser.add_argument(
        "--output", type=Path, default=default_output, help="directory to scan"
    )
    parser.add_argument(
        "--list", action="store_true", help="list ZIPs and scores without prompting"
    )
    args = parser.parse_args(argv)
    root = args.output.resolve()

    submissions = []
    for path in root.rglob("submission.zip"):
        if path.is_file():
            try:
                submissions.append(Submission(path, path.stat()))
            except FileNotFoundError:
                continue
    submissions.sort(key=lambda item: (-item.stat.st_mtime_ns, item.path))
    if not submissions:
        print(f"No submission ZIPs found under {root}")
        return

    print(f"Local submissions under {root}")
    for number, item in enumerate(submissions, start=1):
        print(f"{number:>3}. {item.path.relative_to(root)}\n     {item.summary()}")
    if args.list or not sys.stdin.isatty():
        return

    try:
        while True:
            choice = input(
                "Choose a submission number, or press Enter to exit: "
            ).strip()
            if not choice:
                return
            try:
                number = int(choice)
            except ValueError:
                number = 0
            if 1 <= number <= len(submissions):
                break
            print(f"Enter a number from 1 to {len(submissions)}.")

        selected = submissions[number - 1]
        print(f"Selected {selected.path.relative_to(root)}\n{selected.summary()}")
        name = " ".join(input("Leaderboard name, or press Enter to cancel: ").split())
        if not name or input(
            f"Upload as {name!r} to Hugging Face? [y/N] "
        ).strip().lower() not in {"y", "yes"}:
            return
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.")
        return

    upload(selected, name)


def upload(submission, name):
    import requests
    from huggingface_hub import get_token

    token = get_token()
    if token is None:
        raise SystemExit(
            "Sign in with `hf auth login` or set HF_TOKEN, then try again."
        )

    try:
        with submission.path.open("rb") as archive:
            submission.check_archive(archive)
            with ZipFile(archive) as zip_file:
                if zip_file.getinfo("model.onnx").file_size == 0:
                    raise BadZipFile("model.onnx is empty")
            archive.seek(0)
            with requests.Session() as session:
                print("Connecting to the competition Space…", flush=True)
                for _ in range(12):
                    try:
                        if session.get(
                            f"{COMPETITION}/competition_info", timeout=10
                        ).ok:
                            break
                    except requests.RequestException:
                        pass
                    sleep(5)
                else:
                    raise SystemExit(
                        f"The competition Space did not become ready. {COMPETITION_PAGE}"
                    )

                submission.check_archive(archive)
                print(f"Uploading {submission.path.name} as {name!r}…", flush=True)
                try:
                    response = session.post(
                        f"{COMPETITION}/new_submission",
                        headers={"Authorization": f"Bearer {token}"},
                        files={
                            "submission_file": (
                                "submission.zip",
                                archive,
                                "application/zip",
                            )
                        },
                        data={
                            "hub_model": "unused",
                            "submission_name": name,
                            "submission_comment": "",
                        },
                        timeout=1800,
                        allow_redirects=False,
                    )
                except (requests.RequestException, KeyboardInterrupt) as error:
                    raise SystemExit(
                        f"Upload response was interrupted. Check the competition before retrying. {COMPETITION_PAGE}"
                    ) from error
    except (OSError, BadZipFile, KeyError) as error:
        raise SystemExit(
            f"Could not read the selected submission ZIP. {error}"
        ) from error

    try:
        reply = response.json()
    except ValueError:
        reply = {}
    message = reply.get("response") if isinstance(reply, dict) else None
    if (
        200 <= response.status_code < 300
        and isinstance(message, str)
        and message.startswith("Success")
    ):
        print(f"{message}\nFollow scoring at {COMPETITION_PAGE}")
        return
    detail = reply.get("error") if isinstance(reply, dict) else None
    raise SystemExit(
        f"Hugging Face returned HTTP {response.status_code}. {detail or message or COMPETITION_PAGE}"
    )
