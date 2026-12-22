"""Create a private Kaggle dataset from a local folder and share it with reader accounts.

    # dry run (default): prints what would happen, touches nothing
    python3 scripts/kaggle_private_dataset.py --dir data/kaggle_upload/phoner-covid19 --owner <owner> --slug vn-ie-phoner-covid19 --share <user1> <user2>
    # real run needs KAGGLE_API_TOKEN (or ~/.kaggle credentials) of the OWNER account
    python3 scripts/kaggle_private_dataset.py ... --execute

The dataset is always private. Sharing uses the same Python-API route as DataAugmentation/scripts/kaggle_code_dataset.py,
because `kaggle datasets metadata --update` fails on the collaborator role and, without isPrivate, would make the dataset
public (that cannot be undone). Data with a restricted licence (PhoNER_COVID19, VLSP) must only go to accounts of people
who accepted the licence.
"""
import argparse
import importlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def sh(cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--owner", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--share", nargs="+", required=True, help="Kaggle usernames that get READER access")
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    d = Path(a.dir)
    ref = f"{a.owner}/{a.slug}"
    files = sorted(p for p in d.rglob("*") if p.is_file() and p.name != "dataset-metadata.json")
    print(f"dataset: {ref} (private)\nfrom: {d} ({len(files)} files)\nreaders: {a.share}")
    if not (d / "MANIFEST.sha256").exists():
        sys.exit("MANIFEST.sha256 missing in the folder; refusing to upload unchecked data")
    if not a.execute:
        print("dry run: nothing created or shared; pass --execute to proceed")
        return
    meta = {"title": a.slug, "id": ref, "licenses": [{"name": "other"}], "isPrivate": True}
    (d / "dataset-metadata.json").write_text(json.dumps(meta))
    try:
        state = subprocess.run(["kaggle", "datasets", "status", ref], capture_output=True, text=True)
        if state.returncode == 0 and "ready" in state.stdout:
            print(f"{ref} exists, kept")
        else:
            print(sh(["kaggle", "datasets", "create", "-p", str(d), "-r", "zip"]))
            for _ in range(60):
                if "ready" in subprocess.run(["kaggle", "datasets", "status", ref], capture_output=True, text=True).stdout:
                    break
                time.sleep(10)
            else:
                sys.exit(f"{ref} not ready after 10 minutes")
    finally:
        (d / "dataset-metadata.json").unlink(missing_ok=True)
    from kagglesdk.users.types.users_enums import CollaboratorType
    m = importlib.import_module("kaggle.api.kaggle_api_extended")
    api = m.KaggleApi()
    api.authenticate()

    def nc(name, role):
        u = m.DatasetCollaborator()
        u.username, u.role = name, CollaboratorType[role]
        return u

    m.KaggleApi._new_collaborator = staticmethod(nc)
    tmp = Path(tempfile.mkdtemp())
    (tmp / "dataset-metadata.json").write_text(json.dumps({"id": ref, "title": a.slug, "isPrivate": True, "licenses": [{"name": "other"}],
                                                           "collaborators": [{"username": u, "role": "READER"} for u in a.share]}))
    api.dataset_metadata_update(ref, str(tmp))
    print("shared with", a.share)


if __name__ == "__main__":
    main()
