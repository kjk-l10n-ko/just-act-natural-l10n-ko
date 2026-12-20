"""Refresh installer/config.template.json `files` from out/targets.json (all zstd_delta + gate); header etc. stay as written."""
import json, os
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
c = json.load(open(f"{R}/installer/config.template.json", encoding="utf-8"))
c["files"] = [{"path": p, "mode": "zstd_delta", "gate": True} for p in json.load(open(f"{R}/out/targets.json"))]
json.dump(c, open(f"{R}/installer/config.template.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(len(c["files"]), "files")
