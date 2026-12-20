"""Game assets -> locales/game_ko_approved.po (msgid = English; existing msgstr kept on re-extract).

  tmp/<hash>     TMP m_text of every scene/prefab text object (deduplicated by text)
  so/<field>/<hash> ScriptableObject display fields (achievements, items, bonuses, unlock hints)
  title/<hash>   panel title shown in the header: the panelCode without "Panel_" (the code builds the title at run time)
dll/<hash>     Assembly-CSharp.dll ldstr literals listed in locales/dll_strings.json (curated: display strings only).
usage: python3 scripts/extract.py [--game DIR] [--out locales/game_ko_approved.po]
"""
import argparse, glob, hashlib, json, os, re, struct
import polib, UnityPy
from UnityPy.helpers.TypeTreeGenerator import TypeTreeGenerator

GAME = "/mnt/s/Installation/Steam/steamapps/common/Just Act Natural"
UNITY = "2021.3.11f1"
SO_FIELDS = ("Guide", "displayName", "displayDescription", "itemName", "itemDescription", "bonusTitle", "bonusDescription")
WORDY = re.compile(r"[A-Za-z]{2}")


def raw_strings(d):
    """GameMode ScriptableObjects (id, name, description, tutorial lines) fail typetree reads, so their length-prefixed
    strings are read from the raw bytes: [(offset, text)], the leading id string excluded. [] if it is not such an object."""
    out, i = [], 0
    while i < len(d) - 4:
        n = struct.unpack_from("<i", d, i)[0]
        s = d[i + 4:i + 4 + n]
        if 3 <= n < 400 and len(s) == n and all(32 <= c < 127 or c in (10, 13) for c in s) and re.search(rb"[A-Za-z]{2}", s):
            out.append((i, s.decode())); i += 4 + n; i += -i % 4
        else:
            i += 1
    return out[1:] if len(out) >= 3 and re.fullmatch(r"[A-Za-z]+", out[0][1]) else []


def asset_files(game):
    d = os.path.join(game, "JustActNatural_Data")
    return sorted(glob.glob(d + "/level*[0-9]") + glob.glob(d + "/sharedassets*.assets") + [d + "/resources.assets"])


def walk(v):
    """Yield (field, text) for whitelisted string fields anywhere in a typetree."""
    if isinstance(v, dict):
        for k, x in v.items():
            if k in SO_FIELDS and isinstance(x, str):
                yield k, x
            else:
                yield from walk(x)
    elif isinstance(v, list):
        for x in v:
            yield from walk(x)


def scan(game):
    g = TypeTreeGenerator(UNITY)
    g.load_local_game(game)
    found = {}  # (ctxt, text) -> count
    for f in asset_files(game):
        env = UnityPy.load(f)
        env.typetree_generator = g
        for o in env.objects:
            if o.type.name != "MonoBehaviour":
                continue
            try:
                t = o.read_typetree()
            except Exception:
                for _, text in raw_strings(o.get_raw_data()):
                    found[("gm", text)] = found.get(("gm", text), 0) + 1
                continue
            if isinstance(t.get("m_text"), str):
                items = [("tmp", t["m_text"])]
            elif isinstance(t.get("panelCode"), str) and t["panelCode"].startswith("Panel_"):
                items = [("title", t["panelCode"][6:])]
            else:
                items = [(f"so/{k}", x) for k, x in walk(t)]
            for ctxt, text in items:
                if WORDY.search(text):
                    found[(ctxt, text)] = found.get((ctxt, text), 0) + 1
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default=GAME)
    ap.add_argument("--out", default="locales/game_ko_approved.po")
    a = ap.parse_args()
    old = {(e.msgctxt, e.msgid): e for e in polib.pofile(a.out)} if os.path.exists(a.out) else {}
    po = polib.POFile(wrapwidth=0)
    po.metadata = {"Content-Type": "text/plain; charset=UTF-8", "Language": "ko"}
    for (kind, text), n in sorted(scan(a.game).items()):
        ctxt = f"{kind}/{hashlib.md5(text.encode()).hexdigest()[:8]}"  # unique + stable across re-extracts
        prev = old.get((ctxt, text))
        po.append(polib.POEntry(msgctxt=ctxt, msgid=text, msgstr=prev.msgstr if prev else "",
                                comment=f"x{n}", flags=list(prev.flags) if prev else []))
    for text in json.load(open(os.path.join(os.path.dirname(a.out), "dll_strings.json"), encoding="utf-8")):
        ctxt = f"dll/{hashlib.md5(text.encode()).hexdigest()[:8]}"  # Assembly-CSharp.dll ldstr literal, patched by exact content
        prev = old.get((ctxt, text))
        po.append(polib.POEntry(msgctxt=ctxt, msgid=text, msgstr=prev.msgstr if prev else "", comment="dll ldstr",
                                flags=list(prev.flags) if prev else []))
    po.save(a.out)
    print(f"{a.out}: {len(po)} entries")


if __name__ == "__main__":
    main()
