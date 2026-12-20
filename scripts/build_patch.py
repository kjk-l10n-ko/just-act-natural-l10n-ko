"""Build the Just Act Natural Korean patch into out/ (game-relative paths); pristine copies go to backup/.

1. Text: every TMP `m_text` and ScriptableObject display field (scripts/extract.py SO_FIELDS) <- locales/game_ko_approved.po.
2. Fonts: every static TMP font asset becomes a dynamic one whose source font is the Font object `LiberationSans`
   (sharedassets0 path 448) carrying Griun Cocochoitoon bytes; glyph tables are cleared, atlas replaced by a blank
   readable page, TMP rasterises glyphs at runtime (technique of the King of the Bridge patch).
3. Sprites: assets/images/composed/<name>.png replace the matching Texture2D (+ full-rect Sprite mesh) when present.
Only files that change are written; out/targets.json lists them for installer/config.template.json.
usage: python3 scripts/build_patch.py [--game DIR] [--no-images]
"""
import argparse, hashlib, json, os, shutil, struct, sys
import polib, UnityPy
from UnityPy.helpers.TypeTreeGenerator import TypeTreeGenerator
from UnityPy.files.SerializedFile import FileIdentifier

sys.path.insert(0, os.path.dirname(__file__))
from extract import GAME, UNITY, SO_FIELDS, asset_files, raw_strings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = "JustActNatural_Data"
PO = os.path.join(ROOT, "locales", "game_ko_approved.po")
FONT = os.path.join(ROOT, "assets", "fonts", "Griun_Cocochoitoon-Rg.ttf")
IMG_DIR = os.path.join(ROOT, "assets", "images", "composed")
FONT_FILE, FONT_PATH_ID = f"{D}/sharedassets0.assets", 448  # Font "LiberationSans"
ATLAS = 1024
FACE_DILATE = {"F_GameModeTitle": 0.10}  # original 0.15
LONG = 120  # Korean strings longer than this get TMP auto-sizing


def rel(game, f):
    return os.path.relpath(f, game).replace(os.sep, "/")


def overlay(game):
    """build/pristine: symlinks to every game file, replaced by backup/ copies, so UnityPy finds siblings AND reads originals
    even when the game dir already holds our patched files."""
    ov = os.path.join(ROOT, "build", "pristine")
    shutil.rmtree(ov, ignore_errors=True)
    os.makedirs(ov)
    for dp, _, fs in os.walk(os.path.join(game, D)):
        if os.sep + "StreamingAssets" in dp or os.sep + "Resources" in dp:
            continue
        for fn in fs:
            full = os.path.join(dp, fn)
            link = os.path.join(ov, os.path.relpath(full, game))
            os.makedirs(os.path.dirname(link), exist_ok=True)
            os.symlink(full, link)
    for dp, _, fs in os.walk(os.path.join(ROOT, "backup")):
        for fn in fs:
            full = os.path.join(dp, fn)
            link = os.path.join(ov, os.path.relpath(full, os.path.join(ROOT, "backup")))
            os.makedirs(os.path.dirname(link), exist_ok=True)
            if os.path.lexists(link):
                os.remove(link)
            os.symlink(full, link)
    return ov


PRISTINE = None


def src(game, r):
    return os.path.join(PRISTINE, r)


def ko_maps():
    tmp, so = {}, {}
    for e in polib.pofile(PO):
        kind = e.msgctxt.split("/")[0]
        (tmp if kind in ("tmp", "gm") else so)[(e.msgctxt.rsplit("/", 1)[0], e.msgid)] = e.msgstr
    return tmp, so


def tr_so(v, so):
    n = 0
    if isinstance(v, dict):
        for k, x in v.items():
            if k in SO_FIELDS and isinstance(x, str):
                ko = so.get((f"so/{k}", x))
                if ko is not None and ko != x:
                    v[k] = ko; n += 1
            else:
                n += tr_so(x, so)
    elif isinstance(v, list):
        for x in v:
            n += tr_so(x, so)
    return n


def font_params():
    from fontTools.ttLib import TTFont
    tt = TTFont(FONT)
    return tt, tt["head"].unitsPerEm, tt["hhea"], tt["OS/2"]


def dynamicize(t, ext_font, tt, upm, hh, os2):
    """Turn a static TMP_FontAsset typetree into a blank dynamic one using the shared Cocochoitoon Font object."""
    pt = t["m_FaceInfo"]["m_PointSize"] or 40
    s = pt / upm
    asc, desc = hh.ascent * s, hh.descent * s
    pad = max(t["m_AtlasPadding"], 5)
    t["m_SourceFontFile"] = ext_font
    t["m_AtlasPopulationMode"] = 1
    t["m_AtlasWidth"] = t["m_AtlasHeight"] = ATLAS
    t["m_AtlasPadding"] = pad
    t["m_AtlasRenderMode"] = 4165
    t["m_FaceInfo"].update(m_FamilyName="Cocochoitoon", m_StyleName="Regular", m_UnitsPerEM=upm,
                           m_LineHeight=(hh.ascent - hh.descent + hh.lineGap) * s, m_AscentLine=asc, m_DescentLine=desc,
                           m_CapLine=os2.sCapHeight * s, m_MeanLine=os2.sxHeight * s,
                           m_SuperscriptOffset=asc, m_SubscriptOffset=desc,
                           m_UnderlineOffset=tt["post"].underlinePosition * s,
                           m_UnderlineThickness=tt["post"].underlineThickness * s)
    for k in ("m_GlyphTable", "m_CharacterTable", "m_UsedGlyphRects", "m_glyphInfoList", "m_KerningTable"):
        if k in t:
            t[k] = [] if not isinstance(t[k], dict) else {**t[k], **{kk: [] for kk, vv in t[k].items() if isinstance(vv, list)}}
    t["m_FontFeatureTable"]["m_GlyphPairAdjustmentRecords"] = []
    t["m_FreeGlyphRects"] = [{"m_X": 0, "m_Y": 0, "m_Width": ATLAS - 1, "m_Height": ATLAS - 1}]
    return pad


def full_rect_sprite(o):
    """Tight sprite meshes hug the ENGLISH ink, so Korean outside that outline is clipped in game: use a full-rect quad."""
    t = o.read_typetree()
    rd = t["m_RD"]
    w, h, ppu = t["m_Rect"]["width"], t["m_Rect"]["height"], t["m_PixelsToUnits"]
    px, py = t["m_Pivot"]["x"] * w, t["m_Pivot"]["y"] * h
    x0, x1, y0, y1 = -px / ppu, (w - px) / ppu, -py / ppu, (h - py) / ppu
    vd = rd["m_VertexData"]
    old, n = bytes(vd["m_DataSize"]), vd["m_VertexCount"]
    stride1 = (len(old) - ((n * 12 + 15) // 16) * 16) // n  # stream 1 (uv/colour), zeros in these sprites
    s0 = b"".join(struct.pack("<3f", x, y, 0.0) for x, y in ((x0, y1), (x1, y1), (x1, y0), (x0, y0)))
    vd["m_DataSize"] = s0 + bytes(4 * stride1)
    vd["m_VertexCount"] = 4
    rd["m_IndexBuffer"] = struct.pack("<6H", 0, 1, 2, 0, 2, 3)
    sm = rd["m_SubMeshes"][0]
    sm.update(firstByte=0, indexCount=6, baseVertex=0, firstVertex=0, vertexCount=4)
    rd["m_SubMeshes"] = [sm]
    o.save_typetree(t)


def patch_sprites(env, by):
    """assets/images/composed/<sprite>.png (same size as the sprite's textureRect) -> pasted into its texture, texture stored as inline RGBA32."""
    from PIL import Image
    n = 0
    for o in env.objects:
        if o.type.name != "Sprite":
            continue
        name = o.read().m_Name
        f = os.path.join(IMG_DIR, name + ".png")
        if not os.path.exists(f):
            continue
        rd = o.read_typetree()["m_RD"]
        r = rd["textureRect"]
        x, y, w, h = (round(r[k]) for k in ("x", "y", "width", "height"))
        tx = by[rd["texture"]["m_PathID"]]
        d = tx.read()
        im = d.image.convert("RGBA")  # top-down
        cut = Image.open(f).convert("RGBA")
        assert cut.size == (w, h), (name, cut.size, (w, h))
        im.paste(cut, (x, d.m_Height - y - h))
        t = tx.read_typetree()
        t.update(m_TextureFormat=4, m_MipCount=1, m_IsReadable=True, m_StreamData={"offset": 0, "size": 0, "path": ""})
        t["m_CompleteImageSize"] = d.m_Width * d.m_Height * 4
        t["image data"] = im.transpose(Image.FLIP_TOP_BOTTOM).tobytes()
        tx.save_typetree(t)
        full_rect_sprite(o)
        n += 1
    return n


def patch_file(game, f, gen, tmp, so, tt_params, images):
    r = rel(game, f)
    env = UnityPy.load(src(game, r))
    env.typetree_generator = gen
    sf = env.assets[0]
    by = {o.path_id: o for o in env.objects}
    changed = 0
    font_ext = None
    # font file reference as seen from this serialized file
    if r == FONT_FILE:
        font_ext = {"m_FileID": 0, "m_PathID": FONT_PATH_ID}
    else:
        base = os.path.basename(FONT_FILE)
        idx = next((i for i, x in enumerate(sf.externals) if x.path == base), None)
        font_ext = None if idx is None else {"m_FileID": idx + 1, "m_PathID": FONT_PATH_ID}
    for o in list(env.objects):
        tn = o.type.name
        if tn == "MonoBehaviour":
            try:
                t = o.read_typetree()
            except Exception:
                d = o.get_raw_data()  # GameMode SO: swap each length-prefixed string in place (from the end, so offsets hold)
                for i, text in reversed(raw_strings(d)):
                    ko = tmp.get(("gm", text))
                    if ko and ko != text:
                        b = ko.encode("utf-8")
                        d = d[:i] + struct.pack("<i", len(b)) + b + b"\0" * (-len(b) % 4) + d[i + 4 + len(text.encode()) + (-len(text.encode()) % 4):]
                        changed += 1
                o.set_raw_data(d)
                continue
            if isinstance(t.get("m_text"), str):
                ko = tmp.get(("tmp", t["m_text"]))
                if ko and ko != t["m_text"]:
                    t["m_text"] = ko
                    if len(ko) > LONG and "m_enableAutoSizing" in t:  # long paragraphs overflow their panel: let TMP shrink them
                        t["m_enableAutoSizing"] = True
                        t["m_fontSizeMax"] = t["m_fontSize"]
                        t["m_fontSizeMin"] = max(8, t["m_fontSize"] * 0.55)
                    o.save_typetree(t); changed += 1
            elif "m_AtlasPopulationMode" in t and "m_FaceInfo" in t and font_ext:
                pad = dynamicize(t, font_ext, *tt_params)
                o.save_typetree(t)
                tx = by[t["m_AtlasTextures"][0]["m_PathID"]]
                x = tx.read_typetree()
                x.update(m_Width=ATLAS, m_Height=ATLAS, m_CompleteImageSize=ATLAS * ATLAS, m_IsReadable=True,
                         m_StreamData={"offset": 0, "size": 0, "path": ""}, m_TextureFormat=1)
                x["image data"] = bytes(ATLAS * ATLAS)
                tx.save_typetree(x)
                mo = by[t["material"]["m_PathID"]]
                m = mo.read_typetree()
                want = {"_TextureWidth": ATLAS, "_TextureHeight": ATLAS, "_GradientScale": pad + 1}
                if t.get("m_Name") in FACE_DILATE:  # Cocochoitoon is heavier than the original face: one step thinner than the game's value
                    want["_FaceDilate"] = FACE_DILATE[t["m_Name"]]
                m["m_SavedProperties"]["m_Floats"] = [(k, float(want.get(k, v))) for k, v in m["m_SavedProperties"]["m_Floats"]]
                mo.save_typetree(m)
                changed += 1
            elif isinstance(t.get("m_FontData"), dict) and font_ext and t["m_FontData"]["m_Font"] != font_ext:
                t["m_FontData"]["m_Font"] = font_ext  # legacy UI Text (the Toggle labels in level1) used Unity's built-in Arial
                o.save_typetree(t); changed += 1
            else:
                n = tr_so(t, so)
                if n:
                    o.save_typetree(t); changed += n
        elif tn == "Font" and r == FONT_FILE and o.path_id == FONT_PATH_ID:
            t = o.read_typetree()
            t["m_FontData"] = list(open(FONT, "rb").read())
            t["m_FontNames"] = ["Cocochoitoon"]
            o.save_typetree(t); changed += 1
    if os.path.isdir(IMG_DIR) and r.endswith(("sharedassets0.assets", "sharedassets1.assets")):
        k = patch_sprites(env, by)
        if k:
            print(f"  {r}: {k} sprites replaced")
        changed += k
    return env, changed


DLL = f"{D}/Managed/Assembly-CSharp.dll"


def patch_dll(game, out, targets):
    """Display strings hard-coded in Assembly-CSharp.dll (locales/dll_strings.json via the PO's dll/* entries), exact-content ldstr swap."""
    import subprocess
    m = {e.msgid: e.msgstr for e in polib.pofile(PO) if e.msgctxt.startswith("dll/")}
    mp = os.path.join(ROOT, "build", "dll_map.json")
    json.dump(m, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    tp = os.path.join(ROOT, "build", "title_map.json")  # panel header titles: built at run time from the panel code, see dllpatch --titles
    titles = {e.msgid: e.msgstr for e in polib.pofile(PO) if e.msgctxt.startswith("title/") and e.msgstr}
    json.dump(titles, open(tp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    dst = os.path.join(out, DLL)
    subprocess.run([os.path.join(ROOT, "scripts", "build_dll.sh"), src(game, DLL), mp, dst, tp], check=True)
    b = os.path.join(ROOT, "backup", DLL)
    if not os.path.exists(b):
        os.makedirs(os.path.dirname(b), exist_ok=True)
        shutil.copy2(os.path.join(game, DLL), b)
    targets.append(DLL)
    print(f"{DLL}: {len(m)} strings, {len(titles)} panel titles")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default=GAME)
    ap.add_argument("--out", default=os.path.join(ROOT, "out"))
    a = ap.parse_args()
    global PRISTINE
    PRISTINE = overlay(a.game)
    tmp, so = ko_maps()
    gen = TypeTreeGenerator(UNITY)
    gen.load_local_game(a.game)
    tt_params = font_params()
    targets = []
    for f in asset_files(a.game):
        r = rel(a.game, f)
        env, n = patch_file(a.game, f, gen, tmp, so, tt_params, None)
        if not n:
            continue
        o = os.path.join(a.out, r)
        os.makedirs(os.path.dirname(o), exist_ok=True)
        open(o, "wb").write(env.file.save())
        b = os.path.join(ROOT, "backup", r)
        if not os.path.exists(b):
            os.makedirs(os.path.dirname(b), exist_ok=True)
            shutil.copy2(os.path.join(a.game, r), b)
        targets.append(r)
        print(f"{r}: {n} objects")
    patch_dll(a.game, a.out, targets)
    json.dump(sorted(targets), open(os.path.join(a.out, "targets.json"), "w"), indent=1)
    print(len(targets), "files")


if __name__ == "__main__":
    main()
