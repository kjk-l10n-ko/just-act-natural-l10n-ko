"""Text-baked sprites -> Korean, as five folders under assets/images/ (build input = composed):

  source/      original sprite cut out of the game                                  (export, gitignored game data)
  background/  whole gradient card drawn by script, fitted to the pixels around the lettering (background)
  clip/        the art alone, cut out of the source by SAM2                          (clip; SAM masks the lettering and the art)
  clip_text/   the English lettering alone, cut out by SAM2 (size/position reference)   (clip)
  text/        Korean lettering alone on a transparent canvas, same size            (text)
  composed/    background + clip + text                                             (compose; read by build_patch.py)
usage: python3 scripts/images.py export|clip|background|text|compose|all|sheet [--game DIR] [--only NAME ...]
"""
import argparse, os
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GAME = "/mnt/s/Installation/Steam/steamapps/common/Just Act Natural"
IMG = os.path.join(ROOT, "assets/images")
SRC, BG_DIR, CLIP, CLIP_TEXT, TEXT, OUT = (os.path.join(IMG, d) for d in ("source", "background", "clip", "clip_text", "text", "composed"))
FONT = os.path.join(ROOT, "assets/fonts/Griun_Cocochoitoon-Rg.ttf")
SAM_WEIGHTS = "/mnt/h/02_Workspace/40_WSL/comb-vpr/trained_models/sam2.1_b.pt"
OVERFLOW = ("SelectAvatarButton", "SelectIconButton", "HatHuntersPanelArtV2")  # art sticks out of the card: card extent from the non-art pixels
ART_POINTS = {  # art = SAM objects under these points (one prompt per point), instead of the colour test: the card is as colourful as the characters
    "SelectAvatarButton": [(430, 60), (440, 150), (520, 180), (460, 240), (520, 250), (400, 230), (565, 215)],
    "SelectIconButton": [(410, 40), (510, 70), (330, 150), (350, 110), (480, 200), (470, 150), (400, 250), (540, 250)],
}
ART_BOXES = {"SelectIconButton": [(272, 72, 420, 235)],  # a whole object that points only catch in pieces (the ninja)
             "DiamondGrabPanelArt": [(0, 245, 200, 460), (198, 205, 435, 460), (385, 335, 525, 485), (60, 100, 160, 200),
                                     (10, 135, 100, 215), (100, 195, 195, 275), (10, 210, 52, 250)]}  # boy, boy, gem, cannon, 3 clouds: the glow around the gem is not art  # a whole object that points only catch in pieces (the ninja)
SKY = {"ScavengersPanelArt": [(560, 150), (480, 160), (60, 150)]}  # points on background that SAM must take out of the art (a sky as green as the leaves)
EDGE_CUT = {"UI_Title_Online_HostMatchSELECTED": dict(w=16, top_skip=(150, 320), bottom_from=260, left_to=110)}  # the card's own outline is not art: cut a band along its top/right/bottom/left edge (not where the character crosses it)
TOL = {"CloutChasersPanelArt": 60}  # card-colour tolerance where the sky is a long gradient or has a glow (default 45)
MULTI_LUMP = ("DlcInGameDisplay",)  # two separate pieces of art (ruby, character)
CARD_RIGHT = {"quickMatchButton": 12, "SelectIconButton": 565, "SelectAvatarButton": 564}  # the art hides the card's right edge: read off the source
CARD_BOX = {"UI_Title_Online_HostMatchSELECTED": (26, 28, 567, 170), "HatHuntersPanelArtV2": (21, 106, 576, 506)}  # its own outline is part of the art, so the extent cannot be read: measured
BORDER = {"UI_Title_Online_HostMatchSELECTED": (255, 255, 255)}  # white rim around the card, 4 px
CARDS = ("FindGameButton2", "HostGameButtonHorizontal", "PrivateGameButtonHorizontal", "quickMatchButton")  # pure gradient cards: no art to keep

STICKER = dict(fill=(255, 255, 255), outline=(16, 16, 16), shadow=0.45)
GO = dict(fill=((170, 245, 140), (60, 200, 60)), outline=(28, 80, 24), shadow=0.35)
CLAY = dict(fill=((242, 242, 238), (220, 40, 36)), outline=(20, 20, 20), shadow=0.5)


def B(text, box, angle=0, **kw):
    return dict(text=text, box=box, angle=angle, **kw)


# name: (erase boxes or "all", [blocks]); boxes are x0, y0, x1, y1 in sprite pixels (y down)
SPEC = {  # boxes: per English line; gen_images.py draws the one-line Korean into their union
    "AssassinsPromoArt": ([(0, 0, 580, 132)], [B("어쌔신", (60, 4, 540, 120), -3)]),
    "CloutChasersPanelArt": ([(15, 0, 530, 205)], [B("인기", (60, 4, 500, 100), 4), B("몰이", (60, 100, 500, 200), 4)]),
    "DeathRacePanelArt": ([(165, 0, 540, 205)], [B("데스", (220, 4, 500, 105), 2), B("레이스", (190, 98, 520, 198), 2)]),
    "DiamondGrabPanelArt": ([(30, 0, 600, 215)], [B("다이아몬드", (40, 4, 590, 115)), B("잡기", (170, 105, 470, 210))]),
    "GooseOnTheLoosePanelArtV2": ([(0, 0, 545, 220)], [B("거위", (20, 5, 520, 105), -6), B("주의보", (20, 105, 520, 210), -6)]),
    "HatHuntersPanelArtV2": ([(0, 0, 505, 205)], [B("헤드", (150, 2, 350, 80)), B("헌터", (20, 70, 490, 200))]),
    "KillTheKingPanelArt": ([(165, 0, 575, 205)], [B("킬", (180, 4, 330, 105)), B("더", (340, 20, 560, 90)), B("킹", (290, 95, 520, 200))]),
    "PartyModePanelArt": ([(35, 0, 430, 225)], [B("파 티", (50, 4, 400, 110), 2), B("모 드 !", (60, 100, 420, 218), 2)]),
    "ScavengersPanelArt": ([(0, 0, 605, 152)], [B("스캐빈저", (20, 4, 590, 145), -2)]),
    "FindGameButton2": ([(205, 0, 438, 145)], [B("방", (260, 0, 400, 66), 4), B("찾기", (225, 72, 430, 140), 4)]),
    "quickMatchButton": ([(145, 0, 436, 195)], [B("빠른", (160, 0, 420, 92), -8), B("입장", (160, 98, 420, 192), -8)]),
    "HostGameButtonHorizontal": ([(15, 0, 320, 225)], [B("방", (40, 2, 260, 105), 12), B("만들기", (25, 95, 310, 215), 12)]),
    "UI_Title_Online_HostMatchSELECTED": ([(355, 0, 586, 145)], [B("방", (390, 2, 560, 70), 3), B("만들기", (365, 62, 575, 138), 3)]),
    "PrivateGameButtonHorizontal": ([(45, 15, 380, 115)], [B("비공개 방", (50, 18, 370, 108), 2)]),
    "SelectAvatarButton": ([(5, 35, 365, 255)], [B("아바타", (20, 45, 340, 145), -3), B("선택", (40, 140, 330, 250), -3)]),
    "SelectIconButton": ([(5, 35, 305, 225)], [B("아이콘", (15, 45, 290, 135), -3), B("선택", (40, 128, 280, 220), -3)]),
    "DlcInGameDisplay": ([(155, 0, 445, 72)], [B("뮤지엄", (180, 2, 420, 68))]),
}


KO = {  # name: (English as drawn, Korean)
    "AssassinsPromoArt": ("ASSASSINS", "어쌔신"), "CloutChasersPanelArt": ("CLOUT CHASERS", "인기 몰이"),
    "DeathRacePanelArt": ("DEATH RACE", "데스 레이스"), "DiamondGrabPanelArt": ("DIAMOND GRAB", "다이아몬드 잡기"),
    "GooseOnTheLoosePanelArtV2": ("GOOSE ON THE LOOSE", "거위 주의보"), "HatHuntersPanelArtV2": ("HEAD HUNTERS", "헤드 헌터"),
    "KillTheKingPanelArt": ("KILL THE KING", "킬 더 킹"), "PartyModePanelArt": ("PARTY MODE!", "파티 모드!"),
    "ScavengersPanelArt": ("SCAVENGERS", "스캐빈저"), "FindGameButton2": ("Find Match", "방 찾기"),
    "quickMatchButton": ("Quick Match", "빠른 입장"), "HostGameButtonHorizontal": ("Host Game", "방 만들기"),
    "UI_Title_Online_HostMatchSELECTED": ("Host Game", "방 만들기"), "PrivateGameButtonHorizontal": ("Private", "비공개 방"),
    "SelectAvatarButton": ("Select Avatar", "아바타 선택"), "SelectIconButton": ("Select Icon", "아이콘 선택"),
    "DlcInGameDisplay": ("MUSEUM", "뮤 지 엄")
}


def export(game):
    import UnityPy
    os.makedirs(SRC, exist_ok=True)
    want = set(SPEC)
    for f in ("sharedassets0.assets", "sharedassets1.assets"):
        for o in UnityPy.load(os.path.join(game, "JustActNatural_Data", f)).objects:
            if o.type.name == "Sprite":
                t = o.read()
                if t.m_Name in want:  # sprite image = the sprite's textureRect cut out of its texture
                    t.image.save(os.path.join(SRC, t.m_Name + ".png"))
                    want.discard(t.m_Name)
    assert not want, f"sprites not found: {sorted(want)}"


def fill_layer(size, mask, fill):
    """Solid colour, or (top, bottom) two-tone split slightly below the middle of the ink."""
    if isinstance(fill[0], int):
        return Image.composite(Image.new("RGBA", size, fill + (255,)), Image.new("RGBA", size), mask)
    ys = np.nonzero(np.array(mask).max(1))[0]
    y0, y1 = ys[0], ys[-1]
    t = np.clip((np.arange(size[1]) - y0) / max(1, y1 - y0), 0, 1)
    if fill is CLAY["fill"]:
        t = (t > 0.45).astype(float)
    col = np.array(fill[0])[None, :] * (1 - t[:, None]) + np.array(fill[1])[None, :] * t[:, None]
    img = np.broadcast_to(col[:, None, :], (size[1], size[0], 3)).astype(np.uint8)
    return Image.composite(Image.fromarray(img).convert("RGBA"), Image.new("RGBA", size), mask)


def block(spec):
    st = spec.get("style", STICKER)
    x0, y0, x1, y1 = spec["box"]
    bw, bh = x1 - x0, y1 - y0
    size = 200
    f = ImageFont.truetype(FONT, size)
    l, t, r, b = f.getbbox(spec["text"])
    s = min(bw / (r - l), bh / (b - t)) * spec.get("fit", 0.86)
    size = int(size * s)
    f = ImageFont.truetype(FONT, size)
    bold, out = max(1, size // 40), max(3, size // 14)  # thin enough that counters (ㅂ, ㅁ, ㅇ) stay open
    pad = out + bold + 20
    l, t, r, b = f.getbbox(spec["text"])
    W, H = r - l + 2 * pad, b - t + 2 * pad
    org = (pad - l, pad - t)

    def mask(stroke):
        m = Image.new("L", (W, H))
        ImageDraw.Draw(m).text(org, spec["text"], font=f, fill=255, stroke_width=stroke, stroke_fill=255)
        return m

    inner, outer = mask(bold), mask(bold + out)
    lay = Image.new("RGBA", (W, H))
    sh = outer.filter(ImageFilter.GaussianBlur(out * 0.6)).point(lambda v: int(v * st["shadow"]))
    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    shadow.paste((0, 0, 0, 255), (out // 2, out // 2), sh)
    lay.alpha_composite(shadow)
    lay.alpha_composite(Image.composite(Image.new("RGBA", (W, H), st["outline"] + (255,)), Image.new("RGBA", (W, H)), outer))
    lay.alpha_composite(fill_layer((W, H), inner, st["fill"]))
    if st is CLAY:  # thin clay highlight band along the top edge of the white part
        pass
    lay = lay.rotate(spec["angle"], resample=Image.BICUBIC, expand=True)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return lay, (int(cx - lay.width / 2), int(cy - lay.height / 2))


def _out(d, name):
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name + ".png")


def lettering_box(name):
    return [tuple(map(int, b)) for b in SPEC[name][0]]


def _load(n):
    return np.asarray(Image.open(os.path.join(SRC, n + ".png")).convert("RGBA")).astype(np.float32)


def _mask(n, kind):
    return np.asarray(Image.open(os.path.join(IMG, "mask", f"{n}_{kind}.png"))) > 0


def ring_surface(n, c, hole):
    """Gradient of the card: surface (plane; quadratic for plain cards) fitted to the card pixels in a ring around the lettering, refitted
    without the pixels that stray from it (art in the ring), plus the ring's leftover residual carried into the hole."""
    H, W = c.shape[:2]
    h8 = hole.astype(np.uint8)
    ring = (cv2.dilate(h8, np.ones((61, 61), np.uint8)) > 0) & ~(cv2.dilate(h8, np.ones((9, 9), np.uint8)) > 0)
    core = ring & (c[..., 3] > 100)
    quad = n in CARDS
    feat = (lambda x, y: np.stack([np.ones_like(x), x, y, x * y, x * x, y * y], -1)) if quad else (lambda x, y: np.stack([np.ones_like(x), x, y], -1))
    yy, xx = np.mgrid[0:H, 0:W]
    F = feat(xx / W, yy / H)
    keep = core
    for _ in range(5):
        ys, xs = np.nonzero(keep)
        G = np.stack([F @ np.linalg.lstsq(feat(xs / W, ys / H), c[ys, xs, k], rcond=None)[0] for k in range(4)], -1)
        res = np.abs(c[..., :3] - G[..., :3]).sum(-1)
        keep = core & (res < max(25.0, 1.5 * np.median(res[core])))
    kf = keep.astype(np.float32)
    num = cv2.GaussianBlur((c - G) * kf[..., None], (0, 0), 14)
    G = G + num / np.maximum(cv2.GaussianBlur(kf, (0, 0), 14)[..., None], 1e-3)
    return np.clip(G, c[keep].min(0), c[keep].max(0))


def card_surface(n, c, hole, art):
    """Gradient of the whole card: surface (colour + alpha) fitted to every card pixel that is neither lettering nor art, refitted without
    the pixels that stray from it, clamped to the colours seen. Plain cards: quadratic; picture panels: a plane (art hides most of the
    card, a quadratic runs wild where there is no data)."""
    H, W = c.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    feat = (lambda x, y: np.stack([np.ones_like(x), x, y, x * y, x * x, y * y], -1)) if n in CARDS else (lambda x, y: np.stack([np.ones_like(x), x, y], -1))
    F = feat(xx / W, yy / H)
    for k in (9, 5, 1):  # the art's dark outline is not card: keep it out, as widely as the card pixels left allow
        art_x = cv2.dilate(art.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
        if ((c[..., 3] > 100) & ~art_x & ~hole).sum() > 1500:
            break
    art = art_x
    keep = (c[..., 3] > 100) & ~art & ~hole
    for _ in range(4):
        ys, xs = np.nonzero(keep)
        G = np.stack([F @ np.linalg.lstsq(feat(xs / W, ys / H), c[ys, xs, k], rcond=None)[0] for k in range(4)], -1)
        res = np.abs(c[..., :3] - G[..., :3]).sum(-1)
        keep = (c[..., 3] > 100) & ~art & ~hole & (res < max(30.0, 2 * np.median(res[keep])))
    return np.clip(G, c[keep].min(0), c[keep].max(0))


def clip(names):
    """SAM2 twice on the source: (1) box prompts = the old lettering boxes -> the sticker (fill + outline + shadow) = text mask;
    (2) 'segment everything' -> segments that are not card background (they differ from the fitted gradient) = the art.
    clip/ = the art alone (source alpha kept), everything else transparent."""
    from ultralytics import SAM
    sam = SAM(SAM_WEIGHTS)
    os.makedirs(os.path.join(IMG, "mask"), exist_ok=True)
    for n in names:
        c = _load(n)
        im = Image.fromarray(c.astype(np.uint8), "RGBA")
        gray = Image.new("RGB", im.size, (128, 128, 128)); gray.paste(im, mask=im.split()[3])  # SAM takes RGB: flatten on neutral grey
        tmp = os.path.join(IMG, "mask", n + "_in.png"); gray.save(tmp)
        size = im.size
        up = lambda r: cv2.resize(r.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
        text_m = np.zeros(size[::-1], np.uint8)
        for r in sam(tmp, bboxes=lettering_box(n), verbose=False)[0].masks.data.cpu().numpy():
            text_m |= up(r)
        sticker = cv2.dilate(text_m, np.ones((3, 3), np.uint8))  # SAM's sticker mask (fill + outline), only a hair wider
        lt = c.copy(); lt[..., 3] = c[..., 3] * sticker
        Image.fromarray(lt.astype(np.uint8), "RGBA").save(_out(CLIP_TEXT, n))
        k = 41 if n in CARDS else 21  # the soft drop shadow SAM leaves around the sticker; plain cards have no art next to it to lose
        text_m = cv2.dilate(text_m, np.ones((k, k), np.uint8))
        Image.fromarray(text_m * 255).save(os.path.join(IMG, "mask", n + "_text.png"))
        art = np.zeros(size[::-1], np.uint8)
        if n not in CARDS:
            solid = (c[..., 3] > 20) & (text_m == 0)
            segs = [up(r) > 0 for r in sam(tmp, verbose=False)[0].masks.data.cpu().numpy()]
            G = ring_surface(n, c, text_m > 0)
            pts_art = np.zeros(size[::-1], np.uint8)
            for pt in ART_POINTS.get(n, ()):
                for r in sam(tmp, points=[[list(pt)]], labels=[[1]], verbose=False)[0].masks.data.cpu().numpy():
                    pts_art |= (up(r) > 0).astype(np.uint8)
            for bx in ART_BOXES.get(n, ()):
                for r in sam(tmp, bboxes=[list(bx)], verbose=False)[0].masks.data.cpu().numpy():
                    pts_art |= (up(r) > 0).astype(np.uint8)
            pts_art &= solid.astype(np.uint8)
            for _ in range(3):  # art <-> card gradient: each is judged against the other's latest estimate
                card_like = np.abs(c[..., :3] - G[..., :3]).sum(-1) < TOL.get(n, 45)  # looks like the card's gradient
                art = np.zeros(size[::-1], np.uint8)
                for r in segs:
                    rs = r & solid
                    if rs.sum() > 60 and card_like[rs].mean() < 0.5:
                        art |= rs.astype(np.uint8)
                art |= (solid & ~card_like).astype(np.uint8)  # whatever no segment claimed but is clearly not card
                if n in ART_POINTS or n in ART_BOXES:
                    art = pts_art.copy()
                for pt in SKY.get(n, ()):
                    for r in sam(tmp, points=[[list(pt)]], labels=[[1]], verbose=False)[0].masks.data.cpu().numpy():
                        art[up(r) > 0] = 0
                art = cv2.morphologyEx(art, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
                art = cv2.morphologyEx(art, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                inv = (1 - art).astype(np.uint8)  # holes inside the art (a brim the colour of the card): fill the small ones
                cnt, lab, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
                for i in range(1, cnt):
                    x, y, w, h, area = st[i]
                    if area < 6000 and x > 0 and y > 0 and x + w < size[0] and y + h < size[1]:
                        art[lab == i] = 1
                art = cv2.morphologyEx(art, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
                cnt, lab, st, _ = cv2.connectedComponentsWithStats(art, connectivity=8)
                areas = st[1:, cv2.CC_STAT_AREA]  # the art is ONE lump (MULTI_LUMP: a few); everything detached is background left over
                keep_ids = [i + 1 for i, a_ in enumerate(areas) if (a_ >= 1500 if n in MULTI_LUMP else a_ == areas.max())]
                art = np.isin(lab, keep_ids).astype(np.uint8)
                if n in EDGE_CUT:
                    e, (x0_, y0_, x1_, y1_) = EDGE_CUT[n], CARD_BOX[n]
                    w_ = e["w"]
                    art[:y0_ + w_, :e["top_skip"][0]] = 0                # top edge, except where the character's head rises above it
                    art[:y0_ + w_, e["top_skip"][1]:] = 0
                    white = (c[..., :3].min(-1) > 190) & (c[..., :3].max(-1) - c[..., :3].min(-1) < 60)
                    art[y0_ - 4:y0_ + 6, e["top_skip"][0]:e["top_skip"][1]] &= ~white[y0_ - 4:y0_ + 6, e["top_skip"][0]:e["top_skip"][1]]  # the outline passing behind the head
                    art[y0_ + 6:y1_ - 6, x0_ - 4:x0_ + 8] &= ~white[y0_ + 6:y1_ - 6, x0_ - 4:x0_ + 8]  # and the left edge behind the grey block
                    art[y1_ + 2:] = 0                                   # nothing below the card's bottom edge
                    art[:, x1_ - w_:] = 0                               # right edge
                    art[y1_ - w_:, e["bottom_from"]:] = 0               # bottom edge, right of the character
                    art[:e["left_to"], :x0_ + w_] = 0                   # left edge, above the character
                if n not in OVERFLOW:  # shave the rim that still carries the card colour (art that pokes out of the card has none)
                    art = cv2.erode(art, np.ones((3, 3), np.uint8))
                G = card_surface(n, c, text_m > 0, art > 0)
        Image.fromarray(art * 255).save(os.path.join(IMG, "mask", n + "_art.png"))
        if n in CARDS:  # plain gradient card: nothing to clip, the background is the whole picture
            print("clip", n, "(none)")
            continue
        out = c.copy()
        out[..., 3] = c[..., 3] * cv2.GaussianBlur(art.astype(np.float32), (0, 0), 0.8)
        Image.fromarray(out.astype(np.uint8), "RGBA").save(_out(CLIP, n))
        print("clip", n, "text", int(text_m.sum()), "art", int(art.sum()))


def card_geometry(n):
    """Card box and corner radius in the sprite's own pixel frame, measured from the source: left/right/bottom from the rows below the
    lettering, top from the columns the lettering does not cross (or just under the lettering when the top edge is hidden behind it),
    radius from the bottom corners. CARD_RIGHT / CARD_BOX correct the edges the art or the lettering hides."""
    c = _load(n)
    H, W = c.shape[:2]
    hole, art = _mask(n, "text"), _mask(n, "art")
    # the art may reach past the card (see OVERFLOW): then neither it nor its rim (shaved off the art mask) may stretch the card
    solid = (c[..., 3] > 128) & (~(cv2.dilate(art.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0) if n in OVERFLOW else True)
    hy, hx = np.nonzero(hole)
    below = solid & ~hole
    below[:hy.max() + 1] = False if hy.max() + 1 < H else below[:hy.max() + 1]
    col = below.sum(0)  # an edge is where a column/row is at least half as full as the fullest: arms and clouds that poke a few px past the card do not count
    bx = np.nonzero(col >= 0.5 * col.max())[0]
    x0, x1 = bx.min(), bx.max()
    rows = (solid & ~hole)[:, x0:x1 + 1].sum(1)
    y1 = np.nonzero(rows >= 0.5 * rows.max())[0].max()
    free = np.ones(W, bool); free[hx.min():hx.max() + 1] = False
    free &= (solid & ~hole).any(0)
    if free.any():
        top = (solid & ~hole)[:, free].sum(1)
        y0 = np.nonzero(top >= 0.5 * free.sum())[0].min()
    else:
        y0 = hy.min()
    if y0 >= hy.max() - 0.15 * (hy.max() - hy.min()) or not free.any():  # top edge hidden behind the lettering: it sits a little under the lettering's top
        y0 = hy.min() + int(0.08 * (hy.max() - hy.min()))
    x1 = CARD_RIGHT.get(n, x1)
    if n in CARD_BOX:
        x0, y0, x1, y1 = CARD_BOX[n]
    a0 = solid & ~hole
    r = int(np.clip(np.mean([next((t for t in range(150) if a0[y1 - t, x0 + t]), 0), next((t for t in range(150) if a0[y1 - t, x1 - t]), 0)])
                    / (1 - 1 / np.sqrt(2)), 8, 60))
    return tuple(int(v) for v in (x0, y0, x1, y1, r))


def background(names):
    """The whole card redrawn by script, no source pixel reused: gradient surface (colour + alpha) in the rounded rectangle card_geometry
    measures, soft drop shadow outside it."""
    for n in names:
        c = _load(n)
        H, W = c.shape[:2]
        hole, art = _mask(n, "text"), _mask(n, "art")
        G = card_surface(n, c, hole, art)
        x0, y0, x1, y1, r = card_geometry(n)
        card = np.zeros((H, W), np.float32)
        cv2.rectangle(card, (x0 + r, y0), (x1 - r, y1), 1, -1); cv2.rectangle(card, (x0, y0 + r), (x1, y1 - r), 1, -1)
        for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
            cv2.circle(card, (cx, cy), r, 1, -1)
        card = cv2.GaussianBlur(card, (0, 0), 0.8)
        rim = np.clip(card - cv2.erode(card, np.ones((9, 9), np.uint8)), 0, 1) if n in BORDER else None
        down = np.zeros_like(card); down[5:] = card[:-5]  # 5 px lower, NOT np.roll: that wraps the bottom edge round to the top of the sprite as a stray line
        sh = cv2.GaussianBlur(down, (0, 0), 5) * 0.35 * (1 - card)  # shadow outside the card only: a translucent card keeps its own alpha
        ca = card * np.clip(G[..., 3], 0, 255) / 255
        al = ca + sh * (1 - ca)
        rgb = np.clip(G[..., :3], 0, 255) * ca[..., None] / np.maximum(al, 1e-3)[..., None]
        out = np.dstack([rgb, al * 255])
        if rim is not None:  # rim: border colour opaque over the gradient
            out[..., :3] = out[..., :3] * (1 - rim[..., None]) + np.array(BORDER[n], np.float32) * rim[..., None]
            out[..., 3] = np.maximum(out[..., 3], rim * 255)
        Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGBA").save(_out(BG_DIR, n))
        print("background", n, (x0, y0, x1, y1), "r", r)


TWO_LINE = ("SelectAvatarButton", "SelectIconButton", "DeathRacePanelArt", "DiamondGrabPanelArt", "PartyModePanelArt", "FindGameButton2", "quickMatchButton")  # drawn as the two lines SPEC lists; every other label is one line (spaces kept)


GROW = {"CloutChasersPanelArt": 1.0, "DlcInGameDisplay": 1.8, "PartyModePanelArt": 1.0, "ScavengersPanelArt": 1.1, "HostGameButtonHorizontal": 1.0, "FindGameButton2": 1.0, "quickMatchButton": 1.0}  # per-image override of GROW_ALL
GROW_ALL = 1.25  # lettering larger than the English ink box so it can nearly cover its lower part (centred on it, bottom-aligned; capped to stay inside the sprite)
RIGHT = {"quickMatchButton": 12, "HostGameButtonHorizontal": 6, "UI_Title_Online_HostMatchSELECTED": 6}  # px right of the centred position
DOWN = {"HostGameButtonHorizontal": -8, "UI_Title_Online_HostMatchSELECTED": -8, "SelectAvatarButton": 10, "SelectIconButton": 10, "KillTheKingPanelArt": 15, "CloutChasersPanelArt": 15}  # px lower than the English baseline


def _ink(img):
    """bbox of the opaque ink of a lettering layer (fill + outline; the soft shadow is below alpha 128)."""
    return img.getchannel("A").point(lambda v: 255 if v > 128 else 0).getbbox()


PAD = 300  # working canvas margin: lettering grown past the sprite edge must not be clipped before it is moved back inside


def _draw(spec, canvas):
    lay, pos = block(spec)
    canvas.alpha_composite(lay, (max(0, pos[0] + PAD), max(0, pos[1] + PAD)), (max(0, -pos[0] - PAD), max(0, -pos[1] - PAD)))


def text(names):
    """Korean lettering on a transparent canvas the size of the sprite, matched to the English lettering SAM cut out (clip_text/):
    the ink is scaled to GROW_ALL x the English ink box, centred on it horizontally and bottom-aligned to it (kept inside the sprite).
    One line (spaces kept) fitted to that box, or the two lines SPEC lists for TWO_LINE (the pair is scaled/placed as one group)."""
    for n in names:
        size = Image.open(os.path.join(SRC, n + ".png")).size
        en = _ink(Image.open(os.path.join(CLIP_TEXT, n + ".png")))  # English ink box
        g = GROW.get(n, GROW_ALL)
        ew, eh = min((en[2] - en[0]) * g, size[0] - 8), min((en[3] - en[1]) * g, size[1] - 8)
        first = SPEC[n][1][0]
        base = SPEC[n][1] if n in TWO_LINE else [dict(text=KO[n][1], box=en, angle=first["angle"], **({"style": first["style"]} if "style" in first else {}))]
        scale = 1.0
        for _ in range(4):  # ink grows with the font size: rescale until the ink box matches the target
            specs = []
            gx = (min(sp["box"][0] for sp in base) + max(sp["box"][2] for sp in base)) / 2  # the whole group grows about its own centre,
            gy = (min(sp["box"][1] for sp in base) + max(sp["box"][3] for sp in base)) / 2  # so the lines keep their spacing
            for sp in base:
                x0, y0, x1, y1 = sp["box"]
                cx, cy = gx + ((x0 + x1) / 2 - gx) * scale, gy + ((y0 + y1) / 2 - gy) * scale
                specs.append(dict(sp, box=(cx - (x1 - x0) * scale / 2, cy - (y1 - y0) * scale / 2, cx + (x1 - x0) * scale / 2, cy + (y1 - y0) * scale / 2), fit=0.86))
            canvas = Image.new("RGBA", (size[0] + 2 * PAD, size[1] + 2 * PAD))
            for sp in specs:
                _draw(sp, canvas)
            ink = _ink(canvas)
            k = min(ew / (ink[2] - ink[0]), eh / (ink[3] - ink[1]))
            if abs(k - 1) < 0.02:
                break
            scale *= k
        ink = (ink[0] - PAD, ink[1] - PAD, ink[2] - PAD, ink[3] - PAD)  # in the sprite's frame
        dx = (en[0] + en[2]) // 2 - (ink[0] + ink[2]) // 2 + RIGHT.get(n, 0)
        dy = en[3] - ink[3] + DOWN.get(n, 0)
        dx = max(-ink[0], min(dx, size[0] - ink[2] - 1)); dy = max(-ink[1], min(dy, size[1] - ink[3] - 1))
        out = canvas.crop((PAD - dx, PAD - dy, PAD - dx + size[0], PAD - dy + size[1]))
        out.save(_out(TEXT, n))
        print("text", n, "english ink", (en[2] - en[0], en[3] - en[1]), "korean ink", (ink[2] - ink[0], ink[3] - ink[1]), "shift", (dx, dy))


def compose(names):
    """background, the clipped art over it, the Korean text over that."""
    for n in names:
        out = Image.open(os.path.join(BG_DIR, n + ".png")).convert("RGBA")
        if n not in CARDS:
            out.alpha_composite(Image.open(os.path.join(CLIP, n + ".png")).convert("RGBA"))
        out.alpha_composite(Image.open(os.path.join(TEXT, n + ".png")).convert("RGBA"))
        out.save(_out(OUT, n))
        print("composed", n)


def _bbox(m):
    ys, xs = np.nonzero(m)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None


def analyze(names):
    """Measure each sprite in its own frame (same size as the original) -> assets/images/layout.json, and check the result against it:
    art box, card box + radius, English lettering ink box, Korean ink box, and how well the composed silhouette overlaps the source's
    (IoU outside the lettering, where the two are meant to differ)."""
    import json
    layout = {}
    for n in names:
        src = _load(n)
        comp = np.asarray(Image.open(os.path.join(OUT, n + ".png")).convert("RGBA"))
        art = _mask(n, "art")
        ko = _ink(Image.open(os.path.join(TEXT, n + ".png")))
        en = _ink(Image.open(os.path.join(CLIP_TEXT, n + ".png")))
        x0, y0, x1, y1, r = card_geometry(n)
        ko_alpha = np.asarray(Image.open(os.path.join(TEXT, n + ".png")).convert("RGBA"))[..., 3] > 10
        both = _mask(n, "text") | ko_alpha  # English lettering and Korean lettering are meant to differ
        zone = ~(cv2.dilate(both.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)  # where source and composed must agree
        a, b = (src[..., 3] > 128) & zone, (comp[..., 3] > 128) & zone
        layout[n] = dict(size=[src.shape[1], src.shape[0]], art_box=_bbox(art) if art.any() else None,
                         card=dict(box=[x0, y0, x1, y1], radius=r), english_ink=list(en), korean_ink=list(ko),
                         silhouette_iou=round(float((a & b).sum() / max(1, (a | b).sum())), 4))
        L = layout[n]
        print(f"{n:36s} art {L['art_box']}  card {L['card']['box']} r{r}  EN {L['english_ink']}  KO {L['korean_ink']}  IoU {L['silhouette_iou']}")
    json.dump(layout, open(os.path.join(IMG, "layout.json"), "w"), indent=1)


def sheet(names):
    cells = []
    for n in names:
        a, b = Image.open(os.path.join(SRC, n + ".png")), Image.open(os.path.join(OUT, n + ".png"))
        s = min(1.0, 420 / a.width)
        a, b = (i.resize((int(i.width * s), int(i.height * s)), Image.LANCZOS) for i in (a, b))
        c = Image.new("RGBA", (a.width * 2 + 30, a.height + 10), (70, 70, 78, 255))
        c.alpha_composite(a, (0, 5)); c.alpha_composite(b, (a.width + 30, 5))
        ImageDraw.Draw(c).polygon([(a.width + 8, a.height // 2 - 8), (a.width + 22, a.height // 2), (a.width + 8, a.height // 2 + 8)], fill=(255, 210, 0))
        cells.append(c)
    W = max(c.width for c in cells)
    out = Image.new("RGBA", (W, sum(c.height for c in cells)), (70, 70, 78, 255))
    y = 0
    for c in cells:
        out.alpha_composite(c, (0, y)); y += c.height
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("export", "clip", "background", "text", "compose", "all", "analyze", "sheet"))
    ap.add_argument("--game", default=GAME)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    names = a.only or list(KO)
    if a.cmd == "export":
        export(a.game)
    elif a.cmd == "analyze":
        analyze(names)
    elif a.cmd == "sheet":
        os.makedirs(os.path.join(ROOT, "build"), exist_ok=True)
        sheet(names).save(os.path.join(ROOT, "build/images_sheet.png"))
    else:
        for step in (("clip", "background", "text", "compose") if a.cmd == "all" else (a.cmd,)):
            globals()[step](names)
