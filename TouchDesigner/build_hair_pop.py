"""
Build / add GNM_Hair_POP (3,600-strand real-time GPU POP hair physics + Kajiya-Kay shading)
directly into /project1/GNM_POP_Studio without disturbing the live webcam!
"""

import json
from pathlib import Path

TD_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path(project.folder)
ASSETS_DIR = TD_DIR / "gnm_assets"
HAIR_MANIFEST = json.loads((ASSETS_DIR / "gnm_hair_manifest.json").read_text(encoding="utf-8"))

NUM_STRANDS = int(HAIR_MANIFEST["num_strands"])
SEGMENTS = int(HAIR_MANIFEST["segments"])
ANC = HAIR_MANIFEST["collision_anchors"]


HAIR_PRESETS = {
    "medium": dict(Hairlength=1.05, Hairstiffness=0.34, Haircurl=0.42, Hairgravity=1.05, Hairdrag=0.075, Hairpart=0.14),
    "long":   dict(Hairlength=1.75, Hairstiffness=0.22, Haircurl=0.52, Hairgravity=1.25, Hairdrag=0.065, Hairpart=0.05),
    "short":  dict(Hairlength=0.48, Hairstiffness=0.68, Haircurl=0.28, Hairgravity=0.65, Hairdrag=0.120, Hairpart=0.18),
    "wavy":   dict(Hairlength=1.45, Hairstiffness=0.30, Haircurl=1.25, Hairgravity=1.10, Hairdrag=0.070, Hairpart=0.08),
    "cyber":  dict(Hairlength=1.55, Hairstiffness=0.25, Haircurl=0.65, Hairgravity=0.85, Hairdrag=0.060, Hairpart=0.00),
}

# (rootRGB, tipRGB, specularStrength)
HAIR_COLORS = {
    "espresso": ((0.045, 0.028, 0.020), (0.175, 0.110, 0.072), 1.05),
    "chestnut": ((0.115, 0.052, 0.024), (0.380, 0.205, 0.105), 1.15),
    "blonde":   ((0.390, 0.290, 0.160), (0.860, 0.740, 0.500), 1.20),
    "auburn":   ((0.185, 0.046, 0.020), (0.580, 0.185, 0.068), 1.15),
    "jetblack": ((0.018, 0.022, 0.032), (0.068, 0.078, 0.105), 1.35),
    "cyber":    ((0.040, 0.240, 0.520), (0.280, 0.880, 1.000), 1.35),
}


def _set_pos(o, x, y):
    o.nodeX = x
    o.nodeY = y


def _wire_port(src_comp, out_name, dst_comp, in_name):
    out_c = next(c for c in src_comp.outputConnectors if c.outOP.name == out_name)
    in_c = next(c for c in dst_comp.inputConnectors if c.inOP.name == in_name)
    in_c.connect(out_c)


def install_gnm_hair():
    studio = op("/project1/GNM_POP_Studio")
    if studio is None:
        raise RuntimeError("/project1/GNM_POP_Studio not found!")

    # --- 1. Add 'POP Hair' custom parameter page (idempotent) ---
    has_page = any(pg.name == "POP Hair" for pg in studio.customPages)
    if not has_page:
        p_hair = studio.appendCustomPage("POP Hair")
        p = p_hair.appendToggle("Enablehair", label="Enable Realistic Hair POP")[0]
        p.default = True; p.val = True

        p = p_hair.appendMenu("Hairstyle", label="Hair Style Preset")[0]
        p.menuNames = ["medium", "long", "short", "wavy", "cyber"]
        p.menuLabels = ["Natural Medium", "Long Flowing", "Short Textured", "Wavy Curly", "Cyber Long"]
        p.default = "medium"; p.val = "medium"

        p = p_hair.appendMenu("Haircolor", label="Hair Color")[0]
        p.menuNames = ["espresso", "chestnut", "blonde", "auburn", "jetblack", "cyber"]
        p.menuLabels = ["Dark Espresso", "Warm Chestnut", "Platinum Blonde", "Copper Auburn", "Jet Black", "Cyber Cyan"]
        p.default = "espresso"; p.val = "espresso"

        for pname, plabel, lo, hi, dv in [
            ("Hairlength", "Hair Length", 0.30, 2.40, 1.05),
            ("Hairgravity", "Gravity", 0.0, 2.5, 1.05),
            ("Hairstiffness", "Root Volume / Stiffness", 0.0, 1.0, 0.34),
            ("Hairdrag", "Air Damping", 0.015, 0.30, 0.075),
            ("Hairwind", "Breeze / Wind", 0.0, 2.0, 0.22),
            ("Haircurl", "Wave & Curl", 0.0, 2.0, 0.42),
            ("Hairpart", "Part Offset (-L / +R)", -0.5, 0.5, 0.14),
            ("Hairwidth", "Strand Width (px)", 0.8, 6.0, 3.8),
        ]:
            pf = p_hair.appendFloat(pname, label=plabel)[0]
            pf.min, pf.max, pf.normMin, pf.normMax, pf.default, pf.val = lo, hi, lo, hi, dv, dv

        p_hair.appendPulse("Resethair", label="Reset Hair Physics")

    # --- 2. Build / rebuild GNM_Hair_POP (baseCOMP) ---
    old_h = studio.op("GNM_Hair_POP")
    if old_h is not None:
        old_h.destroy()

    hair = studio.create("baseCOMP", "GNM_Hair_POP")
    _set_pos(hair, 680, -320)
    hair.par.parentshortcut = "GnmHair"

    in_mesh = hair.create("inPOP", "in_mesh")
    _set_pos(in_mesh, 0, 140)

    # Load 64x64 rgba32float root tables (cooks once, zero per-frame CPU!)
    st_ra = hair.create("scriptTOP", "script_roots_a")
    _set_pos(st_ra, 0, -40)
    cb_ra = op(st_ra.par.callbacks.eval())
    cb_ra.par.language = "python"
    cb_ra.text = f"""import numpy as np
_CACHE = None
def onCook(scriptOp):
    global _CACHE
    if _CACHE is None:
        _CACHE = np.ascontiguousarray(np.load(r"{ASSETS_DIR / 'gnm_hair_roots_a.npy'}"), dtype=np.float32)
    scriptOp.copyNumpyArray(_CACHE)
"""
    st_ra.cook(force=True)

    st_rb = hair.create("scriptTOP", "script_roots_b")
    _set_pos(st_rb, 0, -180)
    cb_rb = op(st_rb.par.callbacks.eval())
    cb_rb.par.language = "python"
    cb_rb.text = f"""import numpy as np
_CACHE = None
def onCook(scriptOp):
    global _CACHE
    if _CACHE is None:
        _CACHE = np.ascontiguousarray(np.load(r"{ASSETS_DIR / 'gnm_hair_roots_b.npy'}"), dtype=np.float32)
    scriptOp.copyNumpyArray(_CACHE)
"""
    st_rb.cook(force=True)

    # Wind animation clock (speedCHOP — never absTime.seconds!)
    c_wspd = hair.create("constantCHOP", "const_wind_spd")
    _set_pos(c_wspd, 0, -320)
    c_wspd.par.const0name = "rate"
    c_wspd.par.const0value = 1.0
    spd_w = hair.create("speedCHOP", "speed_wind_time")
    _set_pos(spd_w, 180, -320)
    spd_w.inputConnectors[0].connect(c_wspd)

    # Color palette CHOP driven by Haircolor menu (zero shader recompiles!)
    sc_col = hair.create("scriptCHOP", "script_hair_palette")
    _set_pos(sc_col, 380, -320)
    cb_col = op(sc_col.par.callbacks.eval())
    cb_col.par.language = "python"
    cb_col.text = f"""PALETTES = {HAIR_COLORS!r}
def onCook(scriptOp):
    scriptOp.clear()
    scriptOp.numSamples = 1
    key = parent.GnmStudio.par.Haircolor.eval() if parent.GnmStudio else 'espresso'
    rcol, tcol, spec = PALETTES.get(key, PALETTES['espresso'])
    for name, val in [
        ('rr', rcol[0]), ('rg', rcol[1]), ('rb', rcol[2]),
        ('tr', tcol[0]), ('tg', tcol[1]), ('tb', tcol[2]),
        ('spec', spec),
    ]:
        c = scriptOp.appendChan(name)
        c[0] = float(val)
"""
    sc_col.cook(force=True)

    # Procedural POP hair strands: 3,600 linestrips x 12 vertices = 43,200 GPU points!
    grid = hair.create("gridPOP", "grid_strands")
    _set_pos(grid, 200, 260)
    grid.par.rows = NUM_STRANDS
    grid.par.cols = SEGMENTS
    grid.par.surftype = "linestrips"
    grid.par.linex = True
    grid.par.liney = False
    grid.par.sizex = 0.0
    grid.par.sizey = 0.0

    # Initialize prevP (float3), Color (color), LineWidth (float) attributes
    attr_h = hair.create("attributePOP", "attr_hair_init")
    _set_pos(attr_h, 380, 260)
    attr_h.inputConnectors[0].connect(grid)
    attr_h.par.attr.sequence.numBlocks = 3
    attr_h.par.attr0name = "custom"
    attr_h.par.attr0customname = "prevP"
    attr_h.par.attr0type = "float"
    attr_h.par.attr0numcomps = 3
    attr_h.par.attr1name = "color"
    attr_h.par.attr1type = "color"
    attr_h.par.attr2name = "linewidth"
    attr_h.par.attr2type = "float"
    attr_h.par.attr2value0 = 1.6

    # GPU Feedback loop for Verlet inertia
    fb = hair.create("feedbackPOP", "feedback_hair")
    _set_pos(fb, 580, 260)
    fb.inputConnectors[0].connect(attr_h)

    # 8-Pass Multi-Input GPU Hair Physics + Collision + Kajiya-Kay Shader POP!
    glsl_h = hair.create("glslPOP", "glsl_hair_sim")
    _set_pos(glsl_h, 800, 180)
    glsl_h.inputConnectors[0].connect(fb)
    glsl_h.inputConnectors[1].connect(in_mesh)
    glsl_h.par.outputattrs = "P prevP Color LineWidth"
    glsl_h.par.npasses = 8
    glsl_h.par.prevpassoutput = True
    glsl_h.par.colpop = "in_mesh"
    glsl_h.par.asname = "uHeadAS"
    glsl_h.par.buildflag = "fastbuild"
    glsl_h.par.opaquecolgeo = False
    glsl_h.par.bypass.expr = "not parent.GnmStudio.par.Enablehair"

    glsl_h.par.sampler.sequence.numBlocks = 2
    glsl_h.par.sampler0name = "sRootsA"
    glsl_h.par.sampler0top = "script_roots_a"
    glsl_h.par.sampler0filter = "nearest"
    glsl_h.par.sampler1name = "sRootsB"
    glsl_h.par.sampler1top = "script_roots_b"
    glsl_h.par.sampler1filter = "nearest"

    glsl_h.par.vec.sequence.numBlocks = 4
    glsl_h.par.vec0name = "uPhys"; glsl_h.par.vec0type = "vec4"
    glsl_h.par.vec0valuex.expr = "parent.GnmStudio.par.Hairlength"
    glsl_h.par.vec0valuey.expr = "parent.GnmStudio.par.Hairgravity"
    glsl_h.par.vec0valuez.expr = "parent.GnmStudio.par.Hairstiffness"
    glsl_h.par.vec0valuew.expr = "parent.GnmStudio.par.Hairdrag"

    glsl_h.par.vec1name = "uStyle"; glsl_h.par.vec1type = "vec4"
    glsl_h.par.vec1valuex.expr = "parent.GnmStudio.par.Hairwind"
    glsl_h.par.vec1valuey.expr = "parent.GnmStudio.par.Haircurl"
    glsl_h.par.vec1valuez.expr = "parent.GnmStudio.par.Hairpart"
    glsl_h.par.vec1valuew.expr = "op('speed_wind_time')[0]"

    glsl_h.par.vec2name = "uColRoot"; glsl_h.par.vec2type = "vec4"
    glsl_h.par.vec2valuex.expr = "float(op('script_hair_palette')['rr'])"
    glsl_h.par.vec2valuey.expr = "float(op('script_hair_palette')['rg'])"
    glsl_h.par.vec2valuez.expr = "float(op('script_hair_palette')['rb'])"
    glsl_h.par.vec2valuew.expr = "parent.GnmStudio.par.Hairwidth"

    glsl_h.par.vec3name = "uColTip"; glsl_h.par.vec3type = "vec4"
    glsl_h.par.vec3valuex.expr = "float(op('script_hair_palette')['tr'])"
    glsl_h.par.vec3valuey.expr = "float(op('script_hair_palette')['tg'])"
    glsl_h.par.vec3valuez.expr = "float(op('script_hair_palette')['tb'])"
    glsl_h.par.vec3valuew.expr = "float(op('script_hair_palette')['spec'])"

    hdat = op(glsl_h.par.computedat.eval())
    hdat.par.language = "glsl"
    hdat.text = f"""const uint SEGS = {SEGMENTS}u;
const uint V_CROWN    = {ANC['crown']}u;
const uint V_OCCIPUT  = {ANC['occiput']}u;
const uint V_FOREHEAD = {ANC['forehead']}u;
const uint V_CHIN     = {ANC['chin']}u;
const uint V_LEAR     = {ANC['left_ear']}u;
const uint V_REAR     = {ANC['right_ear']}u;
const uint V_NECKBACK = {ANC['neck_back']}u;
const uint V_CHEST_F  = 11733u;
const uint V_CHEST_B  = 11654u;

vec3 closestOnSegment(vec3 p, vec3 a, vec3 b) {{
    vec3 ab = b - a;
    float denom = dot(ab, ab);
    if (denom < 1e-6) return a;
    float t = clamp(dot(p - a, ab) / denom, 0.0, 1.0);
    return a + ab * t;
}}

vec3 collideWithHeadMesh(vec3 p, vec3 sTop, vec3 sMid, vec3 sBot, float margin) {{
    // Closest point on the live 2-segment interior anatomical spine (skull -> neck -> chest bust)
    vec3 o1 = closestOnSegment(p, sTop, sMid);
    vec3 o2 = closestOnSegment(p, sMid, sBot);
    vec3 d1 = p - o1;
    vec3 d2 = p - o2;
    vec3 orig = (dot(d1, d1) <= dot(d2, d2)) ? o1 : o2;

    vec3 diff = p - orig;
    float dist = length(diff);
    if (dist < 1e-5) return p;
    vec3 dir = diff / dist;

    // Hardware RTX Ray Query against the actual live 33,836-triangle GNM head mesh (uHeadAS)!
    // Track the FARTHEST triangle hit along the outward ray (cleanly skips internal mouth cavity!)
    rayQueryEXT rq;
    float maxSearch = max(dist + 0.55, 2.35);
    rayQueryInitializeEXT(rq, uHeadAS, gl_RayFlagsNoneEXT, 0xFF, orig, 0.002, dir, maxSearch);
    float tFurthest = -1.0;
    while (rayQueryProceedEXT(rq)) {{
        if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {{
            float t = rayQueryGetIntersectionTEXT(rq, false);
            if (t > tFurthest) tFurthest = t;
        }}
    }}

    if (tFurthest > 0.0 && dist < tFurthest + margin) {{
        return orig + dir * (tFurthest + margin);
    }}
    return p;
}}

void main() {{
    const uint id = TDIndex();
    if (id >= TDNumElements()) return;

    uint strandId = id / SEGS;
    uint segId = id % SEGS;
    float u = float(segId) / float(SEGS - 1u);

    // Fetch barycentric scalp attachment & grooming parameters (128x128 texture -> up to 16,384 strands!)
    ivec2 tc = ivec2(int(strandId & 127u), int(strandId >> 7u));
    vec4 ra = texelFetch(sRootsA, tc, 0);
    vec4 rb = texelFetch(sRootsB, tc, 0);

    uint v0 = uint(ra.x + 0.5);
    uint v1 = uint(ra.y + 0.5);
    uint v2 = uint(ra.z + 0.5);
    float b0 = ra.w;
    float b1 = rb.x;
    float b2 = max(0.0, 1.0 - b0 - b1);

    // Uniform clean segment length (zero kinks between root and shaft!)
    float baseStep = rb.y * uPhys.x;
    float segLen = baseStep;
    float clumpH = rb.z;
    float seed   = rb.w;

    // Live deformed scalp root position & normal directly from Input 1 (GNM head POP!)
    vec3 rootP = b0 * TDIn_P(1, v0) + b1 * TDIn_P(1, v1) + b2 * TDIn_P(1, v2);
    vec3 rootN = normalize(b0 * TDIn_N(1, v0) + b1 * TDIn_N(1, v1) + b2 * TDIn_N(1, v2) + vec3(0.0, 0.001, 0.0));

    // Live head coordinate frame from GNM anchor vertices
    vec3 pCrown = TDIn_P(1, V_CROWN);
    vec3 pOccip = TDIn_P(1, V_OCCIPUT);
    vec3 pFore  = TDIn_P(1, V_FOREHEAD);
    vec3 pChin  = TDIn_P(1, V_CHIN);
    vec3 pLEar  = TDIn_P(1, V_LEAR);
    vec3 pREar  = TDIn_P(1, V_REAR);
    vec3 pNeck  = TDIn_P(1, V_NECKBACK);
    vec3 pChF   = TDIn_P(1, V_CHEST_F);
    vec3 pChB   = TDIn_P(1, V_CHEST_B);

    vec3 headCenter = 0.5 * (pFore + pOccip);
    vec3 headUp     = normalize(pCrown - pChin);
    vec3 headRight  = normalize(pLEar - pREar);
    // Verified right-handed frame: headFwd points strictly OUT OF THE FACE (+Z)
    vec3 headFwd    = normalize(cross(headRight, headUp));
    if (dot(headFwd, pFore - pOccip) < 0.0) headFwd = -headFwd;
    headRight       = normalize(cross(headUp, headFwd));

    // Live 3-point interior anatomical spine strictly inside skull -> neck -> chest bust
    vec3 spineTop = headCenter + headUp * 0.08;
    vec3 spineMid = 0.45 * pChin + 0.55 * pNeck + headUp * 0.18;
    vec3 spineBot = 0.5 * (pChF + pChB);

    // Sit root flush on the scalp (+0.008 * rootN -> zero floating gap, zero buried-root snap!)
    rootP += rootN * 0.008;

    vec3 curP = TDIn_P(0, id);
    vec3 oldP = TDIn_prevP(0, id);

    // =========================================================================
    // PASS 0: Verlet Integration + Gravity + Wind + Coherent Combed Flow Field
    // =========================================================================
    if (uTDPass == 0) {{
        if (segId == 0u) {{
            P[id] = rootP;
            prevP[id] = rootP;
            Color[id] = TDIn_Color(0, id);
            LineWidth[id] = uColRoot.w;
            return;
        }}

        // ONE coherent combed flow field radiating smoothly from the part (ZERO 90-degree criss-crossing!)
        vec3 relRoot = rootP - headCenter;
        float sideCoord = dot(relRoot, headRight) - uStyle.z;
        float sideFlow = (sideCoord >= 0.0) ? 1.0 : -1.0;
        float nearPart = exp(-abs(sideCoord) * 5.0);
        float frontAmt = clamp(dot(relRoot, headFwd) * 0.8 + 0.35, 0.0, 1.0);
        float topAmt   = clamp(dot(rootN, headUp), 0.0, 1.0);

        // Smooth salon sweep: crown strands arch smoothly outward to their side & drape down (ZERO forward visor bulge!)
        vec3 sideVec = sideFlow * headRight * (0.48 + 0.32 * frontAmt) - headFwd * (0.14 + 0.18 * frontAmt);
        vec3 downVec = -headUp * (0.72 + 0.85 * u);
        vec3 tangentSweep = normalize(sideVec * (1.0 - 0.45 * u) + downVec);
        float rootLift = mix(0.22, 0.08, frontAmt) + 0.22 * nearPart * topAmt;
        vec3 rootArc = normalize(rootN * rootLift + tangentSweep * 0.92);
        vec3 groomDir = normalize(mix(rootArc, tangentSweep, smoothstep(0.0, 0.30, u)));

        // Coherent clump wave/curl offset (shared within each clump so strands form smooth unified locks!)
        float phase = clumpH * 62.8318 + u * (4.8 + 3.5 * uStyle.y);
        float curlAmp = uStyle.y * 0.048 * u * u;
        vec3 curlOff = (headRight * cos(phase) + headFwd * sin(phase)) * curlAmp;

        vec3 restP = rootP + groomDir * (segLen * float(segId)) + curlOff;

        // Initialize cleanly on first frame or after reset
        bool needInit = (length(oldP) < 1e-4) || (length(curP - rootP) > segLen * float(SEGS) * 2.4 + 0.5);
        if (needInit) {{
            P[id] = restP;
            prevP[id] = restP;
            Color[id] = TDIn_Color(0, id);
            LineWidth[id] = mix(uColRoot.w, uColRoot.w * 0.24, u * u);
            return;
        }}

        // Verlet velocity with damping & stability clamp
        float drag = clamp(uPhys.w, 0.01, 0.45);
        vec3 vel = (curP - oldP) * (1.0 - drag);
        float vLen = length(vel);
        if (vLen > 0.22) vel *= (0.22 / vLen);

        // Gravity (world -Y)
        vec3 acc = vec3(0.0, -uPhys.y * 0.0085, 0.0);

        // Organic 3D studio breeze / traveling wind waves (coherent per clump!)
        float tW = uStyle.w * 2.1;
        float windW = uStyle.x * 0.0032 * smoothstep(0.08, 0.95, u);
        vec3 breeze = vec3(
            sin(tW + curP.y * 2.5 + clumpH * 6.28) + 0.45 * cos(tW * 1.7 + curP.z * 3.0),
            0.35 * sin(tW * 1.3 + curP.x * 2.8 + seed * 4.0),
            cos(tW * 0.85 + curP.x * 2.2 + clumpH * 6.28)
        ) * windW;
        acc += breeze;

        // Natural root volume & curl memory spring (strong near root, silky free at tips!)
        float stiff = uPhys.z * pow(1.0 - u, 1.75) * 0.19;
        vec3 nextP = curP + vel + acc;
        nextP = mix(nextP, restP, clamp(stiff, 0.0, 0.65));

        // Subtle coherent curl wave force along length
        nextP += curlOff * (0.045 * uStyle.y);

        prevP[id] = curP;
        P[id] = nextP;
        Color[id] = TDIn_Color(0, id);
        LineWidth[id] = TDIn_LineWidth(0, id);
        return;
    }}

    // =========================================================================
    // PASSES 1..6: Red-Black Parallel Distance Constraints + Live Head/Face/Shoulder Collision
    // =========================================================================
    if (uTDPass >= 1 && uTDPass <= 6) {{
        vec3 p = curP;
        if (segId == 0u) {{
            p = rootP;
        }} else {{
            // Even/odd alternating constraint pairs (zero race conditions!)
            bool oddPass = ((uTDPass & 1) == 1);
            bool pairWithPrev = oddPass ? ((segId & 1u) == 1u) : ((segId & 1u) == 0u);
            uint otherSeg = pairWithPrev ? (segId - 1u) : (segId + 1u);

            if (otherSeg < SEGS) {{
                uint otherId = strandId * SEGS + otherSeg;
                vec3 pOther = (otherSeg == 0u) ? rootP : TDIn_P(0, otherId);
                vec3 diff = p - pOther;
                float dist = length(diff);
                if (dist > 1e-5) {{
                    float err = (dist - segLen) / dist;
                    // Root has infinite mass (full correction on seg 1), interior pairs split 50/50
                    float weight = (otherSeg == 0u) ? 1.0 : 0.5;
                    p -= diff * (err * weight);
                }}
            }}

            // Exact Hardware-Raytraced Real GNM Head/Face/Nose/Ear/Neck/Shoulder Mesh Collision!
            // Runs on passes 2, 4, 6 (pass 6 guarantees zero penetration before final shading & smoothing!)
            if (uTDPass == 2 || uTDPass == 4 || uTDPass == 6) {{
                float skinMargin = mix(0.012, 0.022, u);
                p = collideWithHeadMesh(p, spineTop, spineMid, spineBot, skinMargin);
            }}
        }}

        P[id] = p;
        prevP[id] = oldP;
        Color[id] = TDIn_Color(0, id);
        LineWidth[id] = TDIn_LineWidth(0, id);
        return;
    }}

    // =========================================================================
    // PASS 7 (Final): Realistic Kajiya-Kay Dual-Lobe Anisotropic Hair Shading + Tapered Width
    // =========================================================================
    vec3 p = curP;
    vec3 pA = (segId > 0u) ? TDIn_P(0, id - 1u) : p;
    vec3 pB = (segId + 1u < SEGS) ? TDIn_P(0, id + 1u) : p;
    vec3 T = normalize(pB - pA + vec3(0.0, -0.0001, 0.0));

    vec3 camPos = vec3(0.0, -0.55, 5.95);
    vec3 V = normalize(camPos - p);
    vec3 L1 = normalize(vec3(0.55, 0.75, 0.80));
    vec3 L2 = normalize(vec3(-0.70, 0.35, -0.45));

    // Per-strand organic melanin variation (real hair is a blend of darker & lighter fibers!)
    float fiberVar = 0.76 + 0.48 * fract(seed * 7.13 + clumpH * 3.71);
    vec3 baseCol = mix(uColRoot.rgb, uColTip.rgb, pow(u, 0.85)) * fiberVar;

    // Gentle natural root shading (rich warm chestnut/espresso, NEVER harsh black ink!)
    float rootAO = mix(0.62, 1.0, smoothstep(0.0, 0.30, u));
    // Soft spherical wrap diffuse using outward direction from head center
    vec3 surfN = normalize(p - headCenter + vec3(0.0, 0.001, 0.0));
    float diff1 = clamp(dot(surfN, L1) * 0.55 + 0.45, 0.0, 1.0);
    float diff2 = max(dot(surfN, L2), 0.0);

    // Kajiya-Kay Dual-Lobe Anisotropic Specular (silky horizontal sheen band!)
    vec3 H1 = normalize(L1 + V);
    vec3 T1 = normalize(T + surfN * (-0.08 + 0.05 * seed));
    vec3 T2 = normalize(T + surfN * (0.14 + 0.04 * clumpH));
    float tdH1 = dot(T1, H1);
    float tdH2 = dot(T2, H1);
    float sinTH1 = sqrt(max(0.0, 1.0 - tdH1 * tdH1));
    float sinTH2 = sqrt(max(0.0, 1.0 - tdH2 * tdH2));
    float specPrimary = pow(sinTH1, 48.0) * 0.62 * uColTip.w;
    float specSecondary = pow(sinTH2, 16.0) * 0.36 * uColTip.w;

    // Back-rim catchlight
    float rim = pow(1.0 - max(dot(surfN, V), 0.0), 2.8) * (0.35 + 0.65 * diff2);

    vec3 shaded = baseCol * (0.28 + 0.85 * diff1 + 0.25 * diff2) * rootAO
                + mix(vec3(0.96, 0.97, 1.0), baseCol * 2.0 + vec3(0.32), 0.35) * specPrimary * rootAO
                + (baseCol * 1.8 + vec3(0.10)) * specSecondary * rootAO
                + (baseCol * 1.4 + vec3(0.22, 0.26, 0.32)) * rim * 0.48;

    // Clean full-opacity shaft + smooth Alpha-to-Coverage tip taper (with depthwriting=True -> ZERO bleed-through!)
    float alpha = mix(1.0, 0.32, smoothstep(0.70, 1.0, u));
    float width = max(1.4, mix(uColRoot.w, uColRoot.w * 0.38, pow(u, 1.3)) * (0.88 + 0.24 * seed));

    P[id] = p;
    prevP[id] = oldP;
    Color[id] = vec4(shaded, alpha);
    LineWidth[id] = width;
}}
"""

    null_loop = hair.create("nullPOP", "null_hair_loop")
    _set_pos(null_loop, 1020, 180)
    null_loop.inputConnectors[0].connect(glsl_h)
    fb.par.targetpop = "null_hair_loop"

    # Post-physics GPU Gaussian Spline Smoothing (turns segmented sticks into silky curved hair locks!)
    sm_hair = hair.create("linesmoothPOP", "smooth_hair")
    _set_pos(sm_hair, 1200, 180)
    sm_hair.inputConnectors[0].connect(null_loop)
    sm_hair.par.filtermethod = "point"
    sm_hair.par.filtertype = "gaussian"
    sm_hair.par.filtersize = 2
    sm_hair.par.effect = 0.85
    sm_hair.par.endpointsfixed = True
    sm_hair.par.bypass.expr = "not parent.GnmStudio.par.Enablehair"

    null_hair_out = hair.create("nullPOP", "null_hair_smooth")
    _set_pos(null_hair_out, 1380, 180)
    null_hair_out.inputConnectors[0].connect(sm_hair)

    out_hair = hair.create("outPOP", "out_hair")
    _set_pos(out_hair, 1560, 180)
    out_hair.inputConnectors[0].connect(null_hair_out)

    # Upgrade mat_cerulean with MetaHuman-style dark scalp hair-cap under the hair roots!
    # Eliminates bright blue scalp peeking through fine hair strands at close range.
    stg_cap = studio.op("Render_Stage")
    mc = stg_cap.op("mat_cerulean") if stg_cap else None
    if mc is not None:
        mc.par.vec.sequence.numBlocks = 1
        mc.par.vec0name = "uHairCap"
        mc.par.vec0valuex.expr = "float(parent.GnmStudio.op('GNM_Hair_POP/script_hair_palette')['rr'])"
        mc.par.vec0valuey.expr = "float(parent.GnmStudio.op('GNM_Hair_POP/script_hair_palette')['rg'])"
        mc.par.vec0valuez.expr = "float(parent.GnmStudio.op('GNM_Hair_POP/script_hair_palette')['rb'])"
        mc.par.vec0valuew.expr = "1.0 if parent.GnmStudio.par.Enablehair else 0.0"
        pdat = op(mc.par.pdat.eval())
        if "uHairCap" not in pdat.text:
            pdat.text = pdat.text.replace(
                "out vec4 fragColor;",
                "uniform vec4 uHairCap;\nout vec4 fragColor;"
            ).replace(
                "    } else if (region > 0.14) {\n"
                "        // Scalp region subtle tint\n"
                "        col = mix(vec3(0.18, 0.44, 0.86), vec3(0.10, 0.25, 0.58), clamp((region - 0.14) * 9.0, 0.0, 1.0));\n"
                "    }",
                "    } else if (region > 0.075) {\n"
                "        // Smooth scalp hair-cap shading (MetaHuman-style dark root base when hair is enabled)\n"
                "        float scalpT = smoothstep(0.075, 0.145, region);\n"
                "        vec3 baldCol = mix(vec3(0.18, 0.44, 0.86), vec3(0.10, 0.25, 0.58), smoothstep(0.14, 0.22, region));\n"
                "        vec3 capCol = uHairCap.rgb * 1.15;\n"
                "        col = mix(baldCol, capCol, scalpT * uHairCap.w);\n"
                "        specAmt = mix(specAmt, 0.12, scalpT * uHairCap.w);\n"
                "    }"
            )

    # Also add uHairCap dark scalp transition to mat_hologram so Hologram mode has a clean scalp too!
    mh = stg_cap.op("mat_hologram") if stg_cap else None
    if mh is not None:
        mh.par.vec.sequence.numBlocks = 1
        mh.par.vec0name = "uHairCap"
        mh.par.vec0valuex.expr = "float(parent.GnmStudio.op('GNM_Hair_POP/script_hair_palette')['rr'])"
        mh.par.vec0valuey.expr = "float(parent.GnmStudio.op('GNM_Hair_POP/script_hair_palette')['rg'])"
        mh.par.vec0valuez.expr = "float(parent.GnmStudio.op('GNM_Hair_POP/script_hair_palette')['rb'])"
        mh.par.vec0valuew.expr = "1.0 if parent.GnmStudio.par.Enablehair else 0.0"
        hv = op(mh.par.vdat.eval())
        hp = op(mh.par.pdat.eval())
        if "regionData" not in hv.text:
            hv.text = hv.text.replace(
                "    vec3 camPos;\n} oVert;",
                "    vec3 camPos;\n    vec4 regionData;\n} oVert;"
            ).replace(
                "    gl_Position = TDWorldToProj(worldSpacePos);",
                "    oVert.regionData = TDColor();\n    gl_Position = TDWorldToProj(worldSpacePos);"
            )
        if "uHairCap" not in hp.text:
            hp.text = hp.text.replace(
                "    vec3 camPos;\n} iVert;",
                "    vec3 camPos;\n    vec4 regionData;\n} iVert;"
            ).replace(
                "out vec4 fragColor;",
                "uniform vec4 uHairCap;\nout vec4 fragColor;"
            ).replace(
                "    fragColor = TDOutputSwizzle(vec4(col, 1.0));",
                "    float scalpT = smoothstep(0.085, 0.155, iVert.regionData.r);\n"
                "    col = mix(col, uHairCap.rgb * (0.35 + diff * 0.9), scalpT * uHairCap.w);\n"
                "    fragColor = TDOutputSwizzle(vec4(col, 1.0));"
            )

    # Parameter executeDAT for Hairstyle presets, Haircolor palette cook, and Resethair pulse!
    pexec_h = hair.create("parameterexecuteDAT", "parexec_hair")
    _set_pos(pexec_h, 580, -180)
    pexec_h.par.op = "../.."
    pexec_h.par.pars = "Hairstyle Haircolor Resethair"
    pexec_h.par.builtin = False
    pexec_h.par.valuechange = True
    pexec_h.par.onpulse = True
    pexec_h.text = f"""PRESETS = {HAIR_PRESETS!r}
def onValueChange(par, prev):
    s = par.owner
    if par.name == 'Hairstyle':
        cfg = PRESETS.get(par.eval())
        if cfg:
            for k, v in cfg.items():
                if hasattr(s.par, k):
                    getattr(s.par, k).val = v
            if par.eval() == 'cyber':
                s.par.Haircolor.val = 'cyber'
    elif par.name == 'Haircolor':
        sc = parent.GnmHair.op('script_hair_palette')
        if sc:
            sc.cook(force=True)
    return

def onPulse(par):
    if par.name == 'Resethair':
        fb = parent.GnmHair.op('feedback_hair')
        if fb:
            fb.par.initializepulse.pulse()
            fb.par.startpulse.pulse()
            fb.par.play = True
    return
"""

    # --- 3. Wire GNM_Hair_POP into Render_Stage (geo_hair + mat_hair) ---
    stg = studio.op("Render_Stage")
    in_r_hair = stg.op("in_hair")
    if in_r_hair is None:
        in_r_hair = stg.create("inPOP", "in_hair")
        _set_pos(in_r_hair, 0, -700)

    mat_h = stg.op("mat_hair")
    if mat_h is not None:
        mat_h.destroy()
    mat_h = stg.create("lineMAT", "mat_hair")
    _set_pos(mat_h, 220, -680)
    mat_h.par.widthnear = 1.45
    mat_h.par.widthfar = 0.85
    mat_h.par.linewidthatt = "LineWidth"
    mat_h.par.linejointtype = "round"
    mat_h.par.linestartcaptype = "round"
    mat_h.par.lineendcaptype = "round"
    mat_h.par.linenearcolorr = 1.0
    mat_h.par.linenearcolorg = 1.0
    mat_h.par.linenearcolorb = 1.0
    mat_h.par.linenearalpha = 1.0
    mat_h.par.pointcoloratt = "Color"
    mat_h.par.drawpoints = False
    # True front-to-back depth occlusion via hardware 8x MSAA Alpha-to-Coverage (ZERO back-hair bleed-through!)
    mat_h.par.blending = False
    mat_h.par.depthtest = True
    mat_h.par.depthwriting = True

    # Dome-compatible Phong hair MAT (auto-selected when render_main uses Fish-Eye 180 / Dual Paraboloid!)
    mat_h_dome = stg.op("mat_hair_dome")
    if mat_h_dome is not None:
        mat_h_dome.destroy()
    mat_h_dome = stg.create("phongMAT", "mat_hair_dome")
    _set_pos(mat_h_dome, 340, -680)
    mat_h_dome.par.applypointcolor = True
    mat_h_dome.par.ambdiff = True
    mat_h_dome.par.diffr = 1.0
    mat_h_dome.par.diffg = 1.0
    mat_h_dome.par.diffb = 1.0
    mat_h_dome.par.blending = False
    mat_h_dome.par.depthtest = True
    mat_h_dome.par.depthwriting = True

    geo_h = stg.op("geo_hair")
    if geo_h is not None:
        geo_h.destroy()
    geo_h = stg.create("geometryCOMP", "geo_hair")
    _set_pos(geo_h, 480, -680)
    for c in list(geo_h.children):
        c.destroy()
    gh_in = geo_h.create("inPOP", "in_h")
    _set_pos(gh_in, 0, 0)
    gh_null = geo_h.create("nullPOP", "null_hair_render")
    _set_pos(gh_null, 200, 0)
    gh_null.inputConnectors[0].connect(gh_in)
    gh_null.display = True
    gh_null.render = True
    geo_h.inputConnectors[0].connect(in_r_hair)
    geo_h.par.material.expr = "'mat_hair_dome' if (op('render_main').par.rendermode.eval() in ('fisheye180', 'dualparaboloid', 'cubemap', 'cubemapods') or parent.GnmStudio.par.Rendermode.eval() != 'render2d') else 'mat_hair'"
    geo_h.par.render.expr = "parent.GnmStudio.par.Enablehair"

    ren = stg.op("render_main")
    ren.par.antialias = "aa8"
    ren.par.transparency = "alphatocoverage"
    if "geo_hair" not in str(ren.par.geometry.val):
        ren.par.geometry = str(ren.par.geometry.val).strip() + " geo_hair"

    # Connect GNM_POP_Deformer/out_mesh -> GNM_Hair_POP/in_mesh -> Render_Stage/in_hair
    defm = studio.op("GNM_POP_Deformer")
    _wire_port(defm, "out_mesh", hair, "in_mesh")
    _wire_port(hair, "out_hair", stg, "in_hair")

    # Frame camera comfortably for full hair volume
    cam = stg.op("cam_main")
    if cam:
        cam.par.ty = -0.32
        cam.par.tz = 6.35

    # Initialize feedbackPOP so hair settles immediately!
    fb.par.initializepulse.pulse()
    fb.par.startpulse.pulse()
    fb.par.play = True

    print(f"INSTALLED GNM_Hair_POP ({NUM_STRANDS} strands x {SEGMENTS} segs = {NUM_STRANDS*SEGMENTS} GPU physics verts)!")


install_gnm_hair()
