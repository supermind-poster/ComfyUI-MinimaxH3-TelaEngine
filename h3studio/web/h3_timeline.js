// H3 Timeline: standalone timeline editor for H3StudioTimeline.
// No imports from the old Director/Podcast widgets or old project status JS.
// State JSON is stored in the hidden `timeline_data` widget.

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const FPS = 24;
const RULER_H = 22;
const PROMPT_H = 64;
const INSERT_H = 14;
const LABEL_H = 14;
const VROW_H = 42;
const AROW_H = 42;
const GAP = 4;
const EDGE = 10;
const MAX_REFS = 9;
const PALETTE = ["#e05c5c", "#e0a54e", "#5cb85c", "#4e9ae0", "#a06ce0",
                 "#e06ca8", "#3fc0b0", "#c0b03f"];

let uidN = 0;
function uid(prefix = "u") {
    uidN += 1;
    return prefix + Date.now().toString(36).slice(-4) + uidN + Math.random().toString(36).slice(2, 5);
}
function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
function asBool(v) {
    if (typeof v === "boolean") return v;
    if (typeof v === "number") return v !== 0;
    return ["1", "true", "yes", "on"].includes(String(v || "").trim().toLowerCase());
}
function int(v, d = 0) {
    const n = Math.round(Number(v));
    return Number.isFinite(n) ? n : d;
}
function fmtTime(sec) {
    const s = Math.max(0, Number(sec) || 0);
    const m = Math.floor(s / 60);
    const r = s - m * 60;
    return String(m).padStart(2, "0") + ":" + r.toFixed(1).padStart(4, "0");
}
function fmtSec(frames) { return (Math.max(0, Number(frames) || 0) / FPS).toFixed(2) + "s"; }
function fmtFramesSec(frames) {
    const n = Math.max(0, Math.round(Number(frames) || 0));
    return n + "f = " + (n / FPS).toFixed(2) + "s";
}
function parseCrop(v) {
    if (!Array.isArray(v) || v.length < 4) return null;
    const n = v.slice(0, 4).map(Number);
    if (n.some((x) => !Number.isFinite(x))) return null;
    const x0 = clamp(Math.min(n[0], n[2]), 0, 1), x1 = clamp(Math.max(n[0], n[2]), 0, 1);
    const y0 = clamp(Math.min(n[1], n[3]), 0, 1), y1 = clamp(Math.max(n[1], n[3]), 0, 1);
    if (x1 - x0 < 0.005 || y1 - y0 < 0.005) return null;
    return [x0, y0, x1, y1];
}
function cropFromStrokes(v) {
    if (!Array.isArray(v)) return null;
    let x0 = 1, y0 = 1, x1 = 0, y1 = 0, any = false;
    for (const st of v) {
        if (!Array.isArray(st) || st.length < 5) continue;
        const n = st.slice(0, 5).map(Number);
        if (n.some((x) => !Number.isFinite(x))) continue;
        const r = clamp(n[4], 0.002, 0.5);
        x0 = Math.min(x0, Math.min(n[0], n[2]) - r);
        y0 = Math.min(y0, Math.min(n[1], n[3]) - r);
        x1 = Math.max(x1, Math.max(n[0], n[2]) + r);
        y1 = Math.max(y1, Math.max(n[1], n[3]) + r);
        any = true;
    }
    return any ? parseCrop([x0, y0, x1, y1]) : null;
}

function baseNameNoExt(path) {
    const base = String(path || "").split(/[\\/]/).pop() || "";
    return base.replace(/\.[^.]+$/, "");
}
function cleanPath(v) {
    let s = String(v ?? "").trim();
    while (s.length >= 2 && (s[0] === '"' || s[0] === "'") && s[s.length - 1] === s[0]) {
        s = s.slice(1, -1).trim();
    }
    return s;
}
// MiniMax H3 clip-length grid: raw clip lengths are 17k+5 frames (5, 22, 39, ...).
const H3_FRAME_STEP = 17;
const H3_FRAME_BASE = 5;
function snapH3Length(n) {
    let v = Math.max(1, Math.round(Number(n) || 0));
    if (v <= H3_FRAME_BASE) return H3_FRAME_BASE;
    const lo = H3_FRAME_BASE + Math.max(0, Math.floor((v - H3_FRAME_BASE) / H3_FRAME_STEP)) * H3_FRAME_STEP;
    const hi = lo + H3_FRAME_STEP;
    return (v - lo) * 2 < H3_FRAME_STEP ? lo : hi;
}
function snapH3LengthWithin(desired, minLen, maxLen, includeMax = false) {
    const lo = Math.max(1, Math.round(Number(minLen) || 1));
    const hi = Math.max(lo, Math.round(Number(maxLen) || lo));
    const want = clamp(Math.round(Number(desired) || lo), lo, hi);
    const opts = [];
    let base = H3_FRAME_BASE + Math.max(0, Math.floor((lo - H3_FRAME_BASE) / H3_FRAME_STEP)) * H3_FRAME_STEP;
    while (base <= hi) {
        if (base >= lo && base <= hi) opts.push(base);
        if (base > hi + H3_FRAME_STEP) break;
        base += H3_FRAME_STEP;
    }
    if (includeMax && !opts.includes(hi)) opts.push(hi);
    if (!opts.length) return want;
    let best = opts[0], bd = Infinity;
    for (const v of opts) {
        const d = Math.abs(v - want);
        if (d < bd) { bd = d; best = v; }
    }
    return best;
}
function fitH3Len(desired, maxLen, includeMax = false) {
    const hi = Math.max(1, Math.round(Number(maxLen) || 1));
    if (hi < H3_FRAME_BASE) return hi;
    const want = clamp(Math.round(Number(desired) || H3_FRAME_BASE), H3_FRAME_BASE, hi);
    return snapH3LengthWithin(want, H3_FRAME_BASE, hi, includeMax);
}
function defaultClipFrames() { return snapH3Length(5 * FPS); }
const EXTEND_BLOCK = 51; // 39f pinned head + 51k shared AV grid new content
function defaultExtendFrames() {
    return Math.max(EXTEND_BLOCK, Math.round(5 * FPS / EXTEND_BLOCK) * EXTEND_BLOCK);
}
function snapExtendLength(n) {
    return Math.max(EXTEND_BLOCK, Math.round((Number(n) || 0) / EXTEND_BLOCK) * EXTEND_BLOCK);
}
function clipLenOnGrid(isExtend, len) {
    const n = Math.round(Number(len) || 0);
    return isExtend ? (n >= EXTEND_BLOCK && n % EXTEND_BLOCK === 0)
        : (n >= H3_FRAME_BASE && (n - H3_FRAME_BASE) % H3_FRAME_STEP === 0);
}
const TAKE_CONTENT_OVERLAP = 13; // matches extend.OVERLAP (soft-hold transition)

// ---- non-destructive take cuts (mirror take_cuts.py / take_edl.py) --------
function _takeGenLength(clip) {
    if (!clip || typeof clip !== "object") return 0;
    let gl = clip.gen_length;
    if (gl == null) gl = clip.length;
    if (gl == null) gl = int(clip.end, 0) - int(clip.start, 0);
    const n = Number(gl);
    return Number.isFinite(n) ? Math.max(0, Math.round(n)) : 0;
}
function takePartsList(clip) {
    return (clip && clip.take_parts != null) ? clip.take_parts : null;
}
function normTakeParts(parts, genLength) {
    if (parts == null) return null;
    const gl = Math.max(0, int(genLength, 0));
    const out = [];
    const seen = new Set();
    const arr = Array.isArray(parts) ? parts : [];
    for (let i = 0; i < arr.length; i++) {
        const p = arr[i];
        if (!p || typeof p !== "object") continue;
        const pid = String(p.id || ("pt_" + (i + 1)));
        if (seen.has(pid)) continue;
        let start = int(p.start, 0), end = int(p.end, 0);
        start = clamp(start, 0, gl);
        end = clamp(end, 0, gl);
        if (end <= start) continue;
        seen.add(pid);
        out.push({ id: pid, start, end });
    }
    out.sort((a, b) => (a.start - b.start) || (a.end - b.end) || a.id.localeCompare(b.id));
    return out;
}
function canonicalTakeParts(parts, genLength) {
    const norm = normTakeParts(parts, genLength);
    if (norm && norm.length === 1 && norm[0].start === 0 &&
        norm[0].end === int(genLength, 0)) return null;
    return norm;
}
function takePlayedLength(clip) {
    const gl = _takeGenLength(clip);
    if (!clip || clip.take_parts == null) return gl;
    const norm = normTakeParts(clip.take_parts, gl) || [];
    return norm.reduce((n, p) => n + (p.end - p.start), 0);
}
function takeAnchorEnd(clip) {
    const gl = _takeGenLength(clip);
    if (!clip || clip.take_parts == null) return gl > 0 ? gl : null;
    const norm = normTakeParts(clip.take_parts, gl) || [];
    if (!norm.length) return null;
    return Math.max(...norm.map((p) => p.end));
}
function takeContentOffset(kind) {
    return String(kind) === "extend" ? TAKE_CONTENT_OVERLAP : 0;
}
function takeLegalCutFrame(frame, join, genLength) {
    const ext = String(join || "cut").toLowerCase() === "extend";
    const base = ext ? 0 : H3_FRAME_BASE;
    const step = H3_FRAME_STEP;
    const gl = Math.max(0, int(genLength, 0));
    const f = Number(frame) || 0;
    if (gl < base) return gl;
    const maxK = Math.floor((gl - base) / step);
    let k = Math.floor((f - base) / step + 0.5);
    k = Math.max(0, Math.min(maxK, k));
    return base + k * step;
}
function snapTakeCut(frame, join, genLength, enabled) {
    const gl = Math.max(0, int(genLength, 0));
    if (enabled) return takeLegalCutFrame(frame, join, gl);
    const f = Math.round(Number(frame) || 0);
    return clamp(f, 0, gl);
}
function takeTransitionOk(parentClip, childAnchor) {
    if (childAnchor == null) return false;
    const gl = _takeGenLength(parentClip);
    let end, start;
    if (!parentClip || parentClip.take_parts == null) {
        end = gl; start = 0;
    } else {
        const norm = normTakeParts(parentClip.take_parts, gl) || [];
        if (!norm.length) return false;
        let last = norm[0];
        for (const p of norm) if (p.end > last.end) last = p;
        end = last.end; start = last.start;
    }
    return end === int(childAnchor, 0) && (end - start) >= TAKE_CONTENT_OVERLAP;
}
function takeOutputToContent(clip, localOut) {
    const gl = _takeGenLength(clip);
    if (clip.take_parts == null) {
        if (localOut < 0 || localOut >= gl) return null;
        return { part: { id: "full", start: 0, end: gl }, content: Math.round(localOut), offset: Math.round(localOut) };
    }
    const parts = normTakeParts(clip.take_parts, gl) || [];
    let acc = 0;
    for (const part of parts) {
        const len = part.end - part.start;
        if (localOut < acc + len) {
            const local = Math.round(localOut - acc);
            return { part, content: part.start + local, offset: local };
        }
        acc += len;
    }
    return null;
}
function buildTakeEdl(st, manifestTakes) {
    const prompts = (st && Array.isArray(st.prompts)) ? st.prompts : [];
    const takes = {};
    for (const t of (Array.isArray(manifestTakes) ? manifestTakes : [])) {
        if (!t || typeof t !== "object") continue;
        const pid = String(t.prompt_id || "");
        if (pid) takes[pid] = t;
    }
    const anyCuts = prompts.some((c) => c && Object.prototype.hasOwnProperty.call(c, "take_parts") && c.take_parts != null);
    const out = [];
    if (!anyCuts) {
        let pos = 0;
        for (const clip of prompts) {
            const played = takePlayedLength(clip);
            if (played <= 0) continue;
            const take = takes[String(clip.id || "")] || {};
            const off = take.content_offset != null && Number.isFinite(Number(take.content_offset))
                ? Math.max(0, int(take.content_offset, 0))
                : takeContentOffset(String(clip.join || "cut").toLowerCase() === "extend" ? "extend" : "cut");
            out.push({
                video: take.video, url: take.url, prompt_id: String(clip.id || ""),
                part_id: "full", kind: "content",
                source_enter: off, source_exit: off + played,
                out_start: pos, out_length: played, out_end: pos + played,
                plain: true, transition: false,
                local_start: 0, local_end: played,
            });
            pos += played;
        }
        return out;
    }
    const clipData = [];
    for (const clip of prompts) {
        const gl = _takeGenLength(clip);
        let parts = normTakeParts(clip.take_parts, gl);
        if (parts == null) parts = [{ id: "full", start: 0, end: gl }];
        const take = takes[String(clip.id || "")] || {};
        const off = take.content_offset != null && Number.isFinite(Number(take.content_offset))
            ? Math.max(0, int(take.content_offset, 0))
            : takeContentOffset(String(clip.join || "cut").toLowerCase() === "extend" ? "extend" : "cut");
        const video = take.video, url = take.url;
        const segs = [];
        for (const part of parts) {
            const s = int(part.start, 0), e = int(part.end, 0);
            const length = e - s;
            if (length <= 0) continue;
            segs.push({
                video, url, prompt_id: String(clip.id || ""),
                part_id: part.id, kind: "content",
                source_enter: off + s, source_exit: off + e,
                out_start: 0, out_length: length, out_end: 0,
                plain: false, transition: false,
                local_start: s, local_end: e,
            });
        }
        clipData.push({ clip, take, parts, segs, offset: off });
    }
    for (let i = 1; i < clipData.length; i++) {
        const child = clipData[i], parent = clipData[i - 1];
        const clip = child.clip;
        const effectiveExtend = String(clip.join || "cut") === "extend" ||
            String(child.take.chain_kind || "") === "extend";
        if (!effectiveExtend) continue;
        if (!child.parts.length || !child.segs.length || !parent.segs.length) continue;
        const firstPart = child.parts[0];
        if (int(firstPart.start, 0) !== 0) continue;
        const anchor = child.take.recorded_anchor;
        if (anchor == null) continue;
        if (!takeTransitionOk(parent.clip, anchor)) continue;
        let overlap = child.take.content_offset != null ? int(child.take.content_offset, 0) : TAKE_CONTENT_OVERLAP;
        if (!(overlap > 0)) overlap = TAKE_CONTENT_OVERLAP;
        const last = parent.segs[parent.segs.length - 1];
        if (int(last.out_length, 0) < overlap) continue;
        last.source_exit = int(last.source_exit, 0) - overlap;
        last.out_length = int(last.out_length, 0) - overlap;
        if (last.out_length <= 0) parent.segs.pop();
        const first = child.segs[0];
        first.source_enter = 0;
        first.out_length = int(first.out_length, 0) + overlap;
        first.transition = true;
        first.kind = "content_transition";
    }
    let pos = 0;
    for (const cd of clipData) {
        for (const seg of cd.segs) {
            if (int(seg.out_length, 0) <= 0) continue;
            seg.out_start = pos;
            seg.out_end = pos + int(seg.out_length, 0);
            pos = seg.out_end;
            out.push(seg);
        }
    }
    return out;
}
let lastNormRepairNotes = [];
function normClipRefs(list) {
    const out = [];
    for (const r of (Array.isArray(list) ? list : [])) {
        let path = "", label = "", id = "";
        if (typeof r === "string") path = cleanPath(r);
        else if (r && typeof r === "object") {
            path = cleanPath(r.path || r.image);
            label = String(r.label || r.name || "").trim();
            id = String(r.id || "");
        }
        if (!path) continue;
        out.push({ id: id || uid("cr"), label: label || baseNameNoExt(path) || "Picture", path });
    }
    return out;
}
function normClipRefmods(list) {
    const out = [];
    for (const r of (Array.isArray(list) ? list : [])) {
        const rr = (typeof r === "string") ? { file: r } : r;
        if (!rr || typeof rr !== "object") continue;
        let file = String(rr.file || rr.name || "").replace(/\\/g, "/").trim();
        if (!file) continue;
        if (file.endsWith(".safetensors")) file = file.slice(0, -12);
        const rawKind = String(rr.kind || "").toLowerCase();
        const kind = ["image", "video", "audio"].includes(rawKind) ? rawKind : "video";
        const wn = Number(rr.weight ?? rr.strength ?? 1.0);
        const weight = Number.isFinite(wn) ? clamp(wn, 0, 10) : 1.0;
        const label = String(rr.label || rr.meta_name || file.split("#")[0].split("/").pop() || "RefMod").trim() || "RefMod";
        out.push({
            id: String(rr.id || uid("rm")),
            file, label, kind,
            concept: String(rr.concept || rr.concept_type || ""),
            subject: String(rr.subject || rr.subject_name || ""),
            weight,
        });
    }
    return out;
}
function globalRefEntries(st) {
    // Mirrors timeline_model.build_reference_pictures ordering:
    // scene (Picture 1) -> speaker crops/images -> extra refs, capped at 9.
    const state = st || {};
    const out = [];
    const sceneP = String(state.scene || "").trim();
    if (sceneP) out.push({ label: "Scene", sub: sceneP.split(/[\\/]/).pop(), path: sceneP, color: "#8fb8e8" });
    for (const sp of state.speakers || []) {
        const hasMedia = !!(sp.image || sp.crop);
        if (sceneP ? hasMedia : sp.image) {
            out.push({
                label: sp.name,
                sub: sp.image ? "uploaded image" : "scene crop",
                path: sp.image || sceneP, color: sp.color,
            });
        }
    }
    for (const r of state.refs || []) {
        if ((r.path || "").trim()) out.push({ label: r.label || "Ref", sub: "extra reference", path: r.path, color: "#b0b8c6" });
    }
    return out;
}
function normClipVideos(list) {
    const out = [];
    for (const r of (Array.isArray(list) ? list : [])) {
        let path = "", label = "", id = "", audio = "", seconds = 8, max_short = 384;
        if (typeof r === "string") path = cleanPath(r);
        else if (r && typeof r === "object") {
            path = cleanPath(r.path || r.video);
            label = String(r.label || r.name || "").trim();
            id = String(r.id || "");
            audio = cleanPath(r.audio || r.soundtrack);
            const sec = Number(r.seconds ?? r.duration ?? 8);
            seconds = Number.isFinite(sec) ? clamp(sec, 0.2, 15) : 8;
            const ms = Number(r.max_short ?? r.resolution ?? 384);
            max_short = Number.isFinite(ms) ? clamp(Math.round(ms), 0, 4096) : 384;
        }
        if (!path) continue;
        out.push({ id: id || uid("cv"), label: label || baseNameNoExt(path) || "Video", path, audio, seconds, max_short });
        if (out.length >= 3) break;
    }
    return out;
}
function normClipAudios(list) {
    const out = [];
    for (const r of (Array.isArray(list) ? list : [])) {
        let path = "", label = "", id = "";
        if (typeof r === "string") path = cleanPath(r);
        else if (r && typeof r === "object") {
            path = cleanPath(r.path || r.audio);
            label = String(r.label || r.name || "").trim();
            id = String(r.id || "");
        }
        if (!path) continue;
        out.push({ id: id || uid("ca"), label: label || baseNameNoExt(path) || "Audio", path });
        if (out.length >= 3) break;
    }
    return out;
}
function promptMediaTags(refs, videos, audios, videoOffset = 0) {
    // H3 media order: pictures -> videos (soundtrack <Audio j> before its
    // <Video k>) -> standalone audios. RefMods continue these counters.
    // In IC Video "as reference" role the shared IC Video slice is always
    // <Video 1>, so clip-owned videos start at <Video 2>.
    let a = 0;
    const pics = (refs || []).map((_, i) => `<Picture ${i + 1}>`);
    const videoTags = [], videoAudioTags = [];
    (videos || []).forEach((v, i) => {
        videoAudioTags.push(v && v.audio ? `<Audio ${++a}>` : "");
        videoTags.push(`<Video ${videoOffset + i + 1}>`);
    });
    const audioTags = (audios || []).map(() => `<Audio ${++a}>`);
    return {
        pictures: pics, videos: videoTags, videoAudios: videoAudioTags, audios: audioTags,
        videoOffset: videoOffset,
        counts: { pictures: (refs || []).length,
                  videos: (videos || []).length + videoOffset, audios: a },
    };
}
function refmodKind(m) {
    const k = String((m && m.kind) || "").toLowerCase();
    return ["image", "video", "audio"].includes(k) ? k : "video";
}
function refmodCopies(weight) {
    const w = Number(weight);
    if (!Number.isFinite(w) || w <= 0) return 0;
    const clamped = Math.min(10, w);
    const whole = Math.floor(clamped + 1e-9);
    const rem = clamped - whole;
    return Math.max(1, Math.min(10, whole + (rem > 1e-6 ? 1 : 0)));
}
function refmodTagsFor(pictureCount, refmods, videoCount = 0, audioCount = 0) {
    // Same per-kind numbering H3 assigns: prompt media first, then active
    // RefMods in order (<Picture N>, <Video N>, <Audio N>).
    const counters = { image: Math.max(0, int(pictureCount, 0)),
                       video: Math.max(0, int(videoCount, 0)),
                       audio: Math.max(0, int(audioCount, 0)) };
    const names = { image: "Picture", video: "Video", audio: "Audio" };
    const out = [];
    for (const m of (Array.isArray(refmods) ? refmods : [])) {
        if (!m || typeof m !== "object") { out.push(""); continue; }
        const kind = refmodKind(m);
        const copies = refmodCopies(m.weight);
        if (copies <= 0) { out.push(""); continue; }
        counters[kind] += 1;
        out.push("<" + names[kind] + " " + counters[kind] + ">");
        counters[kind] += copies - 1;
    }
    return out;
}

function controlFlagsFrom(rawCtrl) {
    const raw = (rawCtrl && typeof rawCtrl === "object" && !Array.isArray(rawCtrl)) ? rawCtrl : {};
    if ("in_ref" in raw || "in_latent" in raw || "in_controlnet" in raw) {
        return {
            in_ref: asBool(raw.in_ref),
            in_latent: asBool(raw.in_latent),
            in_controlnet: asBool(raw.in_controlnet),
        };
    }
    const role = String(raw.ic_role || "").trim().toLowerCase();
    if (["controlnet", "control_only", "control"].includes(role))
        return { in_ref: false, in_latent: false, in_controlnet: true };
    if (["reference", "reference_only", "ref"].includes(role))
        return { in_ref: true, in_latent: false, in_controlnet: false };
    return { in_ref: false, in_latent: true, in_controlnet: true };
}

function normState(raw) {
    let st = raw;
    if (typeof st === "string") {
        try { st = JSON.parse(st); } catch (e) { st = {}; }
    }
    if (!st || typeof st !== "object" || Array.isArray(st)) st = {};
    const speakers = [];
    for (const s of (Array.isArray(st.speakers) ? st.speakers : [])) {
        if (!s || typeof s !== "object") continue;
        const i = speakers.length;
        speakers.push({
            id: String(s.id || uid("sp")),
            name: String(s.name || ("Speaker " + (i + 1))),
            color: String(s.color || PALETTE[i % PALETTE.length]),
            voice: cleanPath(s.voice),
            image: cleanPath(s.image),
            description: String(s.description || ""),
            crop: parseCrop(s.crop) || cropFromStrokes(s.mask),
        });
    }
    const refs = [];
    const rawRefs = Array.isArray(st.refs) ? st.refs : (Array.isArray(st.pictures) ? st.pictures : []);
    for (const r of rawRefs) {
        if (typeof r === "string" && cleanPath(r)) refs.push({ id: uid("rf"), label: cleanPath(r).split(/[\\/]/).pop(), path: cleanPath(r) });
        else if (r && typeof r === "object" && cleanPath(r.path)) {
            refs.push({ id: String(r.id || uid("rf")), label: String(r.label || "Ref"), path: cleanPath(r.path) });
        }
    }
    const ic_video = [];
    for (const c of (Array.isArray(st.ic_video) ? st.ic_video : [])) {
        if (!c || typeof c !== "object") continue;
        const kind = String(c.kind || "video").toLowerCase() === "image" ? "image" : "video";
        const start = Math.max(0, int(c.start, 0));
        const end = kind === "image" ? null : int(c.end, start + 120);
        ic_video.push({
            id: String(c.id || uid("icv")),
            label: String(c.label || (kind === "image" ? "IC Image" : "IC Video")),
            kind, source: cleanPath(c.source), start,
            end: (kind === "image" || end <= start) ? null : end,
            source_in: Math.max(0, int(c.source_in, 0)),
            max_short: clamp(int(c.max_short, 0), 0, 4096),
        });
    }
    ic_video.sort((a, b) => a.start - b.start);
    {
        let prevEnd = 0;
        const kept = [];
        for (const c of ic_video) {
            if (c.end == null) { kept.push(c); break; }
            if (c.start < prevEnd) {
                const len = c.end - c.start;
                c.start = prevEnd;
                c.end = c.start + len;
            }
            kept.push(c);
            prevEnd = Math.max(prevEnd, c.end);
        }
        ic_video.length = 0;
        ic_video.push(...kept);
    }
    const tracks = [];
    for (const tr of (Array.isArray(st.ic_audio_tracks) ? st.ic_audio_tracks : [])) {
        if (!tr || typeof tr !== "object") continue;
        const clips = [];
        for (const c of (Array.isArray(tr.clips) ? tr.clips : [])) {
            if (!c || typeof c !== "object") continue;
            const start = Math.max(0, int(c.start, 0));
            const end = int(c.end, start + 120);
            if (end <= start) continue;
            clips.push({
                id: String(c.id || uid("ac")),
                label: String(c.label || "audio"),
                audio: cleanPath(c.audio), start, end,
                source_in: Math.max(0, int(c.source_in, 0)),
                volume: clamp(Number(c.volume ?? 1), 0, 4),
            });
        }
        clips.sort((a, b) => a.start - b.start);
        // Same-track audio clips cannot overlap; repair legacy data by
        // shifting the later clip right with its duration preserved.
        {
            let prevEnd = 0;
            for (const c of clips) {
                if (c.start < prevEnd) {
                    const len = c.end - c.start;
                    c.start = prevEnd;
                    c.end = c.start + len;
                }
                prevEnd = Math.max(prevEnd, c.end);
            }
        }
        tracks.push({ id: String(tr.id || uid("at")), name: String(tr.name || ("Audio " + (tracks.length + 1))), clips });
    }
    const prompts = [];
    for (const p of (Array.isArray(st.prompts) ? st.prompts : [])) {
        if (!p || typeof p !== "object") continue;
        const hasTakeParts = Object.prototype.hasOwnProperty.call(p, "take_parts");
        const hasGenLen = Object.prototype.hasOwnProperty.call(p, "gen_length");
        const hasCutFields = hasTakeParts || hasGenLen;
        let start = Math.max(0, int(p.start, 0));
        let end = int(p.end, start + (hasCutFields ? 0 : 120));
        const rawLen = Math.max(0, end - start);
        let genLen;
        if (p.gen_length != null) {
            const n = Number(p.gen_length);
            genLen = Number.isFinite(n) ? Math.max(0, Math.round(n)) : rawLen;
        } else {
            genLen = rawLen;
        }
        let parts = (hasTakeParts || hasCutFields)
            ? canonicalTakeParts(hasTakeParts ? p.take_parts : null, genLen)
            : null;
        if (!hasCutFields) {
            if (end <= start) continue;
            genLen = rawLen;
            parts = null;
        } else {
            if (genLen <= 0) continue;
            end = start + takePlayedLength({ gen_length: genLen, take_parts: parts });
        }
        if (parts === undefined) parts = null;
        const rawJoin = String(p.join || "cut").trim().toLowerCase();
        const join = rawJoin === "extend" ? "extend" : "cut";
        const prepend = asBool(p.prepend) || rawJoin === "prepend";
        const rawMode = String(p.mode || p.prompt_mode || "normal").trim().toLowerCase();
        const segMode = ["talking_heads", "talking heads", "talking-heads",
            "avatar", "avatar/podcast", "podcast"].includes(rawMode) ? "talking_heads" : "normal";
        prompts.push({
            id: String(p.id || uid("pr")),
            label: String(p.label || ("Prompt " + (prompts.length + 1))),
            start, end, gen_length: genLen, take_parts: parts, join, prepend,
            length_locked: asBool(p.length_locked),
            edit_locked: asBool(p.edit_locked ?? p.locked),
            prompt_view: (String(p.prompt_view || "") === "raw" || String(p.prompt_view || "") === "sections")
                ? String(p.prompt_view) : "",
            prompt: String(p.prompt || ""),
            mode: segMode,
            refs: normClipRefs(p.refs),
            videos: normClipVideos(p.videos),
            audios: normClipAudios(p.audios),
            refmods: normClipRefmods(p.refmods),
        });
    }
    prompts.sort((a, b) => (a.start - b.start) || (a.end - b.end));
    // Tile prompt clips by their played length (sum of active take parts).
    let pos = 0;
    for (let i = 0; i < prompts.length; i++) {
        const p = prompts[i];
        p.start = pos;
        if (i === 0) p.join = "cut";
        p.end = p.start + takePlayedLength(p);
        pos = p.end;
    }
    lastNormRepairNotes = [];
    repairExtendGeometry(prompts, lastNormRepairNotes);
    // Prompt clips tile from 0; IC Video/Audio anchors may run past the
    // prompt track, so the editable timeline duration includes them too
    // (syncDuration below applies the same max during editing).
    let duration = 0;
    for (const p of prompts) duration = Math.max(duration, Number(p.end) || 0);
    for (const c of ic_video) if (c.end != null) duration = Math.max(duration, c.end);
    for (const tr of tracks) for (const c of tr.clips) duration = Math.max(duration, c.end);
    const rawRun = (st.run && typeof st.run === "object") ? st.run : {};
    const runMode = ["all", "selected", "regenerate"].includes(String(rawRun.mode)) ? String(rawRun.mode) : "all";
    const run = {
        mode: runMode,
        ids: Array.isArray(rawRun.ids) ? rawRun.ids.map(String) : [],
        nonce: String(rawRun.nonce || ""),
    };
    const rawUps = (st.upscale && typeof st.upscale === "object") ? st.upscale : {};
    const upModeRaw = String(rawUps.mode || "").trim().toLowerCase();
    const upscale = {
        mode: ["2k", "2k_ic", "2k_addguide"].includes(upModeRaw) ? upModeRaw : "",
        nonce: String(rawUps.nonce || ""),
    };
    const rawCtrl = (st.controlnet && typeof st.controlnet === "object" && !Array.isArray(st.controlnet)) ? st.controlnet : {};
    const ctrlNum = (v, d, lo, hi) => {
        const n = Number(v);
        return Number.isFinite(n) ? clamp(n, lo, hi) : d;
    };
    const rawCtrlMode = String(rawCtrl.mode || "").trim().toLowerCase();
    const ctrlMode = ["hed", "canny", "raw"].includes(rawCtrlMode) ? rawCtrlMode : "hed";
    const ctrlFlags = controlFlagsFrom(rawCtrl);
    const controlnet = {
        strength: ctrlNum(rawCtrl.strength, 1.0, 0.0, 10.0),
        start_percent: ctrlNum(rawCtrl.start_percent ?? rawCtrl.start, 0.0, 0.0, 1.0),
        end_percent: ctrlNum(rawCtrl.end_percent ?? rawCtrl.end, 1.0, 0.0, 1.0),
        mode: ctrlMode,
        in_ref: ctrlFlags.in_ref,
        in_latent: ctrlFlags.in_latent,
        in_controlnet: ctrlFlags.in_controlnet,
        anchor_audio: asBool(rawCtrl.anchor_audio),
    };
    return {
        version: 1, fps: FPS, duration_frames: duration,
        ic_video_off: asBool(st.ic_video_off),
        audio_muted: asBool(st.audio_muted),
        controlnet,
        global_prompt: String(st.global_prompt || ""),
        audio_mode: String(st.audio_mode || "exact") === "resample" ? "resample" : "exact",
        scene: cleanPath(st.scene), speakers, refs, ic_video,
        ic_audio_tracks: tracks, prompts, run, upscale,
    };
}
function syncDuration(st) {
    let m = 0;
    for (const p of st.prompts) m = Math.max(m, p.end);
    // IC Video / IC Audio anchors may extend past the last prompt; dragging
    // them further right grows the editable timeline instead of being
    // clamped to the prompt track.
    for (const c of st.ic_video) if (c.end != null) m = Math.max(m, c.end);
    for (const tr of st.ic_audio_tracks) for (const c of tr.clips) m = Math.max(m, c.end);
    st.duration_frames = m;
}

// H3 extend chains pin the previous take's tail onto the next latent window.
// Every extend clip must have a content length divisible by 51 frames
// (39f pinned + 51k shared audio/video grid); root/cut clips must sit on the
// H3 17k+5 grid. Repair loaded/edited timelines while snapping every extend
// boundary to that grid (nearest boundaries; subsequent cut clips shift with
// their own durations preserved) and report what changed in the editor.
function repairExtendGeometry(prompts, notes) {
    if (!Array.isArray(prompts) || !prompts.length) return false;
    const origLen = prompts.map((p) => {
        if (p.gen_length == null || !Number.isFinite(Number(p.gen_length))) {
            p.gen_length = Math.max(1, Math.round((Number(p.end) || 0) - (Number(p.start) || 0)));
        }
        return Math.max(1, Math.round(Number(p.gen_length) || 0));
    });
    const lens = origLen.slice();
    let changed = false;
    const note = (p, oldL, newL) => {
        if (oldL === newL) return;
        changed = true;
        if (Array.isArray(notes)) notes.push(`${p.label || p.id}: ${oldL}?${newL}f`);
    };
    let c = 0;
    while (c < prompts.length) {
        let e = c + 1;
        while (e < prompts.length && String(prompts[e].join || "cut") === "extend") e++;
        // Every non-extend clip is a chain root/cut: H3 17k+5.
        if (!clipLenOnGrid(false, lens[c])) {
            const nl = Math.max(H3_FRAME_BASE, snapH3Length(lens[c]));
            note(prompts[c], lens[c], nl);
            lens[c] = nl;
        }
        if (e - c >= 2) {
            // Snap cumulative extend boundaries to 51f blocks relative to the
            // chain start; all extends (including the last) stay on-grid.
            let prevRel = 0;
            let origAccum = 0;
            for (let j = c + 1; j < e; j++) {
                origAccum += origLen[j];
                let rel = Math.max(EXTEND_BLOCK, Math.round(origAccum / EXTEND_BLOCK) * EXTEND_BLOCK);
                if (j > c + 1) rel = Math.max(prevRel + EXTEND_BLOCK, rel);
                const nl = rel - prevRel;
                note(prompts[j], lens[j], nl);
                lens[j] = nl;
                prevRel = rel;
            }
        }
        c = e;
    }
    let partsChanged = false;
    for (let i = 0; i < prompts.length; i++) {
        const p = prompts[i];
        if (Number(p.gen_length) !== lens[i]) {
            p.gen_length = lens[i];
            changed = true;
        }
        if (p.take_parts !== undefined && p.take_parts !== null) {
            const before = JSON.stringify(p.take_parts);
            const canon = canonicalTakeParts(p.take_parts, p.gen_length);
            if (JSON.stringify(canon) !== before) { p.take_parts = canon; partsChanged = true; }
        } else if (p.take_parts === undefined) {
            p.take_parts = null;
        }
    }
    if (changed || partsChanged) {
        let pos = 0;
        for (let i = 0; i < prompts.length; i++) {
            const p = prompts[i];
            p.start = pos;
            p.end = pos + takePlayedLength(p);
            pos = p.end;
        }
    }
    return changed || partsChanged;
}
function mkEl(tag, style = "", text = "") {
    const e = document.createElement(tag);
    if (style) e.style.cssText = style;
    if (text) e.textContent = text;
    return e;
}
function mkInput(type, ph = "", style = "") {
    const el = mkEl("input", style);
    el.className = "h3tl-input";
    el.type = type;
    if (ph) el.placeholder = ph;
    return el;
}
function mkArea(rows = 2, ph = "") {
    const el = mkEl("textarea");
    el.className = "h3tl-input";
    el.rows = rows;
    if (ph) el.placeholder = ph;
    return el;
}
function mkBtn(label, title = "") {
    const b = mkEl("button", "", label);
    b.className = "h3tl-btn";
    b.type = "button";
    if (title) b.title = title;
    b.onpointerdown = (e) => e.stopPropagation();
    b.onmousedown = (e) => e.stopPropagation();
    return b;
}
function mkLabel(text, style = "") {
    const el = mkEl("span", "", text);
    el.className = "h3tl-label";
    if (style) el.style.cssText = style;
    return el;
}
function mkSelect(options, style = "") {
    const el = mkEl("select", style);
    el.className = "h3tl-input";
    for (const [v, t] of options) {
        const o = document.createElement("option");
        o.value = v; o.textContent = t; el.appendChild(o);
    }
    return el;
}
function dropWidgetSockets(node, names) {
    for (const name of names) {
        const at = (node.inputs ?? []).findIndex((slot) => slot.widget && (slot.widget.name === name || slot.name === name));
        if (at < 0 || node.inputs[at].link != null) continue;
        node.removeInput(at);
    }
    const links = node.graph?.links;
    (node.inputs ?? []).forEach((slot, index) => {
        if (!links || slot.link == null) return;
        const link = typeof links.get === "function" ? links.get(slot.link) : links[slot.link];
        if (link) link.target_slot = index;
    });
}

async function uploadFile(file) {
    if (!file) return "";
    const url = "/h3studio/timeline/upload?name=" + encodeURIComponent(file.name || "file.bin");
    const p = (api && api.fetchApi) ? api.fetchApi(url, { method: "POST", body: file, headers: { "Content-Type": "application/octet-stream" } })
        : fetch(url, { method: "POST", body: file });
    const res = await p;
    if (!res || !res.ok) throw new Error("upload failed: HTTP " + (res ? res.status : "network"));
    const d = await res.json();
    return d.path || "";
}
function attachFile(input, accept, onDone) {
    const wrap = mkEl("span", "display:inline-flex;gap:3px;align-items:center;");
    const b = mkBtn("…", "Choose file");
    const f = mkEl("input"); f.type = "file"; if (accept) f.accept = accept; f.style.display = "none";
    b.onclick = () => f.click();
    f.onchange = async () => {
        const file = f.files && f.files[0];
        if (!file) return;
        try {
            const path = await uploadFile(file);
            if (path) { input.value = path; onDone?.(path); }
        } catch (e) { alert("Upload failed: " + (e.message || e)); }
        f.value = "";
    };
    wrap.append(b, f);
    return wrap;
}

let editorCssInjected = false;
function ensureTimelineEditorCss() {
    if (editorCssInjected) return;
    editorCssInjected = true;
    const st = document.createElement("style");
    st.id = "h3-timeline-editor-css";
    st.textContent = `
.h3tl-btn { background:#222b36; color:#dbe4ee; border:1px solid #334052; border-radius:6px; padding:4px 10px; height:28px; line-height:1.1; cursor:pointer; white-space:nowrap; font:600 12px/1.2 "Segoe UI", system-ui, sans-serif; transition: background .12s, border-color .12s, color .12s, opacity .12s; display:inline-flex; align-items:center; justify-content:center; gap:5px; box-sizing:border-box; }
.h3tl-btn:hover:not(:disabled) { background:#2b3747; border-color:#4a5f78; color:#fff; }
.h3tl-btn:active:not(:disabled) { transform:translateY(1px); }
.h3tl-btn:disabled { opacity:.42; cursor:default; }
.h3tl-btn.primary { background:#2563eb; border-color:#3b82f6; color:#fff; }
.h3tl-btn.primary:hover:not(:disabled) { background:#1d4ed8; border-color:#60a5fa; }
.h3tl-btn.warn { background:#5a3d16; border-color:#b7791f; color:#fde8c8; }
.h3tl-btn.warn:hover:not(:disabled) { background:#6b4a1a; border-color:#d69e2e; }
.h3tl-btn.danger { background:#4c2024; border-color:#8f3a40; color:#fecaca; }
.h3tl-btn.danger:hover:not(:disabled) { background:#64282e; border-color:#ef4444; }
.h3tl-btn.ghost { background:transparent; border-color:transparent; color:#9fb0c4; }
.h3tl-btn.ghost:hover:not(:disabled) { background:#1f2937; color:#fff; border-color:#334155; }
.h3tl-input { background:#0f151d; color:#e2e8f0; border:1px solid #2a3646; border-radius:6px; padding:5px 8px; font:12px "Segoe UI", system-ui, sans-serif; min-width:0; box-sizing:border-box; height:28px; }
.h3tl-input:focus { outline:none; border-color:#3b82f6; box-shadow:0 0 0 2px rgba(59,130,246,.22); }
.h3tl-input:disabled { opacity:.5; }
textarea.h3tl-input { height:auto; padding:7px 9px; line-height:1.45; resize:vertical; width:100%; }
.h3tl-label { color:#8fa0b4; white-space:nowrap; font-size:11px; }
.h3tl-node-card { display:flex!important; flex-direction:column; gap:7px; font:12px "Segoe UI",system-ui,sans-serif; color:#e6edf6; padding:9px 10px!important; box-sizing:border-box; width:100%; user-select:none; background:linear-gradient(180deg,#141b24,#0f141b); border:1px solid #273445; border-radius:10px; }
.h3tl-node-head { display:flex; align-items:center; gap:7px; flex-wrap:nowrap; min-width:0; }
.h3tl-node-head .h3tl-btn { height:24px; padding:2px 7px; font-size:10px; }
.h3tl-node-head .h3tl-node-upscale { flex:0 0 auto; }
.h3tl-node-head .h3tl-node-upscale.active { background:#1f4d3d; border-color:#3fa886; color:#eafff6; }
.h3tl-node-badge { padding:2px 7px; border-radius:999px; font:700 10px "Segoe UI",sans-serif; letter-spacing:.02em; background:#2a2f38; color:#f6c177; border:1px solid #6b5637; white-space:nowrap; flex:0 0 auto; }
.h3tl-node-time { margin-left:auto; color:#cbd5e1; font:600 11px ui-monospace,Consolas,monospace; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.h3tl-node-stage { position:relative; width:100%; aspect-ratio:16/9; max-height:150px; background:#000; border:1px solid #223042; border-radius:8px; overflow:hidden; display:flex; align-items:center; justify-content:center; }
.h3tl-node-prev-card { display:none; flex-direction:column; gap:5px; padding:0; background:transparent; box-sizing:border-box; min-width:0; }
.h3tl-node-prev-card .h3tl-node-badge { align-self:flex-start; }
.h3tl-node-prev-prompt { display:block; width:100%; max-height:calc(5 * 1.35em + 12px); overflow-y:auto; overflow-x:hidden; box-sizing:border-box; white-space:pre-wrap; word-break:break-word; color:#f2f5fa; font:11px/1.35 "Segoe UI",sans-serif; text-shadow:0 1px 2px #000; background:rgba(8,12,18,.76); border:1px solid rgba(148,163,184,.32); border-radius:6px; padding:4px 6px; pointer-events:auto; overscroll-behavior:contain; backdrop-filter:blur(3px); scrollbar-width:thin; scrollbar-color:#6b7f96 rgba(15,23,34,.55); }
.h3tl-node-prev-prompt::-webkit-scrollbar, .h3ed-prev-prompt::-webkit-scrollbar { width:7px; }
.h3tl-node-prev-prompt::-webkit-scrollbar-track, .h3ed-prev-prompt::-webkit-scrollbar-track { background:rgba(15,23,34,.4); border-radius:999px; }
.h3tl-node-prev-prompt::-webkit-scrollbar-thumb, .h3ed-prev-prompt::-webkit-scrollbar-thumb { background:#5b7188; border-radius:999px; }
.h3tl-node-timeline { background:#0b1118; border:1px solid #223042; border-radius:7px; padding:4px 5px; display:flex; flex-direction:column; gap:3px; box-sizing:border-box; }
.h3tl-node-timeline-head { display:flex; align-items:center; gap:5px; min-width:0; }
.h3tl-node-timeline-title { color:#8fb8e8; font:700 9px "Segoe UI",sans-serif; letter-spacing:.05em; text-transform:uppercase; white-space:nowrap; }
.h3tl-node-timeline-total { color:#7d8ea3; font:600 9px ui-monospace,Consolas,monospace; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; min-width:0; }
.h3tl-node-timeline-head .h3tl-btn { height:20px; padding:1px 6px; font-size:10px; }
.h3tl-node-timeline-canvas { display:block; width:100%; height:62px; background:#0d141c; border:1px solid #1e2d3d; border-radius:5px; box-sizing:border-box; touch-action:none; cursor:pointer; }
.h3tl-node-foot { display:flex; gap:6px; align-items:center; flex-wrap:wrap; }
.h3tl-node-foot .h3tl-btn { height:24px; padding:2px 8px; font-size:11px; }
.h3tl-node-hint { color:#6f8197; font-size:10px; line-height:1.25; white-space:normal; }
.h3ed-overlay { position:fixed; inset:0; z-index:99990; background:#090d12; display:none; flex-direction:column; font:13px/1.35 "Segoe UI", system-ui, sans-serif; color:#dbe5f0; }
.h3ed-topbar { display:flex; align-items:center; gap:10px; height:48px; padding:0 12px; background:#10161e; border-bottom:1px solid #223042; flex:0 0 auto; box-sizing:border-box; }
.h3ed-brand { display:flex; align-items:center; gap:8px; min-width:0; }
.h3ed-brand-icon { width:28px; height:28px; border-radius:7px; background:linear-gradient(135deg,#2563eb,#0ea5e9); color:#fff; font:800 11px "Segoe UI",sans-serif; display:flex; align-items:center; justify-content:center; letter-spacing:.02em; flex:0 0 auto; }
.h3ed-brand-title { font:700 12px "Segoe UI",sans-serif; color:#f1f5f9; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; max-width:210px; }
.h3ed-project-pill { background:#152131; color:#93c5fd; border:1px solid #274b73; border-radius:999px; padding:2px 9px; font:600 11px "Segoe UI",sans-serif; white-space:nowrap; max-width:220px; overflow:hidden; text-overflow:ellipsis; }
.h3ed-topbar-spacer { flex:1; }
.h3ed-topbar-actions { display:flex; align-items:center; gap:6px; }
.h3ed-body { flex:1; min-height:0; display:flex; overflow:hidden; background:#090d12; }
.h3ed-center { flex:1; min-width:0; min-height:0; display:flex; flex-direction:column; }
.h3ed-preview-dock { flex:1 1 56%; min-height:190px; display:flex; flex-direction:column; padding:10px 12px 8px; background:#0c1118; min-width:0; box-sizing:border-box; }
.h3ed-preview-wrap { flex:1; min-height:0; display:flex; flex-direction:column; gap:8px; }
.h3ed-preview-top { display:flex; align-items:center; gap:10px; flex-wrap:wrap; min-height:28px; }
.h3ed-seg { display:inline-flex; background:#111a24; border:1px solid #293647; border-radius:8px; padding:2px; gap:2px; }
.h3ed-seg .h3tl-btn { height:24px; padding:2px 10px; border:1px solid transparent; background:transparent; color:#9fb0c4; font-size:11px; border-radius:6px; }
.h3ed-seg .h3tl-btn.active { background:#2563eb; color:#fff; border-color:#3b82f6; box-shadow:0 1px 2px rgba(0,0,0,.3); }
.h3ed-preview-info { margin-left:auto; color:#7d8ea3; font-size:11px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; max-width:58%; }
.h3ed-preview-body { flex:1; min-height:0; display:flex; flex-direction:column; gap:8px; }
.h3ed-monitor { flex:1; min-height:0; display:flex; align-items:stretch; justify-content:center; background:#05070a; border:1px solid #1c2632; border-radius:10px; padding:6px; overflow:hidden; box-sizing:border-box; }
.h3ed-stage { position:relative; flex:1; min-width:0; min-height:0; background:#000; border-radius:6px; overflow:hidden; display:flex; align-items:center; justify-content:center; }
.h3ed-prev-card { position:absolute; inset:0; display:none; flex-direction:column; justify-content:flex-end; align-items:stretch; gap:6px; padding:10px 12px; background:transparent; box-sizing:border-box; overflow:hidden; pointer-events:none; }
.h3ed-prev-head { display:flex; align-items:center; justify-content:space-between; gap:8px; min-width:0; }
.h3ed-prev-head .h3tl-node-badge { flex:0 0 auto; }
.h3ed-prev-toggle { pointer-events:auto; flex:0 0 auto; height:22px; padding:1px 8px; font-size:10px; }
.h3ed-prev-prompt { display:block; width:100%; max-height:calc(5 * 1.4em + 16px); overflow-y:auto; overflow-x:hidden; box-sizing:border-box; white-space:pre-wrap; word-break:break-word; color:#f2f5fa; font:13px/1.4 "Segoe UI",sans-serif; text-shadow:0 1px 2px #000; background:rgba(8,12,18,.78); border:1px solid rgba(148,163,184,.32); border-radius:8px; padding:6px 9px; pointer-events:auto; overscroll-behavior:contain; backdrop-filter:blur(4px); scrollbar-width:thin; scrollbar-color:#6b7f96 rgba(15,23,34,.55); }
.h3ed-transport { display:flex; align-items:center; gap:8px; flex-wrap:wrap; padding:6px 8px; background:#101720; border:1px solid #233042; border-radius:8px; box-sizing:border-box; }
.h3ed-timecode { font:600 12px ui-monospace,Consolas,monospace; color:#e2e8f0; white-space:nowrap; padding:0 2px; min-width:112px; text-align:center; }
.h3ed-seek { flex:1 1 180px; min-width:120px; accent-color:#3b82f6; height:4px; }
.h3ed-loop { display:inline-flex; align-items:center; gap:5px; color:#a8b6c8; font-size:11px; cursor:pointer; user-select:none; }
.h3ed-loop input { accent-color:#3b82f6; width:13px; height:13px; margin:0; }
.h3ed-split-label { position:absolute; top:8px; z-index:8; display:none; background:rgba(8,12,18,.78); border:1px solid #3b4b5e; border-radius:999px; padding:2px 8px; font:700 10px "Segoe UI",sans-serif; letter-spacing:.02em; color:#dbeafe; pointer-events:none; backdrop-filter:blur(4px); }
.h3ed-split-label.left { left:8px; } .h3ed-split-label.right { right:8px; }
.h3ed-split-divider { position:absolute; top:0; bottom:0; width:3px; margin-left:-1.5px; background:#f8fafc; box-shadow:0 0 0 1px rgba(0,0,0,.6); cursor:ew-resize; display:none; z-index:9; }
.h3ed-split-divider::after { content:""; position:absolute; left:50%; top:50%; width:22px; height:22px; transform:translate(-50%,-50%); border-radius:50%; background:#f8fafc; box-shadow:0 2px 6px rgba(0,0,0,.5); border:2px solid #0f172a; }
.h3ed-timeline-dock { flex:0 0 42%; min-height:260px; max-height:46vh; display:flex; flex-direction:column; background:#0d1219; border-top:1px solid #223042; min-width:0; }
.h3ed-toolbar { display:flex; flex-direction:column; align-items:stretch; gap:4px; padding:5px 10px 6px; background:#101720; border-bottom:1px solid #1f2b39; flex:0 0 auto; }
.h3ed-toolbar-row { display:flex; align-items:center; gap:3px; flex-wrap:nowrap; min-width:0; overflow-x:auto; overflow-y:hidden; min-height:26px; }
.h3ed-toolgroup { display:inline-flex; align-items:center; gap:3px; padding-right:5px; flex:0 0 auto; flex-wrap:nowrap; white-space:nowrap; }
.h3ed-toolgroup + .h3ed-toolgroup { border-left:1px solid #33465c; padding-left:8px; }
.h3tl-btn.active { background:#1f4d3d; border-color:#3fa886; color:#eafff6; }
.h3ed-toolbar .h3tl-btn { height:24px; min-height:24px; padding:1px 6px; font-size:10px; box-sizing:border-box; vertical-align:middle; }
.h3ed-toolbar .h3tl-btn, .h3ed-toolbar .h3tl-input { flex:0 0 auto; }
.h3tl-rail-btn { flex:0 0 auto !important; height:18px !important; min-height:18px; padding:0 4px !important; line-height:16px !important; font:700 10px/16px "Segoe UI",system-ui,sans-serif !important; display:flex; align-items:center; justify-content:center; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.h3ed-toolbar .h3tl-input { height:24px; padding:1px 5px; }
.h3ed-toolbar input[type=range] { accent-color:#3b82f6; cursor:pointer; }
.h3ed-tlview { flex:1; min-height:0; overflow:auto; padding:4px 6px 2px; background:#0b1016; }
.h3ed-tlview > div { min-height:100%; }
.h3ed-tlview canvas { border-radius:6px; border:1px solid #1f2b39 !important; background:#11161e !important; }
.h3ed-scrollbar { width:calc(100% - 16px); margin:2px 8px; accent-color:#3b82f6; height:14px; }
.h3ed-hint { display:block; margin:0 10px 2px; color:#5f7186; font-size:10px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.h3ed-statusbar { display:flex; align-items:center; gap:12px; padding:5px 10px; background:#0b1016; border-top:1px solid #1f2b39; color:#7d8ea3; font-size:10px; min-height:24px; box-sizing:border-box; flex-wrap:nowrap; overflow:hidden; }
.h3ed-statusbar > span { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.h3ed-inspector { flex:0 0 370px; width:370px; min-height:0; display:flex; flex-direction:column; background:#0f141c; border-left:1px solid #223042; }
.h3ed-tabs { display:flex; gap:4px; padding:8px 10px; border-bottom:1px solid #223042; flex-wrap:wrap; flex:0 0 auto; background:#0d1219; }
.h3ed-tab { background:transparent; color:#94a5ba; border:1px solid transparent; border-radius:7px; padding:5px 9px; cursor:pointer; font:600 11px "Segoe UI",sans-serif; white-space:nowrap; }
.h3ed-tab:hover { background:#172231; color:#e2e8f0; }
.h3ed-tab.active { background:#1d3a5f; color:#dbeafe; border-color:#3b82f6; }
.h3ed-insp-body { flex:1; min-height:0; overflow:auto; padding:12px; display:flex; flex-direction:column; gap:12px; }
.h3ed-pane { display:flex; flex-direction:column; gap:10px; }
.h3ed-hintbox { background:#101b28; border:1px solid #1e3550; border-radius:8px; padding:8px 10px; color:#8fa6bf; font-size:11px; line-height:1.45; }
.h3ed-grid { display:grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap:8px 10px; }
.h3ed-grid.three { grid-template-columns: repeat(3, minmax(0,1fr)); }
.h3ed-field { display:flex; flex-direction:column; gap:4px; min-width:0; }
.h3ed-field.span2 { grid-column: 1 / -1; }
.h3ed-field-label { color:#8b9bb0; font:600 10px "Segoe UI",sans-serif; letter-spacing:.03em; text-transform:uppercase; }
.h3ed-field-ctl { display:flex; align-items:center; gap:6px; min-width:0; }
.h3ed-field-ctl > input, .h3ed-field-ctl > select, .h3ed-field-ctl > textarea { flex:1; min-width:0; width:100% !important; }
.h3ed-field-ctl > button, .h3ed-field-ctl > label { flex:0 0 auto; }
.h3ed-section { background:#111923; border:1px solid #223042; border-radius:10px; padding:10px 12px; display:flex; flex-direction:column; gap:9px; }
.h3ed-section-title { color:#cfe3fb; font:700 11px "Segoe UI",sans-serif; letter-spacing:.06em; text-transform:uppercase; }
.h3ed-section-desc { color:#7f91a8; font-size:11px; line-height:1.45; }
.h3ed-actions { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
.h3ed-checks { display:flex; gap:14px; flex-wrap:wrap; align-items:center; padding:2px 0; }
.h3ed-check { display:inline-flex; align-items:center; gap:5px; color:#b6c4d6; font-size:11px; cursor:pointer; white-space:nowrap; }
.h3ed-check input { accent-color:#3b82f6; width:14px; height:14px; margin:0; }
.h3ed-prompt-preview { display:block; white-space:pre-wrap; word-break:break-word; color:#b9c8da; background:#0b1118; border:1px solid #223042; border-radius:8px; padding:8px 10px; font:11px/1.5 "Segoe UI",sans-serif; max-height:170px; overflow:auto; }
.h3ed-divider { width:1px; height:22px; background:#223042; margin:0 2px; }
@media (max-width: 1050px) { .h3ed-inspector { flex-basis: 330px; width:330px; } }
@media (max-width: 780px) {
  .h3ed-body { flex-direction:column; overflow:auto; }
  .h3ed-inspector { order:-1; flex:0 0 auto; width:100%; max-height:32vh; border-left:none; border-bottom:1px solid #223042; }
  .h3ed-preview-dock { flex:0 0 270px; min-height:230px; }
  .h3ed-timeline-dock { flex:0 0 290px; max-height:none; }
  .h3ed-preview-info { display:none; }
}
`;
    document.head.append(st);
}

function buildTimeline(node) {
    ensureTimelineEditorCss();
    const dataWidget = node.widgets?.find((w) => w.name === "timeline_data");
    if (!dataWidget) return;
    dataWidget.hidden = true;
    if (dataWidget.options) dataWidget.options.hidden = true;
    try { dropWidgetSockets(node, ["timeline_data"]); } catch (e) { /* cosmetic */ }

    let state = normState(dataWidget.value);
    let undoStack = [];
    let redoStack = [];
    const HISTORY_LIMIT = 80;
    let historyLast = snapshotState();
    let trimMode = false; // boundary drags ripple following clips (lengths preserved)
    let cutMode = false; // non-destructive take Cut mode (split/trim/delete parts)
    let snapCuts = true; // snap cut points to the clip's legal H3 anchor grid
    let selectedPartId = null; // selected take part id in the selected prompt clip
    let sel = null; // {type:"prompt"|"icv"|"audio", id, trackId?}
    let promptSel = new Set(); // multi-selected prompt clip ids (Ctrl/Shift+click)
    let drag = null;
    let osDropPreview = null;
    let magnet = true;
    let view = { start: 0, pxPerFrame: 1.5 };
    const mediaLimitCache = new Map();
    // Zooming out can go below Fit (whole timeline = 100% width) down to 25%
    // of the canvas width, leaving visible free space to the right of the end.
    const MIN_ZOOM_RATIO = 0.25;
    let layout = { left: 8, right: 8, W: 800, pxPerFrame: 1.5, viewStart: 0, rows: [], H: 200 };
    let activeSpeakerId = state.speakers[0]?.id || null;
    let modal = null;
    let project = null;
    let projectDirty = false;
    let projectTimer = null, projectAlive = true;
    // preview player state
    let previewOpen = true;
    let previewTakes = [];
    let previewHasProject = false;
    let playhead = 0;
    let playing = false;
    let previewLoop = true;
    let previewRaf = 0;
    let previewLastTs = 0;
    let previewLastMode = "";
    let previewLastTakeKey = "";
    let previewIcvKey = "";
    let previewCardKey = "";
    let previewAudioNodes = [];
    let previewAudioKey = "";
    let previewVideoLastTry = 0;
    let previewIcvLastTry = 0;
    let previewMode = "single";
    let editorPromptCollapsed = false;
    let splitPct = 50;
    let editorOpen = false;
    let splitDragging = false;
    let splitTakeKey = "";
    let splitIcvKey = "";
    let nodePrevTakeKey = "";
    let nodePrevIcvKey = "";
    let speakerTurns = [];
    let speakerTurnsTimer = 0;
    let speakerTurnsKey = "";

    const container = mkEl("div", "display:none;");
    // ---- compact node face: preview card only (full editor lives in overlay) ----
    const nodeCard = mkEl("div");
    nodeCard.className = "h3tl-node-card";
    const nodeHead = mkEl("div"); nodeHead.className = "h3tl-node-head";
    const btnNodeOpen = mkBtn("Open Editor", "Open the full-page H3 video editor");
    btnNodeOpen.classList.add("primary");
    const btnNodeUpscale = mkBtn("Upscale: OFF", "Toggle bypass of the whole Stage 2 (Upscale) frame in the workflow graph. 2K or 2K IC comes from the workflow.");
    btnNodeUpscale.classList.add("h3tl-node-upscale");
    const nodeBadge = mkEl("span", "", "NO TAKE"); nodeBadge.className = "h3tl-node-badge";
    const nodeTime = mkEl("span", "", "00:00.0 / 00:00.0"); nodeTime.className = "h3tl-node-time";
    nodeHead.append(btnNodeOpen, btnNodeUpscale, nodeBadge, nodeTime);
    const nodeStage = mkEl("div"); nodeStage.className = "h3tl-node-stage";
    const nodePrevVideo = mkEl("video", "position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:#000;display:none;");
    nodePrevVideo.playsInline = true; nodePrevVideo.preload = "auto"; nodePrevVideo.muted = true;
    const nodePrevIcvVideo = mkEl("video", "position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:#000;display:none;");
    nodePrevIcvVideo.playsInline = true; nodePrevIcvVideo.muted = true; nodePrevIcvVideo.loop = true; nodePrevIcvVideo.preload = "auto";
    const nodePrevIcvImg = mkEl("img", "position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:#000;display:none;");
    const nodePrevCard = mkEl("div"); nodePrevCard.className = "h3tl-node-prev-card";
    const nodePrevCardBadge = mkEl("div", "", "NOT GENERATED"); nodePrevCardBadge.className = "h3tl-node-badge";
    const nodePrevPrompt = mkEl("div"); nodePrevPrompt.className = "h3tl-node-prev-prompt";
    nodePrevCard.append(nodePrevCardBadge, nodePrevPrompt);
    nodeStage.append(nodePrevIcvVideo, nodePrevIcvImg, nodePrevVideo);
    const nodeFoot = mkEl("div"); nodeFoot.className = "h3tl-node-foot";
    const btnNodePlay = mkBtn("Play", "Play/Pause compact preview");
    const btnNodeStop = mkBtn("Stop", "Stop preview and return playhead to 0");
    const nodeHint = mkEl("span", "", "Click/drag timeline to scrub - double-click preview for the full editor."); nodeHint.className = "h3tl-node-hint";

    // Always-visible fitted prompt-track overview for the compact node face.
    const nodeTimelineWrap = mkEl("div"); nodeTimelineWrap.className = "h3tl-node-timeline";
    const nodeTimelineHead = mkEl("div"); nodeTimelineHead.className = "h3tl-node-timeline-head";
    const nodeTimelineTitle = mkEl("span", "", "TIMELINE"); nodeTimelineTitle.className = "h3tl-node-timeline-title";
    const nodeTimelineTotal = mkEl("span", "", "0f = 0.00s"); nodeTimelineTotal.className = "h3tl-node-timeline-total";
    const nodeTimelineSpacer = mkEl("span", "flex:1 1 auto;min-width:0;");
    nodeTimelineHead.append(nodeTimelineTitle, nodeTimelineTotal, nodeTimelineSpacer, btnNodePlay, btnNodeStop);
    const nodeTimelineCanvas = mkEl("canvas"); nodeTimelineCanvas.className = "h3tl-node-timeline-canvas";
    nodeTimelineCanvas.title = "Timeline overview: all prompt segments fitted to width. Click or drag to move the playhead; double-click to open the full editor.";
    nodeTimelineWrap.append(nodeTimelineHead, nodeTimelineCanvas);

    nodeFoot.append(nodeHint);
    nodeCard.append(nodeHead, nodeTimelineWrap, nodeStage, nodePrevCard, nodeFoot);    nodeCard.addEventListener("pointerdown", (e) => e.stopPropagation());
    nodeCard.addEventListener("wheel", (e) => e.stopPropagation());

    // Timeline toolbar (grouped like a real NLE)
    const top = mkEl("div"); top.className = "h3ed-toolbar";
    const btnAddCut = mkBtn("+ Cut", "Add a hard-cut prompt after the selected clip (splits its time range when a clip follows)");
    const btnAddExtend = mkBtn("+ Extend", "Add an extending prompt (continues the chain; inserted between clips it also prepends before the next)");
    const btnAddPrepend = mkBtn("+ Prepend", "Prepend a prompt clip before the selected/first clip (or at the start): choose hard cut or extend link and duration; existing clips shift right without changing their durations");
    const btnSplit = mkBtn("Split", "Split selected prompt clip in half");
    const btnDel = mkBtn("Delete", "Delete selected clip (asks for confirmation)");
    const btnLock = mkBtn("Lock", "Lock selected segment(s) from editing: cannot be trimmed, moved/reordered, split or deleted until unlocked");
    const btnTrim = mkBtn("Trim", "Trim mode: trimming the SELECTED segment changes only its length; EVERY other segment keeps its length and the ones after it simply shift on the timeline (total length changes). Off = roll boundary (the neighbour absorbs the length change).");
    const btnCutMode = mkBtn("Cut mode: OFF", "Non-destructive take Cut mode: Split cuts the selected take part at the playhead, drag clip edges trims the first/last part, Delete removes only the selected part. Takes are never rewritten or resampled; cuts survive regeneration.");
    const btnSnapCuts = mkBtn("Snap cuts: ON", "Snap cut points to the clip's legal H3 anchor grid (root 17k+5 local frames, extend 17k). OFF = frame-accurate cuts for playback.");
    const btnCutReset = mkBtn("Reset cuts", "Restore the selected clip's full take playback range [0..gen_length) (Undo also restores any prior parts)");
    const btnUndo = mkBtn("Undo", "Undo last timeline change (Ctrl+Z)");
    const btnRedo = mkBtn("Redo", "Redo undone timeline change (Ctrl+Y / Ctrl+Shift+Z)");
    btnUndo.disabled = true;
    btnRedo.disabled = true;
    const btnGenSel = mkBtn("Generate selected", "Queue a Run for the selected prompt clip(s): existing takes are never re-generated automatically; only missing takes are filled");
    btnGenSel.classList.add("primary");
    const btnRegenSel = mkBtn("Regenerate selected", "Queue a fresh regeneration of the selected prompt clip(s) only: these segments get new takes, neighbours stay untouched");
    btnRegenSel.classList.add("warn");
    const btnDeleteGen = mkBtn("Delete generation", "Delete generated take(s) for ALL selected prompt clips so they become NO TAKE again");
    btnDeleteGen.classList.add("danger");
    const btnRestoreTake = mkBtn("Restore take", "Restore this segment from already generated files found in the base folder (no sampling)");
    btnRestoreTake.disabled = true;
    const btnAddIcv = mkBtn("+ IC Video", "Add an IC Video/image clip at the playhead/next free spot ? or click a + handle on the IC Video row / double-click the row / drop a video file from Explorer");
    const btnAddAc = mkBtn("+ IC Audio Clip", "Add an aligned IC Audio clip at the playhead on the selected/first track ? or drop audio files from Explorer onto the timeline");
    const btnAddSp = mkBtn("+ Speaker", "Add a cast speaker (scene crop or uploaded image + optional voice)");
    const btnAddRef = mkBtn("+ Shared picture", "Add a shared fallback reference picture");
    const btnMagnet = mkBtn("Magnet: ON", "Toggle magnetic segment-edge alignment: snaps moving/trimmed edges exactly to clip edges on the same or other tracks (then playhead / timeline ends / 0). Hold Alt to bypass temporarily. Prompt trims snap to the H3 17k+5 frame grid when not aligned to another edge.");
    const btnFit = mkBtn("Fit", "Fit the whole timeline to the canvas width");
    const btnZoomOut = mkBtn("?", "Zoom out ? compress the timeline down to 25% width to see free space right of its end");
    const btnZoomIn = mkBtn("+", "Zoom in");
    const zoomSlider = mkEl("input", "width:64px;accent-color:#3b82f6;cursor:pointer;");
    zoomSlider.type = "range"; zoomSlider.min = "0"; zoomSlider.max = "100"; zoomSlider.step = "1"; zoomSlider.value = "50";
    zoomSlider.title = "Timeline zoom ? drag left to compress the timeline and reveal free space on the right";
    const zoomLabel = mkEl("span", "color:#9fb2c8;font:600 9px ui-monospace,Consolas,monospace;min-width:30px;text-align:right;", "100%");
    const info = mkEl("span", "color:#8fa0b4;font-size:10px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;", "");
    // Three fixed toolbar blocks, one per row; buttons in a block never wrap.
    //   block 1: prompt/media edit  block 2: generation/takes  block 3: view/history/IO
    const row1 = mkEl("div"); row1.className = "h3ed-toolbar-row";
    const row2 = mkEl("div"); row2.className = "h3ed-toolbar-row";
    const row3 = mkEl("div"); row3.className = "h3ed-toolbar-row";
    const grpEdit = mkEl("div"); grpEdit.className = "h3ed-toolgroup";
    grpEdit.append(btnAddCut, btnAddExtend, btnAddPrepend, btnSplit, btnDel,
                   btnAddIcv, btnAddAc, btnLock, btnTrim,
                   btnCutMode, btnSnapCuts, btnCutReset);
    const grpGen = mkEl("div"); grpGen.className = "h3ed-toolgroup";
    grpGen.append(btnGenSel, btnRegenSel, btnDeleteGen, btnRestoreTake);
    const grpView = mkEl("div"); grpView.className = "h3ed-toolgroup";
    grpView.append(btnMagnet, btnFit, btnZoomOut, zoomSlider, zoomLabel, btnZoomIn,
                   btnUndo, btnRedo);
    row1.append(grpEdit);
    row2.append(grpGen);
    row3.append(grpView);
    top.append(row1, row2, row3);

    const canvas = mkEl("canvas", "display:block;border-radius:6px;background:#11161e;border:1px solid #1f2b39;box-sizing:border-box;touch-action:none;flex:1 1 0%;min-width:0;width:auto;");
    canvas.style.flex = "1 1 0%";
    canvas.style.minWidth = "0";
    canvas.style.width = "auto";
    const trackRail = mkEl("div", "position:relative;flex:0 0 132px;width:132px;min-height:120px;box-sizing:border-box;");
    const tlShell = mkEl("div", "display:flex;align-items:flex-start;gap:6px;width:100%;min-width:0;");
    tlShell.append(trackRail, canvas);
    const ctx = canvas.getContext("2d");
    const scrollBar = mkEl("input"); scrollBar.className = "h3ed-scrollbar";
    scrollBar.type = "range"; scrollBar.min = "0"; scrollBar.max = "0"; scrollBar.value = "0";
    const hint = mkLabel("Wheel = scroll ? wheel over ruler = zoom ? Space = play/pause preview ? Delete = delete selected ? drop video/audio files onto the timeline ? click + between prompts to insert ? drag clips to reorder ? drag edges to trim ? magnet snaps to clip edges / ends", "");
    hint.className = "h3ed-hint";
    hint.title = hint.textContent;
    const vscroll = mkEl("div"); vscroll.className = "h3ed-tlview";
    vscroll.append(tlShell);
    for (const t of ["pointerdown", "mousedown", "click", "contextmenu"]) {
        trackRail.addEventListener(t, (ev) => ev.stopPropagation());
    }

    // ---- preview monitor (editor) ----
    const previewWrap = mkEl("div"); previewWrap.className = "h3ed-preview-wrap";
    const previewHead = mkEl("div"); previewHead.className = "h3ed-preview-top";
    const btnPreviewToggle = mkBtn("Preview ?", "Collapse or expand the preview player");
    const btnPreviewMode = mkBtn("Mode: Output", "Toggle preview mode: Output or Before / After split view");
    const btnModeOutput = mkBtn("Output", "Show generated output");
    const btnModeSplit = mkBtn("Before / After", "Compare IC Video source (left) with generated take (right)");
    btnModeOutput.classList.add("active");
    const modeSeg = mkEl("div"); modeSeg.className = "h3ed-seg";
    modeSeg.append(btnModeOutput, btnModeSplit);
    const previewInfo = mkEl("span", "", "No generated takes yet"); previewInfo.className = "h3ed-preview-info";
    previewHead.append(modeSeg, previewInfo);
    const btnPlay = mkBtn("? Play", "Play timeline preview: generated MP4 takes or placeholder cards with IC Video/Audio");
    const btnStop = mkBtn("? Stop", "Stop and return preview playhead to 0");
    const loopWrap = mkEl("label"); loopWrap.className = "h3ed-loop";
    const loopChk = mkEl("input"); loopChk.type = "checkbox"; loopChk.checked = true;
    loopWrap.append(loopChk, mkEl("span", "", "Loop"));
    const previewTime = mkEl("span", "", "00:00.0 / 00:00.0"); previewTime.className = "h3ed-timecode";
    const previewSeek = mkEl("input"); previewSeek.className = "h3ed-seek";
    previewSeek.type = "range"; previewSeek.min = "0"; previewSeek.max = "0"; previewSeek.step = "1"; previewSeek.value = "0";
    const transport = mkEl("div"); transport.className = "h3ed-transport";
    transport.append(btnPlay, btnStop, loopWrap, previewTime, previewSeek);
    const previewBody = mkEl("div"); previewBody.className = "h3ed-preview-body";
    const monitor = mkEl("div"); monitor.className = "h3ed-monitor";
    const previewStage = mkEl("div"); previewStage.className = "h3ed-stage";
    const prevVideo = mkEl("video", "position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:#000;display:none;");
    prevVideo.playsInline = true; prevVideo.preload = "auto";
    const prevIcvVideo = mkEl("video", "position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:#000;display:none;");
    prevIcvVideo.playsInline = true; prevIcvVideo.muted = true; prevIcvVideo.loop = true; prevIcvVideo.preload = "auto";
    const prevIcvImg = mkEl("img", "position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:#000;display:none;");
    const prevSplitLabelL = mkEl("div", "", "BEFORE \u2014 IC VIDEO"); prevSplitLabelL.className = "h3ed-split-label left";
    const prevSplitLabelR = mkEl("div", "", "AFTER \u2014 GENERATED"); prevSplitLabelR.className = "h3ed-split-label right";
    const prevSplitDivider = mkEl("div"); prevSplitDivider.className = "h3ed-split-divider";
    const prevCard = mkEl("div"); prevCard.className = "h3ed-prev-card";
    const prevCardHead = mkEl("div"); prevCardHead.className = "h3ed-prev-head";
    const prevCardBadge = mkEl("div", "", "NOT GENERATED ? preview"); prevCardBadge.className = "h3tl-node-badge";
    const btnPromptToggle = mkBtn("Hide prompt", "Collapse prompt text");
    btnPromptToggle.classList.add("h3ed-prev-toggle");
    prevCardHead.append(prevCardBadge, btnPromptToggle);
    const prevPromptText = mkEl("div"); prevPromptText.className = "h3ed-prev-prompt";
    const prevRefs = mkEl("div", "display:flex;gap:4px;align-items:center;flex-wrap:wrap;");
    prevCard.append(prevCardHead, prevPromptText, prevRefs);
    const applyEditorPromptCollapsed = () => {
        prevPromptText.style.display = editorPromptCollapsed ? "none" : "block";
        btnPromptToggle.textContent = editorPromptCollapsed ? "Show prompt" : "Hide prompt";
        btnPromptToggle.title = editorPromptCollapsed ? "Expand prompt text" : "Collapse prompt text";
        btnPromptToggle.classList.toggle("active", editorPromptCollapsed);
    };
    btnPromptToggle.addEventListener("click", (ev) => {
        ev.stopPropagation();
        editorPromptCollapsed = !editorPromptCollapsed;
        applyEditorPromptCollapsed();
    });
    applyEditorPromptCollapsed();
    previewStage.append(prevIcvVideo, prevIcvImg, prevVideo, prevCard, prevSplitDivider, prevSplitLabelL, prevSplitLabelR);
    monitor.append(previewStage);
    const previewHint = mkLabel("Generated takes play from decoded MP4s; other parts show a placeholder with prompt + refs while IC Video/IC Audio play underneath.", "color:#6f7c8e;font-size:10px;white-space:normal;");
    previewBody.append(monitor, transport);
    previewWrap.append(previewHead, previewBody);
    previewWrap.addEventListener("pointerdown", (e) => e.stopPropagation());
    previewWrap.addEventListener("wheel", (e) => e.stopPropagation());

    // ---- inspector panels ----
    const mkField = (labelText, controls, extraClass = "") => {
        const f = mkEl("div", "", "");
        f.className = "h3ed-field" + (extraClass ? " " + extraClass : "");
        const lbl = mkEl("div", "", labelText); lbl.className = "h3ed-field-label";
        const ctl = mkEl("div"); ctl.className = "h3ed-field-ctl";
        for (const el of (Array.isArray(controls) ? controls : [controls])) {
            if (el) ctl.append(el);
        }
        f.append(lbl, ctl);
        return f;
    };
    const panel = mkEl("div", "display:flex;flex-direction:column;gap:4px;");
    const promptPanel = mkEl("div", "display:flex;flex-direction:column;gap:10px;");
    const pLabel = mkInput("text", "e.g. Shot 1");
    const pStart = mkInput("number", "start");
    const pEnd = mkInput("number", "end");
    const pDur = mkInput("number", "dur s");
    pDur.step = "0.01";
    const pJoin = mkSelect([["cut", "Hard cut"], ["extend", "Extend previous"]]);
    const pEditLockWrap = mkEl("label"); pEditLockWrap.className = "h3ed-check";
    const pEditLock = mkEl("input"); pEditLock.type = "checkbox";
    pEditLockWrap.append(pEditLock, mkEl("span", "", "Lock segment"));
    pEditLockWrap.title = "Lock segment from editing: cannot be trimmed, moved/reordered, split or deleted. Prompt content stays editable; unlock to transform it.";
    const pLockWrap = mkEl("label"); pLockWrap.className = "h3ed-check";
    const pLock = mkEl("input"); pLock.type = "checkbox";
    pLockWrap.append(pLock, mkEl("span", "", "Lock length"));
    pLockWrap.title = "Lock length: edges/end/dur cannot be trimmed and neighbours cannot resize this clip; reordering is still allowed";
    const pPrependWrap = mkEl("label"); pPrependWrap.className = "h3ed-check";
    const pPrepend = mkEl("input"); pPrepend.type = "checkbox";
    pPrependWrap.append(pPrepend, mkEl("span", "", "Prepend next clip"));
    pPrependWrap.title = "prepend next: uses the next clip's IC slice as a forward tail guide";
    const pSegMode = mkSelect([["normal", "Normal"], ["talking_heads", "Talking Heads"]]);
    pSegMode.title = "Segment builder mode: Normal (cinematic H3 prompt) or Talking Heads (one or more speakers, lip-sync, scene/cast, global prompt)";
    const btnEditPrompt = mkBtn("Edit prompt…", "Open prompt editor");
    btnEditPrompt.classList.add("primary");
    const btnDeleteGenRow = mkBtn("Delete generation", "Delete generated take(s) for this prompt clip");
    btnDeleteGenRow.classList.add("danger");
    const btnRestoreTakeRow = mkBtn("Restore take", "Restore this segment from already generated files found in the base folder (no sampling)");
    btnRestoreTakeRow.disabled = true;
    const pRow = mkEl("div"); pRow.className = "h3ed-grid";
    pRow.append(
        mkField("Clip label", pLabel),
        mkField("Join", pJoin),
        mkField("Start frame", pStart),
        mkField("End frame", pEnd),
        mkField("Duration (s)", pDur),
        mkField("Segment mode", pSegMode, "span2")
    );
    const pChecks = mkEl("div"); pChecks.className = "h3ed-checks";
    pChecks.append(pEditLockWrap, pLockWrap, pPrependWrap);
    const pTakeParts = mkEl("div", "display:flex;flex-direction:column;gap:4px;padding:6px;border:1px solid #263446;border-radius:6px;background:#0d131b;font-size:10px;color:#9fb2c8;");
    const pTimeInfo = mkEl("div", "color:#9fc3ea;font:600 10px/1.45 ui-monospace,Consolas,monospace;background:#0b1118;border:1px solid #223042;border-radius:6px;padding:5px 7px;white-space:normal;");
    const pPreview = mkEl("div", "color:#b8c1ce;");
    pPreview.className = "h3ed-prompt-preview";
    const pActions = mkEl("div"); pActions.className = "h3ed-actions";
    pActions.append(btnEditPrompt, btnDeleteGenRow, btnRestoreTakeRow);
    promptPanel.append(pRow, pChecks, pTakeParts, pTimeInfo, pPreview, pActions);

    const icvPanel = mkEl("div", "display:flex;flex-direction:column;gap:10px;");
    const ivLabel = mkInput("text", "label");
    const ivKind = mkSelect([["video", "Video"], ["image", "Static image (infinite)"]]);
    const ivSource = mkInput("text", "video/image path");
    const ivStart = mkInput("number", "start");
    const ivEnd = mkInput("number", "end");
    const ivIn = mkInput("number", "source in");
    const ivMaxShort = mkInput("number", "0 = full output");
    ivMaxShort.min = "0"; ivMaxShort.max = "4096"; ivMaxShort.step = "32";
    ivMaxShort.title = "IC Video guide resolution cap: max short edge in px (0 = target output width x height; e.g. 384/512/720). AddGuide still resizes to model output; lower cap reduces decode/intermediate/guide frame memory.";
    const ivUpload = attachFile(ivSource, "video/*,image/*", () => {
        const iv = selectedIcv();
        if (iv && iv.kind === "video") { iv.source = cleanPath(ivSource.value); if (iv.source) probeMediaMaxFrames(iv.source, "video"); }
        commit(true);
    });
    const ivTimeInfo = mkEl("div", "color:#9fc3ea;font:600 10px/1.45 ui-monospace,Consolas,monospace;background:#0b1118;border:1px solid #223042;border-radius:6px;padding:5px 7px;white-space:normal;");
    const ivRow = mkEl("div"); ivRow.className = "h3ed-grid";
    ivRow.append(
        mkField("Label", ivLabel),
        mkField("Kind", ivKind),
        mkField("Source path", [ivSource, ivUpload], "span2"),
        mkField("Start frame", ivStart),
        mkField("End frame", ivEnd),
        mkField("Source in", ivIn),
        mkField("Resolution cap (short edge px)", ivMaxShort, "span2")
    );
    icvPanel.append(ivRow, ivTimeInfo);

    const audPanel = mkEl("div", "display:flex;flex-direction:column;gap:10px;");
    const acLabel = mkInput("text", "label");
    const acPath = mkInput("text", "audio path");
    const acTrack = mkSelect([]);
    acTrack.title = "Move this IC Audio clip to another track";
    const btnAcNewTrack = mkBtn("Move to new track", "Create a new IC Audio track and move this clip onto it");
    const btnAcDelTrack = mkBtn("Delete track", "Delete this IC Audio track and all its clips");
    btnAcDelTrack.classList.add("danger");
    const acStart = mkInput("number", "start");
    const acEnd = mkInput("number", "end");
    const acIn = mkInput("number", "source in");
    const acVol = mkInput("number", "volume 0..4"); acVol.step = "0.05";
    const acUpload = attachFile(acPath, "audio/*", () => {
        const ac = selectedAudio();
        if (ac) { ac.clip.audio = cleanPath(acPath.value); if (ac.clip.audio) probeMediaMaxFrames(ac.clip.audio, "audio"); }
        commit(true);
    });
    const acRow = mkEl("div"); acRow.className = "h3ed-grid";
    acRow.append(
        mkField("Label", acLabel),
        mkField("Track", acTrack),
        mkField("Audio path", [acPath, acUpload], "span2"),
        mkField("Start frame", acStart),
        mkField("End frame", acEnd),
        mkField("Source in", acIn),
        mkField("Volume", acVol)
    );
    const acTimeInfo = mkEl("div", "color:#9fc3ea;font:600 10px/1.45 ui-monospace,Consolas,monospace;background:#0b1118;border:1px solid #223042;border-radius:6px;padding:5px 7px;white-space:normal;");
    const acActions = mkEl("div"); acActions.className = "h3ed-actions";
    acActions.append(btnAcNewTrack, btnAcDelTrack);
    audPanel.append(acRow, acTimeInfo, acActions);

    // ---- project prompt + shared Cast & Scene ----
    const gPrompt = mkArea(2, "Global prompt (base style / scene description)");
    const gPromptRow = mkField("Global prompt (base style / scene description)", gPrompt, "span2");

    const sceneIn = mkInput("text", "scene image path");
    const sceneUpload = attachFile(sceneIn, "image/*", () => { state.scene = sceneIn.value.trim(); commit(true); loadScene(); });
    const sceneRow = mkEl("div"); sceneRow.className = "h3ed-grid";
    sceneRow.append(mkField("Scene image (shared Cast fallback)", [sceneIn, sceneUpload], "span2"));

    // ---- MiniMax H3 Fun ControlNet (Union 2.0) control type ----
    // Strength / start / end widgets live on H3StudioPlanSampler; the
    // timeline only stores which preprocessing type to derive from IC Video.
    const ctrlMode = mkSelect([
        ["hed", "control: HED soft edge"],
        ["canny", "control: Canny edges"],
        ["raw", "control: raw / preprocessed map"],
    ], "min-width:190px;");
    const ctrlInRef = mkEl("input"); ctrlInRef.type = "checkbox";
    const ctrlInRefWrap = mkEl("label"); ctrlInRefWrap.className = "h3ed-check";
    ctrlInRefWrap.append(ctrlInRef, mkEl("span", "", "in ref"));
    ctrlInRef.title = ctrlInRefWrap.title = "Feed IC Video into prompt references: each segment gets its own time-sliced slice of the shared IC Video as ref_video_1 / <Video 1> (clip-owned videos shift to <Video 2>..). Never encoded into the target latent or image guide.";
    const ctrlInLatent = mkEl("input"); ctrlInLatent.type = "checkbox";
    const ctrlInLatentWrap = mkEl("label"); ctrlInLatentWrap.className = "h3ed-check";
    ctrlInLatentWrap.append(ctrlInLatent, mkEl("span", "", "in latent"));
    ctrlInLatent.title = ctrlInLatentWrap.title = "Feed IC Video into the target latent (repaint): its frames are encoded into the repaint latent / image guide for each task.";
    const ctrlInControlnet = mkEl("input"); ctrlInControlnet.type = "checkbox";
    const ctrlInControlnetWrap = mkEl("label"); ctrlInControlnetWrap.className = "h3ed-check";
    ctrlInControlnetWrap.append(ctrlInControlnet, mkEl("span", "", "in controlnet"));
    ctrlInControlnet.title = ctrlInControlnetWrap.title = "Feed IC Video into ControlNet as the hint source (HED/Canny/raw). Acts only when MODEL_PATCH is wired to H3StudioPlanSampler with strength > 0. Can be combined with in ref and/or in latent.";
    const ctrlFlagsWrap = mkEl("div", "display:flex;gap:10px;align-items:center;flex-wrap:wrap;");
    ctrlFlagsWrap.append(ctrlInRefWrap, ctrlInLatentWrap, ctrlInControlnetWrap);
    const ctrlAudioAnchor = mkEl("input"); ctrlAudioAnchor.type = "checkbox";
    const ctrlAudioAnchorWrap = mkEl("label"); ctrlAudioAnchorWrap.className = "h3ed-check";
    ctrlAudioAnchorWrap.append(ctrlAudioAnchor, mkEl("span", "", "Anchor IC Video audio (ref_audio_1)"));
    ctrlAudioAnchorWrap.title = "Attach the IC Video track's embedded soundtrack as reference audio ref_audio_1 (anchor). Off = fallback audio guide only (plus ref_audio_1 when in_latent is on). Mute Audio disables it.";

    const speakerWrap = mkEl("div"); speakerWrap.className = "h3ed-grid";
    const sceneBox = mkEl("div", "display:flex;flex-direction:column;gap:6px;grid-column:1 / -1;");
    const sceneCanvas = mkEl("canvas", "width:300px;height:170px;background:#111317;border:1px solid #2c313a;border-radius:4px;touch-action:none;cursor:crosshair;");
    sceneCanvas.width = 300; sceneCanvas.height = 170;
    const sctx = sceneCanvas.getContext("2d");
    const maskInfo = mkLabel("Select a speaker and drag on the scene to draw a crop frame", "color:#7d8796;font-size:11px;");
    const sceneTools = mkEl("div", "display:flex;gap:5px;align-items:center;flex-wrap:wrap;");
    const btnClearMask = mkBtn("Reset crop", "Clear the selected speaker's scene crop frame");
    sceneTools.append(btnClearMask);
    sceneBox.append(sceneCanvas, maskInfo, sceneTools);

    const speakersCol = mkEl("div", "display:flex;flex-direction:column;gap:6px;grid-column:1 / -1;");
    const speakersList = mkEl("div", "display:flex;flex-direction:column;gap:4px;max-height:280px;overflow:auto;");
    const refsBox = mkEl("div", "display:flex;flex-direction:column;gap:3px;");
    speakersCol.append(speakersList, refsBox);
    speakerWrap.append(sceneBox, speakersCol);
    // Sidebar inspector: References (prompt + project/cast) and IC (video/audio/ControlNet).
    const panelTabs = mkEl("div"); panelTabs.className = "h3ed-tabs";
    const panelBody = mkEl("div"); panelBody.className = "h3ed-insp-body";
    panel.append(panelTabs, panelBody);
    const mkTabPane = (hintText, contentEl) => {
        const pane = mkEl("div"); pane.className = "h3ed-pane";
        const hint = mkEl("div", "", hintText); hint.className = "h3ed-hintbox";
        pane.append(hint, contentEl);
        return { pane, hint };
    };
    const sectionTitle = (text) => {
        const el = mkEl("div", "", text);
        el.className = "h3ed-section-title";
        return el;
    };
    const promptTabPane = mkTabPane("Select a prompt clip on the timeline (or add one) to edit its prompt, range, join mode, lock and segment mode. Talking Heads clips open project prompt + cast & scene inside Edit prompt.", promptPanel);
    const icvTabPane = mkTabPane("Select an IC Video clip on the timeline to edit its source, range, source-in and resolution cap. The IC Video track doubles as the ControlNet control source.", icvPanel);
    const audioTabPane = mkTabPane("Select an IC Audio clip on the timeline to edit its audio file, track, range, source-in and volume.", audPanel);

    const globalHint = mkEl("div", "", "Project prompt / style applied when a prompt clip has empty text. Prompt media lives inside each prompt clip (double-click a clip).");
    globalHint.className = "h3ed-hintbox";
    const projectSection = mkEl("div"); projectSection.className = "h3ed-section";
    projectSection.append(sectionTitle("PROJECT PROMPT"), globalHint, gPromptRow);
    const castBar = mkEl("div"); castBar.className = "h3ed-actions";
    castBar.append(btnAddSp, btnAddRef);
    const castHint = mkEl("div", "", "Timeline-wide Cast: scene image + speakers (crop frame or uploaded image + optional voice/description). Speaker voices are mixed into the aligned IC Audio guide and auto-diarized when a prompt clip has no own text. Drag on the scene to draw a crop frame for the selected speaker; drag inside to move it and handles to resize. Uploaded Image takes priority over the scene crop.");
    castHint.className = "h3ed-hintbox";
    const castSection = mkEl("div"); castSection.className = "h3ed-section";
    castSection.append(sectionTitle("CAST & SCENE"), castHint, castBar, sceneRow, speakerWrap);
    const promptSection = mkEl("div"); promptSection.className = "h3ed-section";
    promptSection.append(sectionTitle("PROMPT CLIP"), promptTabPane.hint, promptPanel);
    const refsPane = mkEl("div"); refsPane.className = "h3ed-pane";
    // Project prompt + Cast & Scene live inside each Talking Heads segment's
    // prompt editor (open the prompt on a Talking Heads clip); the old
    // timeline-wide sidebar sections are intentionally not shown here.
    refsPane.append(promptSection);

    const icAudioMode = mkSelect([["exact", "Audio: exact"], ["resample", "Audio: resample"]]);
    icAudioMode.title = "Global audio mode for the timeline: exact = keep source/IC Audio; resample = re-render sound";
    const icvSection = mkEl("div"); icvSection.className = "h3ed-section";
    icvSection.append(sectionTitle("IC VIDEO"), icvTabPane.hint, icvPanel);
    const audSection = mkEl("div"); audSection.className = "h3ed-section";
    audSection.append(sectionTitle("IC AUDIO"), mkField("Audio mode", icAudioMode), audioTabPane.hint, audPanel);
    const ctrlSec = mkEl("div"); ctrlSec.className = "h3ed-section";
    const ctrlGrid = mkEl("div"); ctrlGrid.className = "h3ed-grid";
    ctrlGrid.append(
        mkField("IC Video goes into", ctrlFlagsWrap, "span2"),
        mkField("Control type (from IC Video)", ctrlMode, "span2"),
        mkField("Embedded IC Video audio", [ctrlAudioAnchorWrap], "span2"));
    const ctrlNote = mkEl("div", "", "Three independent checkboxes route the IC Video track to any of the 8 combinations: in ref = per-segment time-sliced IC Video slice as prompt reference video ref_video_1 / <Video 1> (clip-owned videos shift to <Video 2>..); in latent = IC Video frames encoded into the target repaint latent + image guide; in controlnet = IC Video frames feed ControlNet (HED/Canny/raw) when MODEL_PATCH is wired to H3StudioPlanSampler with strength > 0. Checked in_controlnet without MODEL_PATCH does nothing unless it is the only option (then validation asks for the patch). Embedded IC Video audio falls back as aligned audio guide unless muted; tick Anchor IC Video audio to also attach it as ref_audio_1 (audio reference anchor). HED soft edge and Canny are valid Union control conditions; raw passes frames through for an already-preprocessed control clip; seed/steps/CFG/sampler/denoise live on H3StudioPlanSampler / TelaH3StudioPlanSampler.");
    ctrlNote.className = "h3ed-section-desc";
    ctrlSec.append(sectionTitle("CONTROLNET UNION"), ctrlGrid, ctrlNote);
    const icPane = mkEl("div"); icPane.className = "h3ed-pane";
    icPane.append(icvSection, audSection, ctrlSec);

    let panelTab = "prompt";
    let lastPanelSelKey = "";
    const panelTabBtns = {};
    const applyPanelTab = () => {
        const map = { prompt: refsPane, ic: icPane };
        for (const [k, el] of Object.entries(map)) el.style.display = panelTab === k ? "flex" : "none";
        for (const [k, b] of Object.entries(panelTabBtns)) b.classList.toggle("active", panelTab === k);
        if (panelTab === "prompt") { try { rebuildSpeakers(); loadScene(); } catch (e) { /* ignore */ } }
    };
    function setPanelTab(tab) {
        if (!["prompt", "ic"].includes(tab)) return;
        panelTab = tab;
        applyPanelTab();
    }
    for (const [key, label] of [["prompt", "Prompt"], ["ic", "IC & ControlNet"]]) {
        const b = mkEl("button", "", label);
        b.className = "h3ed-tab";
        b.type = "button";
        b.title = "Show " + label + " in the inspector";
        b.onpointerdown = (e) => e.stopPropagation();
        b.onmousedown = (e) => e.stopPropagation();
        panelTabBtns[key] = b;
        b.onclick = () => setPanelTab(key);
        panelTabs.append(b);
    }
    panelBody.append(refsPane, icPane);
    applyPanelTab();

    const statusBar = mkEl("div"); statusBar.className = "h3ed-statusbar";
    const durationInfo = mkEl("span", "", ""); durationInfo.style.cssText = "flex:0 1 auto;max-width:56%;color:#a8c7e8;font:600 10px/1.2 ui-monospace,Consolas,monospace;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;";
    const statusText = mkEl("span", "", "Project cache: loading..."); statusText.style.cssText = "flex:1 1 0;min-width:0;color:#93a6bd;font-weight:500;";
    info.style.cssText = "flex:0 1 auto;max-width:44%;color:#8fa0b4;font-size:10px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;";
    const btnRefresh = mkBtn("Refresh", "Refresh project/cache status");
    const btnSaveProj = mkBtn("Save project", "Save current timeline + settings into the latest project_NNN.json");
    const btnLoadProj = mkBtn("Load project", "Load timeline + settings from the latest project_NNN.json");
    statusBar.append(durationInfo, info, statusText);

    panel.addEventListener("pointerdown", (e) => e.stopPropagation());
    panel.addEventListener("wheel", (e) => e.stopPropagation());

    // ---- node output / planning parameters (native node controls) ----
    const getNW = (name, fallback) => {
        const w = node.widgets?.find((x) => x.name === name);
        return w ? w.value : fallback;
    };
    const setNW = (name, value) => {
        const w = node.widgets?.find((x) => x.name === name);
        if (!w) return;
        w.value = value;
        try { w.callback?.(value); } catch (e) { /* ignore */ }
    };
    const nodeParams = mkEl("div", "display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:4px 6px;padding:5px 6px;background:#111923;border:1px solid #243142;border-radius:7px;");
    const paramCell = (label, el, spanAll = false) => {
        const c = mkEl("label", "display:flex;flex-direction:column;gap:2px;min-width:0;" + (spanAll ? "grid-column:1 / -1;" : ""));
        const s = mkEl("span", "font:600 9px 'Segoe UI',sans-serif;color:#8fa0b4;white-space:nowrap;", label);
        if (el.tagName !== "DIV") { el.style.height = "24px"; el.style.fontSize = "11px"; el.style.padding = "2px 5px"; }
        c.append(s, el);
        return c;
    };
    // Resolution selector: aspect ratio + megapixel target -> width/height snapped to x32
    const H3_ASPECTS = [
        ["16:9 (Widescreen)", 16, 9],
        ["9:16 (Portrait Widescreen)", 9, 16],
        ["4:3 (Standard)", 4, 3],
        ["3:4 (Portrait Standard)", 3, 4],
        ["3:2 (Photo)", 3, 2],
        ["2:3 (Portrait Photo)", 2, 3],
        ["1:1 (Square)", 1, 1],
        ["21:9 (Ultrawide)", 21, 9],
    ];
    const nAspect = mkSelect(H3_ASPECTS.map((a) => [a[0], a[0]]));
    nAspect.title = "Output aspect ratio: width x height is calculated from the megapixel target and rounded to a multiple of 32 px";
    const nMegapixels = mkInput("number", "megapixels");
    nMegapixels.min = 0.05; nMegapixels.max = 16; nMegapixels.step = 0.01;
    nMegapixels.title = "Target total megapixels (1 MP = 1024x1024 px); resulting width/height round to the 32 px grid";
    const nResolved = mkEl("div", "color:#bfe3ff;font:600 11px ui-monospace,Consolas,monospace;padding:2px 0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-height:18px;", "");
    const nOverlap = mkInput("number", "overlap"); nOverlap.min = 0; nOverlap.max = 39; nOverlap.step = 1;
    nOverlap.title = "Extend overlap in frames: previous take tail reused as context at each extend join (does not shorten timeline clips)";
    const nBase = mkInput("text", "project");
    nBase.title = "Project name = output/<Project_name>; refs/, stage_one/, stage_two/ and numbered project/final files are automatic";
    nodeParams.append(
        paramCell("ASPECT RATIO", nAspect), paramCell("MEGAPIXELS", nMegapixels),
        paramCell("RESOLUTION (mult of 32 px)", nResolved, true),
        paramCell("OVERLAP FRAMES", nOverlap),
        paramCell("PROJECT NAME", nBase, true)
    );
    nodeCard.insertBefore(nodeParams, nodeFoot);
    for (const el of [nAspect, nMegapixels, nOverlap, nBase]) {
        el.addEventListener("pointerdown", (e) => e.stopPropagation());
        el.addEventListener("wheel", (e) => e.stopPropagation());
    }
    function aspectEntry(name) {
        return H3_ASPECTS.find((a) => a[0] === name) || H3_ASPECTS[0];
    }
    function nearestAspectName(w, h) {
        const val = Math.log(Math.max(1, Number(w) || 1) / Math.max(1, Number(h) || 1));
        let best = H3_ASPECTS[0], bd = Infinity;
        for (const a of H3_ASPECTS) {
            const d = Math.abs(Math.log(a[1] / a[2]) - val);
            if (d < bd) { bd = d; best = a; }
        }
        return best[0];
    }
    function mpFromDims(w, h) { return Math.max(0, (Number(w) || 0) * (Number(h) || 0)) / (1024 * 1024); }
    function resolveAspectDims(aspectName, megapixels) {
        const a = aspectEntry(aspectName);
        const target = clamp(Number(megapixels) || 1, 0.05, 16) * 1024 * 1024;
        const scale = Math.sqrt(target / (a[1] * a[2]));
        const width = clamp(Math.round(a[1] * scale / 32) * 32, 32, 4096);
        const height = clamp(Math.round(a[2] * scale / 32) * 32, 32, 4096);
        return { width, height };
    }
    function updateResolvedLabel(w, h) {
        nResolved.textContent = `${w} x ${h} px | ${mpFromDims(w, h).toFixed(2)} MP`;
    }
    function syncNodeParams() {
        const idle = (el, v) => { if (document.activeElement !== el) el.value = v; };
        const w = alignDim(getNW("width", 1280), 1280);
        const h = alignDim(getNW("height", 720), 720);
        idle(nAspect, nearestAspectName(w, h));
        idle(nMegapixels, mpFromDims(w, h).toFixed(2));
        idle(nOverlap, clamp(int(getNW("overlap_frames", 39), 39), 0, 39));
        idle(nBase, String(getNW("project_name", "project") ?? "project"));
        updateResolvedLabel(w, h);
    }

    panel.className = "h3ed-inspector";
    panel.style.cssText = "";
    panelTabs.style.cssText = "";
    panelBody.style.cssText = "";
    previewWrap.className = "h3ed-preview-wrap";

    const editorOverlay = mkEl("div"); editorOverlay.className = "h3ed-overlay"; editorOverlay.style.display = "none";
    const editorHead = mkEl("div"); editorHead.className = "h3ed-topbar";
    const brand = mkEl("div"); brand.className = "h3ed-brand";
    const brandIcon = mkEl("div", "", "H3"); brandIcon.className = "h3ed-brand-icon";
    const editorTitle = mkEl("div", "", "H3 VIDEO EDITOR"); editorTitle.className = "h3ed-brand-title";
    const editorProject = mkEl("span", "", "base"); editorProject.className = "h3ed-project-pill";
    brand.append(brandIcon, editorTitle, editorProject);
    const topbarSpacer = mkEl("div"); topbarSpacer.className = "h3ed-topbar-spacer";
    const topActions = mkEl("div"); topActions.className = "h3ed-topbar-actions";
    const btnEditorSave = mkBtn("Save", "Save timeline + settings into the latest project_NNN.json");
    btnEditorSave.classList.add("primary");
    const btnEditorLoad = mkBtn("Load", "Load timeline + settings from the latest project_NNN.json");
    const btnEditorRefresh = mkBtn("Refresh", "Refresh project/cache status and preview takes");
    const btnEditorClose = mkBtn("Close (Esc)", "Close full-page editor (Esc)");
    btnEditorClose.classList.add("ghost");
    topActions.append(btnEditorSave, btnEditorLoad, btnEditorRefresh, btnEditorClose);
    editorHead.append(brand, topbarSpacer, topActions);
    btnEditorSave.onclick = () => btnSaveProj.click();
    btnEditorLoad.onclick = () => btnLoadProj.click();
    btnEditorRefresh.onclick = () => btnRefresh.click();
    const editorBody = mkEl("div"); editorBody.className = "h3ed-body";
    const centerCol = mkEl("div"); centerCol.className = "h3ed-center";
    const previewDock = mkEl("section"); previewDock.className = "h3ed-preview-dock"; previewDock.append(previewWrap);
    const timelineDock = mkEl("section"); timelineDock.className = "h3ed-timeline-dock";
    timelineDock.append(top, vscroll, scrollBar, hint, statusBar);
    centerCol.append(previewDock, timelineDock);
    editorBody.append(centerCol, panel);
    editorOverlay.append(editorHead, editorBody);

    function openEditor() {
        if (!editorOverlay.isConnected) document.body.append(editorOverlay);
        editorOverlay.style.display = "flex";
        editorOpen = true;
        try { editorProject.textContent = baseFolder() || "base"; } catch (e) { /* ignore */ }
        try { if (refreshUpscaleButton(true)) syncToWidget(false); } catch (e) { /* ignore */ }
        syncNodeParams();
        applyPanelTab();
        try { drawAll(); syncPreviewFrame(true); } catch (e) { /* ignore */ }
    }
    function closeEditor() {
        try { hideCtxMenu(); } catch (e) { /* ignore */ }
        editorOverlay.style.display = "none";
        if (editorOverlay.isConnected) editorOverlay.remove();
        editorOpen = false;
    }
    btnEditorClose.onclick = () => closeEditor();
    function applyResolutionSelector() {
        let aspect = String(nAspect.value || H3_ASPECTS[0][0]);
        if (!H3_ASPECTS.some((a) => a[0] === aspect)) aspect = H3_ASPECTS[0][0];
        nAspect.value = aspect;
        const mp = clamp(Number(nMegapixels.value) || 1, 0.05, 16);
        nMegapixels.value = String(Math.round(mp * 100) / 100);
        const d = resolveAspectDims(aspect, mp);
        setNW("width", d.width);
        setNW("height", d.height);
        updateResolvedLabel(d.width, d.height);
        syncToWidget(true);
        pollProject(false);
        drawAll();
    }
    nAspect.onchange = applyResolutionSelector;
    nMegapixels.onchange = applyResolutionSelector;
    nOverlap.onchange = () => {
        const v = clamp(int(nOverlap.value, 39), 0, 39); nOverlap.value = v;
        setNW("overlap_frames", v); syncToWidget(true); pollProject(false);
    };
    nBase.onchange = () => { changeBaseFolder(nBase.value); };

    // Split-preview divider drag.
    prevSplitDivider.addEventListener("pointerdown", (ev) => {
        ev.stopPropagation(); splitDragging = true;
        try { prevSplitDivider.setPointerCapture(ev.pointerId); } catch (e) { /* ignore */ }
    });
    window.addEventListener("pointermove", (ev) => {
        if (!splitDragging) return;
        const r = previewStage.getBoundingClientRect();
        splitPct = clamp(((ev.clientX - r.left) / Math.max(1, r.width)) * 100, 5, 95);
        syncPreviewFrame(true);
    });
    window.addEventListener("pointerup", () => { splitDragging = false; });
    window.addEventListener("pointercancel", () => { splitDragging = false; });

    const importFile = mkEl("input"); importFile.type = "file"; importFile.accept = ".json"; importFile.style.display = "none";
    const btnExport = mkBtn("Export", "Export timeline JSON"); const btnImport = mkBtn("Import", "Import timeline JSON");
    grpView.append(btnExport, btnImport, importFile);

    // ------------------------------------------------------------------ state
    function baseFolder() {
        const w = node.widgets?.find((x) => x.name === "project_name");
        return w ? String(w.value ?? "").trim() : "";
    }
    function alignDim(v, fallback) {
        let n = Number(v);
        if (!Number.isFinite(n)) n = fallback;
        n = clamp(n, 32, 4096);
        return clamp(Math.floor(n / 32 + 0.5) * 32, 32, 4096);
    }
    function snapDimWidgets() {
        for (const [name, fallback] of [["width", 1280], ["height", 720]]) {
            const w = node.widgets?.find((x) => x.name === name);
            if (!w) continue;
            if (!w.__h3dimGuard) {
                const prev = w.callback;
                w.callback = function (value, ...rest) {
                    const snapped = alignDim(value, fallback);
                    w.value = snapped;
                    return typeof prev === "function" ? prev.call(this, snapped, ...rest) : undefined;
                };
                w.__h3dimGuard = true;
            }
            const fixed = alignDim(w.value, fallback);
            if (Number(w.value) !== fixed) w.value = fixed;
        }
        // The node face is the compact preview card with native-looking
        // output parameters (width/height/overlap/project_name); keep the
        // underlying planner widgets hidden and serialized.
        for (const name of ["timeline_data",
                            "width", "height", "project_name",
                            "overlap_frames"]) {
            const w = node.widgets?.find((x) => x.name === name);
            if (!w) continue;
            w.hidden = true;
            if (w.options) w.options.hidden = true;
        }
    }
    function nodeSettings() {
        snapDimWidgets();
        const val = (name) => node.widgets?.find((x) => x.name === name)?.value;
        return {
            base_folder: baseFolder(),
            project_name: baseFolder(),
            width: alignDim(val("width"), 1280),
            height: alignDim(val("height"), 720),
            overlap_frames: clamp(int(val("overlap_frames"), 39), 0, 39),
            audio_mode: state.audio_mode,
        };
    }
    function syncToWidget(dirty = true) {
        const notes = Array.isArray(lastNormRepairNotes) ? lastNormRepairNotes.slice() : [];
        lastNormRepairNotes = [];
        const extra = [];
        repairExtendGeometry(state.prompts, extra);
        for (const n of extra) if (!notes.includes(n)) notes.push(n);
        if (notes.length) {
            try {
                statusText.style.color = "#ffcf8a";
                statusText.textContent = "Extend grid snapped (" + EXTEND_BLOCK + "f blocks): " + notes.join(", ") + " — total " + fmtFramesSec(state.duration_frames);
            } catch (e) { /* status not ready */ }
        }
        syncDuration(state);
        previewSeek.max = String(Math.max(0, state.duration_frames));
        playhead = clamp(Number(playhead) || 0, 0, Math.max(0, state.duration_frames));
        if (dirty) projectDirty = true;
        dataWidget.value = JSON.stringify(state);
        try { dataWidget.callback?.(dataWidget.value); } catch (e) { /* ignore */ }
        try { node.setDirtyCanvas?.(true, true); } catch (e) { /* ignore */ }
        try { app.graph?.setDirtyCanvas?.(true, true); } catch (e) { /* ignore */ }
    }
    function snapshotState() {
        try { syncDuration(state); } catch (e) { /* ignore */ }
        return JSON.stringify(state);
    }
    function resetHistory() {
        undoStack = [];
        redoStack = [];
        historyLast = snapshotState();
        updateHistoryButtons();
    }
    function updateHistoryButtons() {
        if (btnUndo) {
            btnUndo.disabled = !undoStack.length;
            btnUndo.title = undoStack.length
                ? "Undo last timeline change (Ctrl+Z) - " + undoStack.length + " step(s) in history"
                : "Nothing to undo";
        }
        if (btnRedo) {
            btnRedo.disabled = !redoStack.length;
            btnRedo.title = redoStack.length
                ? "Redo undone timeline change (Ctrl+Y / Ctrl+Shift+Z) - " + redoStack.length + " step(s)"
                : "Nothing to redo";
        }
    }
    function commit(redraw = true, recordHistory = true) {
        const snap = snapshotState();
        if (recordHistory) {
            if (!historyLast) {
                historyLast = snap;
            } else if (snap !== historyLast) {
                undoStack.push(historyLast);
                if (undoStack.length > HISTORY_LIMIT) undoStack.shift();
                redoStack = [];
                historyLast = snap;
            }
        } else {
            historyLast = snap;
        }
        syncToWidget(true);
        if (redraw) { refreshFields(); drawAll(); }
        updateHistoryButtons();
    }
    function applyHistorySnapshot(snap) {
        drag = null;
        try { stopPreview(); } catch (e) { /* ignore */ }
        state = normState(snap);
        if (sel?.type === "prompt" && !state.prompts.some((p) => p.id === sel.id)) sel = null;
        if (selectedPartId && !(selectedPrompt() && activePartList(selectedPrompt()).some((pt) => pt.id === selectedPartId))) selectedPartId = null;
        if (sel?.type === "icv" && !state.ic_video.some((c) => c.id === sel.id)) sel = null;
        if (sel?.type === "audio" && !state.ic_audio_tracks.some((tr) => tr.clips.some((c) => c.id === sel.id))) sel = null;
        prunePromptSel();
        if (!state.speakers.some((sp) => sp.id === activeSpeakerId)) activeSpeakerId = state.speakers[0]?.id || null;
        syncToWidget(true);
        refreshFields();
        drawAll();
        try { rebuildSpeakers(); loadScene(); ensureAllMediaLimits(); scheduleSpeakerTurns(); } catch (e) { /* ignore */ }
        try { syncPreviewFrame(true); } catch (e) { /* ignore */ }
    }
    function undo() {
        if (!undoStack.length) {
            statusText.style.color = "#8fa0b4";
            statusText.textContent = "Nothing to undo.";
            updateHistoryButtons();
            return false;
        }
        const cur = snapshotState();
        const prev = undoStack.pop();
        redoStack.push(cur);
        if (redoStack.length > HISTORY_LIMIT) redoStack.shift();
        historyLast = prev;
        applyHistorySnapshot(prev);
        historyLast = snapshotState();
        updateHistoryButtons();
        statusText.style.color = "#e8eaee";
        statusText.textContent = "Undid last change" + (undoStack.length ? " (" + undoStack.length + " more in history)" : "") + ".";
        return true;
    }
    function redo() {
        if (!redoStack.length) {
            statusText.style.color = "#8fa0b4";
            statusText.textContent = "Nothing to redo.";
            updateHistoryButtons();
            return false;
        }
        const cur = snapshotState();
        const next = redoStack.pop();
        undoStack.push(cur);
        if (undoStack.length > HISTORY_LIMIT) undoStack.shift();
        historyLast = next;
        applyHistorySnapshot(next);
        historyLast = snapshotState();
        updateHistoryButtons();
        statusText.style.color = "#e8eaee";
        statusText.textContent = "Redid change" + (redoStack.length ? " (" + redoStack.length + " more)" : "") + ".";
        return true;
    }
    function icReferenceVideoOffset() {
        return controlFlagsFrom(state.controlnet).in_ref && !state.ic_video_off &&
            Array.isArray(state.ic_video) && state.ic_video.length ? 1 : 0;
    }
    function selectedPrompt() {
        if (!sel || sel.type !== "prompt") return null;
        return state.prompts.find((p) => p.id === sel.id) || null;
    }
    function selectedPromptIds() {
        return state.prompts.filter((p) => promptSel.has(p.id)).map((p) => p.id);
    }
    function updateCutModeUi() {
        btnCutMode.classList.toggle("active", cutMode);
        btnCutMode.textContent = cutMode ? "Cut mode: ON" : "Cut mode: OFF";
        btnSnapCuts.textContent = snapCuts ? "Snap cuts: ON" : "Snap cuts: OFF";
        btnSnapCuts.classList.toggle("active", snapCuts);
    }
    function selectOnlyPrompt(id) {
        if (sel && sel.type === "prompt" && sel.id !== id) selectedPartId = null;
        sel = id ? { type: "prompt", id } : null;
        promptSel = new Set(id ? [id] : []);
    }
    function prunePromptSel() {
        const alive = new Set(state.prompts.map((p) => p.id));
        promptSel = new Set([...promptSel].filter((id) => alive.has(id)));
        if (sel?.type === "prompt" && !alive.has(sel.id)) {
            sel = promptSel.size ? { type: "prompt", id: [...promptSel][0] } : null;
        }
        if (sel?.type === "prompt" && !promptSel.size) promptSel.add(sel.id);
    }
    function selectedIcv() {
        if (!sel || sel.type !== "icv") return null;
        return state.ic_video.find((c) => c.id === sel.id) || null;
    }
    function selectedAudio() {
        if (!sel || sel.type !== "audio") return null;
        for (const tr of state.ic_audio_tracks) {
            const c = tr.clips.find((x) => x.id === sel.id);
            if (c) return { track: tr, clip: c };
        }
        return null;
    }
    function activeSpeaker() { return state.speakers.find((s) => s.id === activeSpeakerId) || null; }
    function speakerTurnSegments(clip) {
        const t0 = clip.start / FPS, t1 = clip.end / FPS;
        const segs = [];
        for (const turn of speakerTurns) {
            if (turn.end <= t0 || turn.start >= t1) continue;
            const sp = state.speakers[turn.speaker];
            if (!sp) continue;
            const a = Math.max(clip.start, turn.start * FPS);
            const b = Math.min(clip.end, turn.end * FPS);
            if (b > a) segs.push({ a, b, sp });
        }
        return segs;
    }
    function speakerAtFrame(frame) {
        const t = frame / FPS;
        for (const turn of speakerTurns) {
            if (t >= turn.start && t < turn.end) {
                const sp = state.speakers[turn.speaker];
                if (sp) return sp;
            }
        }
        return null;
    }
    function speakerTurnsVoiceSig() {
        return JSON.stringify(state.speakers.filter((s) => s.voice).map((s) => [s.id, s.voice]));
    }
    function scheduleSpeakerTurns() {
        clearTimeout(speakerTurnsTimer);
        speakerTurnsTimer = setTimeout(() => { fetchSpeakerTurns(); }, 350);
    }
    async function fetchSpeakerTurns() {
        const sig = speakerTurnsVoiceSig();
        if (!state.speakers.some((s) => s.voice)) {
            speakerTurnsKey = sig; speakerTurns = [];
            try { drawCanvas(); } catch (e) { /* ignore */ }
            return;
        }
        if (sig === speakerTurnsKey && speakerTurns.length) return;
        speakerTurnsKey = sig;
        try {
            const res = await api.fetchApi("/h3studio/timeline/speaker_turns", {
                method: "POST", headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ timeline: state }),
            });
            if (!res || !res.ok) throw new Error("HTTP " + (res ? res.status : "network"));
            const d = await res.json();
            if (speakerTurnsVoiceSig() !== sig) return;
            speakerTurns = Array.isArray(d.turns) ? d.turns : [];
        } catch (e) {
            speakerTurns = [];
        }
        try { drawCanvas(); } catch (e) { /* ignore */ }
    }

    // ---------------------------------------------------------- project cache
    function fmtSummary(p) {
        if (!p || !p.summary) return "Project cache: no project_NNN.json yet — Run to generate";
        const s = p.summary, total = Number(s.total_chunks) || 0;
        if (!total) return "Project cache: 0 planned chunks" + (p.final?.exists ? " · final ready" : "");
        const parts = [`${s.ready_chunks}/${total} generated (${Math.round((Number(s.progress) || 0) * 100)}%)`];
        if (s.decoded_chunks) parts.push(s.decoded_chunks + " decoded");
        if (s.latent_chunks) parts.push(s.latent_chunks + " latent");
        if (s.cached_chunks) parts.push(s.cached_chunks + " cached");
        if (s.pending_chunks) parts.push(s.pending_chunks + " pending");
        if (s.error_chunks) parts.push(s.error_chunks + " error");
        if (p.final?.path) parts.push("final: " + (p.final.exists === false ? "missing" : "ready"));
        return parts.join(" · ");
    }
    async function pollProject(force = false) {
        const base = baseFolder();
        const url = "/h3studio/timeline/project?light=1&base_folder=" + encodeURIComponent(base) + "&t=" + Date.now();
        try {
            const res = await api.fetchApi(url);
            if (!res || !res.ok) throw new Error("HTTP " + (res ? res.status : "network"));
            const d = await res.json();
            project = (d && !d.missing && d.kind === "timeline") ? d : null;
            statusText.style.color = "#e8eaee";
            statusText.textContent = fmtSummary(project) + (projectDirty ? " · timeline edited — Run to refresh" : "");
            fetchPreviewManifest(false);
        } catch (e) {
            if (force) {
                statusText.style.color = "#ff9a9a";
                statusText.textContent = "Project status error: " + (e.message || e);
            }
        }
    }
    projectTimer = setInterval(() => { if (projectAlive && !document.hidden) pollProject(false); }, 3000);
    btnRefresh.onclick = async () => {
        statusText.textContent = "Project cache: refreshing..."; statusText.style.color = "#c8d0db";
        await pollProject(true);
        if (statusText.style.color !== "#ff9a9a") {
            const d = new Date();
            statusText.textContent += " · updated " + [d.getHours(), d.getMinutes(), d.getSeconds()].map((x) => String(x).padStart(2, "0")).join(":");
        }
    };
    async function saveProjectTo(base, opts = {}) {
        const b = base || baseFolder();
        if (!b) throw new Error("base folder is empty");
        const res = await api.fetchApi("/h3studio/timeline/project", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ base_folder: b, timeline: state, settings: nodeSettings() }),
        });
        const d = await res.json();
        if (!res.ok) throw new Error(d.error || ("HTTP " + res.status));
        if (!opts.keepDirty) projectDirty = false;
        return d;
    }
    async function fetchProjectFor(base) {
        const res = await api.fetchApi("/h3studio/timeline/project?base_folder=" + encodeURIComponent(base) + "&t=" + Date.now());
        const d = await res.json();
        return (d && !d.missing && d.kind === "timeline" && d.timeline) ? d : null;
    }
    function adoptProjectTimeline(d) {
        stopPreview();
        state = normState(d.timeline);
        resetHistory();
        sel = null; promptSel = new Set(); selectedPartId = null;
        activeSpeakerId = state.speakers[0]?.id || null;
        view.start = 0;
        speakerTurnsKey = "";
        projectDirty = false;
        commit(true);
        rebuildSpeakers(); loadScene(); ensureAllMediaLimits(); scheduleSpeakerTurns();
        previewCardKey = ""; previewLastTakeKey = ""; previewLastMode = ""; splitTakeKey = "";
        previewLastTs = 0;
    }
    let baseSwitching = false;
    async function changeBaseFolder(rawValue) {
        if (baseSwitching) return;
        const raw = cleanPath(rawValue);
        const newBase = (baseNameNoExt(raw) ? raw : "base").replace(/\\/g, "/").replace(/^\/+|\/+$/g, "") || "base";
        const oldBase = baseFolder();
        nBase.value = newBase;
        if (newBase === oldBase) { syncNodeParams(); return; }
        baseSwitching = true;
        statusText.style.color = "#c8d0db";
        statusText.textContent = "Switching project folder -> " + newBase + "...";
        try {
            if (oldBase && projectDirty) {
                await saveProjectTo(oldBase);
            }
            setNW("project_name", newBase);
            const d = await fetchProjectFor(newBase);
            if (d) {
                adoptProjectTimeline(d);
                statusText.style.color = "#e8eaee";
                statusText.textContent = "Switched project: loaded " + newBase + "/project_NNN.json";
            } else {
                await saveProjectTo(newBase);
                projectDirty = false;
                statusText.style.color = "#e8eaee";
                statusText.textContent = "New project folder: " + newBase + " (saved current timeline to project_001.json)";
            }
            try { editorProject.textContent = newBase; } catch (e) { /* ignore */ }
            previewCardKey = ""; previewLastTakeKey = ""; previewLastMode = ""; splitTakeKey = "";
            syncNodeParams();
            await pollProject(true);
            fetchPreviewManifest(true);
            drawAll(); refreshFields();
        } catch (e) {
            statusText.style.color = "#ff9a9a";
            statusText.textContent = "Folder switch failed: " + (e.message || e);
            nBase.value = oldBase;
            setNW("project_name", oldBase);
            syncNodeParams();
        } finally {
            baseSwitching = false;
        }
    }
    btnSaveProj.onclick = async () => {
        try {
            await saveProjectTo(baseFolder());
            await pollProject(false);
        } catch (e) { statusText.style.color = "#ff9a9a"; statusText.textContent = "Save project failed: " + (e.message || e); }
    };
    btnLoadProj.onclick = async () => {
        const base = baseFolder();
        try {
            const d = await fetchProjectFor(base);
            if (!d) throw new Error("no saved project");
            adoptProjectTimeline(d);
            await pollProject(false);
            fetchPreviewManifest(true);
        } catch (e) { statusText.style.color = "#ff9a9a"; statusText.textContent = "Load project failed: " + (e.message || e); }
    };

    // ------------------------------------------------------------- speakers
    function rebuildSpeakers() {
        speakersList.innerHTML = "";
        if (!state.speakers.length) speakersList.append(mkLabel("No speakers — optional. Add a scene image and speaker crops/uploads, or use plain reference pictures.", "color:#7d8796;white-space:normal;"));
        for (const sp of state.speakers) {
            const card = mkEl("div", "border-left:3px solid " + sp.color + ";background:" + (sp.id === activeSpeakerId ? "#262b33" : "#1d2026") + ";border-radius:4px;padding:4px 5px;display:flex;flex-direction:column;gap:3px;");
            const head = mkEl("div", "display:flex;gap:4px;align-items:center;");
            const col = mkInput("color", "", "width:22px;height:20px;padding:0;border:none;background:none;");
            col.value = /^#[0-9a-fA-F]{6}$/.test(sp.color) ? sp.color : PALETTE[0];
            const name = mkInput("text", "name", "flex:1;"); name.value = sp.name;
            const del = mkBtn("x", "Remove speaker");
            head.append(col, name, del);
            const voice = mkInput("text", "voice path (optional)", "flex:1;min-width:120px;");
            voice.value = sp.voice;
            const voiceRow = mkEl("div", "display:flex;gap:4px;align-items:center;");
            voiceRow.append(mkLabel("Voice"), voice, attachFile(voice, "audio/*", () => { sp.voice = voice.value.trim(); commit(true); scheduleSpeakerTurns(); }));
            const image = mkInput("text", "uploaded image path (optional)", "flex:1;min-width:120px;");
            image.value = sp.image;
            const imgRow = mkEl("div", "display:flex;gap:4px;align-items:center;");
            imgRow.append(mkLabel("Image"), image, attachFile(image, "image/*", () => { sp.image = image.value.trim(); commit(true); rebuildSpeakers(); drawScene(); }));
            const desc = mkInput("text", "description / speaker line", "width:100%;");
            desc.value = sp.description;
            const foot = mkEl("div", "display:flex;gap:5px;align-items:center;flex-wrap:wrap;");
            const cropTxt = sp.crop
                ? ("scene crop · " + Math.round((sp.crop[2] - sp.crop[0]) * 100) + "% x " + Math.round((sp.crop[3] - sp.crop[1]) * 100) + "%")
                : (sp.image ? "using uploaded image" : "no reference yet");
            const mi = mkLabel(cropTxt, "color:#7d8796;font-size:11px;");
            const clr = mkBtn("Reset crop"); clr.style.padding = "1px 6px"; clr.style.fontSize = "11px";
            clr.title = "Remove this speaker's scene crop frame";
            clr.onclick = () => { sp.crop = null; commit(true); rebuildSpeakers(); drawScene(); };
            foot.append(mi, clr);
            if (sp.image) {
                const clrImg = mkBtn("Clear image"); clrImg.style.padding = "1px 6px"; clrImg.style.fontSize = "11px";
                clrImg.title = "Clear uploaded image (falls back to scene crop)";
                clrImg.onclick = () => { sp.image = ""; image.value = ""; commit(true); rebuildSpeakers(); drawScene(); };
                foot.append(clrImg);
            }
            card.append(head, voiceRow, imgRow, desc, foot);
            card.onpointerdown = () => { if (activeSpeakerId !== sp.id) { activeSpeakerId = sp.id; rebuildSpeakers(); drawScene(); } };
            col.oninput = () => { sp.color = col.value; syncToWidget(true); rebuildSpeakers(); drawScene(); drawCanvas(); };
            name.oninput = () => { sp.name = name.value; syncToWidget(true); drawCanvas(); };
            voice.oninput = () => { sp.voice = voice.value.trim(); syncToWidget(true); drawCanvas(); scheduleSpeakerTurns(); };
            image.oninput = () => { sp.image = image.value.trim(); syncToWidget(true); };
            image.onchange = () => { sp.image = image.value.trim(); commit(true); rebuildSpeakers(); drawScene(); };
            desc.oninput = () => { sp.description = desc.value; syncToWidget(true); };
            del.onclick = () => {
                state.speakers = state.speakers.filter((x) => x.id !== sp.id);
                if (activeSpeakerId === sp.id) activeSpeakerId = state.speakers[0]?.id || null;
                commit(true); rebuildSpeakers(); drawScene(); scheduleSpeakerTurns();
            };
            speakersList.append(card);
        }
        // refs list
        refsBox.innerHTML = "";
        for (const r of state.refs) {
            const row = mkEl("div", "display:flex;gap:4px;align-items:center;");
            const p = mkInput("text", "reference image path", "flex:1;"); p.value = r.path;
            p.onchange = () => { r.path = p.value.trim(); commit(true); };
            const del = mkBtn("x");
            del.onclick = () => { state.refs = state.refs.filter((x) => x.id !== r.id); commit(true); rebuildSpeakers(); };
            row.append(mkLabel("Ref"), p, attachFile(p, "image/*", () => { r.path = p.value.trim(); commit(true); rebuildSpeakers(); }), del);
            refsBox.append(row);
        }
        drawScene();
    }

    // ----------------------------------------------------------- scene crop
    let sceneImg = null, sceneImgPath = "";
    function loadScene() {
        const path = (state.scene || "").trim();
        sceneIn.value = state.scene || "";
        if (!path) { sceneImg = null; sceneImgPath = ""; drawScene(); return; }
        const im = new Image();
        im.onload = () => { if ((state.scene || "").trim() === path) { sceneImg = im; sceneImgPath = path; drawScene(); } };
        im.onerror = () => { sceneImg = null; drawScene(); };
        im.src = "/h3studio/timeline/image?path=" + encodeURIComponent(path) + "&t=" + Date.now();
    }
    function sceneContentRect() {
        const W = sceneCanvas.width, H = sceneCanvas.height;
        if (!sceneImg || !sceneImg.width || !sceneImg.height) return { x: 0, y: 0, w: W, h: H };
        const k = Math.min(W / sceneImg.width, H / sceneImg.height);
        const dw = sceneImg.width * k, dh = sceneImg.height * k;
        return { x: (W - dw) / 2, y: (H - dh) / 2, w: dw, h: dh };
    }
    function cropHandles(c) {
        const mx = (c[0] + c[2]) / 2, my = (c[1] + c[3]) / 2;
        return [
            { name: "nw", x: c[0], y: c[1] }, { name: "n", x: mx, y: c[1] },
            { name: "ne", x: c[2], y: c[1] }, { name: "e", x: c[2], y: my },
            { name: "se", x: c[2], y: c[3] }, { name: "s", x: mx, y: c[3] },
            { name: "sw", x: c[0], y: c[3] }, { name: "w", x: c[0], y: my },
        ];
    }
    function drawScene() {
        const W = sceneCanvas.width, H = sceneCanvas.height;
        sctx.fillStyle = "#111317"; sctx.fillRect(0, 0, W, H);
        const rect = sceneContentRect();
        if (sceneImg) {
            sctx.drawImage(sceneImg, rect.x, rect.y, rect.w, rect.h);
        } else {
            sctx.fillStyle = "#6c7686"; sctx.font = "11px sans-serif";
            sctx.fillText(state.scene ? "scene image not loaded" : "no scene image", 8, 16);
        }
        for (const sp of state.speakers) {
            if (!sp.crop) continue;
            const isAct = sp.id === activeSpeakerId;
            const x = rect.x + sp.crop[0] * rect.w;
            const y = rect.y + sp.crop[1] * rect.h;
            const w = Math.max(1, (sp.crop[2] - sp.crop[0]) * rect.w);
            const h = Math.max(1, (sp.crop[3] - sp.crop[1]) * rect.h);
            sctx.save();
            sctx.fillStyle = sp.color; sctx.globalAlpha = isAct ? 0.16 : 0.07;
            sctx.fillRect(x, y, w, h);
            sctx.globalAlpha = 1; sctx.strokeStyle = sp.color;
            sctx.lineWidth = isAct ? 2 : 1;
            if (!isAct) { sctx.setLineDash([4, 3]); }
            sctx.strokeRect(x + 0.5, y + 0.5, Math.max(0, w - 1), Math.max(0, h - 1));
            sctx.setLineDash([]);
            if (isAct) {
                sctx.fillStyle = sp.color;
                for (const hd of cropHandles(sp.crop)) {
                    const hx = rect.x + hd.x * rect.w, hy = rect.y + hd.y * rect.h;
                    sctx.fillRect(hx - 4, hy - 4, 8, 8);
                    sctx.strokeStyle = "#0b0f14"; sctx.lineWidth = 1;
                    sctx.strokeRect(hx - 4, hy - 4, 8, 8);
                }
            }
            sctx.restore();
        }
        sctx.globalAlpha = 1;
        const sp = activeSpeaker();
        if (!sp) maskInfo.textContent = "Add/select a speaker, then drag on the scene to draw a crop frame";
        else if (!state.scene) maskInfo.textContent = sp.name + ": add a scene image first, or upload Image below";
        else if (!sceneImg) maskInfo.textContent = sp.name + ": scene image not loaded";
        else if (sp.image) maskInfo.textContent = sp.name + ": using uploaded image (clear it to use scene crop)";
        else if (sp.crop) maskInfo.textContent = sp.name + ": drag inside crop to move · handles resize · drag outside to redraw";
        else maskInfo.textContent = sp.name + ": drag on the scene to draw a crop frame";
    }
    function scenePos(ev) {
        const r = sceneCanvas.getBoundingClientRect();
        const cx = clamp((ev.clientX - r.left) / Math.max(1, r.width) * sceneCanvas.width, 0, sceneCanvas.width);
        const cy = clamp((ev.clientY - r.top) / Math.max(1, r.height) * sceneCanvas.height, 0, sceneCanvas.height);
        const rect = sceneContentRect();
        return [clamp((cx - rect.x) / Math.max(1, rect.w), 0, 1),
                clamp((cy - rect.y) / Math.max(1, rect.h), 0, 1)];
    }
    let cropDrag = null;
    sceneCanvas.addEventListener("pointerdown", (ev) => {
        ev.stopPropagation(); ev.preventDefault();
        const sp = activeSpeaker();
        if (!sp || !sceneImg) return;
        const p = scenePos(ev);
        const rect = sceneContentRect();
        if (sp.crop) {
            const px = p[0] * rect.w + rect.x, py = p[1] * rect.h + rect.y;
            let bestH = null, bestD = 11;
            for (const hd of cropHandles(sp.crop)) {
                const hx = hd.x * rect.w + rect.x, hy = hd.y * rect.h + rect.y;
                const d = Math.hypot(px - hx, py - hy);
                if (d <= bestD) { bestD = d; bestH = hd.name; }
            }
            if (bestH) {
                cropDrag = { sp, mode: "resize", handle: bestH, orig: sp.crop.slice() };
            } else if (p[0] >= sp.crop[0] && p[0] <= sp.crop[2] &&
                       p[1] >= sp.crop[1] && p[1] <= sp.crop[3]) {
                cropDrag = { sp, mode: "move", start: p, orig: sp.crop.slice() };
            } else {
                cropDrag = { sp, mode: "new", start: p };
                sp.crop = [p[0], p[1], p[0], p[1]];
            }
        } else {
            cropDrag = { sp, mode: "new", start: p };
            sp.crop = [p[0], p[1], p[0], p[1]];
        }
        try { sceneCanvas.setPointerCapture(ev.pointerId); } catch (e) { /* ignore */ }
        drawScene();
    });
    sceneCanvas.addEventListener("pointermove", (ev) => {
        if (!cropDrag) return;
        ev.stopPropagation(); ev.preventDefault();
        const p = scenePos(ev);
        const { sp } = cropDrag;
        if (cropDrag.mode === "new") {
            const x0 = Math.min(cropDrag.start[0], p[0]);
            const y0 = Math.min(cropDrag.start[1], p[1]);
            const x1 = Math.max(cropDrag.start[0], p[0]);
            const y1 = Math.max(cropDrag.start[1], p[1]);
            if (x1 - x0 >= 0.008 && y1 - y0 >= 0.008) sp.crop = [x0, y0, x1, y1];
        } else if (cropDrag.mode === "move") {
            const o = cropDrag.orig;
            const w = o[2] - o[0], h = o[3] - o[1];
            const nx = clamp(o[0] + (p[0] - cropDrag.start[0]), 0, 1 - w);
            const ny = clamp(o[1] + (p[1] - cropDrag.start[1]), 0, 1 - h);
            sp.crop = [nx, ny, nx + w, ny + h];
        } else if (cropDrag.mode === "resize") {
            const o = cropDrag.orig;
            let x0 = o[0], y0 = o[1], x1 = o[2], y1 = o[3];
            const hd = cropDrag.handle || "";
            if (hd.includes("w")) x0 = clamp(p[0], 0, x1 - 0.01);
            if (hd.includes("e")) x1 = clamp(p[0], x0 + 0.01, 1);
            if (hd.includes("n")) y0 = clamp(p[1], 0, y1 - 0.01);
            if (hd.includes("s")) y1 = clamp(p[1], y0 + 0.01, 1);
            sp.crop = [x0, y0, x1, y1];
        }
        drawScene();
    });
    const endCropDrag = (ev) => {
        if (!cropDrag) return;
        try { ev?.stopPropagation?.(); } catch (e) { /* ignore */ }
        const sp = cropDrag.sp;
        cropDrag = null;
        if (sp) sp.crop = parseCrop(sp.crop) || sp.crop;
        commit(true); rebuildSpeakers(); drawScene();
    };
    sceneCanvas.addEventListener("pointerup", endCropDrag);
    sceneCanvas.addEventListener("pointercancel", endCropDrag);
    sceneCanvas.addEventListener("wheel", (ev) => ev.stopPropagation());
    btnClearMask.onclick = () => {
        const sp = activeSpeaker(); if (!sp) return;
        sp.crop = null; commit(true); rebuildSpeakers(); drawScene();
    };

    // --------------------------------------------------------------- timeline
    function rowsFor() {
        const rows = [];
        let y = RULER_H;
        rows.push({ type: "prompt", y, h: PROMPT_H, clips: state.prompts });
        y += PROMPT_H + GAP;
        rows.push({ type: "icv", y, h: VROW_H, clips: [] });
        y += VROW_H + GAP;
        // IC VIDEO AUDIO is always shown for video clips and locked to the
        // parent IC Video clip; probing only supplies its audio status.
        const embAudio = embeddedAudioClips();
        if (embAudio.length) {
            rows.push({ type: "icvaudio", y, h: AROW_H, clips: embAudio });
            y += AROW_H + GAP;
        }
        for (let ti = 0; ti < state.ic_audio_tracks.length; ti++) {
            rows.push({ type: "audio", y, h: AROW_H, trackIndex: ti, clips: state.ic_audio_tracks[ti].clips });
            y += AROW_H + GAP;
        }
        // Dashed drop target for moving a clip onto a brand-new IC Audio track.
        rows.push({ type: "newaudio", y, h: AROW_H, clips: [] });
        y += AROW_H + GAP;
        return { rows, total: y + 4 };
    }
    function fitPxPerFrame() {
        const W = Math.max(240, Math.floor(canvas.clientWidth || 800));
        return Math.max(0.0001, (W - 16) / Math.max(1, state.duration_frames));
    }
    function minZoomPxPerFrame() {
        return Math.max(0.0001, fitPxPerFrame() * MIN_ZOOM_RATIO);
    }
    function visibleFrames() {
        const W = Math.max(240, Math.floor(canvas.clientWidth || 800));
        return Math.max(1, (W - 16) / Math.max(0.0001, view.pxPerFrame));
    }
    function ensureView() {
        const dur = Math.max(1, state.duration_frames);
        const vis = visibleFrames();
        const minPx = Math.min(30, minZoomPxPerFrame());
        view.pxPerFrame = clamp(view.pxPerFrame, minPx, 30);
        view.start = clamp(view.start, 0, Math.max(0, dur - vis));
    }
    function resetView() {
        const fit = fitPxPerFrame();
        view.start = 0;
        // Short timelines fit whole; long timelines open at a readable ~1.5 px/frame.
        view.pxPerFrame = clamp(Math.max(1.5, fit), Math.min(30, minZoomPxPerFrame()), 30);
    }
    function zoomToSlider(px) {
        const lo = Math.min(30, minZoomPxPerFrame()), hi = 30;
        if (hi <= lo) return 0;
        const t = (Math.log(clamp(px, lo, hi)) - Math.log(lo)) / (Math.log(hi) - Math.log(lo));
        return Math.round(clamp(t, 0, 1) * 100);
    }
    function sliderToZoom(v) {
        const lo = Math.min(30, minZoomPxPerFrame()), hi = 30;
        const t = clamp(Number(v) / 100, 0, 1);
        return Math.exp(Math.log(lo) + t * (Math.log(hi) - Math.log(lo)));
    }
    function applyZoom(nextPx, anchorPx = null) {
        const lo = Math.min(30, minZoomPxPerFrame());
        const oldPx = view.pxPerFrame;
        const px = clamp(nextPx, lo, 30);
        if (anchorPx != null && oldPx > 0) {
            const fAt = view.start + (anchorPx - 8) / oldPx;
            view.pxPerFrame = px;
            view.start = Math.max(0, fAt - (anchorPx - 8) / px);
        } else {
            view.pxPerFrame = px;
        }
        drawAll();
    }
    function xOf(frame) { return layout.left + (frame - layout.viewStart) * layout.pxPerFrame; }
    // DOM widgets live inside ComfyUI's zoomed canvas transform: canvas.clientWidth
    // is the untransformed layout width while getBoundingClientRect() is scaled
    // visually.  Convert screen pixels -> layout pixels by the rect scale.
    function canvasPos(ev) {
        const r = canvas.getBoundingClientRect();
        const sx = r.width > 0 ? (canvas.clientWidth / r.width) : 1;
        const sy = r.height > 0 ? (canvas.clientHeight / r.height) : 1;
        return { x: (ev.clientX - r.left) * sx, y: (ev.clientY - r.top) * sy, sx, sy };
    }
    function frameAt(ev) {
        const p = canvasPos(ev);
        return layout.viewStart + (p.x - layout.left) / layout.pxPerFrame;
    }
    function rowAt(ev) {
        const p = canvasPos(ev);
        const y = p.y;
        for (const row of layout.rows) if (y >= row.y && y <= row.y + row.h) return row;
        return null;
    }
    function roundRect(c, x, y, w, h, r) {
        r = Math.min(r, w / 2, h / 2);
        c.beginPath(); c.moveTo(x + r, y);
        c.arcTo(x + w, y, x + w, y + h, r); c.arcTo(x + w, y + h, x, y + h, r);
        c.arcTo(x, y + h, x, y, r); c.arcTo(x, y, x + w, y, r); c.closePath();
    }
    function promptIcons(clip) {
        const icons = [];
        if (state.ic_video.some((c) => c.start < clip.end && (c.end == null || c.end > clip.start))) icons.push("ICV");
        if (state.ic_audio_tracks.some((tr) => tr.clips.some((c) => c.start < clip.end && c.end > clip.start)) ||
            state.speakers.some((s) => s.voice)) icons.push("ICA");
        const ownRefs = clip.refs?.length || 0;
        const ownVideos = clip.videos?.length || 0;
        const ownAudios = clip.audios?.length || 0;
        const ownMods = clip.refmods?.length || 0;
        const pics = (ownRefs || ownVideos || ownAudios || ownMods) ? ownRefs : globalRefEntries(state).length;
        if (pics) icons.push("P" + Math.min(pics, 9) + (pics > 9 ? "+" : ""));
        if (ownVideos) icons.push("V" + ownVideos);
        if (ownAudios) icons.push("A" + ownAudios);
        if (ownMods) icons.push("M" + ownMods);
        return icons;
    }
    const clipThumbs = new Map();
    function clipThumb(path) {
        const key = String(path || "").trim();
        if (!key) return null;
        let im = clipThumbs.get(key);
        if (!im) {
            im = new Image();
            im.onload = () => { try { drawCanvas(); } catch (e) { /* ignore */ } };
            im.onerror = () => { /* placeholder stays */ };
            im.src = "/h3studio/timeline/image?path=" + encodeURIComponent(key);
            clipThumbs.set(key, im);
        }
        return im;
    }
    function drawBlock(x0, x1, y, h, fill, border, selected, title, sub, badges = []) {
        const w = Math.max(2, x1 - x0);
        roundRect(ctx, x0, y, w, h, 4);
        ctx.fillStyle = fill; ctx.fill();
        ctx.strokeStyle = selected ? "#ffffff" : border; ctx.lineWidth = selected ? 2 : 1; ctx.stroke();
        if (w > 10) {
            ctx.fillStyle = selected ? "rgba(255,255,255,0.9)" : "rgba(255,255,255,0.32)";
            ctx.fillRect(x0 + 2, y + 5, 3, h - 10);
            ctx.fillRect(x1 - 5, y + 5, 3, h - 10);
        }
        ctx.save(); ctx.beginPath(); ctx.rect(x0 + 1, y, Math.max(0, w - 2), h); ctx.clip();
        ctx.fillStyle = "#f2f5fa"; ctx.font = "bold 11px sans-serif"; ctx.textBaseline = "top";
        let tx = x0 + 7;
        for (const b of badges) {
            const bw = Math.max(15, 6 + String(b).length * 6);
            ctx.fillStyle = "rgba(255,255,255,0.14)"; roundRect(ctx, tx, y + 3, bw, 13, 2); ctx.fill();
            ctx.fillStyle = "#9fd3ff"; ctx.font = "bold 9px sans-serif"; ctx.fillText(b, tx + 3, y + 5);
            tx += bw + 2;
        }
        ctx.fillStyle = "#f2f5fa"; ctx.font = "bold 11px sans-serif";
        ctx.fillText(title, tx, y + 3);
        ctx.font = "10px sans-serif"; ctx.fillStyle = "rgba(232,238,246,0.82)";
        ctx.fillText(sub, x0 + 7, y + 18);
        if (h > 38) ctx.fillText((badges.length ? "" : "") + (title ? "" : ""), x0 + 7, y + 32);
        ctx.restore();
    }
    function updateTrackRail() {
        if (!trackRail || !layout || !layout.rows) return;
        trackRail.innerHTML = "";
        trackRail.style.height = (layout.H || 120) + "px";
        trackRail.append(mkEl("div",
            "position:absolute;left:0;right:0;top:0;height:" + RULER_H + "px;display:flex;align-items:flex-start;padding:2px 4px;color:#6f7c8e;font:bold 9px sans-serif;box-sizing:border-box;border-bottom:1px solid #262b33;",
            "TRACKS"));
        const buttonStyle = (active, danger) => {
            const b = mkBtn("", "");
            b.classList.add("h3tl-rail-btn");
            b.style.width = "100%";
            b.style.boxSizing = "border-box";
            if (danger) {
                b.style.background = active ? "#4a2024" : "#22303a";
                b.style.borderColor = active ? "#c26a6a" : "#3d5668";
                b.style.color = active ? "#ffd0d0" : "#d8e3f0";
            } else {
                b.style.background = active ? "#1f4438" : "#22303a";
                b.style.borderColor = active ? "#4f9c80" : "#3d5668";
                b.style.color = active ? "#d5fff2" : "#d8e3f0";
            }
            return b;
        };
        const cell = (row) => {
            const d = mkEl("div",
                "position:absolute;left:0;right:0;display:flex;flex-direction:column;justify-content:center;gap:2px;padding:2px 4px;box-sizing:border-box;border:1px solid #2c313a;border-radius:4px;background:#1b1f25;overflow:hidden;");
            d.style.top = row.y + "px";
            d.style.height = Math.max(18, row.h - 2) + "px";
            trackRail.append(d);
            return d;
        };
        const title = (parent, text, color) => {
            const el = mkEl("div", "flex:0 0 auto;color:" + (color || "#8a9bb5") + ";font:bold 9px/1.1 sans-serif;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;", text);
            parent.append(el);
            return el;
        };
        const hasAudioRows = layout.rows.some((r) => r.type === "audio");
        for (const row of layout.rows) {
            if (row.type === "prompt") {
                const d = cell(row);
                title(d, "PROMPTS", "#8a9bb5");
                d.append(mkEl("div", "flex:0 0 auto;color:#6f7c8e;font:9px/1.2 sans-serif;", "click + handles to add"));
            } else if (row.type === "icv") {
                const d = cell(row);
                title(d, state.ic_video_off ? "IC VIDEO — OFF" : "IC VIDEO", state.ic_video_off ? "#c26a6a" : "#8a9bb5");
                const b = buttonStyle(!state.ic_video_off, false);
                b.textContent = state.ic_video_off ? "IC Video: OFF" : "Off IC Video";
                b.title = state.ic_video_off
                    ? "IC Video is ignored by sampling & preview. Click to enable it again."
                    : "Ignore the IC Video track (clips stay in place) without deleting it.";
                b.onclick = (ev) => {
                    ev.stopPropagation();
                    state.ic_video_off = !state.ic_video_off;
                    commit(true);
                    if (playing) syncPreviewFrame(true);
                };
                d.append(b);
            } else if (row.type === "icvaudio") {
                const d = cell(row);
                const col = state.ic_video_off || state.audio_muted ? "#c26a6a" : "#70cfe0";
                title(d, state.ic_video_off ? "VIDEO AUDIO - OFF"
                    : state.audio_muted ? "VIDEO AUDIO - MUTED" : "IC VIDEO AUDIO", col);
                d.append(mkEl("div", "color:#6f7c8e;font:9px sans-serif;line-height:1.15;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;",
                    "locked to IC Video"));
                continue;
            } else if (row.type === "audio") {
                const d = cell(row);
                if (row.trackIndex === 0) {
                    title(d, state.audio_muted ? "IC AUDIO — MUTED" : "IC AUDIO", state.audio_muted ? "#c26a6a" : "#5f8f80");
                    const b = buttonStyle(!state.audio_muted, true);
                    b.textContent = state.audio_muted ? "Audio Muted" : "Mute Audio";
                    b.title = state.audio_muted
                        ? "IC Audio / speaker voices / IC Video embedded audio are muted. Click to unmute."
                        : "Mute all IC Audio, speaker voices and embedded IC Video audio (clips stay in place).";
                    b.onclick = (ev) => {
                        ev.stopPropagation();
                        state.audio_muted = !state.audio_muted;
                        commit(true);
                        if (playing) syncPreviewFrame(true);
                    };
                    d.append(b);
                } else {
                    title(d, "AUDIO " + (row.trackIndex + 1), "#5f8f80");
                    d.append(mkEl("div", "color:#6f7c8e;font:9px sans-serif;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;", state.ic_audio_tracks[row.trackIndex]?.name || ""));
                }
            } else if (row.type === "newaudio" && !hasAudioRows) {
                const d = cell(row);
                title(d, state.audio_muted ? "IC AUDIO — MUTED" : "IC AUDIO", state.audio_muted ? "#c26a6a" : "#5f8f80");
                const b = buttonStyle(!state.audio_muted, true);
                b.textContent = state.audio_muted ? "Audio Muted" : "Mute Audio";
                b.title = state.audio_muted
                    ? "IC Audio / speaker voices / IC Video embedded audio are muted. Click to unmute."
                    : "Mute all IC Audio, speaker voices and embedded IC Video audio (clips stay in place).";
                b.onclick = (ev) => {
                    ev.stopPropagation();
                    state.audio_muted = !state.audio_muted;
                    commit(true);
                    if (playing) syncPreviewFrame(true);
                };
                d.append(b);
            }
        }
    }
    function drawCanvas() {
        const W = Math.max(240, Math.floor(canvas.clientWidth || 800));
        const rh = rowsFor();
        const H = Math.max(120, rh.total);
        const dpr = window.devicePixelRatio || 1;
        canvas.style.height = H + "px";
        if (canvas.width !== Math.floor(W * dpr) || canvas.height !== Math.floor(H * dpr)) {
            canvas.width = Math.floor(W * dpr); canvas.height = Math.floor(H * dpr);
        }
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, W, H);
        ctx.fillStyle = "#17191d"; ctx.fillRect(0, 0, W, H);
        ensureView();
        layout = { left: 8, right: 8, W, pxPerFrame: view.pxPerFrame, viewStart: view.start, rows: rh.rows, H };
        updateTrackRail();
        const dur = Math.max(1, state.duration_frames);
        const pct = Math.max(1, Math.round(view.pxPerFrame / fitPxPerFrame() * 100));
        zoomSlider.value = String(zoomToSlider(view.pxPerFrame));
        zoomLabel.textContent = pct + "%";
        zoomSlider.disabled = minZoomPxPerFrame() >= 30;
        const vis = visibleFrames();
        scrollBar.max = String(Math.max(0, Math.ceil(dur - vis)));
        scrollBar.value = String(Math.round(view.start));
        scrollBar.disabled = dur <= vis;
        // ruler
        let step = 1;
        for (const c of [0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300]) {
            if (c * FPS * layout.pxPerFrame >= 48) { step = c; break; }
        }
        const end = view.start + vis;
        ctx.strokeStyle = "#262b33"; ctx.lineWidth = 1;
        ctx.fillStyle = "#8791a0"; ctx.font = "10px sans-serif"; ctx.textBaseline = "top";
        const first = Math.floor((view.start / (step * FPS))) * step * FPS;
        for (let f = first; f <= end + step * FPS; f += step * FPS) {
            if (f < 0) continue;
            const x = xOf(f);
            ctx.beginPath(); ctx.moveTo(x + 0.5, RULER_H - 5); ctx.lineTo(x + 0.5, H - 4); ctx.stroke();
            ctx.fillText(fmtTime(f / FPS), x + 3, 3);
        }
        for (const row of rh.rows) {
            roundRect(ctx, layout.left, row.y, W - 16, row.h, 4);
            ctx.fillStyle = row.type === "prompt" ? "rgba(36,42,54,0.65)" : row.type === "audio" ? "rgba(30,42,40,0.5)" : row.type === "icvaudio" ? "rgba(24,44,50,0.55)" : row.type === "newaudio" ? "rgba(22,30,32,0.35)" : "rgba(28,32,40,0.6)";
            ctx.fill();
            if (row.type === "newaudio") {
                const isDrop = drag?.type === "audio" && drag.hoverNew;
                ctx.save();
                ctx.setLineDash([5, 4]);
                ctx.strokeStyle = isDrop ? "#8fe0c0" : "#3b554d";
                ctx.lineWidth = isDrop ? 2 : 1;
                roundRect(ctx, layout.left + 1, row.y + 1, W - 18, row.h - 2, 4);
                ctx.stroke();
                ctx.restore();
            }
            ctx.fillStyle = row.type === "prompt" ? "#7f8fa8" : row.type === "audio" ? "#5f8f80" : row.type === "icvaudio" ? "#70cfe0" : row.type === "newaudio" ? "#6d9a8d" : "#8a9bb5";
            ctx.font = "9px sans-serif"; ctx.textBaseline = "top";
            const vname = state.ic_video_off ? " (OFF)" : "";
            const label = row.type === "prompt" ? (cutMode ? "PROMPT TRACK - CUT MODE (click a part; drag edges to trim; Split at playhead; Delete part)" : "PROMPT TRACK (drag clip edges to trim)")
                : row.type === "icv" ? "IC VIDEO (aligned control)" + vname
                : row.type === "icvaudio" ? ("IC VIDEO AUDIO (locked to IC Video)" + vname + (state.audio_muted ? " (muted)" : ""))
                : row.type === "newaudio" ? (state.audio_muted ? "IC AUDIO (muted) — drop audio file / clip here" : "NEW IC AUDIO TRACK — drop audio file / clip here") : ("IC AUDIO" + (state.audio_muted ? " (muted)" : "") + ": " + (state.ic_audio_tracks[row.trackIndex]?.name || ""));
            ctx.fillText(label, layout.left + (row.type === "prompt" ? 22 : 4), row.y + (row.type === "prompt" ? 1 : 2));
            const bodyY = row.y + LABEL_H;
            const bodyH = Math.max(12, row.h - LABEL_H);
            if (row.type === "icv") {
                for (const c of state.ic_video) {
                    const ce = c.end == null ? Math.max(end + 1, dur) : c.end;
                    const x0 = xOf(c.start), x1 = xOf(ce);
                    if (x1 < layout.left || x0 > W - layout.right) continue;
                    const isSel = sel && sel.type === "icv" && sel.id === c.id;
                    drawBlock(x0, x1, bodyY, bodyH, c.kind === "image" ? "rgba(110,88,170,0.55)" : "rgba(70,105,155,0.6)",
                              c.kind === "image" ? "#a58cf0" : "#7eb0ef", isSel,
                              (c.kind === "image" ? "IMAGE " : "VIDEO ") + (c.label || ""),
                              (c.end == null ? `${c.start}f..∞` : `${c.start}f..${c.end}f`) + "  in:" + c.source_in +
                                  (c.max_short ? "  cap:" + c.max_short + "px" : ""));
                }
            } else if (row.type === "icvaudio") {
                const explicitAudio = state.ic_audio_tracks.some((tr) => (tr.clips || []).some((c) => c.audio)) ||
                    state.speakers.some((sp) => sp.voice);
                for (const c of row.clips) {
                    const ce = c.end == null ? Math.max(end + 1, dur) : c.end;
                    const x0 = xOf(c.start), x1 = xOf(ce);
                    if (x1 < layout.left || x0 > W - layout.right) continue;
                    const aud = mediaAudioInfo(c.source);
                    const missingAudio = aud === "noaudio" || aud === "unknown" || aud === "probing";
                    const status = state.ic_video_off ? "IC Video OFF"
                        : aud === "probing" ? "probing audio…"
                        : aud === "unknown" ? "audio status unknown"
                        : aud === "noaudio" ? "no audio stream"
                        : state.audio_muted ? "muted"
                        : explicitAudio ? "fallback only (explicit IC Audio overrides)"
                        : "embedded audio · auto guide";
                    const dim = state.ic_video_off || state.audio_muted || explicitAudio || missingAudio;
                    const fill = missingAudio ? "rgba(40,46,54,0.52)"
                        : dim ? "rgba(44,58,64,0.45)" : "rgba(45,104,118,0.5)";
                    const border = missingAudio ? "#586675" : dim ? "#557079" : "#70cfe0";
                    const titleTxt = aud === "noaudio" ? "NO AUDIO STREAM"
                        : aud === "probing" ? "IC VIDEO AUDIO (probing…)"
                        : aud === "unknown" ? "IC VIDEO AUDIO (status unknown)"
                        : "IC VIDEO AUDIO";
                    drawBlock(x0, x1, bodyY, bodyH, fill, border, false,
                              titleTxt,
                              `${c.start}f..${ce}f  ${status}  (locked to IC Video)`,
                              missingAudio ? [] : ["LOCK"]);
                }
            } else if (row.type === "audio") {
                for (const c of row.clips) {
                    const x0 = xOf(c.start), x1 = xOf(c.end);
                    if (x1 < layout.left || x0 > W - layout.right) continue;
                    const isSel = sel && sel.type === "audio" && sel.id === c.id;
                    drawBlock(x0, x1, bodyY, bodyH, "rgba(55,120,100,0.55)", "#69b79c", isSel,
                              c.label || "audio", `${c.start}f..${c.end}f  vol ${Number(c.volume).toFixed(2)}`);
                }
            } else if (row.type === "prompt") {
                const clipY = row.y + INSERT_H;
                const clipH = Math.max(20, row.h - INSERT_H);
                const laneY = row.y + INSERT_H / 2;
                const drawPrompts = state.prompts.slice().sort((a, b) =>
                    Number(takeZeroOutput(a)) - Number(takeZeroOutput(b)));
                for (const c of drawPrompts) {
                    const x0 = xOf(c.start), x1raw = xOf(c.end);
                    const zeroOut = takeZeroOutput(c);
                    const cutsOn = takeCutsActive(c);
                    const partList = cutsOn ? activePartList(c) : [];
                    const x1 = zeroOut ? x0 + 28 : x1raw;
                    if (x1 < layout.left || x0 > W - layout.right) continue;
                    const isSel = promptSel.has(c.id) || (sel && sel.type === "prompt" && sel.id === c.id);
                    const hasTake = promptHasTake(c);
                    const icons = promptIcons(c);
                    const badges = icons.slice();
                    if (c.join === "extend") badges.push("EX");
                    if (c.prepend) badges.push("PR");
                    if (c.edit_locked) badges.push("LOCKED");
                    else if (c.length_locked) badges.push("LOCK");
                    if (zeroOut) badges.push("NO OUTPUT");
                    else if (cutsOn) badges.push("CUT " + partList.length);
                    badges.push(hasTake ? "GENERATED" : "NO TAKE");
                    const first = (c.prompt || "").split(/\r?\n/).find((ln) => ln.trim()) || "(empty - auto / click Edit prompt)";
                    const clipLen = Math.max(0, c.end - c.start);
                    const subLine = zeroOut
                        ? "NO OUTPUT - all take parts deleted (Reset cuts / Undo restores)"
                        : first.slice(0, Math.max(6, Math.floor((x1 - x0) / 6))) + "  " + icons.join(" ");
                    drawBlock(x0, x1, clipY, clipH,
                              zeroOut ? "rgba(78,58,44,0.35)" : (isSel ? (hasTake ? "rgba(74,146,112,0.95)" : "rgba(92,104,124,0.8)") : (hasTake ? "rgba(46,112,84,0.72)" : "rgba(58,64,76,0.48)")),
                              zeroOut ? "#b08a64" : (c.edit_locked ? "#f2b35c" : (hasTake ? "#69d0a8" : (c.length_locked ? "#9fc6f0" : "#8d7b62"))), isSel,
                              `${c.label} - ${clipLen}f / ${(clipLen / FPS).toFixed(2)}s - ${c.join}${c.prepend ? "+prepend" : ""}${cutsOn ? " - cuts " + partList.length + "/" + _takeGenLength(c) + "f" : ""}${c.edit_locked ? " - LOCKED" : (c.length_locked ? " - LOCK" : "")}${zeroOut ? " - NO OUTPUT" : ""}`,
                              subLine,
                              badges);
                    if (cutsOn && partList.length) {
                        // Draw active take parts and highlight the selected part.
                        let acc = 0;
                        ctx.save();
                        ctx.beginPath(); ctx.rect(x0, clipY, Math.max(1, x1raw - x0), clipH); ctx.clip();
                        for (let pi = 0; pi < partList.length; pi++) {
                            const part = partList[pi];
                            const plen = Math.max(0, part.end - part.start);
                            const px0 = xOf(c.start + acc), px1p = xOf(c.start + acc + plen);
                            const pSel = isSel && selectedPartId === part.id;
                            if (plen > 0) {
                                if (pSel) {
                                    ctx.fillStyle = "rgba(255,214,120,0.20)";
                                    ctx.fillRect(px0, clipY + 1, Math.max(1, px1p - px0), clipH - 2);
                                }
                                ctx.strokeStyle = pSel ? "#ffd678" : "rgba(235,244,255,0.42)";
                                ctx.lineWidth = pSel ? 2 : 1;
                                ctx.beginPath();
                                ctx.moveTo(px0 + 0.5, clipY + 2); ctx.lineTo(px0 + 0.5, clipY + clipH - 2); ctx.stroke();
                                if (pi === partList.length - 1) {
                                    ctx.beginPath();
                                    ctx.moveTo(px1p - 0.5, clipY + 2); ctx.lineTo(px1p - 0.5, clipY + clipH - 2); ctx.stroke();
                                }
                                if (px1p - px0 > 34) {
                                    ctx.fillStyle = pSel ? "#ffe6a8" : "rgba(220,235,250,0.78)";
                                    ctx.font = "bold 8px ui-monospace,Consolas,monospace";
                                    ctx.textBaseline = "bottom"; ctx.textAlign = "left";
                                    const tag = "#" + (pi + 1) + " " + String(part.id).slice(-4);
                                    ctx.fillText(tag, px0 + 4, clipY + clipH - 4);
                                }
                            }
                            acc += plen;
                        }
                        ctx.restore();
                    }
                    if (!hasTake) {
                        ctx.save();
                        ctx.setLineDash([4, 3]);
                        ctx.strokeStyle = isSel ? "#ffd9a8" : "#b08a64";
                        ctx.lineWidth = 1;
                        roundRect(ctx, x0 + 0.5, clipY + 0.5, Math.max(2, x1 - x0 - 1), clipH - 1, 4);
                        ctx.stroke();
                        ctx.restore();
                    }
                    if (zeroOut) {
                        ctx.save();
                        ctx.setLineDash([3, 3]);
                        ctx.strokeStyle = isSel ? "#ffd9a8" : "#b08a64";
                        ctx.lineWidth = 1;
                        roundRect(ctx, x0 + 0.5, clipY + 0.5, Math.max(2, (x1 - x0) - 1), clipH - 1, 4);
                        ctx.stroke();
                        ctx.restore();
                    }
                    // link markers: left = hard cut (red) / extend (green); right = prepend (amber)
                    if (c.start > 0) {
                        ctx.fillStyle = c.join === "extend" ? "#69d0a8" : "#e07a7a";
                        ctx.fillRect(x0 + 1, clipY + 2, 3, clipH - 4);
                    }
                    if (c.prepend) {
                        ctx.fillStyle = "#e0c06a";
                        ctx.fillRect(x1 - 4, clipY + 2, 3, clipH - 4);
                    }
                    // Speaker diarization markers (from speaker voices) at the
                    // bottom edge of the prompt block; click selects the speaker.
                    const spSegs = speakerTurnSegments(c);
                    if (spSegs.length) {
                        ctx.save();
                        ctx.beginPath(); ctx.rect(x0, clipY, Math.max(1, x1 - x0), clipH); ctx.clip();
                        for (const seg of spSegs) {
                            const sx0 = Math.max(x0, xOf(seg.a));
                            const sx1 = Math.min(x1, xOf(seg.b));
                            if (sx1 <= sx0) continue;
                            ctx.fillStyle = seg.sp.color;
                            ctx.fillRect(sx0, clipY + clipH - 5, Math.max(2, sx1 - sx0), 4);
                        }
                        ctx.restore();
                    }
                    // reference thumbnails + RefMod tiles attached to the clip
                    const ownRefs = c.refs || [], ownMods = c.refmods || [];
                    if ((ownRefs.length || ownMods.length) && x1 - x0 > 44 && clipH >= 46) {
                        ctx.save();
                        const ts = 16, ty = clipY + clipH - ts - 3;
                        let tx = x0 + 7;
                        const tagList = refmodTagsFor(Math.min(ownRefs.length, MAX_REFS), ownMods);
                        const stopX = x1 - 5;
                        for (let i = 0; i < Math.min(ownRefs.length, 4); i++) {
                            if (tx + ts > stopX) break;
                            const im = clipThumb(ownRefs[i].path);
                            roundRect(ctx, tx, ty, ts, ts, 2);
                            ctx.save(); ctx.clip();
                            ctx.fillStyle = "#0e1217"; ctx.fillRect(tx, ty, ts, ts);
                            if (im && im.complete && im.naturalWidth) {
                                const k = Math.max(ts / im.naturalWidth, ts / im.naturalHeight);
                                const dw = im.naturalWidth * k, dh = im.naturalHeight * k;
                                ctx.drawImage(im, tx + (ts - dw) / 2, ty + (ts - dh) / 2, dw, dh);
                            } else {
                                ctx.fillStyle = "#e0a94c"; ctx.font = "bold 8px sans-serif";
                                ctx.textBaseline = "middle"; ctx.textAlign = "center";
                                ctx.fillText("P" + (i + 1), tx + ts / 2, ty + ts / 2);
                            }
                            ctx.restore();
                            ctx.strokeStyle = "rgba(224,169,76,0.85)"; ctx.lineWidth = 1;
                            roundRect(ctx, tx, ty, ts, ts, 2); ctx.stroke();
                            tx += ts + 2;
                        }
                        for (let i = 0; i < Math.min(ownMods.length, 4); i++) {
                            if (tx + ts > stopX) break;
                            const m = ownMods[i], tag = tagList[i] || "";
                            const col = !tag ? "#5f6b7c" : (m.kind === "audio" ? "#b48ce8" : m.kind === "image" ? "#e0a94c" : "#4cc3e0");
                            roundRect(ctx, tx, ty, ts, ts, 2);
                            ctx.fillStyle = "rgba(18,24,32,0.92)"; ctx.fill();
                            ctx.strokeStyle = col; ctx.lineWidth = 1; ctx.stroke();
                            ctx.fillStyle = col; ctx.font = "bold 8px sans-serif";
                            ctx.textBaseline = "middle"; ctx.textAlign = "center";
                            ctx.fillText("M" + (i + 1), tx + ts / 2, ty + ts / 2);
                            tx += ts + 2;
                        }
                        ctx.restore();
                    }
                }
                // Insertion handles live in their own top lane so they never
                // cover the clip trim edges below.
                const drawInsertPlus = (hx, blocked = false) => {
                    if (hx < layout.left - 8 || hx > W - layout.right + 8) return;
                    ctx.save();
                    ctx.beginPath(); ctx.arc(hx, laneY, 6, 0, Math.PI * 2);
                    ctx.fillStyle = blocked ? "#2a3038" : "#1d3a31"; ctx.fill();
                    ctx.strokeStyle = blocked ? "#4a5361" : "#69d0a8"; ctx.lineWidth = 1; ctx.stroke();
                    ctx.fillStyle = blocked ? "#6b7480" : "#c9f3e3";
                    ctx.font = "bold 11px sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
                    ctx.fillText("+", hx, laneY + 0.5);
                    ctx.restore();
                };
                if (state.prompts.length) drawInsertPlus(xOf(0), state.prompts.some((p) => p.edit_locked));
                for (let i = 0; i < state.prompts.length - 1; i++) {
                    const a = state.prompts[i], b = state.prompts[i + 1];
                    drawInsertPlus(xOf(a.end), !!((a.length_locked || a.edit_locked) && (b.length_locked || b.edit_locked)) || state.prompts.slice(i + 1).some((p) => p.edit_locked));
                }
                drawInsertPlus(promptAppendHandleX());
            }
        }
        // Free space right of the timeline end (visible when zoomed out below Fit).
        const durX = xOf(dur);
        const rightEdge = W - layout.right;
        if (durX < rightEdge - 2) {
            ctx.save();
            ctx.fillStyle = "rgba(8,10,14,0.42)";
            const fx0 = Math.max(layout.left, durX);
            ctx.fillRect(fx0, RULER_H - 5, rightEdge - fx0, H - RULER_H + 1);
            ctx.setLineDash([4, 4]);
            ctx.strokeStyle = "rgba(105,208,168,0.5)"; ctx.lineWidth = 1;
            ctx.beginPath(); ctx.moveTo(durX + 0.5, RULER_H - 5); ctx.lineTo(durX + 0.5, H - 4); ctx.stroke();
            ctx.setLineDash([]);
            if (rightEdge - durX > 74) {
                ctx.fillStyle = "rgba(140,170,160,0.75)";
                ctx.font = "10px sans-serif"; ctx.textAlign = "left"; ctx.textBaseline = "top";
                ctx.fillText("free space →", durX + 6, RULER_H + 3);
            }
            ctx.restore();
        }
        // on-canvas + / ? handles for IC Video and IC Audio rows. Add handles
        // are placed inside free space with clearance from clip trim edges and
        // never sit on top of existing clips.
        const addHandles = [];
        const handlePad = 24; // screen px clearance from clip edges / trim zones
        const viewStartF = layout.viewStart;
        const viewEndF = layout.viewStart + visibleFrames();
        const pxPerF = Math.max(0.0001, layout.pxPerFrame);
        for (const row of rh.rows) {
            const hy = row.y + LABEL_H + Math.max(12, row.h - LABEL_H) / 2;
            if (row.type === "icv") {
                const minX = layout.left + 8, maxX = W - layout.right - 8;
                for (const [gs, ge] of icvFreeGaps()) {
                    const a = Math.max(gs, viewStartF), b = Math.min(ge, viewEndF);
                    if (b <= a) continue;
                    const x0 = Math.max(minX, xOf(a)), x1 = Math.min(maxX, xOf(b));
                    if (x1 - x0 < handlePad * 2 + 8) continue;
                    const inGap = playhead >= gs && playhead < ge;
                    const desiredFrame = inGap ? playhead : a;
                    let hx = clamp(xOf(desiredFrame), x0 + handlePad, x1 - handlePad);
                    const hf = clamp(Math.round(viewStartF + (hx - layout.left) / pxPerF), gs, Math.max(gs, ge - 1));
                    hx = clamp(xOf(hf), x0 + handlePad, x1 - handlePad);
                    if (hx > xOf(ge) - 8) continue;
                    addHandles.push({
                        type: "icv_add", frame: hf, x: hx, y: hy, r: 7,
                        title: `Add IC Video at frame ${hf} (${(hf / FPS).toFixed(2)}s)`,
                    });
                }
            } else if (row.type === "audio") {
                const minX = layout.left + 8, maxX = W - layout.right - 96;
                const maxF = Math.max(0, Math.floor(dur) - 1);
                const tr = state.ic_audio_tracks[row.trackIndex];
                const name = tr?.name || "IC Audio";
                let chosen = null;
                for (const [ra, rb] of audioFreeRanges(tr)) {
                    const a = Math.max(ra, viewStartF), b = Math.min(rb, viewEndF);
                    if (b <= a) continue;
                    const x0 = Math.max(minX, xOf(a)), x1 = Math.min(maxX, xOf(b));
                    if (x1 - x0 < handlePad * 2 + 8) continue;
                    const hasPlay = playhead >= ra && playhead < rb && playhead >= viewStartF && playhead <= viewEndF;
                    const frameFor = hasPlay ? playhead : (a + (b - a) * 0.5);
                    const hx0 = clamp(xOf(frameFor), x0 + handlePad, x1 - handlePad);
                    const cand = { x: hx0, lo: x0 + handlePad, hi: x1 - handlePad };
                    if (hasPlay || !chosen) chosen = cand;
                    if (hasPlay) break;
                }
                if (chosen) {
                    const hx = clamp(chosen.x, chosen.lo, chosen.hi);
                    const hf = clamp(Math.round(viewStartF + (hx - layout.left) / pxPerF), 0, maxF);
                    addHandles.push({
                        type: "audio_add", trackIndex: row.trackIndex, frame: hf,
                        x: hx, y: hy, r: 7,
                        title: `Add IC Audio clip at frame ${hf} (${(hf / FPS).toFixed(2)}s) on track "${name}"`,
                    });
                }
                addHandles.push({
                    type: "audio_del", trackIndex: row.trackIndex,
                    x: W - layout.right - 6, y: hy, w: 76, h: 16,
                    title: `Delete IC Audio track "${name}" and all its clips`,
                });
            }
        }
        layout.addHandles = addHandles;
        for (const h of addHandles) {
            const isDel = h.type === "audio_del";
            const isNew = h.type === "newaudio";
            ctx.save();
            if (h.w) {
                const x0 = h.x - h.w, y0 = h.y - h.h / 2;
                roundRect(ctx, x0, y0, h.w, h.h, 4);
                ctx.fillStyle = "rgba(64,28,32,0.96)"; ctx.fill();
                ctx.strokeStyle = "#e07a7a"; ctx.lineWidth = 1.2; ctx.stroke();
                ctx.fillStyle = "#ffd0d0";
                ctx.font = "bold 8px sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
                ctx.fillText("× DELETE TRACK", x0 + h.w / 2, h.y + 0.5);
                ctx.restore();
                continue;
            }
            ctx.beginPath(); ctx.arc(h.x, h.y, h.r || 8, 0, Math.PI * 2);
            ctx.fillStyle = isDel ? "rgba(64,28,32,0.96)" : isNew ? "rgba(26,66,55,0.96)" : "rgba(30,58,49,0.96)";
            ctx.fill();
            ctx.strokeStyle = isDel ? "#e07a7a" : "#69d0a8";
            ctx.lineWidth = 1.4; ctx.stroke();
            ctx.fillStyle = isDel ? "#ffc0c0" : "#d5fff2";
            ctx.font = isDel ? "bold 11px sans-serif" : "bold 14px sans-serif";
            ctx.textAlign = "center"; ctx.textBaseline = "middle";
            ctx.fillText(isDel ? "×" : "+", h.x, h.y + (isDel ? 0 : 0.5));
            ctx.restore();
        }
        // OS file drop marker
        if (osDropPreview) {
            const dx = clamp(xOf(osDropPreview.frame), layout.left, W - layout.right);
            ctx.save();
            ctx.setLineDash([5, 4]);
            ctx.strokeStyle = "#7fe0a8"; ctx.lineWidth = 2;
            ctx.beginPath(); ctx.moveTo(dx, RULER_H - 4); ctx.lineTo(dx, H - 4); ctx.stroke();
            ctx.setLineDash([]);
            const tx = clamp(dx + 6, layout.left + 4, Math.max(layout.left + 4, W - layout.right - 224));
            ctx.fillStyle = "rgba(12,28,22,0.94)"; roundRect(ctx, tx, RULER_H + 3, 220, 17, 3); ctx.fill();
            ctx.fillStyle = "#c9ffdf"; ctx.font = "bold 10px sans-serif"; ctx.textAlign = "left"; ctx.textBaseline = "top";
            ctx.fillText("DROP FILE HERE · frame " + osDropPreview.frame, tx + 6, RULER_H + 6);
            ctx.restore();
        }
        // snap guide while dragging
        if (drag && drag.snapFrame != null) {
            const sx = xOf(drag.snapFrame);
            if (sx >= layout.left && sx <= W - layout.right) {
                ctx.save();
                ctx.setLineDash([4, 3]);
                ctx.strokeStyle = "#5fe0ff"; ctx.lineWidth = 1.5;
                ctx.beginPath(); ctx.moveTo(sx + 0.5, RULER_H - 4); ctx.lineTo(sx + 0.5, H - 4); ctx.stroke();
                ctx.setLineDash([]);
                ctx.fillStyle = "rgba(12,22,28,0.9)"; roundRect(ctx, sx + 3, RULER_H + 1, 62, 14, 3); ctx.fill();
                ctx.fillStyle = "#8feaff"; ctx.font = "bold 9px sans-serif"; ctx.textBaseline = "top";
                ctx.fillText("snap " + drag.snapFrame + "f", sx + 7, RULER_H + 3);
                ctx.restore();
            }
        }
        // prompt reorder insertion marker
        if (drag && drag.type === "prompt" && drag.mode === "move" && drag.reordering && drag.insertFrame != null) {
            const ix = xOf(drag.insertFrame);
            if (ix >= layout.left && ix <= W - layout.right) {
                ctx.save();
                ctx.strokeStyle = "#ffd166"; ctx.lineWidth = 2;
                ctx.beginPath(); ctx.moveTo(ix, RULER_H + 2); ctx.lineTo(ix, rh.rows[0] ? rh.rows[0].y + rh.rows[0].h : RULER_H + PROMPT_H); ctx.stroke();
                ctx.restore();
            }
        }
        // preview playhead across all tracks
        {
            const px = xOf(playhead);
            if (px >= layout.left && px <= W - layout.right) {
                ctx.save();
                ctx.strokeStyle = "#ff5c5c"; ctx.lineWidth = 2;
                ctx.beginPath(); ctx.moveTo(px, RULER_H - 4); ctx.lineTo(px, H - 4); ctx.stroke();
                ctx.fillStyle = "#ff5c5c";
                ctx.beginPath(); ctx.moveTo(px - 5, RULER_H - 7); ctx.lineTo(px + 5, RULER_H - 7); ctx.lineTo(px, RULER_H + 2); ctx.closePath(); ctx.fill();
                ctx.restore();
            }
        }
        // tooltip while dragging
        if (drag?.tip) {
            ctx.fillStyle = "rgba(12,15,20,0.88)"; roundRect(ctx, 8, H - 22, Math.min(W - 16, 360), 18, 3); ctx.fill();
            ctx.fillStyle = "#e8eaee"; ctx.font = "11px sans-serif"; ctx.fillText(drag.tip, 14, H - 20);
        }
    }
    function drawAll() { drawCanvas(); updateInfo(); try { drawNodeTimeline(); } catch (e) { /* ignore */ } if (!playing) syncPreviewFrame(false); }
    function timelineDurationSummary() {
        const total = Math.max(0, Math.round(Number(state.duration_frames) || 0));
        const overlapFrames = clamp(int(getNW("overlap_frames", 39), 39), 0, 39);
        const joins = state.prompts.reduce((n, p, i) => n + ((i > 0 && p.join === "extend") ? 1 : 0), 0);
        const extra = joins * overlapFrames;
        return { total, overlapFrames, joins, extra, withOverlap: total + extra };
    }
    function updateInfo() {
        const selIds = selectedPromptIds();
        const genCount = state.prompts.filter((p) => promptHasTake(p)).length;
        const s = timelineDurationSummary();
        durationInfo.textContent =
            `Timeline ${fmtFramesSec(s.total)}` +
            (s.joins ? `  |  with overlap (+${s.joins} x ${s.overlapFrames}f): ${fmtFramesSec(s.withOverlap)}` : "  |  overlaps: 0");
        durationInfo.title = "Full timeline length in frames and seconds. 'With overlap' adds the previous-take context reused by each extend join; it is extra raw latent context, not extra timeline time.";
        info.textContent = `${state.prompts.length} prompts ? ${genCount} generated / ${state.prompts.length - genCount} no take ? ${state.ic_video.length} IC video ? ${state.ic_audio_tracks.reduce((n, t) => n + t.clips.length, 0)} audio ? ${state.speakers.length} speakers ? view ${fmtTime(view.start / FPS)}`
            + (selIds.length ? ` ? selected: ${selIds.length}` : "");
    }
    function updateRunButtons() {
        const ids = selectedPromptIds();
        const n = ids.length;
        for (const b of [btnGenSel, btnRegenSel]) {
            b.disabled = !n;
            b.style.opacity = n ? "1" : "0.42";
            b.style.cursor = n ? "pointer" : "default";
        }
        const labels = ids.map((id) => state.prompts.find((p) => p.id === id)?.label || id).join(", ");
        if (n) {
            btnGenSel.title = `Queue a Run for selected prompt(s): ${labels} (existing takes stay as-is; only missing takes are generated)`;
            btnRegenSel.title = `Queue a fresh regeneration of: ${labels} (only these segments; all neighbours stay untouched)`;
        }
    }

    function updateDeleteGenButtons() {
        const clips = promptSelectionClips();
        const has = clips.some((p) => promptHasTake(p));
        for (const b of [btnDeleteGen, btnDeleteGenRow]) {
            if (!b) continue;
            b.disabled = !has;
            b.style.opacity = has ? "1" : "0.42";
            b.style.cursor = has ? "pointer" : "default";
        }
    }
    let restoreTakeDialog = null;
    function closeRestoreTakeDialog() {
        if (!restoreTakeDialog) return;
        try { document.removeEventListener("keydown", restoreTakeDialog.onKey, true); } catch (e) { /* ignore */ }
        try { restoreTakeDialog.overlay.remove(); } catch (e) { /* ignore */ }
        restoreTakeDialog = null;
    }
    function updateRestoreButton() {
        const p = selectedPrompt();
        const can = !!p;
        for (const b of [btnRestoreTake, btnRestoreTakeRow]) {
            if (!b) continue;
            b.disabled = !can;
            b.style.opacity = can ? "1" : "0.42";
            b.style.cursor = can ? "pointer" : "default";
            b.title = can
                ? "Choose any previously generated clip from this project folder and restore it into the selected segment (no sampling)"
                : "Select a prompt segment first to restore a generated clip into it";
        }
    }
    async function openRestoreTakeDialog(clip) {
        if (!clip) return;
        closeRestoreTakeDialog();
        const label = clip.label || clip.id || "Prompt";
        const overlay = mkEl("div", "position:fixed;inset:0;background:rgba(6,9,14,0.72);z-index:99998;display:flex;align-items:center;justify-content:center;backdrop-filter:blur(2px);");
        const box = mkEl("div", "width:min(640px,95vw);max-height:86vh;background:#151920;color:#e8eaee;border:1px solid #3b4656;border-radius:10px;padding:14px;display:flex;flex-direction:column;gap:9px;font:12px sans-serif;box-shadow:0 18px 60px rgba(0,0,0,0.6);box-sizing:border-box;");
        const title = mkEl("div", "font-size:15px;font-weight:bold;color:#f2f5fa;", 'Restore generated clip into "' + label + '"');
        const sub = mkEl("div", "color:#8d9aab;font-size:11px;line-height:1.45;",
            "Pick any previously generated clip from " + (baseFolder() || "base") + "/_latents. It does not have to match this segment by number or prompt; the chosen clip is copied into this segment and nothing is sampled.");
        const list = mkEl("div", "display:flex;flex-direction:column;gap:5px;overflow:auto;min-height:80px;max-height:52vh;padding-right:2px;");
        const loadTxt = mkEl("div", "color:#8fa0b4;padding:10px;", "Loading generated clips...");
        list.append(loadTxt);
        const foot = mkEl("div", "display:flex;justify-content:flex-end;");
        const cancel = mkBtn("Cancel", "Close without restoring");
        cancel.onclick = closeRestoreTakeDialog;
        foot.append(cancel);
        box.append(title, sub, list, foot);
        overlay.append(box);
        overlay.addEventListener("pointerdown", (ev) => ev.stopPropagation());
        overlay.addEventListener("mousedown", (ev) => { ev.stopPropagation(); if (ev.target === overlay) closeRestoreTakeDialog(); });
        overlay.addEventListener("wheel", (ev) => ev.stopPropagation());
        const onKey = (ev) => { if (ev.key === "Escape") { ev.stopPropagation(); closeRestoreTakeDialog(); } };
        document.addEventListener("keydown", onKey, true);
        restoreTakeDialog = { overlay, onKey };
        document.body.append(overlay);
        try {
            const res = await api.fetchApi("/h3studio/timeline/restore_candidates?base_folder=" + encodeURIComponent(baseFolder()) + "&t=" + Date.now());
            const data = await res.json();
            if (!res || !res.ok) throw new Error((data && data.error) || ("HTTP " + (res ? res.status : "network")));
            if (!restoreTakeDialog || restoreTakeDialog.overlay !== overlay) return;
            const items = Array.isArray(data.candidates) ? data.candidates : [];
            list.innerHTML = "";
            if (!items.length) {
                list.append(mkEl("div", "color:#8fa0b4;padding:10px;", "No generated clips found in this project folder (_latents is empty)."));
                return;
            }
            for (const c of items) {
                const row = document.createElement("button");
                row.type = "button";
                row.style.cssText = "text-align:left;background:#0f151d;color:#e2e8f0;border:1px solid #263447;border-radius:6px;padding:7px 9px;cursor:pointer;display:flex;flex-direction:column;gap:3px;font:12px Segoe UI,sans-serif;";
                row.onmouseenter = () => { row.style.borderColor = "#69d0a8"; row.style.background = "#13202b"; };
                row.onmouseleave = () => { row.style.borderColor = "#263447"; row.style.background = "#0f151d"; };
                const line1 = mkEl("div", "font-weight:600;color:#e8f1ff;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;",
                    String(c.name || c.source || "clip") +
                    (c.prompt_label ? "  |  " + c.prompt_label : "") +
                    (String(c.prompt_id || "") === String(clip.id) ? "  (current)" : ""));
                const parts = [];
                if (c.frames != null) parts.push(c.frames + "f = " + Number(c.frames / FPS).toFixed(2) + "s");
                if (c.start != null && c.end != null) parts.push("frames " + c.start + ".." + c.end);
                if (c.video) parts.push("decoded mp4");
                if (c.mtime) parts.push(new Date(Number(c.mtime) * 1000).toLocaleString());
                const line2 = mkEl("div", "color:#9ab0c8;font:10px ui-monospace,Consolas,monospace;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;", parts.join("  |  "));
                row.append(line1, line2);
                if (c.prompt_preview) row.append(mkEl("div", "color:#7d8796;font-size:10px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;", String(c.prompt_preview)));
                row.title = String(c.source || "") + (c.prompt_preview ? "\n" + String(c.prompt_preview) : "");
                row.onclick = () => { closeRestoreTakeDialog(); void restoreTakeForPrompt(clip, c.source || c.latent); };
                list.append(row);
            }
        } catch (e) {
            list.innerHTML = "";
            list.append(mkEl("div", "color:#ff9a9a;padding:10px;", "Could not list generated clips: " + (e.message || e)));
        }
    }
    async function restoreTakeForPrompt(clip, source = null) {
        if (!clip) return;
        if (!source) { await openRestoreTakeDialog(clip); return; }
        const label = clip.label || clip.id || "Prompt";
        const srcName = String(source).split("/").pop();
        statusText.style.color = "#c8d0db";
        statusText.textContent = "Restoring " + srcName + " into " + label + "...";
        try {
            const res = await api.fetchApi("/h3studio/timeline/restore_take", {
                method: "POST", headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    base_folder: baseFolder(), timeline: state, prompt_id: clip.id,
                    source: source,
                    width: alignDim(getNW("width", 1280), 1280),
                    height: alignDim(getNW("height", 720), 720),
                }),
            });
            const data = await res.json();
            if (!res || !res.ok) throw new Error((data && data.error) || ("HTTP " + (res ? res.status : "network")));
            if (data.project) project = data.project;
            if (data.preview && Array.isArray(data.preview.takes)) {
                previewTakes = data.preview.takes.slice().sort((a, b) => (Number(a.start) || 0) - (Number(b.start) || 0));
                previewHasProject = !!(data.preview.has_project ?? true);
            } else {
                await fetchPreviewManifest(true);
            }
            previewCardKey = ""; previewLastTakeKey = ""; previewLastMode = ""; splitTakeKey = "";
            try { await pollProject(true); } catch (e) { /* ignore */ }
            syncPreviewFrame(true); drawAll(); refreshFields();
            const n = Array.isArray(data.restored) ? data.restored.length : 0;
            const miss = Array.isArray(data.missing) ? data.missing.length : 0;
            statusText.style.color = miss ? "#ffcf8a" : "#e8eaee";
            statusText.textContent = "Restored " + srcName + " into " + label + (miss ? " (" + miss + " chunk(s) still missing)" : "");
        } catch (e) {
            statusText.style.color = "#ff9a9a";
            statusText.textContent = "Restore take failed: " + (e.message || e);
        }
    }
    async function deleteGenerationForPrompts(clips) {
        const list = (Array.isArray(clips) ? clips : [clips]).filter((c) => c && promptHasTake(c));
        if (!list.length) return;
        const labels = list.map((c) => c.label || c.id || "Prompt").join(", ");
        const one = list.length === 1;
        if (!window.confirm('Delete generated take(s) for "' + labels + '"?\n\n' +
            (one ? "The segment will become NO TAKE" : "These segments will become NO TAKE") +
            ' and will be regenerated on the next run. Timeline state and prompt text stay intact.')) return;
        statusText.style.color = "#ffcf8a";
        statusText.textContent = "Deleting generation for " + labels + "...";
        const deleted = [], failed = [];
        for (const clip of list) {
            try {
                const res = await api.fetchApi("/h3studio/timeline/delete_take", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ base_folder: baseFolder(), prompt_id: clip.id }),
                });
                const data = await res.json();
                if (!res || !res.ok) throw new Error((data && data.error) || ("HTTP " + (res ? res.status : "network")));
                if (data.project) project = data.project;
                if (data.preview && Array.isArray(data.preview.takes)) {
                    previewTakes = data.preview.takes.slice().sort((a, b) => (Number(a.start) || 0) - (Number(b.start) || 0));
                    previewHasProject = !!(data.preview.has_project ?? true);
                }
                deleted.push(clip.label || clip.id || "Prompt");
            } catch (e) {
                failed.push((clip.label || clip.id || "Prompt") + ": " + (e?.message || e));
            }
        }
        if (!previewTakes || (failed.length && deleted.length === 0)) {
            try { await fetchPreviewManifest(true); } catch (e) { /* ignore */ }
        }
        previewCardKey = ""; previewLastTakeKey = ""; previewLastMode = ""; splitTakeKey = "";
        try { await pollProject(true); } catch (e) { /* ignore */ }
        syncPreviewFrame(true);
        drawAll();
        refreshFields();
        if (failed.length) {
            statusText.style.color = "#ff9a9a";
            statusText.textContent = "Delete generation failed: " + failed.join("; ") +
                (deleted.length ? " | deleted: " + deleted.join(", ") : "");
        } else {
            statusText.style.color = "#e8eaee";
            statusText.textContent = "Deleted generation for " + deleted.join(", ") + " - " +
                (deleted.length === 1 ? "segment is" : "segments are") + " NO TAKE";
        }
    }
    async function deleteGenerationForPrompt(clip) {
        return deleteGenerationForPrompts([clip]);
    }

    // ------------------------------------------------------------ inspector
    function promptSelectionClips() {
        const ids = selectedPromptIds();
        if (ids.length) return state.prompts.filter((p) => ids.includes(p.id));
        const p = selectedPrompt();
        return p ? [p] : [];
    }
    function updateLockButton() {
        const clips = promptSelectionClips();
        const allLocked = clips.length > 0 && clips.every((p) => p.edit_locked);
        btnLock.disabled = !clips.length;
        btnLock.textContent = allLocked ? "Unlock" : "Lock";
        btnLock.classList.toggle("warn", allLocked);
        btnLock.title = !clips.length
            ? "Select a segment to lock/unlock"
            : allLocked
                ? "Unlock selected segment(s) for trimming, moving, splitting or deleting"
                : "Lock selected segment(s) from editing: cannot be trimmed, moved/reordered, split or deleted until unlocked";
    }
    function togglePromptEditLock() {
        const clips = promptSelectionClips();
        if (!clips.length) return;
        const allLocked = clips.every((p) => p.edit_locked);
        for (const p of clips) p.edit_locked = !allLocked;
        commit(true);
        statusText.style.color = "#e8eaee";
        statusText.textContent = (allLocked ? "Unlocked " : "Locked ") + clips.map((p) => p.label || p.id).join(", ") +
            (allLocked ? " ? editing enabled again." : " ? cannot be trimmed, moved, split or deleted until unlocked.");
    }
    function refreshFields() {
        const idle = (el, v) => { if (document.activeElement !== el) el.value = v; };
        idle(gPrompt, state.global_prompt);
        icAudioMode.value = state.audio_mode === "resample" ? "resample" : "exact";
        if (document.activeElement !== sceneIn) sceneIn.value = state.scene;
        const ctrl = state.controlnet || { mode: "hed" };
        ctrlMode.value = ["hed", "canny", "raw"].includes(ctrl.mode) ? ctrl.mode : "hed";
        const ctrlFlags = controlFlagsFrom(ctrl);
        ctrlInRef.checked = !!ctrlFlags.in_ref;
        ctrlInLatent.checked = !!ctrlFlags.in_latent;
        ctrlInControlnet.checked = !!ctrlFlags.in_controlnet;
        ctrlAudioAnchor.checked = !!ctrl.anchor_audio;
        const p = selectedPrompt();
        const iv = selectedIcv();
        const ac = selectedAudio();
        promptPanel.style.display = p ? "flex" : "none";
        icvPanel.style.display = iv ? "flex" : "none";
        audPanel.style.display = ac ? "flex" : "none";
        promptTabPane.hint.style.display = p ? "none" : "block";
        icvTabPane.hint.style.display = iv ? "none" : "block";
        audioTabPane.hint.style.display = ac ? "none" : "block";
        const selKey = sel ? (sel.type + ":" + sel.id) : "none";
        if (selKey !== lastPanelSelKey) {
            lastPanelSelKey = selKey;
            if (sel && (sel.type === "prompt" || sel.type === "icv" || sel.type === "audio")) {
                const targetTab = sel.type === "prompt" ? "prompt" : "ic";
                if (panelTab !== targetTab) { panelTab = targetTab; applyPanelTab(); }
            }
        }
        if (p) {
            idle(pLabel, p.label);
            idle(pStart, p.start);
            idle(pEnd, p.end);
            idle(pDur, ((p.end - p.start) / FPS).toFixed(3));
            pJoin.value = p.join;
            const pIdx = state.prompts.indexOf(p);
            const prevP = pIdx > 0 ? state.prompts[pIdx - 1] : null;
            const nextP = pIdx >= 0 && pIdx < state.prompts.length - 1 ? state.prompts[pIdx + 1] : null;
            const lockStart = !!p.length_locked || !!(prevP && prevP.length_locked);
            const lockEnd = !!p.length_locked || !!(nextP && nextP.length_locked);
            pJoin.disabled = state.prompts[0]?.id === p.id;
            pEditLock.checked = !!p.edit_locked;
            pLock.checked = !!p.length_locked;
            pLockWrap.title = nextP || prevP
                ? "Lock length: this clip and its shared boundaries cannot be trimmed; dragging inside still reorders the clip"
                : "Lock length: timeline end cannot be trimmed; dragging inside still reorders the clip";
            pPrepend.checked = !!p.prepend;
            const hasNextP = pIdx >= 0 && pIdx < state.prompts.length - 1;
            pPrependWrap.title = hasNextP
                ? "Prepend this clip before the next clip (uses the next clip's IC slice as a forward tail guide)"
                : "No next clip yet: this flag becomes active when a clip follows";
            pPrependWrap.style.opacity = hasNextP ? "1" : "0.65";
            pSegMode.value = p.mode === "talking_heads" ? "talking_heads" : "normal";
            pPreview.textContent = (p.prompt || "(empty prompt — auto speaker prompt if speakers have voices)").slice(0, 600);
            const editLocked = !!p.edit_locked;
            pStart.disabled = state.prompts[0]?.id === p.id || lockStart || editLocked;
            pEnd.disabled = lockEnd || editLocked;
            pDur.disabled = lockEnd || editLocked;
            const gridTip = p.join === "extend"
                ? `Extend clips snap to ${EXTEND_BLOCK}-frame blocks (39f pin + 51k AV grid).`
                : "Root/cut clips snap to the H3 17k+5 grid.";
            pStart.title = pStart.disabled ? (editLocked ? "Segment is locked: unlock to trim" : (state.prompts[0]?.id === p.id ? "First clip starts at 0" : "Locked by this or previous clip's length lock")) : gridTip;
            pEnd.title = pEnd.disabled ? (editLocked ? "Segment is locked: unlock to trim" : "Locked by this or next clip's length lock") : gridTip;
            pDur.title = pDur.disabled ? (editLocked ? "Segment is locked: unlock to trim" : "Locked by this or next clip's length lock") : gridTip;
            const pLen = Math.max(0, p.end - p.start);
            const ov = clamp(int(getNW("overlap_frames", 39), 39), 0, 39);
            const cutsOn = p.take_parts != null;
            const cutParts = cutsOn ? activePartList(p) : [];
            const genLen = _takeGenLength(p);
            const gridLine = cutsOn
                ? `cuts: ${cutParts.length} part(s) - played ${pLen}f / gen ${genLen}f` +
                  ((p.join === "extend") ? ` (extend grid ${EXTEND_BLOCK}f blocks)` : ` (root grid 17k+5)`) +
                  (pLen === 0 ? " - NO OUTPUT" : "")
                : (p.join === "extend"
                    ? (clipLenOnGrid(true, pLen)
                        ? `extend grid: ${pLen}f = ${pLen / EXTEND_BLOCK} \u00d7 ${EXTEND_BLOCK}f`
                        : `extend grid: must be a multiple of ${EXTEND_BLOCK}f`)
                    : `clip grid: ${pLen}f = 17\u00d7${Math.max(0, (pLen - H3_FRAME_BASE) / H3_FRAME_STEP)}+5`);
            pTimeInfo.textContent =
                `start ${fmtFramesSec(p.start)}  ->  end ${fmtFramesSec(p.end)}\n` +
                `length ${fmtFramesSec(pLen)}` +
                (p.join === "extend" ? `  ?  overlap context ${fmtFramesSec(ov)}` : "") +
                (p.prepend ? "  ?  prepend guide: next IC slice (39f end guide)" : "") +
                `\n${gridLine}`;
            // Take-cut part chips (click to select a part for Delete/Split).
            pTakeParts.innerHTML = "";
            const partsHead = mkEl("div", "display:flex;align-items:center;justify-content:space-between;gap:6px;color:#cfe3fb;font-weight:700;letter-spacing:.04em;",
                cutsOn ? ("TAKE CUTS ? " + cutParts.length + " PART(S)" + (pLen === 0 ? " ? NO OUTPUT" : "")) : "TAKE CUTS ? FULL TAKE");
            pTakeParts.append(partsHead);
            if (!cutsOn) {
                pTakeParts.append(mkEl("div", "color:#7f91a8;", "No take cuts: plays full [0.." + genLen + "). Enable Cut mode to split/trim/delete take parts non-destructively."));
            } else if (!cutParts.length) {
                pTakeParts.append(mkEl("div", "color:#f0c674;", "NO OUTPUT ? all take parts are deleted. The prompt clip and take stay; Reset cuts or Undo restores full playback."));
            } else {
                const chips = mkEl("div", "display:flex;flex-wrap:wrap;gap:4px;");
                cutParts.forEach((part, pi) => {
                    const pSel = selectedPartId === part.id;
                    const chip = mkBtn(
                        "#" + (pi + 1) + " " + part.start + ".." + part.end + "f (" + (part.end - part.start) + "f)",
                        "Take part " + part.id + " ? click to select (Delete removes only this part)");
                    chip.style.cssText += "font-size:10px;padding:1px 6px;" + (pSel ? "background:#5a4520;border-color:#ffd678;color:#fff0c8;" : "");
                    chip.onclick = () => {
                        selectedPartId = part.id;
                        sel = { type: "prompt", id: p.id };
                        promptSel = new Set([p.id]);
                        refreshFields(); drawAll();
                        statusText.style.color = "#c8d0db";
                        statusText.textContent = "Selected take part #" + (pi + 1) + " (" + part.start + ".." + part.end + "f) of \"" + (p.label || p.id) + "\".";
                    };
                    chips.append(chip);
                });
                pTakeParts.append(chips);
            }
        }
        updateLockButton();
        if (iv) {
            idle(ivLabel, iv.label);
            idle(ivSource, iv.source);
            idle(ivStart, iv.start);
            idle(ivEnd, iv.end == null ? "" : iv.end);
            idle(ivIn, iv.source_in);
            idle(ivMaxShort, iv.max_short ?? 0);
            ivKind.value = iv.kind;
            ivEnd.disabled = iv.kind === "image";
            ivMaxShort.disabled = iv.kind === "image";
            ivTimeInfo.textContent = iv.end == null
                ? `start ${fmtFramesSec(iv.start)}  ?  infinite still  ?  source in ${fmtFramesSec(iv.source_in || 0)}`
                : `start ${fmtFramesSec(iv.start)}  ->  end ${fmtFramesSec(iv.end)}\nlength ${fmtFramesSec(iv.end - iv.start)}  ?  source in ${fmtFramesSec(iv.source_in || 0)}`;
        }
        if (ac) {
            idle(acLabel, ac.clip.label);
            idle(acPath, ac.clip.audio);
            acTrack.innerHTML = "";
            for (const tr of state.ic_audio_tracks) {
                const o = document.createElement("option");
                o.value = tr.id;
                o.textContent = tr.name || tr.id;
                acTrack.appendChild(o);
            }
            acTrack.value = ac.track.id;
            idle(acStart, ac.clip.start);
            idle(acEnd, ac.clip.end);
            idle(acIn, ac.clip.source_in);
            idle(acVol, ac.clip.volume);
            acTimeInfo.textContent =
                `start ${fmtFramesSec(ac.clip.start)}  ->  end ${fmtFramesSec(ac.clip.end)}\n` +
                `length ${fmtFramesSec(ac.clip.end - ac.clip.start)}  ?  source in ${fmtFramesSec(ac.clip.source_in || 0)}`;
        }
        updateRunButtons();
        try { updateDeleteGenButtons(); } catch (e) { /* ignore */ }
        try { updateRestoreButton(); } catch (e) { /* ignore */ }
        try { syncNodeParams(); } catch (e) { /* ignore */ }
    }

    // ------------------------------------------------- editing / track helpers
    function promptTrackEnd() {
        const last = state.prompts[state.prompts.length - 1];
        return last ? last.end : 0;
    }
    // ---- real-media duration limits + non-overlapping audio helpers --------
    function mediaMaxFrames(path, kind) {
        const key = kind + "|" + cleanPath(path);
        const e = mediaLimitCache.get(key);
        return e ? Math.max(0, Number(e.maxFrames) || 0) : 0;
    }
    function mediaHasAudio(path, kind = "video") {
        const key = kind + "|" + cleanPath(path);
        const e = mediaLimitCache.get(key);
        return !!(e && e.audioKnown && e.hasAudio);
    }
    function embeddedAudioClips() {
        // The IC VIDEO AUDIO row is always present for video clips and is
        // locked to the parent clip span. Media probing only fills in the
        // status (audio stream / no audio / probing / unknown).
        return state.ic_video.filter((c) => c.kind === "video" && c.source);
    }
    function mediaAudioInfo(path) {
        const e = mediaLimitCache.get("video|" + cleanPath(path));
        if (!e) return "probing";
        if (!e.audioKnown) return e.loading ? "probing" : "unknown";
        if (e.audioUnknown) return "unknown";
        return e.hasAudio ? "audio" : "noaudio";
    }
    function probeMediaMaxFrames(path, kind) {
        const p = cleanPath(path);
        if (!p) return;
        const key = kind + "|" + p;
        const ent = mediaLimitCache.get(key);
        if (ent && ent.loading) return;
        if (ent && ent.finished && ent.maxFrames > 0 &&
            (kind !== "video" || ent.audioKnown)) return;
        const rec = {
            loading: true, maxFrames: ent && ent.maxFrames > 0 ? ent.maxFrames : 0,
            finished: false, hasAudio: !!(ent && ent.hasAudio), audioKnown: !!(ent && ent.audioKnown),
            audioUnknown: !!(ent && ent.audioUnknown),
        };
        mediaLimitCache.set(key, rec);
        const finish = (frames, hasAudio = false, audioKnown = false, audioUnknown = false) => {
            if (rec.finished) return;
            rec.finished = true;
            rec.loading = false;
            const n = Math.max(0, Math.round(Number(frames) || 0));
            if (n > 0) rec.maxFrames = n;
            if (kind === "video") {
                rec.hasAudio = !!hasAudio;
                rec.audioKnown = !!audioKnown;
                rec.audioUnknown = !!audioUnknown;
            }
            if (rec.maxFrames > 0) applyMediaLimit(kind, p, rec.maxFrames);
            if (kind === "video" && rec.audioKnown &&
                state.ic_video.some((c) => c.kind === "video" && cleanPath(c.source) === p)) {
                try { drawAll(); } catch (e) { /* ignore */ }
            }
        };
        const browserProbe = () => {
            if (rec.finished) return;
            try {
                const el = document.createElement(kind === "audio" ? "audio" : "video");
                el.preload = "metadata";
                el.muted = true;
                const timer = setTimeout(() => { try { el.removeAttribute("src"); el.load?.(); } catch (e) {} finish(0, false, kind === "video", kind === "video"); }, 4000);
                const done = (frames, hasAudio = false, audioKnown = false, audioUnknown = false) => {
                    clearTimeout(timer);
                    try { el.removeAttribute("src"); el.load?.(); } catch (e) { /* ignore */ }
                    finish(frames, hasAudio, audioKnown, audioUnknown);
                };
                el.onloadedmetadata = () => {
                    const d = Number(el.duration);
                    const frames = Number.isFinite(d) && d > 0 ? Math.floor(d * FPS + 0.05) : 0;
                    // Browser fallback cannot reliably detect an audio stream on all engines.
                    const known = kind === "video" && typeof el.mozHasAudio === "boolean";
                    done(frames, known ? !!el.mozHasAudio : false, kind === "video", kind === "video" && !known);
                };
                el.onerror = () => done(0, false, kind === "video", kind === "video");
                el.src = previewMediaUrl(p);
            } catch (e) {
                finish(0, false, kind === "video", kind === "video");
            }
        };
        try {
            const url = "/h3studio/timeline/media_info?kind=" + encodeURIComponent(kind) +
                "&path=" + encodeURIComponent(p) + "&t=" + Date.now();
            const req = (api && api.fetchApi) ? api.fetchApi(url) : fetch(url);
            Promise.resolve(req).then((res) => {
                if (!res || !res.ok) throw new Error("HTTP " + (res ? res.status : "network"));
                return res.json();
            }).then((d) => {
                if (!d || d.error) throw new Error((d && d.error) || "probe failed");
                const frames = Math.max(0, Math.round(Number(d.frames) || 0));
                if (frames > 0) {
                    finish(frames, kind === "video" ? !!d.has_audio : true, kind === "video");
                } else {
                    browserProbe();
                }
            }).catch(() => browserProbe());
        } catch (e) {
            browserProbe();
        }
    }
    function applyMediaLimit(kind, path, maxFrames) {
        if (!maxFrames || maxFrames <= 0) return;
        let changed = false;
        if (kind === "video") {
            for (const c of state.ic_video) {
                if (c.kind !== "video" || cleanPath(c.source) !== path || c.end == null) continue;
                let srcIn = Math.max(0, int(c.source_in, 0));
                if (srcIn >= maxFrames) { srcIn = Math.max(0, maxFrames - 1); c.source_in = srcIn; changed = true; }
                const maxLen = Math.max(1, maxFrames - srcIn);
                if (c.end - c.start > maxLen) {
                    c.end = c.start + maxLen;
                    changed = true;
                }
            }
        } else {
            for (const tr of state.ic_audio_tracks) {
                for (const c of tr.clips || []) {
                    if (cleanPath(c.audio) !== path) continue;
                    let srcIn = Math.max(0, int(c.source_in, 0));
                    if (srcIn >= maxFrames) { srcIn = Math.max(0, maxFrames - 1); c.source_in = srcIn; changed = true; }
                    const maxLen = Math.max(1, maxFrames - srcIn);
                    if (c.end - c.start > maxLen) {
                        c.end = c.start + maxLen;
                        changed = true;
                    }
                }
            }
        }
        if (changed) {
            syncDuration(state);
            if (drag) { refreshFields(); drawCanvas(); }
            else commit(true);
        }
    }
    function ensureAllMediaLimits() {
        for (const c of state.ic_video) {
            if (c.kind === "video" && c.source) probeMediaMaxFrames(c.source, "video");
        }
        for (const tr of state.ic_audio_tracks) {
            for (const c of tr.clips || []) if (c.audio) probeMediaMaxFrames(c.audio, "audio");
        }
    }
    function audioClipsSorted(track, exclude = null) {
        return (track?.clips || []).filter((c) => c !== exclude).slice()
            .sort((a, b) => a.start - b.start || a.end - b.end);
    }
    function audioFreeRanges(track, exclude = null) {
        const clips = audioClipsSorted(track, exclude);
        const ranges = [];
        let cur = 0;
        for (const c of clips) {
            if (c.start > cur) ranges.push([cur, c.start]);
            cur = Math.max(cur, c.end);
        }
        ranges.push([cur, MAX_ANCHOR_FRAME]);
        return ranges;
    }
    function findAudioSlot(track, preferred, len, exclude = null) {
        const pref = clamp(Math.round(Number(preferred) || 0), 0, MAX_ANCHOR_FRAME - 1);
        const L = Math.max(1, Math.round(Number(len) || 1));
        const ranges = audioFreeRanges(track, exclude);
        for (const [a, b] of ranges) {
            if (b - a < L) continue;
            const s = Math.max(pref, a);
            if (s + L <= b) return s;
        }
        let best = null, bd = Infinity;
        for (const [a, b] of ranges) {
            if (b - a < L) continue;
            const s = clamp(pref, a, b - L);
            const d = Math.abs(s - pref);
            if (d < bd) { bd = d; best = s; }
        }
        return best;
    }
    function audioAllowedStart(track, clip, desired, len) {
        const ranges = audioFreeRanges(track, clip);
        const L = Math.max(1, Math.round(len));
        let best = null, bd = Infinity;
        for (const [a, b] of ranges) {
            if (b - a < L) continue;
            const s = clamp(Math.round(desired), a, b - L);
            const d = Math.abs(s - desired);
            if (d < bd) { bd = d; best = s; }
        }
        return best;
    }
    function audioNeighborBounds(track, clip) {
        let prevEnd = 0, nextStart = MAX_ANCHOR_FRAME;
        for (const c of audioClipsSorted(track, clip)) {
            if (c.end <= clip.start) prevEnd = Math.max(prevEnd, c.end);
            else if (c.start >= clip.end) nextStart = Math.min(nextStart, c.start);
        }
        return { prevEnd, nextStart };
    }
    function retilePrompts() {
        for (const p of state.prompts) {
            if (p.take_parts == null) {
                const len = Math.max(1, Math.round((Number(p.end) || 0) - (Number(p.start) || 0)));
                p.gen_length = len;
                p.take_parts = null;
            } else {
                if (p.gen_length == null || !Number.isFinite(Number(p.gen_length)) || Number(p.gen_length) <= 0) {
                    p.gen_length = Math.max(1, Math.round((Number(p.end) || 0) - (Number(p.start) || 0)));
                }
                p.take_parts = canonicalTakeParts(p.take_parts, p.gen_length);
            }
        }
        repairExtendGeometry(state.prompts);
        let pos = 0;
        for (let i = 0; i < state.prompts.length; i++) {
            const p = state.prompts[i];
            p.start = pos;
            p.end = pos + takePlayedLength(p);
            if (i === 0) p.join = "cut";
            pos = p.end;
        }
        syncDuration(state);
    }
    function takeCutsActive(clip) {
        return !!(clip && clip.take_parts != null);
    }
    function takeZeroOutput(clip) {
        if (!clip || clip.take_parts == null) return false;
        return (normTakeParts(clip.take_parts, _takeGenLength(clip)) || []).length === 0;
    }
    function activePartList(clip) {
        if (!clip) return [];
        const gl = _takeGenLength(clip);
        if (clip.take_parts == null) {
            return [{ id: "full", start: 0, end: gl }];
        }
        return normTakeParts(clip.take_parts, gl) || [];
    }
    function splitPartAt(clip, partId, frame) {
        if (!clip || clip.edit_locked) return null;
        const gl = _takeGenLength(clip);
        if (gl <= 0) return null;
        const wasLegacy = clip.take_parts == null;
        const parts = wasLegacy
            ? [{ id: uid("pt"), start: 0, end: gl }]
            : (normTakeParts(clip.take_parts, gl) || []).map((p) => ({ ...p }));
        let idx = parts.findIndex((p) => p.id === partId);
        if (wasLegacy) idx = 0;
        if (idx < 0) {
            if (parts.length === 1) idx = 0;
            else return null;
        }
        const part = parts[idx];
        const f = snapTakeCut(frame, clip.join, gl, snapCuts);
        if (!(f > part.start && f < part.end)) return null;
        const right = { id: uid("pt"), start: f, end: part.end };
        part.end = f;
        parts.splice(idx + 1, 0, right);
        clip.gen_length = gl;
        clip.take_parts = canonicalTakeParts(parts, gl);
        selectedPartId = right.id;
        retilePrompts();
        return { partId: right.id, leftId: part.id, frame: f };
    }
    function trimPart(clip, partId, edge, frame) {
        if (!clip || clip.edit_locked || clip.length_locked) return false;
        const gl = _takeGenLength(clip);
        if (gl <= 0) return false;
        const wasLegacy = clip.take_parts == null;
        const parts = wasLegacy
            ? [{ id: uid("pt"), start: 0, end: gl }]
            : (normTakeParts(clip.take_parts, gl) || []).map((p) => ({ ...p }));
        let idx = parts.findIndex((p) => p.id === partId);
        if (wasLegacy) idx = 0;
        if (idx < 0) {
            if (edge === "start") idx = 0;
            else idx = parts.length - 1;
        }
        if (idx < 0 || !parts[idx]) return false;
        const part = parts[idx];
        let f = snapTakeCut(frame, clip.join, gl, snapCuts);
        const prev = idx > 0 ? parts[idx - 1] : null;
        const next = idx < parts.length - 1 ? parts[idx + 1] : null;
        if (edge === "start") {
            const lo = prev ? Math.max(0, prev.end) : 0;
            f = clamp(f, lo, Math.max(lo, part.end - 1));
            if (f === part.start) return false;
            part.start = f;
        } else {
            const hi = next ? Math.min(gl, next.start) : gl;
            f = clamp(f, Math.min(hi, part.start + 1), Math.max(part.start + 1, hi));
            if (f === part.end) return false;
            part.end = f;
        }
        clip.gen_length = gl;
        clip.take_parts = canonicalTakeParts(parts, gl);
        if (clip.take_parts == null) selectedPartId = null;
        retilePrompts();
        return true;
    }
    function deletePart(clip, partId) {
        if (!clip || clip.edit_locked) return false;
        const gl = _takeGenLength(clip);
        if (gl <= 0) return false;
        const wasLegacy = clip.take_parts == null;
        const parts = wasLegacy
            ? [{ id: partId || uid("pt"), start: 0, end: gl }]
            : (normTakeParts(clip.take_parts, gl) || []).map((p) => ({ ...p }));
        let idx = parts.findIndex((p) => p.id === partId);
        if (wasLegacy) idx = 0;
        if (idx < 0) {
            if (!partId && parts.length) idx = parts.length - 1;
            else return false;
        }
        const removed = parts.splice(idx, 1)[0];
        clip.gen_length = gl;
        clip.take_parts = canonicalTakeParts(parts, gl);
        if (selectedPartId === removed.id) {
            selectedPartId = parts.length ? parts[Math.min(idx, parts.length - 1)].id : null;
        }
        retilePrompts();
        return true;
    }
    function resetTakeCuts(clip) {
        if (!clip) return false;
        const gl = _takeGenLength(clip) || Math.max(1, Math.round((Number(clip.end) || 0) - (Number(clip.start) || 0)));
        clip.gen_length = gl;
        clip.take_parts = null;
        // Keep displayed span equal to gen_length before retilePrompts derives
        // legacy (no-cuts) generation lengths from start/end.
        clip.end = (Number(clip.start) || 0) + gl;
        selectedPartId = null;
        retilePrompts();
        return true;
    }
    function promptTrimBlocked(clip, edge) {
        const idx = state.prompts.indexOf(clip);
        if (idx < 0) return true;
        if (clip.edit_locked) return true;
        if (clip.length_locked) return true;
        if (edge === "start") {
            if (idx === 0) return true;
            const prev = state.prompts[idx - 1];
            return !!(prev && prev.length_locked);
        }
        if (edge === "end") {
            const next = state.prompts[idx + 1];
            return !!(next && next.length_locked);
        }
        return false;
    }
    const INSERT_MODES = {
        "cut+cut": { join: "cut", prepend: false, desc: "left: cut · right: cut (independent clip)" },
        "cut+extend": { join: "extend", prepend: false, desc: "left: extend (continues left clip) · right: cut" },
        "prepend+cut": { join: "cut", prepend: true, desc: "left: cut · right: prepend (before right clip)" },
        "prepend+extend": { join: "extend", prepend: true, desc: "left: extend · right: prepend (both links)" },
    };
    function insertDonor(boundaryIdx) {
        const arr = state.prompts;
        const left = arr[boundaryIdx], right = arr[boundaryIdx + 1];
        if (!left || !right) return null;
        const useLeft = !left.length_locked && !left.edit_locked;
        const useRight = !right.length_locked && !right.edit_locked;
        if (!useLeft && !useRight) return null;
        const donor = useLeft ? left : right;
        const donorLen = Math.max(0, donor.end - donor.start);
        if (donorLen <= 1) return null;
        const maxFrames = Math.max(H3_FRAME_BASE, donorLen);
        const targetLen = Math.max(H3_FRAME_BASE, Math.floor(donorLen / 2));
        const defaultFrames = fitH3Len(Math.min(defaultClipFrames(), targetLen), maxFrames);
        return { left, right, donor, donorLen, maxFrames, defaultFrames, useLeft };
    }
    function insertPromptBetween(boundaryIdx, modeKey, frames) {
        const arr = state.prompts;
        if (arr.slice(boundaryIdx + 1).some((p) => p.edit_locked)) {
            statusText.style.color = "#ffcf8a";
            statusText.textContent = "Insert blocked: a segment after this point is locked. Unlock it first.";
            return false;
        }
        const donorInfo = insertDonor(boundaryIdx);
        if (!donorInfo) return false;
        const mode = INSERT_MODES[modeKey] || INSERT_MODES["cut+cut"];
        const wantLen = Number(frames) || donorInfo.defaultFrames;
        const len = fitH3Len(wantLen, donorInfo.maxFrames);
        // H3 clip lengths are 17k+5. Inserting a legal new clip and keeping
        // the donor neighbour legal means the combined span advances by 5f
        // (or more for legacy non-grid donor lengths); retilePrompts then
        // keeps every other clip's own duration and shifts them if needed.
        const remainLen = snapH3Length(Math.max(H3_FRAME_BASE, donorInfo.donorLen - len));
        let start, end;
        if (donorInfo.useLeft) {
            donorInfo.left.end = donorInfo.left.start + remainLen;
            start = donorInfo.left.end;
            end = start + len;
        } else {
            donorInfo.right.end = donorInfo.right.start + remainLen;
            start = donorInfo.right.start;
            end = start + len;
        }
        const clip = {
            id: uid("pr"), label: "Prompt " + (arr.length + 1), start, end,
            join: mode.join, prepend: mode.prepend, length_locked: false, edit_locked: false,
            prompt_view: "", mode: "normal", prompt: "",
            refs: [], videos: [], audios: [], refmods: [],
        };
        arr.splice(boundaryIdx + 1, 0, clip);
        retilePrompts();
        selectOnlyPrompt(clip.id);
        sel = { type: "prompt", id: clip.id };
        commit(true);
        return true;
    }
    const APPEND_MODES = {
        cut: { desc: "hard cut after the previous clip (independent prompt)" },
        extend: { desc: "extend chain: continues the previous clip as one take chain" },
    };
    function promptAppendHandleX() {
        const W = Math.max(240, Math.floor(layout.W || canvas.clientWidth || 800));
        return clamp(xOf(promptTrackEnd()), layout.left + 14, W - layout.right - 12);
    }
    function appendPromptClip(modeKey, frames, prepend = false) {
        const arr = state.prompts;
        const start = promptTrackEnd();
        const last = arr[arr.length - 1];
        const makeExtend = modeKey === "extend" && !!last;
        const len = makeExtend
            ? snapExtendLength(Math.round(Number(frames) || defaultExtendFrames()))
            : snapH3Length(Math.round(Number(frames) || defaultClipFrames()));
        const clip = {
            id: uid("pr"), label: "Prompt " + (arr.length + 1),
            start, end: start + len,
            join: makeExtend ? "extend" : "cut",
            prepend: !!prepend, length_locked: false, edit_locked: false, prompt_view: "",
            mode: "normal", prompt: "",
            refs: [], videos: [], audios: [], refmods: [],
        };
        arr.push(clip);
        retilePrompts();
        selectOnlyPrompt(clip.id);
        sel = { type: "prompt", id: clip.id };
        commit(true);
        return clip;
    }
    const PREPEND_LINK_MODES = {
        "cut+cut": { oldJoin: "cut", prepend: false,
            desc: "hard cut: new clip is an independent root; old first clip keeps its own cut" },
        "cut+extend": { oldJoin: "extend", prepend: false,
            desc: "extend: old first clip continues seamlessly from the new root clip" },
        "prepend+cut": { oldJoin: "cut", prepend: true,
            desc: "prepend guide: new clip uses old first's IC slice as a forward end guide; hard cut after" },
        "prepend+extend": { oldJoin: "extend", prepend: true,
            desc: "prepend guide + extend: new clip is guided by old first; old first continues from it" },
    };
    function insertPromptBeforeFirst(modeKey, frames, durationSeconds = null) {
        const arr = state.prompts;
        if (arr.some((p) => p.edit_locked)) {
            statusText.style.color = "#ffcf8a";
            statusText.textContent = "Prepend blocked: a segment is locked and would be shifted. Unlock it first.";
            return null;
        }
        const mode = PREPEND_LINK_MODES[modeKey] || PREPEND_LINK_MODES["cut+extend"];
        let want = Number(frames) || 0;
        if ((!Number.isFinite(want) || want <= 0) && durationSeconds != null) {
            const d = Number(durationSeconds);
            if (Number.isFinite(d) && d > 0) want = Math.round(d * FPS);
        }
        if (!Number.isFinite(want) || want <= 0) want = defaultClipFrames();
        const len = fitH3Len(Math.max(H3_FRAME_BASE, Math.round(want)), 600 * FPS);
        const clip = {
            id: uid("pr"), label: "Prompt " + (arr.length + 1),
            start: 0, end: len, join: "cut", prepend: !!mode.prepend,
            length_locked: false, edit_locked: false, mode: "normal", prompt: "",
            refs: [], videos: [], audios: [], refmods: [],
        };
        arr.unshift(clip);
        if (arr.length > 1) arr[1].join = mode.oldJoin; // old first keeps its own duration
        retilePrompts();
        selectOnlyPrompt(clip.id);
        sel = { type: "prompt", id: clip.id };
        commit(true);
        return clip;
    }
    function openInsertDialog(boundaryIdx, kind = "between") {
        const isAppend = kind === "append";
        const isPrependStart = kind === "prependStart";
        const arr = state.prompts;
        if (isPrependStart && !arr.length) { kind = "append"; }
        const isAppendNow = kind === "append";
        const isStartNow = kind === "prependStart";
        if (isStartNow && arr.some((p) => p.edit_locked)) {
            statusText.style.color = "#ffcf8a";
            statusText.textContent = "Prepend blocked: a segment is locked and would be shifted. Unlock it first.";
            return;
        }
        if (!isAppendNow && !isStartNow && arr.slice(boundaryIdx + 1).some((p) => p.edit_locked)) {
            statusText.style.color = "#ffcf8a";
            statusText.textContent = "Insert blocked: a segment after this point is locked. Unlock it first.";
            return;
        }
        const infoD = isAppendNow ? {
            left: arr[arr.length - 1] || null, right: null,
            defaultFrames: defaultClipFrames(), maxFrames: 60 * FPS,
            useLeft: false, append: true,
        } : isStartNow ? {
            left: null, right: arr[0] || null,
            defaultFrames: defaultClipFrames(), maxFrames: 600 * FPS,
            useLeft: false, prependStart: true,
        } : insertDonor(boundaryIdx);
        if (!infoD) {
            statusText.style.color = "#ffcf8a";
            statusText.textContent = "Insert blocked: both neighbouring clips are length-locked (or the donor has no room). Unlock one to insert here.";
            return;
        }
        const overlay = mkEl("div", "position:fixed;inset:0;background:rgba(6,9,14,0.72);z-index:99999;display:flex;align-items:center;justify-content:center;backdrop-filter:blur(2px);");
        const box = mkEl("div", "width:min(560px,95vw);max-height:92vh;overflow:auto;background:#151920;color:#e8eaee;border:1px solid #3b4656;border-radius:10px;padding:14px;display:flex;flex-direction:column;gap:9px;font:12px sans-serif;box-shadow:0 18px 60px rgba(0,0,0,0.6);");
        const title = mkEl("div", "font-size:15px;font-weight:bold;color:#f2f5fa;",
            isAppendNow ? ("Add prompt clip after " + (infoD.left ? '"' + infoD.left.label + '"' : "timeline start"))
            : isStartNow ? ("Prepend prompt clip before \"" + infoD.right.label + "\"")
            : ("Insert prompt between \"" + infoD.left.label + "\" and \"" + infoD.right.label + "\""));
        const sub = mkEl("div", "color:#8d9aab;font-size:11px;line-height:1.45;",
            isAppendNow
                ? ("The new clip starts at frame " + promptTrackEnd() + " (" + fmtSec(promptTrackEnd()) + ") and extends the prompt track; no existing clip is trimmed. H3 lengths snap to 17k+5 frames.")
                : isStartNow
                    ? ("The new clip starts at frame 0 (0.00s) and shifts all existing clips right by its full length; existing clip durations stay unchanged. H3 lengths snap to 17k+5 frames. Choose whether the old first clip hard-cuts or extends from the new root.")
                    : ("Choose how the new clip links to its neighbours. H3 lengths snap to 17k+5 frames (" +
                       (infoD.useLeft ? "left clip is unlocked" : "left is length-locked, right clip is unlocked") +
                       "); the donor keeps the nearest valid duration, so an insertion adds at least 5f. Max " +
                       infoD.maxFrames + "f (" + (infoD.maxFrames / FPS).toFixed(2) + "s)."));
        const durRow = mkEl("div", "display:flex;gap:6px;align-items:center;flex-wrap:wrap;");
        const durIn = mkInput("number", "frames", "width:96px;");
        durIn.min = String(H3_FRAME_BASE); durIn.max = String(infoD.maxFrames); durIn.step = String(H3_FRAME_STEP); durIn.value = String(infoD.defaultFrames);
        const durSec = mkEl("span", "color:#9fd3ff;font:600 11px ui-monospace,Consolas,monospace;", "");
        durRow.append(mkEl("span", "", "Length (frames, 17k+5)"), durIn, durSec);
        function syncDurSec() {
            const raw = Math.max(1, int(durIn.value, infoD.defaultFrames));
            const snapped = fitH3Len(raw, infoD.maxFrames);
            durSec.textContent = fmtFramesSec(raw) + (snapped !== raw ? " -> H3 " + fmtFramesSec(snapped) : "");
        }
        durIn.oninput = syncDurSec;
        syncDurSec();
        const btnGrid = mkEl("div", "display:grid;grid-template-columns:1fr 1fr;gap:7px;");
        function close() {
            try { document.removeEventListener("keydown", onKey); } catch (e) {}
            if (overlay.isConnected) overlay.remove();
        }
        function onKey(ev) { if (ev.key === "Escape") { ev.stopPropagation(); close(); } }
        const linkModes = isAppendNow ? APPEND_MODES : isStartNow ? PREPEND_LINK_MODES : INSERT_MODES;
        const keys = isAppendNow ? ["cut", "extend"] : ["cut+cut", "cut+extend", "prepend+cut", "prepend+extend"];
        for (const key of keys) {
            const m = linkModes[key];
            const b = document.createElement("button");
            b.style.cssText = "background:#22303a;color:#e8eaee;border:1px solid #3d5668;border-radius:6px;padding:8px 9px;cursor:pointer;text-align:left;font:12px sans-serif;display:flex;flex-direction:column;gap:2px;";
            const k = mkEl("span", "font-weight:bold;color:#bfe9dc;", key.replaceAll("+", " + "));
            const d = mkEl("span", "color:#8d9aab;font-size:10px;line-height:1.3;", m.desc);
            b.append(k, d);
            b.onclick = () => {
                const frames = fitH3Len(int(durIn.value, infoD.defaultFrames), infoD.maxFrames);
                close();
                if (isAppendNow) {
                    const c = appendPromptClip(key, frames);
                    info.textContent = "Added " + key + " at the end";
                    statusText.style.color = "#e8eaee";
                    statusText.textContent = "Added " + c.label + " (" + key + ", " + fmtFramesSec(c.end - c.start) + ", 17k+5) after the last prompt; timeline now " + fmtFramesSec(promptTrackEnd()) + ".";
                } else if (isStartNow) {
                    const oldFirst = infoD.right;
                    const c = insertPromptBeforeFirst(key, frames);
                    info.textContent = "Prepended " + key + " before first clip";
                    statusText.style.color = "#e8eaee";
                    statusText.textContent = "Prepended " + c.label + " (" + key + ", " + fmtFramesSec(c.end - c.start) + ", 17k+5) before \"" + (oldFirst?.label || "first clip") + "\"; timeline now " + fmtFramesSec(promptTrackEnd()) + ".";
                } else if (insertPromptBetween(boundaryIdx, key, frames)) {
                    const c = selectedPrompt();
                    info.textContent = "Inserted " + key + " between clips";
                    statusText.style.color = "#e8eaee";
                    statusText.textContent = "Inserted prompt (" + key + ", " + (c ? fmtFramesSec(c.end - c.start) : fmtFramesSec(frames)) + ", 17k+5) between \"" + infoD.left.label + "\" and \"" + infoD.right.label + "\"; timeline now " + fmtFramesSec(promptTrackEnd()) + ".";
                }
            };
            btnGrid.append(b);
        }
        const foot = mkEl("div", "display:flex;justify-content:flex-end;gap:6px;");
        const cancel = mkBtn("Cancel", "Close without inserting");
        cancel.onclick = close;
        foot.append(cancel);
        box.append(title, sub, durRow, btnGrid, foot);
        overlay.append(box);
        overlay.addEventListener("pointerdown", (ev) => ev.stopPropagation());
        overlay.addEventListener("mousedown", (ev) => { ev.stopPropagation(); if (ev.target === overlay) close(); });
        overlay.addEventListener("wheel", (ev) => ev.stopPropagation());
        document.addEventListener("keydown", onKey);
        document.body.append(overlay);
        durIn.focus();
        durIn.select?.();
    }

    function findAudioTrack(clip) {
        for (const tr of state.ic_audio_tracks) if (tr.clips.includes(clip)) return tr;
        return null;
    }
    function nextAudioTrackName() {
        const used = new Set(state.ic_audio_tracks.map((t) => t.name));
        let n = state.ic_audio_tracks.length + 1;
        let name = "Audio " + n;
        while (used.has(name)) { n += 1; name = "Audio " + n; }
        return name;
    }
    function moveAudioClipToTrack(clip, targetTrack, removeEmpty = true, preferredStart = null) {
        const src = findAudioTrack(clip);
        if (!src || !targetTrack || src === targetTrack) return false;
        const len = Math.max(1, clip.end - clip.start);
        // Never create same-track overlaps: place the clip at the preferred
        // (or current) start if free, otherwise in the nearest free gap.
        const pref = preferredStart == null ? clip.start : Math.round(Number(preferredStart) || 0);
        const slot = findAudioSlot(targetTrack, pref, len, null);
        if (slot == null) return false;
        clip.start = slot;
        clip.end = slot + len;
        src.clips = src.clips.filter((c) => c !== clip);
        targetTrack.clips.push(clip);
        targetTrack.clips.sort((a, b) => a.start - b.start);
        if (removeEmpty && src.clips.length === 0) {
            state.ic_audio_tracks = state.ic_audio_tracks.filter((tr) => tr !== src);
        }
        return true;
    }
    function moveAudioClipToNewTrack(clip) {
        const nt = { id: uid("at"), name: nextAudioTrackName(), clips: [] };
        state.ic_audio_tracks.push(nt);
        moveAudioClipToTrack(clip, nt, true);
        return nt;
    }
    function icvFreeGaps() {
        const dur = Math.max(1, state.duration_frames);
        const arr = state.ic_video.slice().sort((a, b) => a.start - b.start);
        const gaps = [];
        let cur = 0;
        for (const c of arr) {
            if (c.start > cur) gaps.push([cur, c.start]);
            cur = Math.max(cur, c.end == null ? dur : c.end);
        }
        if (cur < dur) gaps.push([cur, dur]);
        return gaps;
    }
    function addIcvAt(frame) {
        const dur = Math.max(1, state.duration_frames);
        const sorted = state.ic_video.slice().sort((a, b) => a.start - b.start);
        let start = clamp(Math.round(Number(frame) || 0), 0, MAX_ANCHOR_FRAME - 1);
        for (let guard = 0; guard <= sorted.length; guard++) {
            const hit = sorted.find((c) => c.start <= start && start < (c.end == null ? MAX_ANCHOR_FRAME : c.end));
            if (!hit) break;
            start = hit.end == null ? MAX_ANCHOR_FRAME - 1 : hit.end;
        }
        if (start >= MAX_ANCHOR_FRAME - 1) {
            statusText.style.color = "#ffcf8a";
            statusText.textContent = "No free space for an IC Video clip here.";
            return null;
        }
        const nextStart = sorted.reduce((m, c) => (c.start > start ? Math.min(m, c.start) : m), MAX_ANCHOR_FRAME);
        const wantLen = defaultClipFrames();
        const maxLen = Math.max(1, Math.min(nextStart - start, MAX_ANCHOR_FRAME - start));
        const end = start + snapH3LengthWithin(wantLen, Math.min(H3_FRAME_BASE, maxLen), maxLen, false);
        const c = { id: uid("icv"), label: "IC Video", kind: "video", source: "", start, end, source_in: 0, max_short: 0 };
        state.ic_video.push(c);
        state.ic_video.sort((a, b) => a.start - b.start);
        sel = { type: "icv", id: c.id };
        promptSel = new Set();
        commit(true);
        return c;
    }
    function addAudioClipToTrack(tr, frame) {
        if (!tr) return null;
        const len = defaultClipFrames();
        const preferred = clamp(Math.round(Number(frame) || 0), 0, MAX_ANCHOR_FRAME - 1);
        const start = findAudioSlot(tr, preferred, len, null);
        if (start == null) {
            statusText.style.color = "#ffcf8a";
            statusText.textContent = "No free gap on this IC Audio track for a new clip.";
            return null;
        }
        const end = start + len;
        const clip = { id: uid("ac"), label: "audio", audio: "", start, end, source_in: 0, volume: 1.0 };
        tr.clips.push(clip);
        tr.clips.sort((a, b) => a.start - b.start);
        sel = { type: "audio", id: clip.id };
        promptSel = new Set();
        commit(true);
        if (start !== preferred) {
            statusText.style.color = "#c8d0db";
            statusText.textContent = `IC Audio track "${tr.name}": placed the new clip (${fmtFramesSec(len)}) at the next free gap ${start}f (${fmtSec(start)}) - no same-track overlaps.`;
        }
        return clip;
    }
    function addAudioTrackAndClip(frame) {
        const tr = { id: uid("at"), name: nextAudioTrackName(), clips: [] };
        state.ic_audio_tracks.push(tr);
        const clip = addAudioClipToTrack(tr, frame);
        if (clip) {
            statusText.style.color = "#e8eaee";
            statusText.textContent = `Added IC Audio track "${tr.name}" with a clip (${fmtFramesSec(clip.end - clip.start)}) at ${clip.start}f (${fmtSec(clip.start)}) - paste/upload the audio file in the inspector.`;
        }
        return tr;
    }
    function deleteAudioTrack(indexOrTrack) {
        const idx = (typeof indexOrTrack === "number")
            ? indexOrTrack : state.ic_audio_tracks.indexOf(indexOrTrack);
        const tr = idx >= 0 ? state.ic_audio_tracks[idx] : null;
        if (!tr) return false;
        const name = tr.name || "IC Audio";
        const names = (tr.clips || []).map((c) => c.label || c.audio).filter(Boolean);
        if (!window.confirm('Delete IC Audio track "' + name + '"' +
            (names.length ? ' with ' + names.length + ' clip' + (names.length === 1 ? '' : 's') : '') +
            '?\n\nAll clips on this track will be removed.\nYou can undo this with Undo / Ctrl+Z.')) return false;
        const ac = selectedAudio();
        if (ac && ac.track === tr) sel = null;
        state.ic_audio_tracks.splice(idx, 1);
        commit(true);
        statusText.style.color = "#e8eaee";
        statusText.textContent = `Deleted IC Audio track "${name}"` +
            (names.length ? ` (${names.length} clip${names.length === 1 ? "" : "s"})` : "") + ".";
        return true;
    }
    function addHandleAt(ev) {
        const p = canvasPos(ev);
        const hs = layout.addHandles || [];
        const rad = Math.max(9, 9 * (p.sx || 1));
        let best = null, bd = 1e9;
        for (const h of hs) {
            if (h.w && h.h) {
                const x0 = h.x - h.w, y0 = h.y - h.h / 2;
                if (p.x >= x0 - 2 && p.x <= h.x + 2 && p.y >= y0 - 2 && p.y <= y0 + h.h + 2) return h;
                continue;
            }
            const d = Math.hypot(p.x - h.x, p.y - h.y);
            if (d <= rad && d < bd) { best = h; bd = d; }
        }
        return best;
    }
    function clickAddHandle(h) {
        if (!h) return;
        if (h.type === "icv_add") addIcvAt(h.frame);
        else if (h.type === "audio_add") addAudioClipToTrack(state.ic_audio_tracks[h.trackIndex], h.frame);
        else if (h.type === "audio_del") deleteAudioTrack(h.trackIndex);
    }

    // ------------------------------------------------------------- magnets
    // Magnet is primarily for aligning segment edges exactly on the same or
    // different tracks. Playhead / timeline ends are lower-priority fallbacks;
    // the old 1-second grid was removed because it stole snaps from segments.
    function snapCandidateGroups(excludeClip) {
        const segs = [], anchors = [], seen = new Set();
        const mk = (out) => (f) => {
            const n = Math.round(Number(f));
            if (!Number.isFinite(n) || n < 0) return;
            if (seen.has(n)) return;
            seen.add(n); out.push(n);
        };
        const addSeg = mk(segs), addAnchor = mk(anchors);
        for (const p of state.prompts) {
            if (p === excludeClip) continue;
            addSeg(p.start); addSeg(p.end);
        }
        for (const c of state.ic_video) {
            if (c === excludeClip) continue;
            addSeg(c.start); if (c.end != null) addSeg(c.end);
        }
        for (const tr of state.ic_audio_tracks) for (const c of tr.clips) {
            if (c === excludeClip) continue;
            addSeg(c.start); addSeg(c.end);
        }
        addAnchor(0); addAnchor(state.duration_frames); addAnchor(playhead);
        return { segs, anchors };
    }
    function _bestSnap(vals, targets, thr) {
        let best = null, bestD = thr + 1e-9;
        for (const c of targets) {
            const d = Math.abs(c - vals);
            if (d <= thr && d < bestD) { best = c; bestD = d; }
        }
        return best;
    }
    function snapEdge(frame, sx, enabled, excludeClip) {
        const rounded = Math.round(frame);
        if (!enabled) return { frame: rounded, snap: null };
        const thr = 10 * (sx || 1) / Math.max(0.001, layout.pxPerFrame);
        const groups = snapCandidateGroups(excludeClip);
        for (const targets of [groups.segs, groups.anchors]) {
            const best = _bestSnap(frame, targets, thr);
            if (best != null) return { frame: best, snap: best };
        }
        return { frame: rounded, snap: null };
    }
    function snapMoveStart(start, len, sx, enabled, excludeClip) {
        if (!enabled) return { start: Math.round(start), snap: null };
        const thr = 10 * (sx || 1) / Math.max(0.001, layout.pxPerFrame);
        const groups = snapCandidateGroups(excludeClip);
        for (const targets of [groups.segs, groups.anchors]) {
            let best = null, bestD = thr + 1e-9, bestSnap = null;
            for (const c of targets) {
                for (const edge of [start, start + len]) {
                    const d = c - edge;
                    if (Math.abs(d) <= thr && Math.abs(d) < bestD) {
                        best = start + d; bestD = Math.abs(d); bestSnap = c;
                    }
                }
            }
            if (best != null) return { start: Math.round(best), snap: bestSnap };
        }
        return { start: Math.round(start), snap: null };
    }

    // ------------------------------------------------------------- hit test
    function hitAt(ev) {
        const row = rowAt(ev);
        if (!row) return null;
        const p = canvasPos(ev);
        const f = frameAt(ev);
        const px = p.x;
        const edgePx = Math.max(8, EDGE * p.sx);   // ~10 screen px at any node zoom
        if (row.type === "newaudio") return { row, type: "newaudio", clip: null, edge: null, frame: f };
        if (row.type === "icvaudio") return { row, type: "icvaudio", clip: null, edge: null, frame: f };
        // The prompt insert-handle lane sits above the clip blocks and never
        // steals pointer hits from the trim edges below it.
        if (p.y < row.y + LABEL_H - 1) {
            return { row, type: row.type, clip: null, edge: null, frame: f };
        }
        const items = [];
        if (row.type === "prompt") {
            const ps = state.prompts.slice().sort((a, b) =>
                Number(takeZeroOutput(a)) - Number(takeZeroOutput(b)));
            for (const c of ps) items.push({ c, type: "prompt" });
        }
        if (row.type === "icv") for (const c of state.ic_video) items.push({ c, type: "icv" });
        if (row.type === "audio") for (const c of row.clips) items.push({ c, type: "audio" });
        for (let i = items.length - 1; i >= 0; i--) {
            const { c, type } = items[i];
            const inf = type === "icv" && c.end == null;
            const isPrompt = type === "prompt";
            const zeroOut = isPrompt && takeZeroOutput(c);
            const x0 = xOf(c.start);
            let x1 = inf ? 1e12 : xOf(c.end);
            if (zeroOut) x1 = x0 + 28;
            if (px >= x0 - 2 && px <= x1 + 2) {
                let partId = null;
                if (isPrompt && !zeroOut) {
                    const mapped = takeOutputToContent(c, f - c.start);
                    if (mapped && mapped.part) partId = c.take_parts == null ? "full" : mapped.part.id;
                }
                if (zeroOut) {
                    return { row, type, clip: c, edge: null, frame: f, partId: null, zeroOutput: true };
                }
                let edge = null;
                const drawnX1 = Math.min(x1, layout.W + edgePx);
                if (px <= x0 + edgePx) edge = "start";
                else if (!inf && px >= drawnX1 - edgePx) edge = "end";
                if ((drawnX1 - x0) / p.sx < 24 && !inf) {
                    edge = px >= (x0 + drawnX1) / 2 ? "end" : "start";
                }
                if (type === "icv" && inf && edge === "end") edge = "move";
                if (isPrompt && c.start === 0 && edge === "start") edge = "move";
                return { row, type, clip: c, edge, frame: f, partId };
            }
        }
        return { row, type: row.type, clip: null, edge: null, frame: f };
    }
    function speakerMarkerAt(ev) {
        const hit = hitAt(ev);
        if (!hit || hit.type !== "prompt" || !hit.clip) return null;
        const p = canvasPos(ev);
        if (p.y < hit.row.y + hit.row.h - 8) return null;
        const sp = speakerAtFrame(hit.frame);
        return sp ? { row: hit.row, clip: hit.clip, sp, frame: hit.frame } : null;
    }
    function insertHandleAt(ev) {
        const p = canvasPos(ev);
        const row = layout.rows.find((r) => r.type === "prompt");
        if (!row) return null;
        if (p.y < row.y - 2 || p.y > row.y + INSERT_H + 4) return null;
        const radius = Math.max(6.5, 7 * p.sx);
        const laneY = row.y + INSERT_H / 2;
        if (state.prompts.length) {
            const sx = xOf(0);
            if (Math.abs(p.x - sx) <= radius) {
                return { row, boundary: -1, kind: "prependStart", x: sx, y: laneY, disabled: false };
            }
        }
        for (let i = 0; i < state.prompts.length - 1; i++) {
            const a = state.prompts[i], b = state.prompts[i + 1];
            const hx = xOf(a.end);
            if (Math.abs(p.x - hx) <= radius) {
                return { row, boundary: i, kind: "between", x: hx, y: laneY, disabled: !!((a.length_locked || a.edit_locked) && (b.length_locked || b.edit_locked)) || state.prompts.slice(i + 1).some((p) => p.edit_locked) };
            }
        }
        const ax = promptAppendHandleX();
        if (Math.abs(p.x - ax) <= radius) {
            return { row, boundary: Math.max(0, state.prompts.length - 1), kind: "append", x: ax, y: laneY, disabled: false };
        }
        return null;
    }

    function isExtendClipAt(idx) {
        const p = state.prompts[idx];
        return !!(p && idx > 0 && String(p.join || "cut") === "extend");
    }
    function snapPromptBoundary(idx, desired) {
        const left = state.prompts[idx], right = state.prompts[idx + 1];
        if (!left || !right) return null;
        const leftExt = isExtendClipAt(idx);
        const rightExt = isExtendClipAt(idx + 1);
        const minL = leftExt ? EXTEND_BLOCK : H3_FRAME_BASE;
        const minR = rightExt ? EXTEND_BLOCK : H3_FRAME_BASE;
        const lo = left.start + minL;
        const hi = right.end - minR;
        if (lo > hi) return null;
        const stepL = leftExt ? EXTEND_BLOCK : H3_FRAME_STEP;
        const baseL = left.start + minL;
        const want = clamp(Math.round(desired), lo, hi);
        const k0 = Math.round((want - baseL) / stepL);
        let best = null, bd = Infinity;
        const consider = (B) => {
            if (B < lo || B > hi) return;
            if (!clipLenOnGrid(rightExt, right.end - B)) return;
            const dist = Math.abs(B - want);
            if (dist < bd) { bd = dist; best = B; }
        };
        for (let dk = -40; dk <= 40; dk++) consider(baseL + stepL * (k0 + dk));
        if (best === null) {
            const maxK = Math.floor((hi - baseL) / stepL);
            for (let k = 0; k <= maxK; k++) consider(baseL + stepL * k);
        }
        return best;
    }
    function snapLastClipLength(clip, desiredLen) {
        const ext = String(clip.join || "cut") === "extend";
        const want = Math.max(ext ? EXTEND_BLOCK : H3_FRAME_BASE, Math.round(Number(desiredLen) || 0));
        return ext ? snapExtendLength(want) : Math.max(H3_FRAME_BASE, snapH3Length(want));
    }
    function snapPromptClipLen(clip, desiredLen) {
        const ext = String(clip.join || "cut") === "extend";
        const min = ext ? EXTEND_BLOCK : H3_FRAME_BASE;
        const want = Math.max(min, Math.round(Number(desiredLen) || 0));
        if (ext) return snapExtendLength(want);
        return Math.max(min, snapH3Length(want));
    }
    function rippleTrimSelected(idx, edge, frame) {
        const arr = state.prompts;
        const clip = arr[idx];
        if (!clip) return false;
        const oldStart = clip.start, oldEnd = clip.end;
        if (edge === "end") {
            // Right boundary moves with the drag: selected clip's end/length
            // changes; all following clips shift by the same delta.
            const newLen = snapPromptClipLen(clip,
                Math.round(frame) - clip.start);
            const newEnd = clamp(clip.start + newLen, clip.start + 1, MAX_ANCHOR_FRAME);
            const delta = newEnd - oldEnd;
            if (!delta) return false;
            clip.end = newEnd;
            if (clip.take_parts == null) clip.gen_length = Math.max(1, Math.round(clip.end - clip.start));
            for (let j = idx + 1; j < arr.length; j++) {
                arr[j].start += delta;
                arr[j].end += delta;
            }
        } else if (edge === "start" && idx > 0) {
            // In a tiled timeline the clip start touches the previous clip,
            // so trimming the SELECTED clip's in-point shortens/lengthens it
            // from the right side of its box: start stays pinned to prev.end,
            // end moves, and all following clips shift keeping their lengths.
            const dragDelta = Math.round(frame) - oldStart;
            const newLen = snapPromptClipLen(clip, (oldEnd - oldStart) - dragDelta);
            const newEnd = clamp(clip.start + newLen, clip.start + 1, MAX_ANCHOR_FRAME);
            const delta = newEnd - oldEnd;
            if (!delta) return false;
            clip.end = newEnd;
            if (clip.take_parts == null) clip.gen_length = Math.max(1, Math.round(clip.end - clip.start));
            for (let j = idx + 1; j < arr.length; j++) {
                arr[j].start += delta;
                arr[j].end += delta;
            }
        } else {
            return false;
        }
        syncDuration(state);
        return true;
    }
    function setPromptBoundary(clip, edge, frame, snapLen = false) {
        const idx = state.prompts.indexOf(clip);
        if (idx < 0) return;
        if (clip.take_parts != null) {
            // A clip with take parts trims its first/last played part edge;
            // the take master stays full length (non-destructive).
            if (clip.edit_locked || clip.length_locked) return;
            const parts = activePartList(clip);
            if (!parts.length) return;
            const target = edge === "start" ? parts[0] : parts[parts.length - 1];
            const delta = Math.round(frame) - (edge === "start" ? clip.start : clip.end);
            const want = (edge === "start" ? target.start : target.end) + delta;
            trimPart(clip, target.id, edge, want);
            return;
        }
        if (trimMode) {
            // Ripple trim edits the SELECTED clip only: its own length changes
            // (snapped to its grid); every other clip keeps its length and all
            // clips after it shift. Locked selected clip stays protected.
            if (clip.edit_locked || clip.length_locked) return;
            rippleTrimSelected(idx, edge, frame);
            return;
        }
        if (promptTrimBlocked(clip, edge)) return;
        if (edge === "end") {
            const next = state.prompts[idx + 1];
            if (next) {
                const b = snapPromptBoundary(idx, frame);
                if (b === null) return;
                clip.end = b;
                next.start = b;
            } else {
                clip.end = clamp(clip.start + snapLastClipLength(clip, Math.round(frame) - clip.start),
                                 clip.start + 1, MAX_ANCHOR_FRAME);
            }
        } else if (edge === "start" && idx > 0) {
            const b = snapPromptBoundary(idx - 1, frame);
            if (b === null) return;
            const prev = state.prompts[idx - 1];
            prev.end = b;
            clip.start = b;
        }
        if (clip.take_parts == null) clip.gen_length = Math.max(1, Math.round(clip.end - clip.start));
        syncDuration(state);
    }
    const MAX_ANCHOR_FRAME = 3600 * FPS; // 1 hour safety cap for anchor clips
    function icvBounds(clip) {
        // IC Video is one aligned track: finite clips may not overlap and an
        // infinite image clip behaves as the last clip (matches backend).
        const arr = state.ic_video.slice().sort((a, b) => a.start - b.start);
        const i = arr.indexOf(clip);
        const dur = Math.max(1, state.duration_frames);
        const prev = i > 0 ? arr[i - 1] : null;
        const next = i >= 0 && i + 1 < arr.length ? arr[i + 1] : null;
        return {
            dur,
            prevEnd: prev ? (prev.end == null ? 0 : prev.end) : 0,
            nextStart: next ? next.start : MAX_ANCHOR_FRAME,
        };
    }
    function icvMaxEnd(clip, b) {
        let maxEnd = Math.max(clip.start + 1, b.nextStart);
        if (clip.kind === "video") {
            const lim = mediaMaxFrames(clip.source, "video");
            if (lim > 0) {
                maxEnd = Math.min(maxEnd, clip.start + Math.max(1, lim - (Number(clip.source_in) || 0)));
            }
        }
        return maxEnd;
    }
    function audioMaxLen(clip) {
        const lim = mediaMaxFrames(clip.audio, "audio");
        return lim > 0 ? Math.max(1, lim - (Number(clip.source_in) || 0)) : 0;
    }
    function setClipBoundary(clip, type, edge, frame, snapLen = false) {
        if (type === "prompt") { setPromptBoundary(clip, edge, frame, snapLen); return; }
        if (type === "icv") {
            const b = icvBounds(clip);
            const f = clamp(Math.round(frame), 0, MAX_ANCHOR_FRAME);
            if (edge === "start") {
                const hi = clip.end != null ? clip.end - 1 : Math.max(0, b.nextStart - 1);
                let lo = Math.min(b.prevEnd, Math.max(0, hi));
                let includeMax = false;
                if (clip.kind === "video") {
                    const lim = mediaMaxFrames(clip.source, "video");
                    if (lim > 0 && clip.end != null) {
                        const realLo = clip.end - Math.max(1, lim - (Number(clip.source_in) || 0));
                        includeMax = realLo >= lo;
                        lo = Math.max(lo, realLo);
                    }
                }
                let start = clamp(f, lo, Math.max(lo, hi));
                if (snapLen && clip.end != null) {
                    const maxLen = Math.max(1, clip.end - lo);
                    start = clip.end - fitH3Len(clip.end - start, maxLen, includeMax);
                    start = clamp(start, lo, Math.max(lo, hi));
                }
                clip.start = start;
            } else if (edge === "end" && clip.end != null) {
                let limLen = 0;
                if (clip.kind === "video") {
                    const lim = mediaMaxFrames(clip.source, "video");
                    if (lim > 0) limLen = Math.max(1, lim - (Number(clip.source_in) || 0));
                }
                const mediaEnd = limLen > 0 ? clip.start + limLen : null;
                const maxEnd = Math.min(icvMaxEnd(clip, b), mediaEnd == null ? b.nextStart : mediaEnd);
                let end = clamp(f, clip.start + 1, Math.max(clip.start + 1, maxEnd));
                if (snapLen) {
                    const maxLen = Math.max(1, maxEnd - clip.start);
                    const includeMax = limLen > 0 && clip.start + limLen <= b.nextStart;
                    end = clip.start + fitH3Len(end - clip.start, maxLen, includeMax);
                    end = clamp(end, clip.start + 1, Math.max(clip.start + 1, maxEnd));
                }
                clip.end = end;
            }
            syncDuration(state);
            return;
        }
        if (type === "audio") {
            const track = findAudioTrack(clip);
            const b = audioNeighborBounds(track, clip);
            const limLen = audioMaxLen(clip);
            if (edge === "start") {
                const hi = clip.end - 1;
                let lo = Math.min(b.prevEnd, Math.max(0, hi));
                let includeMax = false;
                if (limLen > 0) {
                    const realLo = clip.end - limLen;
                    includeMax = realLo >= lo;
                    lo = Math.max(lo, realLo);
                }
                let start = clamp(Math.round(frame), lo, Math.max(lo, hi));
                if (snapLen) {
                    const maxLen = Math.max(1, clip.end - lo);
                    start = clip.end - fitH3Len(clip.end - start, maxLen, includeMax);
                    start = clamp(start, lo, Math.max(lo, hi));
                }
                clip.start = start;
            } else {
                let maxEnd = Math.min(b.nextStart, MAX_ANCHOR_FRAME);
                let includeMax = false;
                if (limLen > 0) {
                    const mEnd = clip.start + limLen;
                    includeMax = mEnd <= b.nextStart;
                    maxEnd = Math.min(maxEnd, mEnd);
                }
                let end = clamp(Math.round(frame), clip.start + 1, Math.max(clip.start + 1, maxEnd));
                if (snapLen) {
                    const maxLen = Math.max(1, maxEnd - clip.start);
                    end = clip.start + fitH3Len(end - clip.start, maxLen, includeMax);
                    end = clamp(end, clip.start + 1, Math.max(clip.start + 1, maxEnd));
                }
                clip.end = end;
            }
            syncDuration(state);
            return;
        }
        const f = clamp(Math.round(frame), 0, MAX_ANCHOR_FRAME);
        if (edge === "start") clip.start = clamp(f, 0, clip.end - 1);
        else clip.end = clamp(f, clip.start + 1, MAX_ANCHOR_FRAME);
        syncDuration(state);
    }

    // ------------------------------------------------------ timeline context menu
    const ctxMenu = mkEl("div", "position:fixed;z-index:99995;display:none;flex-direction:column;min-width:184px;background:#1b212b;border:1px solid #3b4656;border-radius:6px;padding:4px;box-shadow:0 10px 30px rgba(0,0,0,0.55);font:12px sans-serif;color:#e8eaee;");
    const ctxMenuTitle = mkEl("div", "padding:3px 8px 5px;color:#9fb2c8;font-size:10px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:260px;", "");
    for (const t of ["pointerdown", "mousedown", "wheel", "contextmenu"]) {
        ctxMenu.addEventListener(t, (ev) => ev.stopPropagation());
    }
    function hideCtxMenu() {
        ctxMenu.style.display = "none";
        if (ctxMenu.isConnected) ctxMenu.remove();
    }
    function mkCtxItem(label, title, disabled = false) {
        const b = mkEl("button",
            "display:block;width:100%;text-align:left;padding:5px 8px;margin:1px 0;background:transparent;border:1px solid transparent;border-radius:4px;color:#e8eaee;font:12px sans-serif;cursor:pointer;",
            label);
        b.type = "button";
        b.title = title || "";
        if (disabled) {
            b.disabled = true;
            b.style.opacity = "0.42";
            b.style.cursor = "default";
        } else {
            b.addEventListener("pointerenter", () => { b.style.background = "#2b3a4d"; b.style.borderColor = "#4c6a88"; });
            b.addEventListener("pointerleave", () => { b.style.background = "transparent"; b.style.borderColor = "transparent"; });
        }
        ctxMenu.append(b);
        return b;
    }
    function showPromptCtxMenu(ev, clip) {
        hideCtxMenu();
        ctxMenu.innerHTML = "";
        ctxMenuTitle.textContent = "Prompt: " + (clip.label || clip.id);
        ctxMenu.append(ctxMenuTitle);
        const has = promptHasTake(clip);
        const lockItem = mkCtxItem(clip.edit_locked ? "Unlock segment" : "Lock segment (no trim / move / delete)",
            clip.edit_locked ? "Unlock this segment for editing again" : "Protect this segment from accidental trimming, moving/reordering, splitting or deletion");
        lockItem.onclick = () => {
            hideCtxMenu();
            selectOnlyPrompt(clip.id);
            sel = { type: "prompt", id: clip.id };
            clip.edit_locked = !clip.edit_locked;
            commit(true);
            statusText.style.color = "#e8eaee";
            statusText.textContent = (clip.edit_locked ? "Locked " : "Unlocked ") + (clip.label || clip.id) + ".";
        };
        const editItem = mkCtxItem("Edit prompt\u2026", "Open the prompt editor");
        editItem.onclick = () => { hideCtxMenu(); openPromptModal(clip); };
        const delItem = mkCtxItem(has ? "Delete generation" : "Delete generation (no take)",
            "Delete generated take(s) for this prompt clip so it becomes NO TAKE again", !has);
        if (has) {
            delItem.style.color = "#ffd0d0";
            delItem.onclick = () => { hideCtxMenu(); deleteGenerationForPrompt(clip); };
        }
        if (!ctxMenu.isConnected) document.body.append(ctxMenu);
        ctxMenu.style.display = "flex";
        const r = ctxMenu.getBoundingClientRect();
        const vw = window.innerWidth || 1280, vh = window.innerHeight || 800;
        ctxMenu.style.left = clamp(ev.clientX, 4, Math.max(4, vw - r.width - 4)) + "px";
        ctxMenu.style.top = clamp(ev.clientY, 4, Math.max(4, vh - r.height - 4)) + "px";
    }
    window.addEventListener("pointerdown", (ev) => {
        if (ctxMenu.style.display === "flex" && !ctxMenu.contains(ev.target)) hideCtxMenu();
    }, true);
    window.addEventListener("keydown", (ev) => {
        if (ev.key === "Escape" && ctxMenu.style.display === "flex") {
            ev.preventDefault();
            ev.stopImmediatePropagation();
            hideCtxMenu();
        }
    }, true);
    window.addEventListener("blur", hideCtxMenu);
    canvas.addEventListener("contextmenu", (ev) => {
        const hit = hitAt(ev);
        if (hit && hit.type === "prompt" && hit.clip) {
            ev.preventDefault(); ev.stopPropagation();
            const clip = hit.clip;
            selectOnlyPrompt(clip.id);
            sel = { type: "prompt", id: clip.id };
            refreshFields();
            drawAll();
            showPromptCtxMenu(ev, clip);
        } else {
            hideCtxMenu();
        }
    });

    canvas.addEventListener("pointerdown", (ev) => {
        if (ev.button === 2) { ev.stopPropagation(); return; }
        hideCtxMenu();
        ev.stopPropagation();
        const p0 = canvasPos(ev);
        if (p0.y <= RULER_H) {
            playhead = suggestPreviewFrame(frameAt(ev));
            drag = { type: "playhead", moved: false };
            previewSeek.value = String(Math.round(playhead));
            syncPreviewFrame(true);
            drawAll();
            try { canvas.setPointerCapture(ev.pointerId); } catch (e) {}
            ev.preventDefault();
            return;
        }
        const addH = addHandleAt(ev);
        if (addH) {
            clickAddHandle(addH);
            ev.preventDefault();
            return;
        }
        const handle = insertHandleAt(ev);
        if (handle) {
            openInsertDialog(handle.boundary, handle.kind);
            ev.preventDefault();
            return;
        }
        const spkHit = speakerMarkerAt(ev);
        if (spkHit) {
            activeSpeakerId = spkHit.sp.id;
            rebuildSpeakers(); drawScene();
            try { if (editorOpen) setPanelTab("global"); } catch (e) { /* ignore */ }
            statusText.textContent = "Selected speaker: " + (spkHit.sp.name || spkHit.sp.id);
            drawAll();
            ev.preventDefault();
            return;
        }
        const hit = hitAt(ev);
        if (hit && hit.type === "newaudio") {
            // The dashed row is a drop target only: audio tracks are created
            // by dropping a file/clip here, not by clicking a + button.
            ev.preventDefault();
            return;
        }
        if (hit && hit.type === "icvaudio") {
            // Embedded audio is not an independently editable clip: select
            // its parent IC Video clip so length edits apply to both at once.
            const parent = (hit.row.clips || []).find((c) => hit.frame >= c.start && (c.end == null || hit.frame < c.end));
            promptSel = new Set();
            sel = parent ? { type: "icv", id: parent.id } : null;
            refreshFields();
            drawAll();
            ev.preventDefault();
            return;
        }
        if (!hit || !hit.clip) {
            sel = null; promptSel = new Set(); refreshFields(); drawAll(); return;
        }
        if (hit.type === "prompt") {
            const c = hit.clip;
            if (ev.ctrlKey || ev.metaKey) {
                const set = new Set(promptSel);
                if (set.has(c.id)) set.delete(c.id); else set.add(c.id);
                promptSel = set;
                sel = promptSel.has(c.id) ? { type: "prompt", id: c.id } : null;
                refreshFields(); drawAll(); ev.preventDefault(); return;
            }
            if (ev.shiftKey && sel?.type === "prompt" && sel.id !== c.id) {
                const arr = state.prompts;
                const a = arr.findIndex((p) => p.id === sel.id);
                const b = arr.findIndex((p) => p.id === c.id);
                if (a >= 0 && b >= 0) {
                    const ns = new Set(promptSel);
                    for (let i = Math.min(a, b); i <= Math.max(a, b); i++) ns.add(arr[i].id);
                    promptSel = ns;
                    sel = { type: "prompt", id: c.id };
                    refreshFields(); drawAll(); ev.preventDefault(); return;
                }
            }
            selectOnlyPrompt(c.id);
            sel = { type: "prompt", id: c.id };
        } else {
            promptSel = new Set();
            sel = { type: hit.type, id: hit.clip.id };
        }
        if (hit.type === "prompt" && hit.partId && hit.partId !== "full") selectedPartId = hit.partId;
        refreshFields();
        if (hit.type === "prompt" && hit.clip.edit_locked) {
            statusText.style.color = "#ffcf8a";
            statusText.textContent = "Segment locked: \"" + (hit.clip.label || hit.clip.id) + "\" cannot be trimmed, moved, split or deleted. Unlock it first.";
            drawAll();
            ev.preventDefault();
            return;
        }
        if (cutMode && hit.type === "prompt") {
            const c = hit.clip;
            const parts = activePartList(c);
            if (hit.zeroOutput || !parts.length) {
                selectedPartId = null;
                refreshFields(); drawAll();
                statusText.style.color = "#c8d0db";
                statusText.textContent = "NO OUTPUT: all take parts are deleted for \"" + (c.label || c.id) + "\". Use Reset cuts or Undo to restore.";
                ev.preventDefault();
                return;
            }
            if (hit.edge) {
                selectedPartId = hit.edge === "start"
                    ? (c.take_parts != null ? parts[0].id : null)
                    : (c.take_parts != null ? parts[parts.length - 1].id : null);
                drag = {
                    type: "prompt", clip: c, mode: hit.edge,
                    grab: hit.frame - c.start, origStart: c.start, origEnd: c.end,
                    startMouse: hit.frame, moved: false,
                    emptiedIds: null, hoverNew: false, trackMoved: false, snapFrame: null,
                    cutTrim: true,
                };
                try { canvas.setPointerCapture(ev.pointerId); } catch (e) {}
                refreshFields(); drawCanvas();
                ev.preventDefault();
                return;
            }
            selectedPartId = (hit.partId && hit.partId !== "full") ? hit.partId : null;
            refreshFields(); drawAll();
            statusText.style.color = "#c8d0db";
            const selPart = selectedPartId
                ? parts.find((p) => p.id === selectedPartId)
                : parts[0];
            statusText.textContent = "Cut mode: \"" + (c.label || c.id) + "\" selected part " +
                (selPart ? `${selPart.start}..${selPart.end}f` : "full") +
                " - Split at playhead / Delete part / drag clip edges to trim.";
            ev.preventDefault();
            return;
        }
        drag = {
            type: hit.type, clip: hit.clip, mode: hit.edge || "move",
            grab: hit.frame - hit.clip.start, origStart: hit.clip.start, origEnd: hit.clip.end,
            startMouse: hit.frame, moved: false,
            emptiedIds: null, hoverNew: false, trackMoved: false, snapFrame: null,
        };
        try { canvas.setPointerCapture(ev.pointerId); } catch (e) {}
        ev.preventDefault(); drawCanvas();
    });
    canvas.addEventListener("pointermove", (ev) => {
        ev.stopPropagation();
        if (!drag) {
            const addH = addHandleAt(ev);
            if (addH) {
                canvas.style.cursor = "pointer";
                canvas.title = addH.title || "Click to add";
                return;
            }
            const handle = insertHandleAt(ev);
            if (handle) {
                canvas.style.cursor = handle.disabled ? "not-allowed" : "pointer";
                canvas.title = handle.disabled
                    ? "Both neighbours are length-locked - unlock one to insert a prompt here"
                    : handle.kind === "prependStart"
                        ? `Prepend a new prompt clip before "${state.prompts[0]?.label || "first clip"}" (shifts existing clips right; choose hard cut or extend link)`
                        : handle.kind === "append"
                            ? "Add a new prompt clip after the last prompt (extends the timeline)"
                            : `Insert a prompt clip between "${state.prompts[handle.boundary].label}" and "${state.prompts[handle.boundary + 1].label}"`;
                return;
            }
            const p0 = canvasPos(ev);
            if (p0.y <= RULER_H) {
                canvas.style.cursor = "col-resize";
                canvas.title = "Click/drag to scrub preview playhead";
                return;
            }
            const hit = hitAt(ev);
            canvas.title = "";
            const spkHover = speakerMarkerAt(ev);
            if (spkHover) {
                canvas.style.cursor = "pointer";
                canvas.title = "Speaker: " + (spkHover.sp.name || spkHover.sp.id) + " — click to select this speaker";
                return;
            }
            if (hit && hit.row && hit.row.type === "icvaudio") {
                canvas.style.cursor = "pointer";
                canvas.title = "IC Video audio - locked to its IC Video clip (embedded audio / no audio / probing). Click to select the IC Video; trim/move the video to change the audio span.";
                return;
            }
            if (hit && hit.row && !hit.clip &&
                (hit.row.type === "icv" || hit.row.type === "audio" || hit.row.type === "newaudio")) {
                const fr = Math.round(hit.frame);
                if (hit.row.type === "newaudio") {
                    canvas.style.cursor = "default";
                    canvas.title = `Drop an audio file here (or drag an existing audio clip here) to create a new IC Audio track`;
                    return;
                }
                canvas.style.cursor = "copy";
                canvas.title = hit.row.type === "icv"
                    ? `Double-click to add IC Video at frame ${fr} — or drop a video/image file here from Explorer`
                    : `Double-click to add an IC Audio clip at frame ${fr} on this track — or drop an audio file here`;
                return;
            }
            const editBlocked = !!(hit && hit.clip && hit.type === "prompt" && hit.clip.edit_locked);
            const trimBlocked = editBlocked || !!(hit && hit.clip && hit.type === "prompt" && hit.edge && hit.edge !== "move" && promptTrimBlocked(hit.clip, hit.edge));
            canvas.style.cursor = editBlocked ? "not-allowed" : trimBlocked ? "not-allowed" : (hit && hit.clip
                ? ((hit.edge && hit.edge !== "move" && !(hit.type === "prompt" && !hit.edge))
                    ? "ew-resize" : (hit.type === "prompt" ? "pointer" : "grab"))
                : "default");
            if (editBlocked) canvas.title = "Segment locked: unlock it to trim, move, split or delete";
            else if (trimBlocked) canvas.title = "Trim blocked by length lock";
            else if (cutMode && hit && hit.type === "prompt" && hit.clip) {
                const co = hit.clip;
                canvas.title = takeZeroOutput(co)
                    ? "NO OUTPUT clip - Reset cuts / Undo restores playback"
                    : (hit.edge ? "Cut mode: drag edge to trim first/last take part"
                        : "Cut mode: click to select a take part; Split at playhead; Delete removes selected part");
            }
            return;
        }
        const p = canvasPos(ev);
        const f = frameAt(ev);
        const sx = p.sx;
        if (drag.type === "playhead") {
            drag.moved = true;
            playhead = suggestPreviewFrame(f);
            previewSeek.value = String(Math.round(playhead));
            syncPreviewFrame(true);
            drawAll();
            return;
        }
        const c = drag.clip;
        if (drag.type === "prompt" && c.edit_locked) { drag = null; drawCanvas(); return; }
        const snapOn = magnet && !ev.altKey;
        if (drag.type === "prompt") {
            if (drag.mode === "move") {
                const arr = state.prompts;
                let idx = arr.indexOf(c);
                if (idx < 0) return;
                let reordered = false, guard = 0;
                while (guard++ < arr.length) {
                    if (idx > 0 && f < c.start - 1) {
                        arr.splice(idx, 1); arr.splice(idx - 1, 0, c);
                        retilePrompts(); reordered = true; idx = arr.indexOf(c);
                    } else if (idx < arr.length - 1 && f > c.end + 1) {
                        arr.splice(idx, 1); arr.splice(idx + 1, 0, c);
                        retilePrompts(); reordered = true; idx = arr.indexOf(c);
                    } else break;
                }
                if (reordered) {
                    drag.reordering = true;
                    drag.moved = true;
                    drag.insertFrame = c.start;
                    drag.snapFrame = null;
                    promptSel = new Set([c.id]);
                    sel = { type: "prompt", id: c.id };
                    drag.tip = `${c.label}: position ${arr.indexOf(c) + 1}/${arr.length} · ${c.start}..${c.end} (${fmtFramesSec(c.end - c.start)})`;
                    refreshFields();
                    drawCanvas();
                } else if (Math.abs(f - drag.startMouse) >= 0.5) {
                    drag.tip = `${c.label}: drag across a neighbour to reorder (length stays ${fmtFramesSec(c.end - c.start)})`;
                    drag.moved = true;
                    drawCanvas();
                }
                return;
            } else {
                const snapped = snapEdge(f, sx, snapOn, c);
                setPromptBoundary(c, drag.mode, snapped.frame, snapped.snap == null);
                if (Math.abs(f - drag.startMouse) >= 0.25) drag.moved = true;
                drag.snapFrame = snapped.snap;
                drag.tip = `${c.label}: ${c.start}..${c.end} (${fmtFramesSec(c.end - c.start)}) join=${c.join}`;
            }
        } else if (drag.mode === "move") {
            const dur = Math.max(1, state.duration_frames);
            let len = Math.max(1, drag.origEnd - drag.origStart);
            const delta = Math.round(f - drag.startMouse);
            const snapped = snapMoveStart(drag.origStart + delta, len, sx, snapOn, c);
            if (drag.type === "icv") {
                const b = icvBounds(c);
                let actualStart, actualEnd = null;
                if (c.end == null) {
                    const hi = Math.max(0, b.nextStart - 1);
                    const lo = Math.min(b.prevEnd, hi);
                    actualStart = clamp(snapped.start, Math.max(0, lo), hi);
                    c.start = actualStart;
                } else {
                    if (c.kind === "video") {
                        const lim = mediaMaxFrames(c.source, "video");
                        if (lim > 0) len = Math.min(len, Math.max(1, lim - (Number(c.source_in) || 0)));
                    }
                    const lo = Math.max(0, b.prevEnd);
                    const hi = Math.max(lo, b.nextStart - len);
                    actualStart = clamp(snapped.start, lo, hi);
                    actualEnd = actualStart + len;
                    c.start = actualStart; c.end = actualEnd;
                }
                drag.snapFrame = (snapped.snap != null && (snapped.snap === actualStart || (actualEnd != null && snapped.snap === actualEnd))) ? snapped.snap : null;
            } else if (drag.type === "audio") {
                const row = rowAt(ev);
                drag.hoverNew = false;
                let target = findAudioTrack(c);
                let targetTr = null;
                if (row && row.type === "newaudio") {
                    drag.hoverNew = true;
                } else if (row && row.type === "audio") {
                    targetTr = state.ic_audio_tracks[row.trackIndex] || null;
                    if (targetTr && target !== targetTr) {
                        const slot = findAudioSlot(targetTr, snapped.start, len, null);
                        if (slot != null && Math.abs(slot - snapped.start) <= 2) {
                            const src = target;
                            moveAudioClipToTrack(c, targetTr, false, snapped.start);
                            if (src && src.clips.length === 0) {
                                drag.emptiedIds = drag.emptiedIds || new Set();
                                drag.emptiedIds.add(src.id);
                            }
                            drag.trackMoved = true;
                            target = targetTr;
                        }
                    }
                }
                if (target) {
                    const allowed = audioAllowedStart(target, c, snapped.start, len);
                    if (allowed != null) {
                        c.start = allowed; c.end = allowed + len;
                        drag.snapFrame = (snapped.snap != null &&
                            (snapped.snap === allowed || snapped.snap === allowed + len)) ? snapped.snap : null;
                    }
                }
            }
            if (Math.abs(f - drag.startMouse) >= 0.2 || drag.trackMoved || drag.hoverNew) drag.moved = true;
            syncDuration(state);
            drag.tip = `${(c.label || "clip")}: ${c.start}..${c.end == null ? "∞" : c.end}${c.end != null ? " (" + fmtFramesSec(c.end - c.start) + ")" : ""}` +
                (drag.type === "audio" ? (drag.hoverNew ? " → drop on NEW IC Audio track" : " · drag vertically to change track") : "");
        } else {
            const snapped = snapEdge(f, sx, snapOn, c);
            setClipBoundary(c, drag.type, drag.mode, snapped.frame, snapped.snap == null);
            if (Math.abs(f - drag.startMouse) >= 0.2) drag.moved = true;
            drag.snapFrame = snapped.snap;
            drag.tip = `${(c.label || "clip")}: ${c.start}..${c.end == null ? "∞" : c.end}${c.end != null ? " (" + fmtFramesSec(c.end - c.start) + ")" : ""}`;
        }
        refreshFields();
        drawCanvas();
    });
    const endDrag = (ev) => {
        if (!drag) return;
        try { ev.stopPropagation?.(); } catch (e) {}
        const d = drag;
        try { canvas.releasePointerCapture(ev.pointerId); } catch (e) {}
        if (d.type === "playhead") {
            drag = null;
            if (d.moved) syncPreviewFrame(true);
            drawAll();
            return;
        }
        if (d.type === "audio" && d.moved) {
            const c = d.clip;
            if (d.hoverNew) moveAudioClipToNewTrack(c);
            if (d.emptiedIds && d.emptiedIds.size) {
                state.ic_audio_tracks = state.ic_audio_tracks.filter((tr) => tr.clips.length > 0 || !d.emptiedIds.has(tr.id));
            }
            if (sel?.type === "audio" && !selectedAudio()) sel = { type: "audio", id: c.id };
        }
        drag = null;
        if (d.moved) commit(true);
    };
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);
    canvas.addEventListener("dblclick", (ev) => {
        const hit = hitAt(ev);
        if (hit && hit.type === "prompt" && hit.clip) {
            selectOnlyPrompt(hit.clip.id);
            sel = { type: "prompt", id: hit.clip.id };
            refreshFields(); openPromptModal(hit.clip);
            return;
        }
        if (hit && hit.row && !hit.clip) {
            if (canvasPos(ev).y < hit.row.y + LABEL_H) return;
            if (hit.row.type === "icv") addIcvAt(hit.frame);
            else if (hit.row.type === "audio") {
                addAudioClipToTrack(state.ic_audio_tracks[hit.row.trackIndex], hit.frame);
            }
        }
    });
    canvas.addEventListener("wheel", (ev) => {
        // Let ComfyUI's graph zoom handle Ctrl+wheel; timeline zoom is the
        // slider, or plain wheel while the pointer is over the ruler.
        if (ev.ctrlKey || ev.metaKey) return;
        ev.stopPropagation();
        ev.preventDefault();
        const p = canvasPos(ev);
        if (p.y <= RULER_H) {
            const factor = ev.deltaY < 0 ? 1.18 : 1 / 1.18;
            applyZoom(view.pxPerFrame * factor, p.x);
            return;
        }
        view.start += (ev.deltaY + (ev.shiftKey ? ev.deltaX : 0)) / Math.max(0.0001, view.pxPerFrame) * 0.6;
        drawAll();
    }, { passive: false });
    scrollBar.oninput = () => { view.start = Number(scrollBar.value); drawAll(); };
    zoomSlider.oninput = () => {
        const anchor = Math.max(240, Math.floor(canvas.clientWidth || 800)) / 2;
        applyZoom(sliderToZoom(zoomSlider.value), anchor);
    };
    btnFit.onclick = () => { view.start = 0; view.pxPerFrame = fitPxPerFrame(); ensureView(); drawAll(); };
    btnZoomIn.onclick = () => {
        const anchor = Math.max(240, Math.floor(canvas.clientWidth || 800)) / 2;
        applyZoom(view.pxPerFrame * 1.35, anchor);
    };
    btnZoomOut.onclick = () => {
        const anchor = Math.max(240, Math.floor(canvas.clientWidth || 800)) / 2;
        applyZoom(view.pxPerFrame / 1.35, anchor);
    };

    // ------------------------------------------------- OS file drag & drop
    function fileMediaKind(file) {
        const t = String(file?.type || "").toLowerCase();
        const n = String(file?.name || "").toLowerCase();
        if (t.startsWith("audio/") || /\.(wav|mp3|flac|ogg|opus|m4a|aac|aiff?)$/.test(n)) return "audio";
        if (t.startsWith("image/") || /\.(png|jpe?g|webp|bmp|gif|tiff?)$/.test(n)) return "image";
        if (t.startsWith("video/") || /\.(mp4|mov|webm|mkv|m4v|avi|mpg|mpeg)$/.test(n)) return "video";
        return "";
    }
    function probeMediaDuration(file, kind) {
        return new Promise((resolve) => {
            if (kind === "image") { resolve(0); return; }
            const el = document.createElement(kind === "audio" ? "audio" : "video");
            el.preload = "metadata";
            const url = URL.createObjectURL(file);
            let done = false;
            const finish = (v) => {
                if (done) return;
                done = true;
                try { URL.revokeObjectURL(url); } catch (e) {}
                try { el.removeAttribute("src"); el.load?.(); } catch (e) {}
                resolve(Math.max(0, Number(v) || 0));
            };
            const timer = setTimeout(() => finish(0), 3000);
            el.onloadedmetadata = () => {
                clearTimeout(timer);
                const d = Number(el.duration);
                finish(Number.isFinite(d) && d > 0 && d < 1e6 ? d : 0);
            };
            el.onerror = () => { clearTimeout(timer); finish(0); };
            el.src = url;
        });
    }
    async function importDroppedFiles(files, dropFrame, row) {
        const items = [];
        for (const f of (files || [])) {
            const kind = fileMediaKind(f);
            if (kind) items.push({ file: f, kind });
        }
        if (!items.length) {
            statusText.style.color = "#ff9a9a";
            statusText.textContent = "Unsupported drop: use a video/image (IC Video track) or an audio file (IC Audio track).";
            return;
        }
        let cursor = Math.max(0, Math.round(Number(dropFrame) || 0));
        let added = 0;
        for (const item of items) {
            statusText.style.color = "#c8d0db";
            statusText.textContent = "Uploading " + item.file.name + "…";
            let path = "", dur = 0;
            try {
                [path, dur] = await Promise.all([
                    uploadFile(item.file),
                    probeMediaDuration(item.file, item.kind),
                ]);
            } catch (e) {
                statusText.style.color = "#ff9a9a";
                statusText.textContent = "Drop upload failed (" + item.file.name + "): " + (e?.message || e);
                continue;
            }
            if (!path) continue;
            const durFrames = dur > 0 ? Math.max(1, Math.min(600 * FPS, Math.floor(dur * FPS + 0.05))) : 0;
            const cacheKey = item.kind + "|" + cleanPath(path);
            if (item.kind !== "image" && durFrames > 0) {
                mediaLimitCache.set(cacheKey, {
                    loading: false, maxFrames: durFrames, finished: true,
                    hasAudio: false, audioKnown: false,
                });
            }
            const len = durFrames > 0 ? durFrames : defaultClipFrames();
            const label = (String(item.file.name || "").replace(/\.[^.]+$/, "") || (item.kind + " file")).slice(0, 80);
            if (item.kind === "audio") {
                let tr = null;
                if (row && row.type === "audio" && state.ic_audio_tracks[row.trackIndex]) {
                    tr = state.ic_audio_tracks[row.trackIndex];
                }
                let start = Math.max(0, cursor);
                let slot = tr ? findAudioSlot(tr, start, len, null) : null;
                if (!tr || slot == null) {
                    tr = { id: uid("at"), name: nextAudioTrackName(), clips: [] };
                    state.ic_audio_tracks.push(tr);
                    slot = findAudioSlot(tr, start, len, null);
                }
                if (slot == null) {
                    statusText.style.color = "#ffcf8a";
                    statusText.textContent = "No free space for dropped audio clip " + item.file.name + ".";
                    continue;
                }
                const clip = {
                    id: uid("ac"), label, audio: path,
                    start: slot, end: slot + Math.max(1, len),
                    source_in: 0, volume: 1.0,
                };
                tr.clips.push(clip);
                tr.clips.sort((a, b) => a.start - b.start);
                sel = { type: "audio", id: clip.id };
                promptSel = new Set();
                cursor = clip.end;
                added++;
                commit(true);
            } else if (item.kind === "image") {
                let start = Math.max(0, cursor);
                const later = state.ic_video.some((c) => c.start > start);
                if (later) {
                    start = state.ic_video.reduce((m, c) => Math.max(m, c.start), 0);
                }
                const clip = {
                    id: uid("icv"), label, kind: "image", source: path,
                    start, end: null, source_in: 0, max_short: 0,
                };
                state.ic_video.push(clip);
                state.ic_video.sort((a, b) => a.start - b.start);
                sel = { type: "icv", id: clip.id };
                promptSel = new Set();
                added++;
                commit(true);
            } else {
                let start = Math.max(0, cursor);
                const sorted = state.ic_video.slice().sort((a, b) => a.start - b.start);
                for (const c of sorted) {
                    const ce = c.end == null ? MAX_ANCHOR_FRAME : c.end;
                    if (start < ce && start + len > c.start) start = ce;
                }
                if (start + len > MAX_ANCHOR_FRAME) start = Math.max(0, MAX_ANCHOR_FRAME - len);
                const clip = {
                    id: uid("icv"), label, kind: "video", source: path,
                    start, end: start + Math.max(1, len), source_in: 0, max_short: 0,
                };
                state.ic_video.push(clip);
                state.ic_video.sort((a, b) => a.start - b.start);
                sel = { type: "icv", id: clip.id };
                promptSel = new Set();
                cursor = clip.end;
                added++;
                commit(true);
            }
            if (item.kind === "video" || (item.kind === "audio" && durFrames <= 0)) {
                probeMediaMaxFrames(path, item.kind);
            }
        }
        if (added) {
            syncDuration(state);
            commit(true);
            statusText.style.color = "#e8eaee";
            statusText.textContent = "Added " + added + " file" + (added === 1 ? "" : "s") + " from drag & drop.";
        }
    }
    canvas.addEventListener("dragenter", (ev) => {
        if (!ev.dataTransfer || !Array.from(ev.dataTransfer.types || []).includes("Files")) return;
        ev.preventDefault(); ev.stopPropagation();
        ev.dataTransfer.dropEffect = "copy";
    });
    canvas.addEventListener("dragover", (ev) => {
        if (!ev.dataTransfer || !Array.from(ev.dataTransfer.types || []).includes("Files")) return;
        ev.preventDefault(); ev.stopPropagation();
        ev.dataTransfer.dropEffect = "copy";
        const f = Math.max(0, Math.round(frameAt(ev)));
        if (!osDropPreview || osDropPreview.frame !== f) {
            osDropPreview = { frame: f };
            drawCanvas();
        }
    });
    canvas.addEventListener("dragleave", (ev) => {
        if (!osDropPreview) return;
        ev.preventDefault(); ev.stopPropagation();
        const r = canvas.getBoundingClientRect();
        if (ev.clientX <= r.left || ev.clientX >= r.right || ev.clientY <= r.top || ev.clientY >= r.bottom) {
            osDropPreview = null;
            drawCanvas();
        }
    });
    canvas.addEventListener("drop", async (ev) => {
        ev.preventDefault(); ev.stopPropagation();
        osDropPreview = null;
        const files = Array.from(ev.dataTransfer?.files || []);
        const row = rowAt(ev);
        const dropF = Math.max(0, Math.round(frameAt(ev)));
        drawCanvas();
        if (!files.length) return;
        await importDroppedFiles(files, dropF, row);
    });

    // ------------------------------------------------------------- preview player
    function previewMediaUrl(path) {
        return "/h3studio/timeline/media?path=" + encodeURIComponent(String(path || ""));
    }
    function previewImageUrl(path) {
        return "/h3studio/timeline/image?path=" + encodeURIComponent(String(path || ""));
    }
    function suggestPreviewFrame(frame) {
        return clamp(Math.round(Number(frame) || 0), 0, Math.max(0, state.duration_frames));
    }
    function promptAtFrame(frame) {
        for (const p of state.prompts) if (frame >= p.start && frame < p.end) return p;
        return null;
    }
    function takeMatchesPrompt(t, clip) {
        if (!t || !clip) return false;
        if (t.prompt_id) return String(t.prompt_id) === String(clip.id);
        const s = Number(t.start) || 0, e = Number(t.end) || 0;
        return e > Number(clip.start) && s < Number(clip.end);
    }
    function previewSourceTime(take, frame) {
        const outStart = Number(take.out_start ?? take.start ?? 0) || 0;
        const srcEnter = Number(take.source_enter ?? 0) || 0;
        return Math.max(0, (srcEnter + (frame - outStart)) / FPS);
    }
    function previewTakeAt(frame) {
        // Map output timeline frame through the same EDL used by final decode:
        // trim/split/delete parts and extend transition rules apply immediately
        // to the local preview without re-saving or re-rendering takes.
        const edl = buildTakeEdl(state, previewTakes);
        for (const seg of edl) {
            if (!(frame >= Number(seg.out_start) && frame < Number(seg.out_end))) continue;
            const mt = previewTakes.find((t) => t && (t.url || t.video) &&
                String(t.prompt_id || "") === String(seg.prompt_id || "") &&
                ((seg.video && t.video === seg.video) || (seg.url && t.url === seg.url))) ||
                previewTakes.find((t) => t && (t.url || t.video) &&
                String(t.prompt_id || "") === String(seg.prompt_id || "")) || null;
            const video = seg.video || (mt && mt.video) || "";
            const url = seg.url || (mt && mt.url) || "";
            if (!video && !url) continue;
            return {
                ...(mt || {}),
                index: (mt && mt.index != null) ? mt.index : seg.prompt_id,
                prompt_id: seg.prompt_id,
                video, url,
                start: Number(seg.out_start),
                out_start: Number(seg.out_start),
                out_end: Number(seg.out_end),
                source_enter: Number(seg.source_enter || 0),
                source_exit: Number(seg.source_exit || 0),
                part_id: seg.part_id,
                transition: !!seg.transition,
                kind: seg.kind,
                _seg: seg,
            };
        }
        return null;
    }
    function previewIcvAt(frame) {
        if (state.ic_video_off) return null;
        for (const c of state.ic_video) {
            if (c.start > frame) continue;
            if (c.end == null || frame < c.end) return c;
        }
        return null;
    }
    function previewPromptAt(frame) {
        if (!state.prompts.length) return null;
        for (const p of state.prompts) if (frame >= p.start && frame < p.end) return p;
        return state.prompts[state.prompts.length - 1];
    }
    function previewAudioSources(frame) {
        const out = [];
        if (state.audio_muted) return out;
        for (const tr of state.ic_audio_tracks) {
            for (const c of tr.clips) {
                if (!c.audio) continue;
                if (frame >= c.start && frame < c.end) {
                    out.push({
                        key: tr.id + ":" + c.id + ":" + c.audio,
                        path: c.audio, start: c.start,
                        sourceIn: Math.max(0, Number(c.source_in) || 0),
                        volume: clamp(Number(c.volume ?? 1), 0, 1),
                    });
                }
            }
        }
        for (const sp of state.speakers) {
            if (sp.voice) {
                out.push({ key: "speaker:" + sp.id + ":" + sp.voice, path: sp.voice, start: 0, sourceIn: 0, volume: 0.85 });
            }
        }
        return out;
    }
    function stopPreviewAudio() {
        for (const item of previewAudioNodes) {
            try { item.el.pause(); item.el.removeAttribute("src"); item.el.load?.(); } catch (e) { /* ignore */ }
        }
        previewAudioNodes = [];
        previewAudioKey = "";
    }
    function syncPreviewAudio(frame, wantPlay) {
        const sources = previewAudioSources(frame);
        const key = sources.map((s) => s.key).join("|");
        let create = false;
        if (key !== previewAudioKey) {
            stopPreviewAudio();
            if (!wantPlay) return;
            previewAudioKey = key;
            create = true;
        } else if (wantPlay && key && previewAudioNodes.length === 0) {
            create = true;
        }
        if (create) {
            for (const s of sources) {
                const el = new Audio(previewMediaUrl(s.path));
                el.preload = "auto";
                el.volume = clamp(Number(s.volume), 0, 1);
                previewAudioNodes.push({ el, source: s, lastTry: 0 });
            }
        }
        if (!previewAudioNodes.length) return;
        for (const item of previewAudioNodes) {
            const s = item.source;
            const target = Math.max(0, (s.sourceIn + (frame - s.start)) / FPS);
            try {
                const dur = Number(item.el.duration);
                if (Number.isFinite(dur) && dur > 0 && target >= dur) {
                    if (!item.el.paused) item.el.pause();
                    continue;
                }
                if (Number.isFinite(target) && Math.abs((Number(item.el.currentTime) || 0) - target) > 0.35) {
                    item.el.currentTime = target;
                }
                if (wantPlay && previewAudioKey === key) {
                    if (item.el.paused && performance.now() - item.lastTry > 350) {
                        item.lastTry = performance.now();
                        item.el.play().catch(() => {});
                    }
                } else if (!item.el.paused) {
                    item.el.pause();
                }
            } catch (e) { /* ignore */ }
        }
    }
    function setPreviewVideoSrc(url) {
        const key = String(url || "");
        if (prevVideo.dataset.key === key) return;
        prevVideo.dataset.key = key;
        if (!key) {
            try { prevVideo.pause(); prevVideo.removeAttribute("src"); prevVideo.load?.(); } catch (e) { /* ignore */ }
            return;
        }
        prevVideo.src = key;
        try { prevVideo.load?.(); } catch (e) { /* ignore */ }
    }
    function buildPreviewCard(clip) {
        prevPromptText.scrollTop = 0;
        if (!clip) {
            prevCardBadge.textContent = "NO PROMPT CLIP — preview";
            prevPromptText.textContent = "Add a prompt clip or move the playhead inside the prompt track.";
            prevRefs.innerHTML = "";
            return;
        }
        if (takeZeroOutput(clip)) {
            prevCardBadge.textContent = "NO OUTPUT ? preview ? " + (clip.label || "Prompt");
            prevPromptText.textContent = "All take parts deleted for this clip: 0 frames of output. Use Reset cuts or Undo to restore playback; the take file is untouched.";
            prevRefs.innerHTML = "";
            return;
        }
        prevCardBadge.textContent = "NOT GENERATED — preview · " + (clip.label || "Prompt");
        const txt = String(clip.prompt || "").trim();
        prevPromptText.textContent = txt || "(empty prompt — uses global prompt / auto speaker prompt)";
        prevRefs.innerHTML = "";
        const own = (clip.refs?.length || clip.videos?.length || clip.audios?.length || clip.refmods?.length);
        const pics = own ? (clip.refs || []) : globalRefEntries(state).map((e) => ({ path: e.path, label: e.label }));
        for (const r of pics.slice(0, MAX_REFS)) {
            const box = mkEl("span", "display:inline-flex;align-items:center;gap:3px;background:rgba(10,14,20,0.76);border:1px solid #6f5a34;border-radius:3px;padding:1px 4px;color:#d9e2ee;font:10px sans-serif;max-width:150px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;");
            const im = mkEl("img", "width:20px;height:20px;object-fit:cover;border-radius:2px;background:#111;");
            if (r.path) im.src = previewImageUrl(r.path); else im.style.display = "none";
            box.append(im, mkEl("span", "", r.label || "picture"));
            prevRefs.append(box);
        }
        const files = (clip.videos || []).map((v, i) => ({ kind: "V", n: i + 1, label: v.label || v.path || "video" }))
            .concat((clip.audios || []).map((a, i) => ({ kind: "A", n: i + 1, label: a.label || a.path || "audio" })))
            .concat((clip.refmods || []).map((m, i) => ({ kind: "M", n: i + 1, label: m.label || m.file || "RefMod" })));
        for (const f of files) {
            const chip = mkEl("span", "background:rgba(10,14,20,0.76);border:1px solid #3d5668;border-radius:3px;padding:1px 5px;color:#bfe4ff;font:bold 10px sans-serif;",
                f.kind + f.n + (f.label ? " " + String(f.label).slice(0, 18) : ""));
            prevRefs.append(chip);
        }
        if (!prevRefs.children.length) {
            prevRefs.append(mkEl("span", "color:#9aa8ba;font-size:10px;", "no prompt media/refs"));
        }
    }
    function stopPreview() {
        playing = false;
        previewLastTs = 0;
        if (previewRaf) {
            try { cancelAnimationFrame(previewRaf); } catch (e) { /* ignore */ }
            previewRaf = 0;
        }
        playhead = 0;
        btnPlay.textContent = "▶ Play";
        btnNodePlay.textContent = "Play";
        try { prevVideo.pause(); prevIcvVideo.pause(); } catch (e) { /* ignore */ }
        stopPreviewAudio();
        previewSeek.value = "0";
        syncPreviewFrame(true);
        drawAll();
    }
    function setPlaying(v) {
        if (v && state.duration_frames <= 0) {
            statusText.style.color = "#ffcf8a";
            statusText.textContent = "Preview: timeline is empty — add a prompt clip first.";
            return;
        }
        playing = !!v;
        btnPlay.textContent = playing ? "⏸ Pause" : "▶ Play";
        btnNodePlay.textContent = playing ? "Pause" : "Play";
        if (playing) {
            if (playhead >= state.duration_frames - 0.001) playhead = 0;
            previewLastTs = 0;
            syncPreviewFrame(true);
            if (!previewRaf) previewRaf = requestAnimationFrame(previewTick);
        } else {
            if (previewRaf) {
                try { cancelAnimationFrame(previewRaf); } catch (e) { /* ignore */ }
                previewRaf = 0;
            }
            try { prevVideo.pause(); prevIcvVideo.pause(); } catch (e) { /* ignore */ }
            syncPreviewAudio(playhead, false);
            syncPreviewFrame(true);
            drawAll();
        }
    }
    function previewTick(ts) {
        if (!playing) { previewRaf = 0; return; }
        const dt = Math.min(0.25, Math.max(0, (ts - (previewLastTs || ts)) / 1000));
        previewLastTs = ts;
        const dur = Math.max(0, state.duration_frames);
        if (dur <= 0) { setPlaying(false); return; }
        let f = playhead + dt * FPS;
        if (f >= dur) {
            if (previewLoop) {
                f = f % dur;
                playhead = f;
                syncPreviewFrame(true);
            } else {
                playhead = dur;
                syncPreviewFrame(true);
                setPlaying(false);
                drawAll();
                return;
            }
        } else {
            playhead = f;
            syncPreviewFrame(false);
        }
        drawCanvas();
        previewRaf = requestAnimationFrame(previewTick);
    }
    function promptHasTake(clip) {
        if (!clip) return false;
        return previewTakes.some((t) => takeMatchesPrompt(t, clip));
    }
    function resetPreviewSplitStyles() {
        for (const el of [prevIcvVideo, prevIcvImg, prevVideo, prevCard]) {
            el.style.left = ""; el.style.right = ""; el.style.width = "";
            el.style.height = ""; el.style.top = ""; el.style.bottom = "";
        }
        prevSplitDivider.style.display = "none";
        prevSplitLabelL.style.display = "none";
        prevSplitLabelR.style.display = "none";
    }
    function syncEditorPreviewSplit(frame, forceSeek) {
        const leftP = clamp(splitPct, 5, 95), rightP = 100 - leftP;
        prevSplitDivider.style.display = "block";
        prevSplitDivider.style.left = leftP + "%";
        prevSplitLabelL.style.display = "block";
        prevSplitLabelR.style.display = "block";
        const leftBox = (el) => {
            el.style.left = "0"; el.style.right = "auto"; el.style.top = "0"; el.style.bottom = "0";
            el.style.width = leftP + "%"; el.style.height = "100%";
        };
        const rightBox = (el) => {
            el.style.left = leftP + "%"; el.style.right = "auto"; el.style.top = "0"; el.style.bottom = "0";
            el.style.width = rightP + "%"; el.style.height = "100%";
        };
        const take = previewTakeAt(frame);
        const icv = previewIcvAt(frame);
        const explicitAudio = previewAudioSources(frame).length > 0;
        const icKey = icv ? (icv.id + "|" + icv.kind + "|" + icv.source) : "";
        prevIcvVideo.style.display = "none";
        prevIcvImg.style.display = "none";
        if (icKey !== splitIcvKey) {
            splitIcvKey = icKey;
            try { prevIcvVideo.pause(); prevIcvVideo.removeAttribute("src"); prevIcvVideo.load?.(); } catch (e) { /* ignore */ }
            prevIcvImg.removeAttribute("src");
            if (icv && icv.source && icv.kind === "image") {
                prevIcvImg.src = previewImageUrl(icv.source);
            } else if (icv && icv.source && icv.kind === "video") {
                prevIcvVideo.src = previewMediaUrl(icv.source);
                try { prevIcvVideo.load?.(); } catch (e) { /* ignore */ }
            }
        }
        if (icv && icv.source && icv.kind === "image") {
            leftBox(prevIcvImg); prevIcvImg.style.display = "block";
        } else if (icv && icv.source && icv.kind === "video") {
            leftBox(prevIcvVideo); prevIcvVideo.style.display = "block";
            let t = Math.max(0, (Number(icv.source_in || 0) + (frame - icv.start)) / FPS);
            const vd = Number(prevIcvVideo.duration);
            if (Number.isFinite(vd) && vd > 0 && t >= vd) t = t % vd;
            if (forceSeek || Math.abs((Number(prevIcvVideo.currentTime) || 0) - t) > 0.35) {
                try { prevIcvVideo.currentTime = t; } catch (e) { /* ignore */ }
            }
            prevIcvVideo.muted = !!take || state.audio_muted || state.ic_video_off || explicitAudio;
            if (playing) {
                if (prevIcvVideo.paused && performance.now() - previewIcvLastTry > 250) {
                    previewIcvLastTry = performance.now();
                    prevIcvVideo.play().catch(() => {});
                }
            } else if (!prevIcvVideo.paused) {
                prevIcvVideo.pause();
            }
        } else if (icv) {
            prevSplitLabelL.textContent = "BEFORE \u2014 IC VIDEO";
        }
        prevCard.style.left = leftP + "%"; prevCard.style.right = "auto";
        prevCard.style.top = "0"; prevCard.style.bottom = "0";
        prevCard.style.width = rightP + "%"; prevCard.style.height = "100%";
        if (take) {
            prevSplitLabelR.textContent = "AFTER \u2014 GENERATED";
            prevCard.style.display = "none";
            rightBox(prevVideo);
            prevVideo.style.display = "block";
            stopPreviewAudio();
            const url = take.url || previewMediaUrl(take.video);
            const takeKey = String(take.index) + "|" + url + "|" + take.out_start + "|" + take.source_enter + "|" + take.part_id;
            setPreviewVideoSrc(url);
            const target = previewSourceTime(take, frame);
            if (forceSeek || previewLastMode !== "split" || splitTakeKey !== takeKey ||
                Math.abs((Number(prevVideo.currentTime) || 0) - target) > 0.28) {
                try { prevVideo.currentTime = target; } catch (e) { /* ignore */ }
            }
            splitTakeKey = takeKey;
            if (playing) {
                if (prevVideo.paused && performance.now() - previewVideoLastTry > 250) {
                    previewVideoLastTry = performance.now();
                    prevVideo.play().catch(() => {});
                }
            } else if (!prevVideo.paused) {
                prevVideo.pause();
            }
        } else {
            prevSplitLabelR.textContent = "AFTER \u2014 NOT GENERATED";
            prevVideo.style.display = "none";
            setPreviewVideoSrc("");
            previewLastTakeKey = "";
            rightBox(prevCard);
            prevCard.style.display = "flex";
            const clip = previewPromptAt(frame);
            const cardKey = clip ? [clip.id, clip.label || "", clip.prompt || "",
                JSON.stringify(clip.refs || []), JSON.stringify(clip.videos || []),
                JSON.stringify(clip.audios || []), JSON.stringify(clip.refmods || []),
                state.scene || "", String((state.speakers || []).length),
                JSON.stringify((state.refs || []).map((r) => r.path || r)),
            ].join("|") : "none";
            if (cardKey !== previewCardKey) {
                previewCardKey = cardKey;
                buildPreviewCard(clip);
            }
            if (playing && !prevIcvVideo.paused) syncPreviewAudio(frame, true);
            else syncPreviewAudio(frame, playing);
        }
    }
    function renderNodePreview(frame) {
        const dur = Math.max(0, state.duration_frames);
        nodeTime.textContent = fmtTime(playhead / FPS) + " / " + fmtTime(dur / FPS);
        try { drawNodeTimeline(); } catch (e) { /* ignore */ }
        const take = previewTakeAt(frame);
        const icv = previewIcvAt(frame);
        const clip = previewPromptAt(frame);
        if (take) {
            nodeBadge.textContent = "GENERATED";
            nodeBadge.style.background = "#143b2d"; nodeBadge.style.color = "#86efac"; nodeBadge.style.borderColor = "#2f7a5b";
        } else if (clip && takeZeroOutput(clip)) {
            nodeBadge.textContent = "NO OUTPUT";
            nodeBadge.style.background = "#3a2020"; nodeBadge.style.color = "#fca5a5"; nodeBadge.style.borderColor = "#7a3a3a";
        } else {
            nodeBadge.textContent = "NO TAKE";
            nodeBadge.style.background = "#3a2a18"; nodeBadge.style.color = "#fcd34d"; nodeBadge.style.borderColor = "#7a5a2f";
        }
        const reset = (el) => {
            el.style.left = ""; el.style.right = ""; el.style.width = ""; el.style.height = "";
            el.style.top = ""; el.style.bottom = "";
        };
        for (const el of [nodePrevVideo, nodePrevIcvVideo, nodePrevIcvImg]) reset(el);
        const split = previewMode === "split";
        const half = (el, rightSide) => {
            el.style.left = rightSide ? "50%" : "0"; el.style.right = "auto";
            el.style.width = split ? "50%" : "100%"; el.style.height = "100%";
            el.style.top = "0"; el.style.bottom = "0";
        };
        nodePrevIcvVideo.style.display = "none";
        nodePrevIcvImg.style.display = "none";
        nodePrevVideo.style.display = "none";
        nodePrevCard.style.display = "none";
        nodePrevVideo.muted = true;
        nodePrevIcvVideo.muted = true;
        const icKey = icv ? (icv.id + "|" + icv.kind + "|" + icv.source) : "";
        if (!icv || icKey !== nodePrevIcvKey) {
            nodePrevIcvKey = icKey;
            try { nodePrevIcvVideo.pause(); nodePrevIcvVideo.removeAttribute("src"); nodePrevIcvVideo.load?.(); } catch (e) { /* ignore */ }
            nodePrevIcvImg.removeAttribute("src");
            if (icv && icv.source && icv.kind === "image") {
                nodePrevIcvImg.src = previewImageUrl(icv.source);
            } else if (icv && icv.source && icv.kind === "video") {
                nodePrevIcvVideo.src = previewMediaUrl(icv.source);
                try { nodePrevIcvVideo.load?.(); } catch (e) { /* ignore */ }
            }
        }
        if (icv && icv.source && icv.kind === "image") {
            half(nodePrevIcvImg, false); nodePrevIcvImg.style.display = (take && !split) ? "none" : "block";
        } else if (icv && icv.source && icv.kind === "video") {
            half(nodePrevIcvVideo, false); nodePrevIcvVideo.style.display = (take && !split) ? "none" : "block";
            let t = Math.max(0, (Number(icv.source_in || 0) + (frame - icv.start)) / FPS);
            const vd = Number(nodePrevIcvVideo.duration);
            if (Number.isFinite(vd) && vd > 0 && t >= vd) t = t % vd;
            if (Math.abs((Number(nodePrevIcvVideo.currentTime) || 0) - t) > 0.35) {
                try { nodePrevIcvVideo.currentTime = t; } catch (e) { /* ignore */ }
            }
            if (playing && (!take || split)) nodePrevIcvVideo.play().catch(() => {});
            else if (!nodePrevIcvVideo.paused) nodePrevIcvVideo.pause();
        }
        if (take) {
            half(nodePrevVideo, split);
            nodePrevVideo.style.display = "block";
            const url = take.url || previewMediaUrl(take.video);
            const key = String(take.index) + "|" + url + "|" + take.out_start + "|" + take.source_enter + "|" + take.part_id;
            if (nodePrevTakeKey !== key) {
                nodePrevTakeKey = key; nodePrevVideo.pause();
                nodePrevVideo.src = url; try { nodePrevVideo.load?.(); } catch (e) { /* ignore */ }
            }
            const target = previewSourceTime(take, frame);
            if (Math.abs((Number(nodePrevVideo.currentTime) || 0) - target) > 0.28) {
                try { nodePrevVideo.currentTime = target; } catch (e) { /* ignore */ }
            }
            if (playing) nodePrevVideo.play().catch(() => {});
            else if (!nodePrevVideo.paused) nodePrevVideo.pause();
            nodePrevCard.style.display = "none";
        } else {
            if (nodePrevTakeKey) { nodePrevTakeKey = ""; try { nodePrevVideo.pause(); nodePrevVideo.removeAttribute("src"); nodePrevVideo.load?.(); } catch (e) { /* ignore */ } }
            nodePrevCard.style.display = "flex";
            nodePrevCardBadge.textContent = "NOT GENERATED";
            const promptText = clip ? (String(clip.prompt || "").trim() || "(empty prompt)") : "No prompt clip";
            if (nodePrevPrompt.textContent !== promptText) {
                nodePrevPrompt.textContent = promptText;
                nodePrevPrompt.scrollTop = 0;
            }
        }
    }
    function drawNodeTimeline() {
        if (!nodeTimelineCanvas) return;
        const W = Math.max(120, Math.floor(nodeTimelineCanvas.clientWidth || nodeTimelineCanvas.parentElement?.clientWidth || 360));
        const H = 62;
        const dpr = window.devicePixelRatio || 1;
        if (nodeTimelineCanvas.width !== Math.floor(W * dpr) || nodeTimelineCanvas.height !== Math.floor(H * dpr)) {
            nodeTimelineCanvas.width = Math.floor(W * dpr);
            nodeTimelineCanvas.height = Math.floor(H * dpr);
        }
        const c = nodeTimelineCanvas.getContext("2d");
        c.setTransform(dpr, 0, 0, dpr, 0, 0);
        c.clearRect(0, 0, W, H);
        c.fillStyle = "#0d141c"; c.fillRect(0, 0, W, H);
        const total = Math.max(1, Math.round(Number(state.duration_frames) || 0));
        nodeTimelineTotal.textContent = fmtFramesSec(total);
        const padL = 6, padR = 6, rulerH = 12, top = rulerH, bottom = H - 5;
        const xOfF = (f) => padL + clamp((Number(f) || 0) / total, 0, 1) * (W - padL - padR);
        // ruler
        c.strokeStyle = "#223042"; c.lineWidth = 1;
        c.beginPath(); c.moveTo(padL, rulerH + 0.5); c.lineTo(W - padR, rulerH + 0.5); c.stroke();
        c.fillStyle = "#7f91a6"; c.font = "8px ui-monospace,Consolas,monospace"; c.textBaseline = "top";
        c.textAlign = "left"; c.fillText("0.0s", padL, 1);
        if (total / FPS >= 2) {
            c.textAlign = "center";
            c.fillText((total / FPS / 2).toFixed(1) + "s", W / 2, 1);
        }
        c.textAlign = "right"; c.fillText((total / FPS).toFixed(1) + "s", W - padR, 1);
        // prompt track segments fitted across the full width
        if (!state.prompts.length) {
            c.fillStyle = "#56677a"; c.font = "10px 'Segoe UI',sans-serif"; c.textAlign = "center"; c.textBaseline = "middle";
            c.fillText("No prompt segments - open Editor to add", W / 2, (top + bottom) / 2);
        } else {
            const th = Math.max(18, bottom - top - 2);
            const selP = selectedPrompt();
            const miniPrompts = state.prompts.slice().sort((a, b) =>
                Number(takeZeroOutput(a)) - Number(takeZeroOutput(b)));
            for (const p of miniPrompts) {
                const xa = xOfF(p.start), xb = xOfF(p.end);
                const x = Math.min(xa, xb), w = Math.max(2, Math.abs(xb - xa) - 1);
                const has = promptHasTake(p);
                const isSel = (sel && sel.type === "prompt" && sel.id === p.id) || promptSel.has(p.id);
                roundRect(c, x + 0.5, top + 2.5, w, th, 4);
                c.fillStyle = isSel
                    ? (has ? "rgba(74,146,112,0.98)" : "rgba(84,108,142,0.94)")
                    : (has ? "rgba(46,112,84,0.82)" : "rgba(58,64,76,0.68)");
                c.fill();
                c.strokeStyle = isSel ? "#ffffff" : (has ? "#69d0a8" : "#8d7b62");
                c.lineWidth = isSel ? 1.6 : 1;
                c.stroke();
                if (!has && w > 8) {
                    c.save();
                    c.setLineDash([2, 2]);
                    c.strokeStyle = "#c79a5a"; c.lineWidth = 1;
                    roundRect(c, x + 1.5, top + 3.5, Math.max(1, w - 2), Math.max(1, th - 2), 3);
                    c.stroke();
                    c.restore();
                }
                if (w > 14) {
                    c.save();
                    c.beginPath(); c.rect(x + 2, top + 2, Math.max(0, w - 3), th); c.clip();
                    c.fillStyle = isSel ? "#ffffff" : "#e6edf6";
                    c.font = "600 9px 'Segoe UI',sans-serif"; c.textBaseline = "top"; c.textAlign = "left";
                    const tags = (p.join === "extend" ? " - EX" : "") + (p.prepend ? " - PR" : "") + (p.edit_locked ? " - LOCKED" : (p.length_locked ? " - LOCK" : ""));
                    c.fillText(String(p.label || "Prompt") + tags, x + 4, top + 5);
                    if (w > 34) {
                        c.fillStyle = has ? "#b8f0d8" : "#e0c08a";
                        c.font = "8px ui-monospace,Consolas,monospace";
                        c.fillText(((p.end - p.start) / FPS).toFixed(2) + "s", x + 4, top + 17);
                    }
                    if (w > 60 && th >= 28) {
                        c.fillStyle = "rgba(225,235,246,0.68)";
                        c.font = "8px 'Segoe UI',sans-serif";
                        const pv = String(p.prompt || "").replace(/\s+/g, " ").trim() || (has ? "generated" : "no take");
                        c.fillText(pv, x + 4, top + 29);
                    }
                    c.restore();
                }
            }
        }
        // playhead
        const px = xOfF(playhead);
        c.save();
        c.strokeStyle = "#ff5c5c"; c.lineWidth = 1.6;
        c.beginPath(); c.moveTo(px, rulerH - 1); c.lineTo(px, H - 2); c.stroke();
        c.fillStyle = "#ff5c5c";
        c.beginPath(); c.moveTo(px - 4, 0); c.lineTo(px + 4, 0); c.lineTo(px, 7); c.closePath(); c.fill();
        c.restore();
    }
    let nodeTimelineDragging = false;
    function scrubNodeTimeline(ev) {
        const r = nodeTimelineCanvas.getBoundingClientRect();
        if (!r.width) return;
        const total = Math.max(1, Math.round(Number(state.duration_frames) || 0));
        const padL = 6 * (r.width / Math.max(1, nodeTimelineCanvas.clientWidth || r.width));
        const padR = padL;
        const x = clamp(ev.clientX - r.left, padL, Math.max(padL, r.width - padR));
        const frac = (x - padL) / Math.max(1, r.width - padL - padR);
        playhead = clamp(Math.round(frac * total), 0, total);
        previewSeek.value = String(Math.round(playhead));
        previewLastTs = 0;
        syncPreviewFrame(true);
        drawNodeTimeline();
    }
    nodeTimelineCanvas.addEventListener("pointerdown", (ev) => {
        if (ev.button === 2) return;
        ev.stopPropagation(); ev.preventDefault();
        nodeTimelineDragging = true;
        try { nodeTimelineCanvas.setPointerCapture(ev.pointerId); } catch (e) { /* ignore */ }
        scrubNodeTimeline(ev);
    });
    nodeTimelineCanvas.addEventListener("pointermove", (ev) => {
        if (!nodeTimelineDragging) return;
        ev.stopPropagation(); scrubNodeTimeline(ev);
    });
    const endNodeTimelineScrub = (ev) => {
        if (!nodeTimelineDragging) return;
        nodeTimelineDragging = false;
        try { ev.stopPropagation?.(); } catch (e) { /* ignore */ }
        try { nodeTimelineCanvas.releasePointerCapture(ev.pointerId); } catch (e) { /* ignore */ }
        try { drawNodeTimeline(); } catch (e) { /* ignore */ }
    };
    nodeTimelineCanvas.addEventListener("pointerup", endNodeTimelineScrub);
    nodeTimelineCanvas.addEventListener("pointercancel", endNodeTimelineScrub);
    nodeTimelineCanvas.addEventListener("dblclick", (ev) => { ev.stopPropagation(); openEditor(); });
    for (const t of ["pointerdown", "mousedown", "click", "contextmenu"]) nodeTimelineWrap.addEventListener(t, (ev) => ev.stopPropagation());
    nodeTimelineWrap.addEventListener("wheel", (ev) => ev.stopPropagation());

    function setPreviewMode(mode) {
        previewMode = mode === "split" ? "split" : "single";
        btnPreviewMode.textContent = "Mode: " + (previewMode === "split" ? "Before/After" : "Output");
        try {
            btnModeOutput.classList.toggle("active", previewMode === "single");
            btnModeSplit.classList.toggle("active", previewMode === "split");
        } catch (e) { /* ignore */ }
        nodeHint.textContent = previewMode === "split"
            ? "Split preview: left IC Video / right Generated. Click/drag timeline to scrub; double-click preview for the full editor."
            : "Click/drag timeline to scrub - double-click preview for the full editor.";
        splitTakeKey = ""; splitIcvKey = "";
        previewIcvKey = ""; previewLastTakeKey = ""; previewLastMode = "";
        resetPreviewSplitStyles();
        try { renderNodePreview(playhead); } catch (e) { /* ignore */ }
    }
    function syncPreviewFrame(forceSeek = false) {
        const dur = Math.max(0, state.duration_frames);
        playhead = clamp(Number(playhead) || 0, 0, dur);
        previewSeek.max = String(dur);
        if (document.activeElement !== previewSeek) previewSeek.value = String(Math.round(playhead));
        previewTime.textContent = fmtTime(playhead / FPS) + " / " + fmtTime(dur / FPS);
        const frame = playhead;
        if (previewMode === "split") {
            syncEditorPreviewSplit(frame, forceSeek);
            previewLastMode = "split";
            try { renderNodePreview(frame); } catch (e) { /* ignore */ }
            return;
        }
        resetPreviewSplitStyles();
        const take = previewTakeAt(frame);
        const mode = take ? "video" : "placeholder";
        const modeChanged = mode !== previewLastMode;
        if (mode === "video") {
            stopPreviewAudio();
            try { prevIcvVideo.pause(); } catch (e) { /* ignore */ }
            prevIcvVideo.style.display = "none";
            prevIcvImg.style.display = "none";
            prevCard.style.display = "none";
            prevVideo.style.display = "block";
            const url = take.url || previewMediaUrl(take.video);
            const takeKey = String(take.index) + "|" + url + "|" + take.out_start + "|" + take.source_enter + "|" + take.part_id;
            setPreviewVideoSrc(url);
            const target = previewSourceTime(take, frame);
            if (forceSeek || modeChanged || previewLastTakeKey !== takeKey ||
                Math.abs((Number(prevVideo.currentTime) || 0) - target) > 0.28) {
                try { prevVideo.currentTime = target; } catch (e) { /* ignore */ }
            }
            previewLastTakeKey = takeKey;
            if (playing) {
                if (prevVideo.paused && performance.now() - previewVideoLastTry > 250) {
                    previewVideoLastTry = performance.now();
                    prevVideo.play().catch(() => {});
                }
            } else if (!prevVideo.paused) {
                prevVideo.pause();
            }
        } else {
            if (previewLastMode === "video") {
                try { prevVideo.pause(); } catch (e) { /* ignore */ }
                setPreviewVideoSrc("");
            }
            prevVideo.style.display = "none";
            previewLastTakeKey = "";
            const icv = previewIcvAt(frame);
            // Embedded IC Video audio plays through the IC Video element when
            // no explicit IC Audio clip / speaker voice is active at this frame
            // (same precedence as the backend audio guide).
            const explicitPreviewAudio = previewAudioSources(frame).length > 0;
            prevIcvVideo.muted = state.audio_muted || !icv || state.ic_video_off || explicitPreviewAudio;
            const icKey = icv ? (icv.id + "|" + icv.kind + "|" + icv.source) : "";
            if (icKey !== previewIcvKey) {
                previewIcvKey = icKey;
                try { prevIcvVideo.pause(); prevIcvVideo.removeAttribute("src"); prevIcvVideo.load?.(); } catch (e) { /* ignore */ }
                prevIcvImg.removeAttribute("src");
                if (icv && icv.source && icv.kind === "image") {
                    prevIcvImg.src = previewImageUrl(icv.source);
                    prevIcvImg.style.display = "block";
                    prevIcvVideo.style.display = "none";
                } else if (icv && icv.source && icv.kind === "video") {
                    prevIcvVideo.src = previewMediaUrl(icv.source);
                    prevIcvVideo.style.display = "block";
                    prevIcvImg.style.display = "none";
                    try { prevIcvVideo.load?.(); } catch (e) { /* ignore */ }
                } else {
                    prevIcvVideo.style.display = "none";
                    prevIcvImg.style.display = "none";
                }
            }
            if (icv && icv.kind === "video" && icv.source && icv.end != null) {
                let t = Math.max(0, (Number(icv.source_in || 0) + (frame - icv.start)) / FPS);
                const vdur = Number(prevIcvVideo.duration);
                if (Number.isFinite(vdur) && vdur > 0 && t >= vdur) t = t % vdur;
                if (forceSeek || modeChanged || Math.abs((Number(prevIcvVideo.currentTime) || 0) - t) > 0.35) {
                    try { prevIcvVideo.currentTime = t; } catch (e) { /* ignore */ }
                }
                if (playing) {
                    if (prevIcvVideo.paused && performance.now() - previewIcvLastTry > 250) {
                        previewIcvLastTry = performance.now();
                        prevIcvVideo.play().catch(() => {});
                    }
                } else if (!prevIcvVideo.paused) {
                    prevIcvVideo.pause();
                }
            } else if (!prevIcvVideo.paused) {
                prevIcvVideo.pause();
            }
            prevCard.style.display = "flex";
            const clip = previewPromptAt(frame);
            const cardKey = clip ? [
                clip.id, clip.label || "", clip.prompt || "",
                JSON.stringify(clip.refs || []), JSON.stringify(clip.videos || []),
                JSON.stringify(clip.audios || []), JSON.stringify(clip.refmods || []),
                state.scene || "", String((state.speakers || []).length),
                JSON.stringify((state.refs || []).map((r) => r.path || r)),
            ].join("|") : "none";
            if (cardKey !== previewCardKey) {
                previewCardKey = cardKey;
                buildPreviewCard(clip);
            }
            syncPreviewAudio(frame, playing);
        }
        previewLastMode = mode;
        try { renderNodePreview(frame); } catch (e) { /* ignore */ }
    }
    async function fetchPreviewManifest(force = false) {
        if (!force && document.hidden) return;
        const base = baseFolder();
        let manifestChanged = false;
        try {
            const res = await api.fetchApi("/h3studio/timeline/preview?base_folder=" + encodeURIComponent(base) + "&t=" + Date.now());
            if (!res || !res.ok) throw new Error("HTTP " + (res ? res.status : "network"));
            const d = await res.json();
            previewHasProject = !!d.has_project;
            const nextTakes = Array.isArray(d.takes)
                ? d.takes.slice().sort((a, b) => (Number(a.start) || 0) - (Number(b.start) || 0))
                : [];
            manifestChanged = JSON.stringify(nextTakes) !== JSON.stringify(previewTakes);
            previewTakes = nextTakes;
        } catch (e) {
            if (force) previewInfo.textContent = "Preview manifest error: " + (e.message || e);
        }
        const genClips = state.prompts.filter((p) => promptHasTake(p)).length;
        const validTakes = previewTakes.filter((t) => state.prompts.some((p) => takeMatchesPrompt(t, p)));
        const staleCount = Math.max(0, previewTakes.length - validTakes.length);
        const staleNote = staleCount ? (" (" + staleCount + " stale take(s) ignored)") : "";
        previewInfo.textContent = validTakes.length
            ? (validTakes.length + " take(s) - " + genClips + "/" + state.prompts.length + " prompt segment(s) GENERATED" + staleNote)
            : (previewHasProject
                ? ("No matching takes - 0/" + state.prompts.length + " prompt segment(s) GENERATED" + staleNote)
                : "No project yet - NO TAKE");
        try { updateDeleteGenButtons(); updateRestoreButton(); updateInfo(); drawCanvas(); drawNodeTimeline(); } catch (e) { /* ignore */ }
        if (manifestChanged) syncPreviewFrame(true);
        else if (!playing) syncPreviewFrame(false);
        try { renderNodePreview(playhead); } catch (e) { /* ignore */ }
    }
    function updateMagnetButton() {
        btnMagnet.textContent = magnet ? "Magnet: ON" : "Magnet: OFF";
        btnMagnet.style.background = magnet ? "#264a3c" : "";
        btnMagnet.style.borderColor = magnet ? "#4f9c80" : "";
    }
    updateMagnetButton();
    updateCutModeUi();
    btnMagnet.onclick = () => {
        magnet = !magnet;
        updateMagnetButton();
        statusText.style.color = "#c8d0db";
        statusText.textContent = "Magnets " + (magnet ? "ON - snap dragged edges to the nearest segment edge on any track first, then playhead/timeline ends (Alt bypasses)" : "OFF - free placement") + ".";
    };
    btnPreviewToggle.onclick = () => {
        previewOpen = !previewOpen;
        previewBody.style.display = previewOpen ? "flex" : "none";
        btnPreviewToggle.textContent = previewOpen ? "Preview ▾" : "Preview ▸";
        if (previewOpen) { syncPreviewFrame(true); fetchPreviewManifest(true); }
    };
    btnPreviewMode.onclick = () => {
        setPreviewMode(previewMode === "split" ? "single" : "split");
        syncPreviewFrame(true);
        drawAll();
    };
    btnModeOutput.onclick = () => { setPreviewMode("single"); syncPreviewFrame(true); drawAll(); };
    btnModeSplit.onclick = () => { setPreviewMode("split"); syncPreviewFrame(true); drawAll(); };
    btnDeleteGen.onclick = () => deleteGenerationForPrompts(promptSelectionClips());
    btnDeleteGenRow.onclick = () => deleteGenerationForPrompts(promptSelectionClips());
    btnRestoreTake.onclick = () => { const p = selectedPrompt(); if (p) restoreTakeForPrompt(p); };
    btnRestoreTakeRow.onclick = () => { const p = selectedPrompt(); if (p) restoreTakeForPrompt(p); };
    btnPlay.onclick = () => setPlaying(!playing);
    btnStop.onclick = () => stopPreview();
    // NLE-style keyboard controls while hovering the node.
    let nodeHovered = false;
    nodeCard.addEventListener("pointerenter", () => { nodeHovered = true; });
    nodeCard.addEventListener("pointerleave", () => { nodeHovered = false; });
    editorOverlay.addEventListener("pointerenter", () => { nodeHovered = true; });
    editorOverlay.addEventListener("pointerleave", () => { nodeHovered = false; });
    btnNodeOpen.onclick = (ev) => { ev.stopPropagation(); openEditor(); };
    nodeStage.addEventListener("dblclick", (ev) => { ev.stopPropagation(); openEditor(); });
    btnNodePlay.onclick = () => setPlaying(!playing);
    btnNodeStop.onclick = () => stopPreview();
    container.addEventListener("pointerenter", () => { nodeHovered = true; });
    container.addEventListener("pointerleave", () => { nodeHovered = false; });
    window.addEventListener("keydown", (ev) => {
        if (modal || !nodeHovered || ctxMenu.style.display === "flex") return;
        const t = ev.target;
        if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" ||
                  t.tagName === "SELECT" || t.isContentEditable)) return;
        if ((ev.code === "Space" || ev.key === " ") && !ev.ctrlKey && !ev.metaKey && !ev.altKey) {
            ev.preventDefault(); ev.stopPropagation();
            setPlaying(!playing);
        } else if ((ev.key === "Delete" || ev.key === "Backspace") &&
                   !ev.ctrlKey && !ev.metaKey && !ev.altKey) {
            ev.preventDefault(); ev.stopPropagation();
            btnDel.click();
        }
    }, true);
    loopChk.onchange = () => { previewLoop = !!loopChk.checked; };
    previewSeek.oninput = () => {
        playhead = suggestPreviewFrame(Number(previewSeek.value));
        syncPreviewFrame(true);
        drawAll();
    };

    // ---------------------------------------------------------- prompt modal
    // Structured H3 prompt editor modelled on Fantastic H3 Prompt Builder's
    // "Edit prompt…" modal: six guide sections with optional-section toggles,
    // live composed prompt preview, validation hints, reference picture cards
    // with thumbnails, speaker chips, grouped delivery tags, raw-text mode,
    // copy prompt and an unsaved-changes guard.
    const H3_SECTIONS = [
        { key: "subject_definitions", rows: 3, optional: true,
          hint: "Define named subjects and visual roles (leave empty if unused)." },
        { key: "summary", rows: 2, optional: false,
          hint: "One-paragraph summary of the target clip." },
        { key: "retention_analysis", rows: 4, optional: true,
          hint: "How source anchors and subjects are preserved across shots." },
        { key: "detailed_description", rows: 9, optional: false,
          hint: "Shot-by-shot action, camera, lighting and <d>…</d> dialogue." },
        { key: "overall_soundscape", rows: 3, optional: true,
          hint: "Ambient and diegetic sound." },
        { key: "non_diegetic_music", rows: 3, optional: true,
          hint: "Audience-only score (or N/A)." },
    ];
    const SECTION_KEYS = H3_SECTIONS.map((s) => s.key);
    const TALKING_HEADS_SECTION_META = {
        subject_definitions: { label: "Scene & Cast", rows: 4, optional: true,
          hint: "Static-frame background, lighting/style and each on-camera person (appearance, outfit, role)." },
        summary: { label: "Static-frame summary", rows: 2, optional: false,
          hint: "Who is on camera, where, and the talking mood — locked static frame with lip-synced speech." },
        retention_analysis: { label: "Identity / continuity retention", rows: 3, optional: true,
          hint: "Keep faces, wardrobe, background and voices consistent across chunks." },
        detailed_description: { label: "Action, lip-sync & dialogue", rows: 9, optional: false,
          hint: "Micro-movements, eye contact, gestures and lip-synced <d>…</d> lines for each speaker." },
        overall_soundscape: { label: "Room tone & soundscape", rows: 3, optional: true,
          hint: "Room tone, microphone/room acoustics and ambient sound." },
        non_diegetic_music: { label: "Music (optional)", rows: 3, optional: true,
          hint: "Background music (or N/A)." },
    };
    const DELIVERY_TAG_GROUPS = [
        { group: "Pauses and breath", tags: [
            ["<pause>", "Short pause"], ["<long pause>", "Longer pause"],
            ["<breath>", "Breathing sound"], ["<inhale>", "In breath"],
            ["<exhale>", "Out breath"], ["<catches breath>", "Out of breath"],
            ["<deep breath>", "Calming down"],
        ] },
        { group: "Delivery and emphasis", tags: [
            ["<i>", "Emphasize 1–4 words", true],
            ["<whisper>", "Whisper delivery", true],
            ["<softer>", "Quieter delivery"],
            ["<humming>", "Humming a tune", true],
            ["<stutter>", "Stutters the words"],
            ["<uh>", "Filler / hesitation"],
        ] },
        { group: "Non-verbal sounds", tags: [
            ["<laughs>", "Laughing"], ["<chuckle>", "Small laugh"],
            ["<sighs>", "Sigh"], ["<gasp>", "Sharp intake"],
            ["<coughs>", "Cough"], ["<clears throat>", "Throat clear"],
            ["<sniff>", "Sniffing"], ["<mhm>", "Agreement sound"],
            ["<phew>", "Relief"],
        ] },
        { group: "Dialogue", tags: [
            ["<d>[Russian] ", "Spoken Russian dialogue line (wrap selection or type inside)", false, "</d>", "dialogue (RU)"],
            ["<d>", "Spoken dialogue block (type inside)", false, "</d>", "dialogue"],
        ] },
    ];
    const TAG_NAMES = [];
    for (const g of DELIVERY_TAG_GROUPS) for (const [tag] of g.tags) {
        const m = String(tag).match(/^<([a-z ]+)>/i);
        if (m && !TAG_NAMES.includes(m[1])) TAG_NAMES.push(m[1]);
    }
    const TAG_SPLIT_RE = new RegExp(
        "(^[a-z_]+:)|(<d>[\\s\\S]*?<\\/d>)|(<\\/?(?:Picture|Video|Audio|Subject) \\d+>)|" +
        "(\\(S\\d+(?:\\s*,\\s*S\\d+)*\\))|(\\[Shot \\d+\\])|" +
        "(<\\/?(?:" + TAG_NAMES.sort((a, b) => b.length - a.length).join("|") + ")>)|" +
        "(<d>|<\\/d>)", "gm");
    const TAG_STYLE = {
        section: "color:#9fc3ea;font-weight:bold;",
        dialogue: "color:#9ee0b5;",
        picture: "color:#e0a94c;font-weight:bold;",
        video: "color:#4cc3e0;font-weight:bold;",
        audio: "color:#b48ce8;font-weight:bold;",
        subject: "color:#8fb8e8;font-weight:bold;",
        speaker: "color:#c7a0ff;font-weight:bold;",
        shot: "color:#8fd3ff;font-weight:bold;",
        tag: "color:#f0a6c8;",
    };
    function parsePromptSections(text) {
        const vals = {};
        for (const k of SECTION_KEYS) vals[k] = "";
        const src = String(text || "");
        const re = new RegExp("^(" + SECTION_KEYS.join("|") + "):[ \\t]*\\n?", "gim");
        const hits = [];
        let m;
        while ((m = re.exec(src))) hits.push({ key: m[1].toLowerCase(), at: m.index, body: re.lastIndex });
        if (!hits.length) return { structured: false, vals };
        for (let i = 0; i < hits.length; i++) {
            const end = i + 1 < hits.length ? hits[i + 1].at : src.length;
            const body = src.slice(hits[i].body, end).trim();
            const k = hits[i].key;
            vals[k] = vals[k] ? (vals[k] + "\n" + body) : body;
        }
        return { structured: true, vals };
    }
    function composePromptSections(vals, off) {
        const parts = [];
        for (const { key } of H3_SECTIONS) {
            if (off && off[key]) continue;
            const v = String(vals[key] || "").trim();
            if (v) parts.push(key + ":\n" + v);
        }
        return parts.join("\n");
    }
    let modalKeyHandler = null;
    function closeModal() {
        if (modalKeyHandler) {
            window.removeEventListener("keydown", modalKeyHandler, true);
            modalKeyHandler = null;
        }
        if (modal) { modal.remove(); modal = null; }
    }
    function openPromptModal(clip) {
        closeModal();
        let dirty = false;
        let lastFocus = null;
        let dialogOpen = false;
        let clearTimer = null;
        const parsed = parsePromptSections(clip.prompt || "");
        const isTalkingHeads = clip.mode === "talking_heads";
        const savedView = (clip.prompt_view === "raw" || clip.prompt_view === "sections") ? clip.prompt_view : "";
        // Remember how this clip's prompt was entered/saved: a raw prompt
        // keeps opening in Raw even when it happens to contain section-like
        // labels (summary:, detailed_description:, ...).
        let mode = isTalkingHeads ? "raw" : (savedView || ((clip.prompt && !parsed.structured) ? "raw" : "sections"));
        const vals = parsed.vals;
        const off = {};
        let rawValue = clip.prompt || "";
        // Sections are derived from raw, not authoritative until the user
        // actually edits a section field/toggle. This keeps an unstructured or
        // differently named raw prompt byte-for-byte intact when just viewing
        // sections or saving without section edits.
        let sectionsDirty = false;
        let unstructuredRaw = !!(clip.prompt && !parsed.structured);
        let pane = "prompt";              // "prompt" | "refs"
        const draftRefs = normClipRefs(clip.refs);
        const draftVideos = normClipVideos(clip.videos);
        const draftAudios = normClipAudios(clip.audios);
        const draftRefmods = normClipRefmods(clip.refmods);
        // Talking Heads drafts: edits are applied to the shared timeline
        // state only on Save prompt (Cancel discards them).
        const talkingDraft = isTalkingHeads ? {
            global_prompt: String(state.global_prompt || ""),
            scene: String(state.scene || ""),
            ic_audio_tracks: JSON.parse(JSON.stringify(state.ic_audio_tracks || [])),
            speakers: JSON.parse(JSON.stringify(state.speakers || [])),
            refs: JSON.parse(JSON.stringify(state.refs || [])),
        } : null;
        let refLibrary = null;            // {loading, installed, items, error}
        let refLibraryOpen = false;
        let libQuery = "";
        const sectionAreas = {};
        let rawArea = null;

        const overlay = mkEl("div", "position:fixed;inset:0;background:rgba(6,9,14,0.72);z-index:99999;display:flex;align-items:center;justify-content:center;backdrop-filter:blur(2px);");
        const box = mkEl("div", "position:relative;width:min(1280px,97vw);height:min(91vh,960px);display:flex;flex-direction:column;background:#151920;color:#e8eaee;border:1px solid #3b4656;border-radius:10px;overflow:hidden;font:12px sans-serif;box-shadow:0 18px 60px rgba(0,0,0,0.55);");

        // ---- header: title + Refs & RefMods + Raw text + Clear + close
        const head = mkEl("div", "display:flex;gap:7px;align-items:center;padding:10px 12px;background:#1d232c;border-bottom:1px solid #303a48;flex-wrap:wrap;");
        const title = mkEl("div", "font-size:15px;font-weight:bold;color:#f2f5fa;flex:1 1 260px;min-width:180px;",
            isTalkingHeads ? "Talking Heads Prompt Builder" : "H3 Prompt Builder");
        const small = mkEl("small", "color:#6f7c8e;font-size:10px;font-weight:normal;margin-left:8px;",
            isTalkingHeads ? "static frame · 1+ speakers talking / lip-sync" : "prompt + references + RefMods per clip");
        const sub = mkEl("span", "color:#8b98aa;font-size:11px;font-weight:normal;margin-left:8px;",
            `${clip.label} · ${clip.start}..${clip.end}f (${((clip.end - clip.start) / FPS).toFixed(2)}s) · ${clip.join}`);
        title.append(small, sub);
        const dirtyBadge = mkEl("span", "padding:2px 7px;border-radius:10px;background:#3b2f1d;color:#f0c674;font-size:10px;display:none;", "unsaved");
        const btnRefs = mkBtn("Media & RefMods", "Attach prompt media (pictures, videos, audio refs) and RefMods to this clip");
        const btnMode = mkBtn(mode === "raw" ? "Sections" : "Raw text", "Toggle between the six H3 sections and raw prompt text");
        const btnClear = mkBtn("Clear prompt", "Clear all prompt fields (click twice to confirm)");
        const btnClose = mkBtn("✕", "Close prompt editor");
        head.append(title, dirtyBadge, btnRefs, btnMode, btnClear, btnClose);

        // ---- body: left form (prompt fields + refs pane), right rail
        const body = mkEl("div", "display:flex;flex:1;min-height:0;");
        const form = mkEl("div", "flex:1;min-width:0;overflow:auto;padding:12px 14px;display:flex;flex-direction:column;gap:11px;box-sizing:border-box;");
        const promptFieldsEl = mkEl("div", "display:flex;flex-direction:column;gap:11px;");
        const refsPaneEl = mkEl("div", "display:none;flex-direction:column;gap:11px;");
        form.append(promptFieldsEl, refsPaneEl);

        const side = mkEl("div", "width:390px;min-width:290px;max-width:40%;overflow:auto;padding:10px 11px;background:#11151b;border-left:1px solid #2a3340;box-sizing:border-box;display:flex;flex-direction:column;gap:9px;");
        const mediaEl = mkEl("div", "display:flex;flex-direction:column;gap:6px;");
        const refsSideEl = mkEl("div", "display:flex;flex-direction:column;gap:6px;");
        const speakersEl = mkEl("div", "display:flex;flex-direction:column;gap:5px;");
        const tagEl = mkEl("div", "display:flex;flex-direction:column;gap:5px;");
        const previewEl = mkEl("pre", "margin:0;padding:8px 9px;border-radius:5px;background:#0d1116;border:1px solid #293340;color:#d7dee8;font:11px/1.45 ui-monospace,SFMono-Regular,Consolas,monospace;white-space:pre-wrap;overflow-wrap:break-word;word-break:normal;tab-size:4;user-select:text;min-height:110px;max-height:260px;overflow:auto;");
        const issuesEl = mkEl("div", "display:flex;flex-direction:column;gap:3px;font-size:10px;line-height:1.4;");

        const foot = mkEl("div", "display:flex;gap:8px;align-items:center;padding:9px 12px;background:#1b212a;border-top:1px solid #2d3745;color:#8794a6;font-size:11px;flex-wrap:wrap;");
        const statsEl = mkEl("span", "flex:1 1 220px;min-width:140px;color:#8b98aa;");
        const btnCopy = mkBtn("Copy prompt", "Copy the composed prompt text");
        const btnCancel = mkBtn("Cancel", "Close without applying changes");
        const btnSave = mkBtn("Save prompt", "Save prompt + refs + RefMods to this clip (Ctrl+Enter)");
        btnSave.style.cssText += "background:#245846;border-color:#3fa886;font-weight:bold;";
        foot.append(statsEl, btnCopy, btnCancel, btnSave);

        body.append(form, side);
        box.append(head, body, foot);
        overlay.append(box);
        document.body.append(overlay);
        modal = overlay;

        // ---- helpers
        function markDirty() {
            dirty = true;
            dirtyBadge.style.display = "inline-block";
            updatePreview();
        }
        function currentText() {
            if (mode === "raw") return rawValue;
            if (!sectionsDirty) return rawValue;
            return composePromptSections(vals, off);
        }
        function sectionByDefault() {
            if (vals.detailed_description) return "detailed_description";
            if (vals.subject_definitions) return "subject_definitions";
            if (vals.summary) return "summary";
            return "detailed_description";
        }
        function currentArea() {
            if (mode === "raw") return rawArea;
            if (lastFocus && lastFocus.isConnected && !lastFocus.disabled && lastFocus.dataset.h3section) return lastFocus;
            const pref = sectionByDefault();
            if (!off[pref] && sectionAreas[pref]) return sectionAreas[pref];
            for (const { key } of H3_SECTIONS) {
                if (!off[key] && sectionAreas[key]) return sectionAreas[key];
            }
            return null;
        }
        function focusArea() {
            const el = mode === "raw" ? rawArea : currentArea();
            try { el?.focus(); } catch (e) { /* ignore */ }
        }
        function insertText(text, close = "") {
            const t = currentArea();
            if (!t) return;
            const start = t.selectionStart ?? t.value.length;
            const end = t.selectionEnd ?? start;
            const held = t.value.slice(start, end);
            const before = t.value.slice(0, start);
            const after = t.value.slice(end);
            let pad = "";
            if (before && !/[\s(\[\u2014]$/.test(before) && !/^[,.;:?!)\]]/.test(text)) pad = " ";
            const base = before.length + pad.length;
            if (close) {
                t.value = before + pad + text + held + close + after;
                t.selectionStart = base + text.length;
                t.selectionEnd = base + text.length + held.length;
            } else {
                t.value = before + pad + text + after;
                t.selectionStart = t.selectionEnd = base + text.length;
            }
            t.focus();
            // Input event updates vals/rawValue, marks dirty and refreshes the preview.
            t.dispatchEvent(new Event("input", { bubbles: true }));
        }
        function insertIntoPrompt(text, close = "") {
            if (!text) return;
            if (pane !== "prompt") { pane = "prompt"; applyPane(false); }
            insertText(text, close);
        }
        function insertIntoSection(key, text, close = "") {
            const ta = sectionAreas[key];
            if (ta && !ta.disabled) {
                lastFocus = ta;
                insertIntoPrompt(text, close);
            } else {
                insertIntoPrompt(text, close);
            }
        }
        function mediaSrc(path) {
            return "/h3studio/timeline/image?path=" + encodeURIComponent(path || "") + "&t=" + Date.now();
        }
        function refSummary() {
            const maxRefs = Math.min(draftRefs.length, MAX_REFS);
            const own = draftRefs.length > 0 || draftVideos.length > 0 ||
                        draftAudios.length > 0 || draftRefmods.length > 0;
            const fallbackState = (isTalkingHeads && talkingDraft)
                ? Object.assign({}, state, { scene: talkingDraft.scene,
                    speakers: talkingDraft.speakers, refs: talkingDraft.refs })
                : state;
            const fallback = globalRefEntries(fallbackState);
            const pics = own ? maxRefs : Math.min(fallback.length, MAX_REFS);
            const mediaTags = promptMediaTags(
                own ? draftRefs.slice(0, MAX_REFS) : fallback.slice(0, pics),
                own ? draftVideos : [], own ? draftAudios : [], icReferenceVideoOffset());
            const mc = mediaTags.counts;
            const tags = refmodTagsFor(mc.pictures, draftRefmods, mc.videos, mc.audios);
            let active = 0, maxPic = mc.pictures, maxVideo = mc.videos, maxAudio = mc.audios;
            for (const m of draftRefmods) {
                const copies = refmodCopies(m.weight);
                if (copies <= 0) continue;
                active += 1;
                const k = refmodKind(m);
                if (k === "image") maxPic += copies;
                else if (k === "audio") maxAudio += copies;
                else maxVideo += copies;
            }
            return { own, fallback, pics, picsAvailable: own ? maxRefs : fallback.length,
                     mediaTags, tags, active, maxPic, maxVideo, maxAudio,
                     videoCount: own ? draftVideos.length : 0,
                     audioCount: own ? draftAudios.length : 0 };
        }
        function lookupRefmod(file) {
            if (!refLibrary || !Array.isArray(refLibrary.items)) return null;
            for (const card of refLibrary.items) {
                for (const ch of card.channels || []) if (ch.file === file) return { card, channel: ch };
            }
            return null;
        }

        // ---- Talking Heads setup (project prompt / cast & scene / audio)
        function renderTalkingHeadFields() {
            const d = talkingDraft;
            if (!d) return;
            const addBlock = (title, hint, node) => {
                const sec = mkEl("div", "display:flex;flex-direction:column;gap:6px;padding:8px;border:1px solid #2b3747;border-radius:6px;background:#171d25;");
                sec.append(mkEl("div", "color:#9fc3ea;font-weight:bold;font-size:11px;letter-spacing:0.04em;", title));
                if (hint) sec.append(mkEl("div", "color:#7f8c9e;font-size:10px;line-height:1.4;", hint));
                sec.append(node);
                promptFieldsEl.append(sec);
            };

            // Project prompt
            const gpWrap = mkEl("div", "display:flex;flex-direction:column;gap:4px;");
            gpWrap.append(mkEl("div", "color:#8fa0b4;font-size:10px;font-weight:600;", "GLOBAL PROMPT (BASE STYLE / SCENE DESCRIPTION)"));
            const gp = mkArea(3, "global prompt / scene style");
            gp.value = d.global_prompt || "";
            gp.style.cssText = "width:100%;box-sizing:border-box;background:#12161c;border:1px solid #2c3542;color:#e8eaee;border-radius:4px;padding:6px 7px;min-height:64px;font-family:inherit;font-size:12px;line-height:1.4;resize:vertical;";
            gp.oninput = () => { d.global_prompt = gp.value; markDirty(); };
            gpWrap.append(gp);
            addBlock("PROJECT PROMPT", "Project prompt / style applied when a prompt clip has empty text. Prompt media lives inside each prompt clip (double-click a clip).", gpWrap);

            // Cast & Scene: scene crop canvas + speakers + shared refs
            const castWrap = mkEl("div", "display:flex;flex-direction:column;gap:7px;");
            const castBar = mkEl("div", "display:flex;gap:6px;flex-wrap:wrap;");
            const btnAddSpeaker = mkBtn("+ Speaker", "Add a cast speaker (scene crop or uploaded image + optional voice)");
            const btnAddShared = mkBtn("+ Shared picture", "Add a shared fallback reference picture");
            castBar.append(btnAddSpeaker, btnAddShared);
            const sceneLbl = mkEl("div", "color:#8fa0b4;font-size:10px;font-weight:600;", "SCENE IMAGE (SHARED CAST FALLBACK)");
            const sceneIn = mkInput("text", "scene image path");
            sceneIn.value = d.scene || "";
            const sceneRow = mkEl("div", "display:flex;gap:5px;align-items:center;");
            const sceneUpload = attachFile(sceneIn, "image/*", (p) => {
                sceneIn.value = p; d.scene = cleanPath(p); markDirty(); loadDraftScene();
            });
            sceneIn.oninput = () => { d.scene = cleanPath(sceneIn.value); markDirty(); };
            sceneIn.onchange = () => { d.scene = cleanPath(sceneIn.value); markDirty(); loadDraftScene(); };
            sceneRow.append(sceneIn, sceneUpload);
            const sceneCanvas = mkEl("canvas", "width:100%;max-width:300px;height:170px;background:#111317;border:1px solid #2c313a;border-radius:4px;touch-action:none;cursor:crosshair;display:block;");
            sceneCanvas.width = 300; sceneCanvas.height = 170;
            const sctx = sceneCanvas.getContext("2d");
            const maskInfo = mkLabel("Select a speaker and drag on the scene to draw a crop frame", "color:#7d8796;font-size:11px;white-space:normal;");
            const btnClearCrop = mkBtn("Reset crop", "Clear the selected speaker's scene crop frame");
            btnClearCrop.style.cssText += "font-size:10px;padding:2px 6px;";
            const spListEl = mkEl("div", "display:flex;flex-direction:column;gap:5px;max-height:320px;overflow:auto;");
            const refsListEl = mkEl("div", "display:flex;flex-direction:column;gap:4px;");
            castWrap.append(castBar, sceneLbl, sceneRow, sceneCanvas, maskInfo, btnClearCrop, spListEl, refsListEl);

            let activeSpkId = d.speakers[0]?.id || null;
            let draftSceneImg = null, draftScenePath = "";
            function activeDraftSpeaker() { return d.speakers.find((s) => s.id === activeSpkId) || null; }
            function draftSceneRect() {
                const W = sceneCanvas.width, H = sceneCanvas.height;
                if (!draftSceneImg || !draftSceneImg.width || !draftSceneImg.height) return { x: 0, y: 0, w: W, h: H };
                const k = Math.min(W / draftSceneImg.width, H / draftSceneImg.height);
                const dw = draftSceneImg.width * k, dh = draftSceneImg.height * k;
                return { x: (W - dw) / 2, y: (H - dh) / 2, w: dw, h: dh };
            }
            function draftCropHandles(c) {
                const mx = (c[0] + c[2]) / 2, my = (c[1] + c[3]) / 2;
                return [
                    { name: "nw", x: c[0], y: c[1] }, { name: "n", x: mx, y: c[1] },
                    { name: "ne", x: c[2], y: c[1] }, { name: "e", x: c[2], y: my },
                    { name: "se", x: c[2], y: c[3] }, { name: "s", x: mx, y: c[3] },
                    { name: "sw", x: c[0], y: c[3] }, { name: "w", x: c[0], y: my },
                ];
            }
            function drawDraftScene() {
                const W = sceneCanvas.width, H = sceneCanvas.height;
                sctx.fillStyle = "#111317"; sctx.fillRect(0, 0, W, H);
                const rect = draftSceneRect();
                if (draftSceneImg) sctx.drawImage(draftSceneImg, rect.x, rect.y, rect.w, rect.h);
                else {
                    sctx.fillStyle = "#6c7686"; sctx.font = "11px sans-serif";
                    sctx.fillText(d.scene ? "scene image not loaded" : "no scene image", 8, 16);
                }
                for (const sp of d.speakers) {
                    if (!sp.crop) continue;
                    const isAct = sp.id === activeSpkId;
                    const x = rect.x + sp.crop[0] * rect.w;
                    const y = rect.y + sp.crop[1] * rect.h;
                    const w = Math.max(1, (sp.crop[2] - sp.crop[0]) * rect.w);
                    const h = Math.max(1, (sp.crop[3] - sp.crop[1]) * rect.h);
                    sctx.save();
                    sctx.fillStyle = sp.color; sctx.globalAlpha = isAct ? 0.16 : 0.07;
                    sctx.fillRect(x, y, w, h);
                    sctx.globalAlpha = 1; sctx.strokeStyle = sp.color;
                    sctx.lineWidth = isAct ? 2 : 1;
                    if (!isAct) sctx.setLineDash([4, 3]);
                    sctx.strokeRect(x + 0.5, y + 0.5, Math.max(0, w - 1), Math.max(0, h - 1));
                    sctx.setLineDash([]);
                    if (isAct) {
                        sctx.fillStyle = sp.color;
                        for (const hd of draftCropHandles(sp.crop)) {
                            const hx = rect.x + hd.x * rect.w, hy = rect.y + hd.y * rect.h;
                            sctx.fillRect(hx - 4, hy - 4, 8, 8);
                            sctx.strokeStyle = "#0b0f14"; sctx.lineWidth = 1;
                            sctx.strokeRect(hx - 4, hy - 4, 8, 8);
                        }
                    }
                    sctx.restore();
                }
                sctx.globalAlpha = 1;
                const sp = activeDraftSpeaker();
                if (!sp) maskInfo.textContent = "Add/select a speaker, then drag on the scene to draw a crop frame";
                else if (!String(d.scene || "").trim()) maskInfo.textContent = sp.name + ": add a scene image first, or upload Image below";
                else if (!draftSceneImg) maskInfo.textContent = sp.name + ": scene image not loaded";
                else if (sp.image) maskInfo.textContent = sp.name + ": using uploaded image (clear it to use scene crop)";
                else if (sp.crop) maskInfo.textContent = sp.name + ": drag inside crop to move · handles resize · drag outside to redraw";
                else maskInfo.textContent = sp.name + ": drag on the scene to draw a crop frame";
            }
            function loadDraftScene() {
                const path = String(d.scene || "").trim();
                if (!path) { draftSceneImg = null; draftScenePath = ""; drawDraftScene(); return; }
                const im = new Image();
                im.onload = () => {
                    if (String(d.scene || "").trim() === path) {
                        draftSceneImg = im; draftScenePath = path; drawDraftScene();
                    }
                };
                im.onerror = () => { draftSceneImg = null; drawDraftScene(); };
                im.src = "/h3studio/timeline/image?path=" + encodeURIComponent(path) + "&t=" + Date.now();
            }
            function draftScenePos(ev) {
                const r = sceneCanvas.getBoundingClientRect();
                const cx = clamp((ev.clientX - r.left) / Math.max(1, r.width) * sceneCanvas.width, 0, sceneCanvas.width);
                const cy = clamp((ev.clientY - r.top) / Math.max(1, r.height) * sceneCanvas.height, 0, sceneCanvas.height);
                const rect = draftSceneRect();
                return [clamp((cx - rect.x) / Math.max(1, rect.w), 0, 1),
                        clamp((cy - rect.y) / Math.max(1, rect.h), 0, 1)];
            }
            let draftCropDrag = null;
            sceneCanvas.addEventListener("pointerdown", (ev) => {
                ev.stopPropagation(); ev.preventDefault();
                const sp = activeDraftSpeaker();
                if (!sp || !draftSceneImg) return;
                const p = draftScenePos(ev);
                const rect = draftSceneRect();
                if (sp.crop) {
                    const px = p[0] * rect.w + rect.x, py = p[1] * rect.h + rect.y;
                    let bestH = null, bestD = 11;
                    for (const hd of draftCropHandles(sp.crop)) {
                        const hx = hd.x * rect.w + rect.x, hy = hd.y * rect.h + rect.y;
                        const dd = Math.hypot(px - hx, py - hy);
                        if (dd <= bestD) { bestD = dd; bestH = hd.name; }
                    }
                    if (bestH) draftCropDrag = { sp, mode: "resize", handle: bestH, orig: sp.crop.slice() };
                    else if (p[0] >= sp.crop[0] && p[0] <= sp.crop[2] && p[1] >= sp.crop[1] && p[1] <= sp.crop[3]) {
                        draftCropDrag = { sp, mode: "move", start: p, orig: sp.crop.slice() };
                    } else {
                        draftCropDrag = { sp, mode: "new", start: p };
                        sp.crop = [p[0], p[1], p[0], p[1]];
                    }
                } else {
                    draftCropDrag = { sp, mode: "new", start: p };
                    sp.crop = [p[0], p[1], p[0], p[1]];
                }
                try { sceneCanvas.setPointerCapture(ev.pointerId); } catch (e) { /* ignore */ }
                drawDraftScene();
            });
            sceneCanvas.addEventListener("pointermove", (ev) => {
                if (!draftCropDrag) return;
                ev.stopPropagation(); ev.preventDefault();
                const p = draftScenePos(ev);
                const { sp } = draftCropDrag;
                if (draftCropDrag.mode === "new") {
                    const x0 = Math.min(draftCropDrag.start[0], p[0]);
                    const y0 = Math.min(draftCropDrag.start[1], p[1]);
                    const x1 = Math.max(draftCropDrag.start[0], p[0]);
                    const y1 = Math.max(draftCropDrag.start[1], p[1]);
                    if (x1 - x0 >= 0.008 && y1 - y0 >= 0.008) sp.crop = [x0, y0, x1, y1];
                } else if (draftCropDrag.mode === "move") {
                    const o = draftCropDrag.orig;
                    const w = o[2] - o[0], h = o[3] - o[1];
                    const nx = clamp(o[0] + (p[0] - draftCropDrag.start[0]), 0, 1 - w);
                    const ny = clamp(o[1] + (p[1] - draftCropDrag.start[1]), 0, 1 - h);
                    sp.crop = [nx, ny, nx + w, ny + h];
                } else if (draftCropDrag.mode === "resize") {
                    const o = draftCropDrag.orig;
                    let x0 = o[0], y0 = o[1], x1 = o[2], y1 = o[3];
                    const hd = draftCropDrag.handle || "";
                    if (hd.includes("w")) x0 = clamp(p[0], 0, x1 - 0.01);
                    if (hd.includes("e")) x1 = clamp(p[0], x0 + 0.01, 1);
                    if (hd.includes("n")) y0 = clamp(p[1], 0, y1 - 0.01);
                    if (hd.includes("s")) y1 = clamp(p[1], y0 + 0.01, 1);
                    sp.crop = [x0, y0, x1, y1];
                }
                drawDraftScene();
            });
            const endDraftCropDrag = (ev) => {
                if (!draftCropDrag) return;
                try { ev?.stopPropagation?.(); } catch (e) { /* ignore */ }
                const sp = draftCropDrag.sp;
                draftCropDrag = null;
                if (sp) sp.crop = parseCrop(sp.crop) || sp.crop;
                markDirty(); renderCastSpeakers(); drawDraftScene(); buildStaticSide();
            };
            sceneCanvas.addEventListener("pointerup", endDraftCropDrag);
            sceneCanvas.addEventListener("pointercancel", endDraftCropDrag);
            sceneCanvas.addEventListener("wheel", (ev) => ev.stopPropagation());
            btnClearCrop.onclick = () => {
                const sp = activeDraftSpeaker(); if (!sp) return;
                sp.crop = null; markDirty(); renderCastSpeakers(); drawDraftScene(); buildStaticSide();
            };
            function castMediaCount() {
                let n = String(d.scene || "").trim() ? 1 : 0;
                for (const sp of d.speakers) if (sp.image || sp.crop) n += 1;
                n += d.refs.length;
                return n;
            }
            btnAddSpeaker.onclick = () => {
                if (castMediaCount() >= MAX_REFS) { alert("H3 supports at most 9 reference pictures total (scene + speakers + refs)."); return; }
                const sp = { id: uid("sp"), name: "Speaker " + (d.speakers.length + 1),
                    color: PALETTE[d.speakers.length % PALETTE.length], voice: "", image: "",
                    description: "", crop: null };
                d.speakers.push(sp); activeSpkId = sp.id;
                markDirty(); renderCastSpeakers(); buildStaticSide();
            };
            btnAddShared.onclick = () => {
                if (castMediaCount() >= MAX_REFS) { alert("H3 supports at most 9 reference pictures total (scene + speakers + refs)."); return; }
                d.refs.push({ id: uid("rf"), label: "Ref " + (d.refs.length + 1), path: "" });
                markDirty(); renderCastRefs(); buildStaticSide();
            };
            function renderCastSpeakers() {
                spListEl.innerHTML = "";
                if (!d.speakers.length) {
                    spListEl.append(mkLabel("No speakers — optional. Add a scene image and speaker crops/uploads, or use plain reference pictures.", "color:#7d8796;white-space:normal;font-size:10px;"));
                    return;
                }
                d.speakers.forEach((sp, si) => {
                    if (!sp.id) sp.id = uid("sp");
                    if (!sp.name) sp.name = "Speaker " + (si + 1);
                    if (!sp.color) sp.color = PALETTE[si % PALETTE.length];
                    const card = mkEl("div", "border-left:3px solid " + sp.color + ";background:" + (sp.id === activeSpkId ? "#262b33" : "#121820") + ";border-radius:4px;padding:5px 6px;display:flex;flex-direction:column;gap:4px;");
                    const hrow = mkEl("div", "display:flex;gap:4px;align-items:center;");
                    const col = mkInput("color", "", "width:22px;height:20px;padding:0;border:none;background:none;");
                    col.value = /^#[0-9a-fA-F]{6}$/.test(sp.color) ? sp.color : PALETTE[0];
                    const nm = mkInput("text", "speaker name", "flex:1;min-width:80px;");
                    nm.value = sp.name || "";
                    const del = mkBtn("x", "Remove speaker");
                    hrow.append(col, nm, del);
                    const voiceRow = mkEl("div", "display:flex;gap:4px;align-items:center;");
                    const voiceIn = mkInput("text", "voice path (optional)", "flex:1;min-width:100px;");
                    voiceIn.value = sp.voice || "";
                    const voiceUp = attachFile(voiceIn, "audio/*", (p) => { voiceIn.value = p; sp.voice = cleanPath(p); markDirty(); buildStaticSide(); });
                    voiceRow.append(mkLabel("Voice", "font-size:10px;"), voiceIn, voiceUp);
                    const imgRow = mkEl("div", "display:flex;gap:4px;align-items:center;");
                    const imgIn = mkInput("text", "uploaded image path (optional)", "flex:1;min-width:100px;");
                    imgIn.value = sp.image || "";
                    const afterImg = () => { markDirty(); renderCastSpeakers(); drawDraftScene(); buildStaticSide(); };
                    const imgUp = attachFile(imgIn, "image/*", (p) => { imgIn.value = p; sp.image = cleanPath(p); afterImg(); });
                    imgRow.append(mkLabel("Image", "font-size:10px;"), imgIn, imgUp);
                    const descIn = mkInput("text", "appearance / role description");
                    descIn.value = sp.description || "";
                    const foot = mkEl("div", "display:flex;gap:5px;align-items:center;flex-wrap:wrap;");
                    const cropTxt = sp.crop
                        ? ("scene crop · " + Math.round((sp.crop[2] - sp.crop[0]) * 100) + "% x " + Math.round((sp.crop[3] - sp.crop[1]) * 100) + "%")
                        : (sp.image ? "using uploaded image" : "no reference yet");
                    const mi = mkLabel(cropTxt, "color:#7d8796;font-size:10px;");
                    const clr = mkBtn("Reset crop", "Remove this speaker's scene crop frame");
                    clr.style.cssText += "font-size:10px;padding:1px 6px;";
                    clr.onclick = () => { sp.crop = null; markDirty(); renderCastSpeakers(); drawDraftScene(); buildStaticSide(); };
                    foot.append(mi, clr);
                    if (sp.image) {
                        const clrImg = mkBtn("Clear image", "Clear uploaded image (falls back to scene crop)");
                        clrImg.style.cssText += "font-size:10px;padding:1px 6px;";
                        clrImg.onclick = () => { sp.image = ""; imgIn.value = ""; markDirty(); renderCastSpeakers(); drawDraftScene(); buildStaticSide(); };
                        foot.append(clrImg);
                    }
                    card.append(hrow, voiceRow, imgRow, descIn, foot);
                    card.onpointerdown = (ev) => {
                        if (ev.target && ev.target.closest && ev.target.closest("input,button,select,textarea")) return;
                        if (activeSpkId !== sp.id) { activeSpkId = sp.id; renderCastSpeakers(); drawDraftScene(); }
                    };
                    col.oninput = () => { sp.color = col.value; card.style.borderLeftColor = sp.color; markDirty(); drawDraftScene(); buildStaticSide(); };
                    nm.oninput = () => { sp.name = nm.value; markDirty(); };
                    voiceIn.oninput = () => { sp.voice = cleanPath(voiceIn.value); markDirty(); };
                    imgIn.oninput = () => { sp.image = cleanPath(imgIn.value); markDirty(); };
                    imgIn.onchange = () => { sp.image = cleanPath(imgIn.value); afterImg(); };
                    descIn.oninput = () => { sp.description = descIn.value; markDirty(); };
                    del.onclick = () => {
                        d.speakers.splice(si, 1);
                        if (activeSpkId === sp.id) activeSpkId = d.speakers[0]?.id || null;
                        markDirty(); renderCastSpeakers(); drawDraftScene(); buildStaticSide();
                    };
                    spListEl.append(card);
                });
            }
            function renderCastRefs() {
                refsListEl.innerHTML = "";
                d.refs.forEach((r, ri) => {
                    const row = mkEl("div", "display:flex;gap:4px;align-items:center;");
                    const p = mkInput("text", "reference image path", "flex:1;min-width:90px;");
                    p.value = r.path || "";
                    p.oninput = () => { r.path = cleanPath(p.value); markDirty(); };
                    p.onchange = () => { r.path = cleanPath(p.value); markDirty(); buildStaticSide(); };
                    const up = attachFile(p, "image/*", (pp) => { p.value = pp; r.path = cleanPath(pp); markDirty(); buildStaticSide(); });
                    const del = mkBtn("x", "Remove shared picture");
                    del.onclick = () => {
                        d.refs.splice(ri, 1); markDirty(); renderCastRefs(); buildStaticSide();
                    };
                    row.append(mkLabel("Ref", "font-size:10px;"), p, up, del);
                    refsListEl.append(row);
                });
            }
            addBlock("CAST & SCENE",
                "Timeline-wide Cast: scene image + speakers (crop frame or uploaded image + optional voice/description). Speaker voices are mixed into the aligned IC Audio guide and auto-diarized when a prompt clip has no own text. Drag on the scene to draw a crop frame for the selected speaker; drag inside to move it and handles to resize. Uploaded Image takes priority over the scene crop.",
                castWrap);
            loadDraftScene();
            renderCastSpeakers();
            renderCastRefs();

            // Audio tracks (IC Audio)
            const tracksBox = mkEl("div", "display:flex;flex-direction:column;gap:6px;");
            const renderTracks = () => {
                tracksBox.innerHTML = "";
                const tracks = d.ic_audio_tracks;
                const head = mkEl("div", "display:flex;gap:6px;align-items:center;justify-content:space-between;");
                head.append(mkEl("span", "color:#8794a6;font-size:10px;", `${tracks.length} track(s)`));
                const addTrack = mkBtn("+ Add audio track", "Add an IC Audio track");
                addTrack.onclick = () => {
                    tracks.push({ id: uid("at"), name: "Audio " + (tracks.length + 1), clips: [] });
                    markDirty(); renderTracks(); buildStaticSide();
                };
                head.append(addTrack);
                tracksBox.append(head);
                if (!tracks.length) {
                    tracksBox.append(mkEl("div", "color:#637082;font-size:10px;line-height:1.4;",
                        "No audio tracks: add a track + clip (voice / soundtrack) or keep using the timeline IC Audio track."));
                    return;
                }
                tracks.forEach((tr, ti) => {
                    if (!Array.isArray(tr.clips)) tr.clips = [];
                    const card = mkEl("div", "display:flex;flex-direction:column;gap:5px;padding:6px;border:1px solid #273241;border-radius:5px;background:#121820;");
                    const hrow = mkEl("div", "display:flex;gap:5px;align-items:center;");
                    const nm = mkInput("text", "track name");
                    nm.value = tr.name || "";
                    nm.oninput = () => { tr.name = nm.value; markDirty(); };
                    const del = mkBtn("Delete track", "Remove this track and its clips");
                    del.classList.add("danger");
                    del.onclick = () => { tracks.splice(ti, 1); markDirty(); renderTracks(); buildStaticSide(); };
                    hrow.append(nm, del);
                    card.append(hrow);
                    tr.clips.forEach((cl, ci) => {
                        if (!cl.id) cl.id = uid("ac");
                        if (cl.start == null) cl.start = clip.start;
                        if (cl.end == null) cl.end = clip.end;
                        if (cl.source_in == null) cl.source_in = 0;
                        if (cl.volume == null) cl.volume = 1;
                        const crow = mkEl("div", "display:flex;flex-direction:column;gap:4px;padding:5px;border:1px solid #223040;border-radius:4px;background:#0e141b;");
                        const pathIn = mkInput("text", "audio file path");
                        pathIn.value = cl.audio || "";
                        const setAudio = (p) => { cl.audio = p; if (!cl.label) cl.label = (String(p || "").split(/[\\/]/).pop() || "audio"); markDirty(); };
                        pathIn.oninput = () => setAudio(cleanPath(pathIn.value));
                        const up = attachFile(pathIn, "audio/*", (p) => { pathIn.value = p; setAudio(cleanPath(p)); });
                        const prow = mkEl("div", "display:flex;gap:5px;align-items:center;");
                        prow.append(pathIn, up);
                        const numGrid = mkEl("div", "display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:4px;");
                        const mkNum = (label, getter, setter) => {
                            const wrap = mkEl("label", "display:flex;flex-direction:column;gap:1px;font-size:9px;color:#8fa0b4;");
                            const inp = mkInput("number", label);
                            inp.value = String(getter() ?? 0);
                            inp.oninput = () => { const n = Number(inp.value); if (Number.isFinite(n)) { setter(n); markDirty(); } };
                            wrap.append(mkEl("span", "", label), inp);
                            return wrap;
                        };
                        numGrid.append(
                            mkNum("start", () => cl.start, (v) => { cl.start = int(v, cl.start); }),
                            mkNum("end", () => cl.end, (v) => { cl.end = int(v, cl.end); }),
                            mkNum("source in", () => cl.source_in, (v) => { cl.source_in = int(v, cl.source_in); }),
                            mkNum("volume", () => cl.volume, (v) => { cl.volume = clamp(v, 0, 4); })
                        );
                        const cdel = mkBtn("Remove clip", "Remove this audio clip");
                        cdel.classList.add("danger");
                        cdel.onclick = () => { tr.clips.splice(ci, 1); markDirty(); renderTracks(); buildStaticSide(); };
                        crow.append(prow, numGrid, cdel);
                        card.append(crow);
                    });
                    const addClip = mkBtn("+ Add audio clip", "Add an audio clip to this track");
                    addClip.onclick = () => {
                        tr.clips.push({ id: uid("ac"), label: "voice.wav", audio: "",
                                        start: clip.start, end: clip.end, source_in: 0, volume: 1 });
                        markDirty(); renderTracks(); buildStaticSide();
                    };
                    card.append(addClip);
                    tracksBox.append(card);
                });
            };
            renderTracks();
            addBlock("AUDIO TRACKS (IC Audio)",
                "Voice and soundtrack tracks/clips mixed into the aligned audio guide for this segment's window. Global exact/resample is set once in IC & ControlNet → IC AUDIO.", tracksBox);

        }
        // ---- prompt fields (sections / raw) -------------------------------
        function renderPromptFields(keepFocus = false) {
            promptFieldsEl.innerHTML = "";
            for (const k of Object.keys(sectionAreas)) delete sectionAreas[k];
            rawArea = null;
            if (isTalkingHeads) {
                renderTalkingHeadFields();
                const psec = mkEl("div", "display:flex;flex-direction:column;gap:4px;padding:8px;border:1px solid #2b3747;border-radius:6px;background:#171d25;");
                psec.append(mkEl("div", "color:#9fc3ea;font-weight:bold;font-size:11px;letter-spacing:0.04em;", "PROMPT / DIALOGUE"));
                psec.append(mkEl("div", "color:#7f8c9e;font-size:10px;line-height:1.4;",
                    "Action, lip-sync and <d>dialogue</d> for this segment. Leave empty to auto-build from the global prompt and active speakers / audio."));
                rawArea = mkArea(6, "Talking Heads prompt or dialogue ...");
                rawArea.value = rawValue;
                rawArea.style.cssText += "width:100%;box-sizing:border-box;background:#12161c;border:1px solid #2c3542;color:#e8eaee;border-radius:4px;padding:6px 7px;min-height:120px;font-family:inherit;font-size:12px;line-height:1.4;";
                rawArea.addEventListener("input", () => { rawValue = rawArea.value; markDirty(); });
                psec.append(rawArea);
                promptFieldsEl.append(psec);
                lastFocus = rawArea;
                if (keepFocus) requestAnimationFrame(focusArea);
                return;
            }
            if (mode === "sections") {
                promptFieldsEl.append(mkEl("div", "color:#8794a6;font-size:11px;line-height:1.45;",
                    isTalkingHeads
                        ? "Talking Heads builder: static frame with one or more people talking. Fill scene & cast, then action/lip-sync/dialogue. Cast speaker shortcuts are in the right rail. Leave empty to auto-build from the global prompt and active speakers."
                        : "Six H3 prompt sections. Untick an optional section to omit it from the saved prompt; empty fields are omitted automatically. " +
                          "Leave the whole prompt empty to let the node auto-build one from the global prompt and active speakers in this window."));
                if (unstructuredRaw && !sectionsDirty) {
                    promptFieldsEl.append(mkEl("div", "color:#f0c674;background:#2b2417;border:1px solid #5b4a2a;border-radius:4px;padding:4px 6px;font-size:11px;line-height:1.4;",
                        "This prompt uses non-standard section names/format. Raw text is preserved verbatim until you edit a section field or toggle below."));
                }
                const sections = isTalkingHeads
                    ? H3_SECTIONS.map((sec) => ({ ...sec, ...(AVATAR_SECTION_META[sec.key] || {}) }))
                    : H3_SECTIONS;
                for (const sec of sections) {
                    const key = sec.key;
                    const block = mkEl("div", "display:flex;flex-direction:column;gap:3px;");
                    const row = mkEl("div", "display:flex;align-items:center;gap:6px;flex-wrap:wrap;");
                    if (sec.optional) {
                        const cb = mkEl("input");
                        cb.type = "checkbox"; cb.checked = !off[key];
                        cb.style.cssText = "margin:0;width:13px;height:13px;accent-color:#5aa9e6;cursor:pointer;";
                        cb.title = "Include this optional section in the prompt";
                        cb.onchange = () => {
                            off[key] = !cb.checked;
                            previewDirtyFromToggle(key);
                        };
                        row.append(cb);
                    }
                    row.append(mkEl("label", "color:#9fc3ea;font-weight:bold;font-size:11px;letter-spacing:0.02em;",
                        (sec.label ? sec.label + " · " : "") + key + (sec.optional ? "" : " *")));
                    row.append(mkEl("span", "color:#6f7c8e;font-size:10px;", sec.hint));
                    const ta = mkArea(sec.rows, key + "…");
                    ta.rows = sec.rows;
                    ta.dataset.h3section = key;
                    ta.style.cssText += "width:100%;box-sizing:border-box;background:#12161c;border:1px solid #2c3542;color:#e8eaee;border-radius:4px;padding:6px 7px;resize:vertical;min-height:" +
                        Math.max(42, sec.rows * 18) + "px;font-family:inherit;font-size:12px;line-height:1.4;";
                    ta.value = vals[key] || "";
                    ta.disabled = !!off[key];
                    ta.style.opacity = off[key] ? "0.45" : "1";
                    ta.addEventListener("input", () => {
                        vals[key] = ta.value;
                        sectionsDirty = true;
                        markDirty();
                    });
                    sectionAreas[key] = ta;
                    block.append(row, ta);
                    promptFieldsEl.append(block);
                    if (key === "detailed_description") {
                        const dlgRow = mkEl("div", "display:flex;gap:5px;align-items:center;flex-wrap:wrap;margin-top:-6px;");
                        dlgRow.append(mkEl("span", "color:#6f7c8e;font-size:10px;", "Dialogue block:"));
                        for (const [lang, label] of [["Russian", "RU"], ["English", "EN"], ["", "blank"]]) {
                            const b = mkBtn("<d>" + (lang ? `[${lang}] ` : " "), "Insert a <d> dialogue block");
                            b.style.cssText += "font-size:10px;padding:1px 6px;font-family:monospace;";
                            b.onclick = () => insertText("<d>" + (lang ? `[${lang}] ` : " "), "</d>");
                            dlgRow.append(b);
                        }
                        promptFieldsEl.append(dlgRow);
                    }
                }
            } else {
                promptFieldsEl.append(mkEl("div", "color:#8794a6;font-size:11px;line-height:1.45;",
                    "Raw prompt text. Switch back to Sections to edit the six H3 fields; any section labels (e.g. summary:, detailed_description:) are parsed automatically."));
                rawArea = mkArea(20, "Prompt text…");
                rawArea.style.cssText += "width:100%;box-sizing:border-box;background:#12161c;border:1px solid #2c3542;color:#e8eaee;border-radius:4px;padding:8px 9px;min-height:460px;font-family:inherit;font-size:13px;line-height:1.45;resize:vertical;";
                rawArea.value = rawValue;
                rawArea.addEventListener("input", () => {
                    rawValue = rawArea.value;
                    sectionsDirty = false;
                    markDirty();
                });
                promptFieldsEl.append(rawArea);
                lastFocus = rawArea;
            }
            if (keepFocus) requestAnimationFrame(focusArea);
        }
        function previewDirtyFromToggle(key) {
            const ta = sectionAreas[key];
            if (ta) { ta.disabled = !!off[key]; ta.style.opacity = off[key] ? "0.45" : "1"; }
            sectionsDirty = true;
            markDirty();
        }

        // ---- references + RefMods pane ------------------------------------
        function smallBtn(label, title) {
            const b = mkBtn(label, title || label);
            b.style.cssText += "font-size:10px;padding:2px 6px;";
            return b;
        }
        function thumbBox(src, fallbackText, color) {
            const th = mkEl("div", "width:62px;height:42px;border-radius:3px;overflow:hidden;background:#0e1217;border:1px solid #33404f;display:flex;align-items:center;justify-content:center;flex-shrink:0;color:" +
                (color || "#8fb8e8") + ";font-weight:bold;font-size:11px;");
            if (src) {
                const im = mkEl("img");
                im.src = src; im.alt = "";
                im.style.cssText = "width:100%;height:100%;object-fit:cover;display:block;";
                im.onerror = () => { im.remove(); th.textContent = fallbackText || "?"; };
                th.append(im);
            } else th.textContent = fallbackText || "?";
            return th;
        }
        function renderRefsPane() {
            if (!document.body.contains(modal)) return;
            btnRefs.textContent = `Media & RefMods (${draftRefs.length + draftVideos.length + draftAudios.length + draftRefmods.length})`;
            refsPaneEl.innerHTML = "";
            // ----- clip reference pictures
            const h1 = mkEl("div", "display:flex;align-items:center;gap:8px;flex-wrap:wrap;");
            h1.append(mkEl("div", "color:#9fc3ea;font-weight:bold;font-size:12px;", "PROMPT MEDIA"));
            h1.append(mkEl("span", "color:#6f7c8e;font-size:10px;", "Prompt-level references: pictures, videos, audio tracks and RefMods — not IC anchors."));
            refsPaneEl.append(h1);
            refsPaneEl.append(mkEl("div", "color:#8794a6;font-size:11px;line-height:1.45;",
                "Everything here belongs to this prompt clip only and gets its H3 reference tag. IC Video / IC Audio are different: those are aligned timeline anchors (control video / exact audio guide), configured on the timeline tracks, not here. If the clip has no own prompt media or RefMods, the shared timeline scene / speaker crops / shared refs are used as fallback."));
            const pmTags = promptMediaTags(draftRefs.slice(0, MAX_REFS), draftVideos, draftAudios,
                icReferenceVideoOffset());
            if (draftRefs.length) {
                draftRefs.forEach((r, i) => {
                    const row = mkEl("div", "display:flex;gap:7px;align-items:center;padding:5px;border:1px solid #2a3442;border-radius:5px;background:#1a2029;");
                    row.append(thumbBox(mediaSrc(r.path), "P" + (i + 1), "#e0a94c"));
                    const info = mkEl("div", "flex:1;min-width:0;display:flex;flex-direction:column;gap:3px;");
                    const top = mkEl("div", "display:flex;gap:5px;align-items:center;min-width:0;");
                    top.append(mkEl("span", "color:#e0a94c;font-family:monospace;font-weight:bold;font-size:11px;flex-shrink:0;", `<Picture ${i + 1}>`));
                    const labelIn = mkInput("text", "label", "flex:1;min-width:80px;");
                    labelIn.value = r.label || "";
                    labelIn.oninput = () => { r.label = labelIn.value; markDirty(); renderRefsSide(); };
                    top.append(labelIn);
                    const pathRow = mkEl("div", "display:flex;gap:4px;align-items:center;min-width:0;");
                    const pathIn = mkInput("text", "image path", "flex:1;min-width:100px;font-size:10px;");
                    pathIn.value = r.path || "";
                    pathIn.oninput = () => { r.path = pathIn.value.trim(); markDirty(); };
                    pathIn.onchange = () => { r.path = pathIn.value.trim(); markDirty(); renderRefsPane(); renderRefsSide(); };
                    pathRow.append(pathIn, attachFile(pathIn, "image/*", () => {
                        r.path = pathIn.value.trim(); markDirty(); renderRefsPane(); renderRefsSide();
                    }));
                    info.append(top, pathRow);
                    const acts = mkEl("div", "display:flex;gap:3px;align-items:center;flex-shrink:0;");
                    const up = smallBtn("↑", "Move picture earlier (renumbers tags)");
                    const down = smallBtn("↓", "Move picture later (renumbers tags)");
                    const del = smallBtn("✕", "Remove this clip reference");
                    up.disabled = i === 0; down.disabled = i === draftRefs.length - 1;
                    up.onclick = () => { if (i <= 0) return; [draftRefs[i - 1], draftRefs[i]] = [draftRefs[i], draftRefs[i - 1]]; markDirty(); renderRefsPane(); renderRefsSide(); };
                    down.onclick = () => { if (i >= draftRefs.length - 1) return; [draftRefs[i + 1], draftRefs[i]] = [draftRefs[i], draftRefs[i + 1]]; markDirty(); renderRefsPane(); renderRefsSide(); };
                    del.onclick = () => { draftRefs.splice(i, 1); markDirty(); renderRefsPane(); renderRefsSide(); };
                    acts.append(up, down, del);
                    row.append(info, acts);
                    refsPaneEl.append(row);
                });
            } else {
                refsPaneEl.append(mkEl("div", "padding:8px;border:1px dashed #33404f;border-radius:5px;color:#7d8796;font-size:11px;",
                    "No clip references yet. Use Add pictures below (upload) or paste an image path."));
            }
            const addRow = mkEl("div", "display:flex;gap:6px;align-items:center;flex-wrap:wrap;");
            const addPicBtn = mkBtn("+ Add pictures…", "Upload reference pictures for this clip");
            addPicBtn.style.cssText += "font-size:11px;padding:3px 8px;";
            const fileIn = mkEl("input"); fileIn.type = "file"; fileIn.accept = "image/*"; fileIn.multiple = true; fileIn.style.display = "none";
            addPicBtn.onclick = () => { if (draftRefs.length >= MAX_REFS) { alert("H3 supports at most 9 reference pictures per clip."); return; } fileIn.click(); };
            fileIn.onchange = async () => {
                const files = Array.from(fileIn.files || []);
                let failed = "";
                for (const f of files) {
                    if (draftRefs.length >= MAX_REFS) { failed = "Only the first " + MAX_REFS + " clip reference pictures are kept."; break; }
                    try {
                        const path = await uploadFile(f);
                        if (path) {
                            draftRefs.push({ id: uid("cr"), label: baseNameNoExt(f.name) || "Picture", path });
                            markDirty();
                        }
                    } catch (e) { failed = String(e.message || e); }
                }
                fileIn.value = "";
                renderRefsPane(); renderRefsSide(); updatePreview();
                if (failed) alert(failed);
            };
            const pathAddIn = mkInput("text", "or paste image path", "flex:1;min-width:130px;");
            const pathAddBtn = mkBtn("Add path", "Add a reference picture by path");
            pathAddBtn.style.cssText += "font-size:11px;padding:3px 8px;";
            pathAddBtn.onclick = () => {
                const path = pathAddIn.value.trim();
                if (!path) return;
                if (draftRefs.length >= MAX_REFS) { alert("H3 supports at most 9 reference pictures per clip."); return; }
                draftRefs.push({ id: uid("cr"), label: baseNameNoExt(path) || "Picture", path });
                markDirty(); renderRefsPane(); renderRefsSide(); updatePreview();
            };
            pathAddIn.onkeydown = (e) => { e.stopPropagation(); if (e.key === "Enter") { e.preventDefault(); pathAddBtn.click(); } };
            addRow.append(addPicBtn, fileIn, pathAddIn, pathAddBtn);
            refsPaneEl.append(addRow);
            if (draftRefs.length > MAX_REFS) {
                refsPaneEl.append(mkEl("div", "color:#f0c674;font-size:10px;", `Only the first ${MAX_REFS} clip reference pictures are sent to H3.`));
            }

            // ----- prompt video references
            const hv = mkEl("div", "display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-top:4px;");
            hv.append(mkEl("div", "color:#4cc3e0;font-weight:bold;font-size:12px;", "VIDEOS"));
            hv.append(mkEl("span", "color:#6f7c8e;font-size:10px;", "Prompt video references as <Video N> (max 3)."));
            refsPaneEl.append(hv);
            if (icReferenceVideoOffset()) {
                refsPaneEl.append(mkEl("div", "color:#9fd3ff;font-size:10px;line-height:1.4;",
                    "IC Video in_ref = ON: the shared per-segment IC Video slice occupies <Video 1> in every segment; clip-owned videos below start at <Video 2>."));
            }
            refsPaneEl.append(mkEl("div", "color:#8794a6;font-size:11px;line-height:1.45;",
                "Reference videos for this prompt. Each video has its own duration (first N seconds at 24 fps; default 8s, H3 recommends 2–15s) and resolution cap (max short edge in px; default 384, 0 = source resolution, no downscale). Optional soundtrack gets <Audio N> right before its <Video N> tag."));
            if (draftVideos.length) {
                draftVideos.forEach((v, i) => {
                    const row = mkEl("div", "display:flex;gap:7px;align-items:center;padding:5px;border:1px solid #2a3442;border-radius:5px;background:#1a2029;");
                    row.append(thumbBox(null, "V" + (i + 1), "#4cc3e0"));
                    const info = mkEl("div", "flex:1;min-width:0;display:flex;flex-direction:column;gap:3px;");
                    const top = mkEl("div", "display:flex;gap:5px;align-items:center;min-width:0;flex-wrap:wrap;");
                    top.append(mkEl("span", "color:#4cc3e0;font-family:monospace;font-weight:bold;font-size:11px;flex-shrink:0;", pmTags.videos[i] || ""));
                    if (pmTags.videoAudios[i]) top.append(mkEl("span", "color:#b48ce8;font-family:monospace;font-weight:bold;font-size:11px;flex-shrink:0;", pmTags.videoAudios[i]));
                    const labelIn = mkInput("text", "label", "flex:1;min-width:70px;");
                    labelIn.value = v.label || "";
                    labelIn.oninput = () => { v.label = labelIn.value; markDirty(); renderRefsSide(); };
                    top.append(labelIn);
                    const pathRow = mkEl("div", "display:flex;gap:4px;align-items:center;min-width:0;");
                    const pathIn = mkInput("text", "video path", "flex:1;min-width:100px;font-size:10px;");
                    pathIn.value = v.path || "";
                    pathIn.oninput = () => { v.path = pathIn.value.trim(); markDirty(); };
                    pathIn.onchange = () => { v.path = pathIn.value.trim(); markDirty(); renderRefsPane(); renderRefsSide(); };
                    pathRow.append(pathIn, attachFile(pathIn, "video/*", () => {
                        v.path = pathIn.value.trim(); markDirty(); renderRefsPane(); renderRefsSide();
                    }));
                    const audRow = mkEl("div", "display:flex;gap:4px;align-items:center;min-width:0;");
                    const audIn = mkInput("text", "soundtrack path (optional)", "flex:1;min-width:100px;font-size:10px;");
                    audIn.value = v.audio || "";
                    audIn.oninput = () => { v.audio = audIn.value.trim(); markDirty(); renderRefsSide(); };
                    audIn.onchange = () => { v.audio = audIn.value.trim(); markDirty(); renderRefsPane(); renderRefsSide(); };
                    audRow.append(mkEl("span", "color:#6f7c8e;font-size:10px;flex-shrink:0;", "audio:"), audIn, attachFile(audIn, "audio/*", () => {
                        v.audio = audIn.value.trim(); markDirty(); renderRefsPane(); renderRefsSide();
                    }));
                    const setRow = mkEl("div", "display:flex;gap:5px;align-items:center;min-width:0;flex-wrap:wrap;");
                    const durIn = mkInput("number", "duration s", "width:84px;font-size:10px;");
                    durIn.min = "0.2"; durIn.max = "15"; durIn.step = "0.5";
                    durIn.value = String(v.seconds ?? 8);
                    durIn.title = "Use only the first N seconds of this video reference (at 24 fps; default 8s; H3 recommends 2-15s).";
                    durIn.oninput = () => {
                        const n = Number(durIn.value);
                        if (Number.isFinite(n)) { v.seconds = clamp(n, 0.2, 15); markDirty(); }
                    };
                    durIn.onchange = () => {
                        const n = Number(durIn.value);
                        v.seconds = Number.isFinite(n) ? clamp(n, 0.2, 15) : 8;
                        durIn.value = String(v.seconds); markDirty();
                    };
                    const resIn = mkInput("number", "max short px (0=source)", "width:148px;font-size:10px;");
                    resIn.min = "0"; resIn.max = "4096"; resIn.step = "32";
                    resIn.value = String(v.max_short ?? 384);
                    resIn.title = "Maximum short edge of frames decoded for H3 (default 384 px; 0 = source resolution / no downscale). Lower = faster & less memory, lower fidelity.";
                    resIn.oninput = () => {
                        const n = Number(resIn.value);
                        if (Number.isFinite(n)) { v.max_short = clamp(Math.round(n), 0, 4096); markDirty(); }
                    };
                    resIn.onchange = () => {
                        const n = Number(resIn.value);
                        v.max_short = Number.isFinite(n) ? clamp(Math.round(n), 0, 4096) : 384;
                        resIn.value = String(v.max_short); markDirty();
                    };
                    setRow.append(mkEl("span", "color:#6f7c8e;font-size:10px;flex-shrink:0;", "duration s"), durIn,
                                  mkEl("span", "color:#6f7c8e;font-size:10px;flex-shrink:0;", "max short px"), resIn);
                    info.append(top, pathRow, audRow, setRow);
                    const acts = mkEl("div", "display:flex;gap:3px;align-items:center;flex-shrink:0;");
                    const up = smallBtn("↑", "Move video earlier (renumbers tags)");
                    const down = smallBtn("↓", "Move video later (renumbers tags)");
                    const del = smallBtn("✕", "Remove this prompt video reference");
                    up.disabled = i === 0; down.disabled = i === draftVideos.length - 1;
                    up.onclick = () => { if (i <= 0) return; [draftVideos[i - 1], draftVideos[i]] = [draftVideos[i], draftVideos[i - 1]]; markDirty(); renderRefsPane(); renderRefsSide(); };
                    down.onclick = () => { if (i >= draftVideos.length - 1) return; [draftVideos[i + 1], draftVideos[i]] = [draftVideos[i], draftVideos[i + 1]]; markDirty(); renderRefsPane(); renderRefsSide(); };
                    del.onclick = () => { draftVideos.splice(i, 1); markDirty(); renderRefsPane(); renderRefsSide(); };
                    acts.append(up, down, del);
                    row.append(info, acts);
                    refsPaneEl.append(row);
                });
            } else {
                refsPaneEl.append(mkEl("div", "padding:8px;border:1px dashed #33404f;border-radius:5px;color:#7d8796;font-size:11px;", "No prompt video references yet."));
            }
            const addVidRow = mkEl("div", "display:flex;gap:6px;align-items:center;flex-wrap:wrap;");
            const addVidBtn = mkBtn("+ Add videos…", "Upload prompt video references (max 3)");
            addVidBtn.style.cssText += "font-size:11px;padding:3px 8px;";
            const vidFileIn = mkEl("input"); vidFileIn.type = "file"; vidFileIn.accept = "video/*"; vidFileIn.multiple = true; vidFileIn.style.display = "none";
            addVidBtn.onclick = () => { if (draftVideos.length >= 3) { alert("H3 supports at most 3 prompt video references per clip."); return; } vidFileIn.click(); };
            vidFileIn.onchange = async () => {
                const files = Array.from(vidFileIn.files || []);
                let failed = "";
                for (const f of files) {
                    if (draftVideos.length >= 3) { failed = "Only the first 3 prompt video references are kept."; break; }
                    try {
                        const path = await uploadFile(f);
                        if (path) { draftVideos.push({ id: uid("cv"), label: baseNameNoExt(f.name) || "Video", path, audio: "", seconds: 8, max_short: 384 }); markDirty(); }
                    } catch (e) { failed = String(e.message || e); }
                }
                vidFileIn.value = "";
                renderRefsPane(); renderRefsSide(); updatePreview();
                if (failed) alert(failed);
            };
            const vidPathIn = mkInput("text", "or paste video path", "flex:1;min-width:130px;");
            const vidPathBtn = mkBtn("Add video", "Add a prompt video reference by path");
            vidPathBtn.style.cssText += "font-size:11px;padding:3px 8px;";
            vidPathBtn.onclick = () => {
                const path = vidPathIn.value.trim();
                if (!path) return;
                if (draftVideos.length >= 3) { alert("H3 supports at most 3 prompt video references per clip."); return; }
                draftVideos.push({ id: uid("cv"), label: baseNameNoExt(path) || "Video", path, audio: "", seconds: 8, max_short: 384 });
                markDirty(); renderRefsPane(); renderRefsSide(); updatePreview();
            };
            vidPathIn.onkeydown = (e) => { e.stopPropagation(); if (e.key === "Enter") { e.preventDefault(); vidPathBtn.click(); } };
            addVidRow.append(addVidBtn, vidFileIn, vidPathIn, vidPathBtn);
            refsPaneEl.append(addVidRow);

            // ----- prompt audio track references
            const ha = mkEl("div", "display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-top:4px;");
            ha.append(mkEl("div", "color:#b48ce8;font-weight:bold;font-size:12px;", "AUDIO TRACKS"));
            ha.append(mkEl("span", "color:#6f7c8e;font-size:10px;", "Standalone prompt audio references as <Audio N> (max 3)."));
            refsPaneEl.append(ha);
            refsPaneEl.append(mkEl("div", "color:#8794a6;font-size:11px;line-height:1.45;",
                "Audio references for this prompt (voice timbre, music style, sound reference, etc.). This is NOT the aligned IC Audio guide — IC Audio tracks live on the timeline and sync exact sound/lip-sync."));
            if (draftAudios.length) {
                draftAudios.forEach((a, i) => {
                    const row = mkEl("div", "display:flex;gap:7px;align-items:center;padding:5px;border:1px solid #2a3442;border-radius:5px;background:#1a2029;");
                    row.append(thumbBox(null, "A" + (i + 1), "#b48ce8"));
                    const info = mkEl("div", "flex:1;min-width:0;display:flex;flex-direction:column;gap:3px;");
                    const top = mkEl("div", "display:flex;gap:5px;align-items:center;min-width:0;");
                    top.append(mkEl("span", "color:#b48ce8;font-family:monospace;font-weight:bold;font-size:11px;flex-shrink:0;", pmTags.audios[i] || ""));
                    const labelIn = mkInput("text", "label", "flex:1;min-width:70px;");
                    labelIn.value = a.label || "";
                    labelIn.oninput = () => { a.label = labelIn.value; markDirty(); renderRefsSide(); };
                    top.append(labelIn);
                    const pathRow = mkEl("div", "display:flex;gap:4px;align-items:center;min-width:0;");
                    const pathIn = mkInput("text", "audio path", "flex:1;min-width:100px;font-size:10px;");
                    pathIn.value = a.path || "";
                    pathIn.oninput = () => { a.path = pathIn.value.trim(); markDirty(); };
                    pathIn.onchange = () => { a.path = pathIn.value.trim(); markDirty(); renderRefsPane(); renderRefsSide(); };
                    pathRow.append(pathIn, attachFile(pathIn, "audio/*", () => {
                        a.path = pathIn.value.trim(); markDirty(); renderRefsPane(); renderRefsSide();
                    }));
                    info.append(top, pathRow);
                    const acts = mkEl("div", "display:flex;gap:3px;align-items:center;flex-shrink:0;");
                    const up = smallBtn("↑", "Move audio reference earlier (renumbers tags)");
                    const down = smallBtn("↓", "Move audio reference later (renumbers tags)");
                    const del = smallBtn("✕", "Remove this prompt audio reference");
                    up.disabled = i === 0; down.disabled = i === draftAudios.length - 1;
                    up.onclick = () => { if (i <= 0) return; [draftAudios[i - 1], draftAudios[i]] = [draftAudios[i], draftAudios[i - 1]]; markDirty(); renderRefsPane(); renderRefsSide(); };
                    down.onclick = () => { if (i >= draftAudios.length - 1) return; [draftAudios[i + 1], draftAudios[i]] = [draftAudios[i], draftAudios[i + 1]]; markDirty(); renderRefsPane(); renderRefsSide(); };
                    del.onclick = () => { draftAudios.splice(i, 1); markDirty(); renderRefsPane(); renderRefsSide(); };
                    acts.append(up, down, del);
                    row.append(info, acts);
                    refsPaneEl.append(row);
                });
            } else {
                refsPaneEl.append(mkEl("div", "padding:8px;border:1px dashed #33404f;border-radius:5px;color:#7d8796;font-size:11px;", "No prompt audio references yet."));
            }
            const addAudRow = mkEl("div", "display:flex;gap:6px;align-items:center;flex-wrap:wrap;");
            const addAudBtn = mkBtn("+ Add audio track…", "Upload prompt audio references (max 3)");
            addAudBtn.style.cssText += "font-size:11px;padding:3px 8px;";
            const audFileIn = mkEl("input"); audFileIn.type = "file"; audFileIn.accept = "audio/*"; audFileIn.multiple = true; audFileIn.style.display = "none";
            addAudBtn.onclick = () => { if (draftAudios.length >= 3) { alert("H3 supports at most 3 prompt audio references per clip."); return; } audFileIn.click(); };
            audFileIn.onchange = async () => {
                const files = Array.from(audFileIn.files || []);
                let failed = "";
                for (const f of files) {
                    if (draftAudios.length >= 3) { failed = "Only the first 3 prompt audio references are kept."; break; }
                    try {
                        const path = await uploadFile(f);
                        if (path) { draftAudios.push({ id: uid("ca"), label: baseNameNoExt(f.name) || "Audio", path }); markDirty(); }
                    } catch (e) { failed = String(e.message || e); }
                }
                audFileIn.value = "";
                renderRefsPane(); renderRefsSide(); updatePreview();
                if (failed) alert(failed);
            };
            const audPathIn = mkInput("text", "or paste audio path", "flex:1;min-width:130px;");
            const audPathBtn = mkBtn("Add audio", "Add a prompt audio reference by path");
            audPathBtn.style.cssText += "font-size:11px;padding:3px 8px;";
            audPathBtn.onclick = () => {
                const path = audPathIn.value.trim();
                if (!path) return;
                if (draftAudios.length >= 3) { alert("H3 supports at most 3 prompt audio references per clip."); return; }
                draftAudios.push({ id: uid("ca"), label: baseNameNoExt(path) || "Audio", path });
                markDirty(); renderRefsPane(); renderRefsSide(); updatePreview();
            };
            audPathIn.onkeydown = (e) => { e.stopPropagation(); if (e.key === "Enter") { e.preventDefault(); audPathBtn.click(); } };
            addAudRow.append(addAudBtn, audFileIn, audPathIn, audPathBtn);
            refsPaneEl.append(addAudRow);

            // ----- RefMods attached to this clip
            const h2 = mkEl("div", "display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-top:3px;");
            h2.append(mkEl("div", "color:#9fc3ea;font-weight:bold;font-size:12px;", "REFMODS"));
            h2.append(mkEl("span", "color:#6f7c8e;font-size:10px;", "Real RefMod files from models/refmods encoded for this clip."));
            refsPaneEl.append(h2);
            refsPaneEl.append(mkEl("div", "color:#8794a6;font-size:11px;line-height:1.45;",
                "Visual RefMods are cited as <Video N> or <Picture N> after the clip pictures; voice RefMods as <Audio N>. Weight up to 1 sets strength; above 1 adds copies. Requires ComfyUI-Fantastic-MiniMaxH3-PromptBuilder (RefMod Text Encode)."));
            const modTags = refmodTagsFor(pmTags.counts.pictures, draftRefmods, pmTags.counts.videos, pmTags.counts.audios);
            if (draftRefmods.length) {
                draftRefmods.forEach((m, i) => {
                    const tag = modTags[i];
                    const kind = refmodKind(m);
                    const found = lookupRefmod(m.file);
                    const previewUrl = found?.card?.preview_url || null;
                    const kindColor = kind === "audio" ? "#b48ce8" : (kind === "image" ? "#e0a94c" : "#4cc3e0");
                    const row = mkEl("div", "display:flex;gap:7px;align-items:center;padding:5px;border:1px solid #2a3442;border-radius:5px;background:#1a2029;");
                    row.append(thumbBox(previewUrl, kind === "audio" ? "AUD" : (kind === "image" ? "PIC" : "VID"), kindColor));
                    const info = mkEl("div", "flex:1;min-width:0;display:flex;flex-direction:column;gap:2px;");
                    const top = mkEl("div", "display:flex;gap:6px;align-items:center;min-width:0;flex-wrap:wrap;");
                    const tagBtn = smallBtn(tag || "—", tag ? ("Insert " + tag + " into the prompt") : "Weight 0 disables this RefMod");
                    tagBtn.disabled = !tag;
                    tagBtn.style.cssText += "font-family:monospace;color:#9fd3ff;";
                    tagBtn.onclick = () => { if (tag) insertIntoPrompt(tag); };
                    top.append(tagBtn, mkEl("b", "color:#e8eaee;font-size:11px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;", m.label || m.file));
                    const metaBits = [kind, m.concept || "generic"];
                    if (m.subject) metaBits.push("subject: " + m.subject);
                    const desc = found?.card?.desc || "";
                    info.append(top);
                    info.append(mkEl("div", "color:#8794a6;font-size:10px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;",
                        metaBits.join(" · ") + (desc ? " · " + desc : "")));
                    info.append(mkEl("div", "color:#5f6b7c;font-size:10px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;", m.file));
                    const acts = mkEl("div", "display:flex;gap:4px;align-items:center;flex-shrink:0;");
                    const wIn = mkInput("number", "×", "width:58px;");
                    wIn.min = "0"; wIn.max = "10"; wIn.step = "0.1"; wIn.value = String(m.weight);
                    wIn.title = "RefMod weight (0 = off, 1 = full strength, >1 adds copies)";
                    wIn.oninput = () => {
                        const wn = Number(wIn.value);
                        if (!Number.isFinite(wn)) return;
                        m.weight = clamp(wn, 0, 10);
                        markDirty(); renderRefsSide();
                    };
                    wIn.onchange = () => {
                        const wn = Number(wIn.value);
                        m.weight = Number.isFinite(wn) ? clamp(wn, 0, 10) : 1.0;
                        markDirty(); renderRefsPane(); renderRefsSide(); updatePreview();
                    };
                    wIn.onkeydown = (e) => { e.stopPropagation(); if (e.key === "Enter") { e.preventDefault(); wIn.blur(); } };
                    const del = smallBtn("✕", "Remove this RefMod from the clip");
                    del.onclick = () => { draftRefmods.splice(i, 1); markDirty(); renderRefsPane(); renderRefsSide(); updatePreview(); };
                    acts.append(wIn, del);
                    row.append(info, acts);
                    refsPaneEl.append(row);
                });
            } else {
                refsPaneEl.append(mkEl("div", "padding:8px;border:1px dashed #33404f;border-radius:5px;color:#7d8796;font-size:11px;",
                    "No RefMods attached to this clip yet."));
            }
            // ----- RefMod library picker
            const libRow = mkEl("div", "display:flex;gap:6px;align-items:center;flex-wrap:wrap;");
            const btnLib = mkBtn(refLibraryOpen ? "Hide RefMod library" : "Browse RefMod library…", "Pick RefMods from models/refmods");
            btnLib.style.cssText += "font-size:11px;padding:3px 8px;";
            btnLib.onclick = () => { refLibraryOpen = !refLibraryOpen; renderRefsPane(); if (refLibraryOpen) ensureLibrary(); };
            const btnReload = mkBtn("↻ Rescan", "Rescan models/refmods");
            btnReload.style.cssText += "font-size:11px;padding:3px 8px;";
            btnReload.onclick = () => { refLibrary = null; ensureLibrary(true); renderRefsPane(); };
            libRow.append(btnLib, btnReload);
            if (refLibrary?.loading) libRow.append(mkEl("span", "color:#8794a6;font-size:11px;", "Loading RefMod library…"));
            if (refLibrary?.error) libRow.append(mkEl("span", "color:#f0c674;font-size:11px;", refLibrary.error));
            else if (refLibrary && refLibrary.installed === false && !refLibrary.loading) {
                libRow.append(mkEl("span", "color:#f0c674;font-size:11px;", "RefMod library unavailable"));
            }
            refsPaneEl.append(libRow);
            if (refLibraryOpen) {
                if (!refLibrary) ensureLibrary();
                if (refLibrary && Array.isArray(refLibrary.items)) {
                    if (!refLibrary.items.length) {
                        refsPaneEl.append(mkEl("div", "padding:8px;border:1px dashed #33404f;border-radius:5px;color:#7d8796;font-size:11px;",
                            "No RefMods found under models/refmods. Create or copy .safetensors RefMods there, then press Rescan."));
                    } else {
                        const searchIn = mkInput("text", "Search RefMods by name, folder, concept…", "width:100%;");
                        searchIn.value = libQuery;
                        const libListEl = mkEl("div", "display:flex;flex-direction:column;gap:5px;max-height:360px;overflow:auto;padding-right:2px;");
                        searchIn.oninput = () => { libQuery = searchIn.value; renderLibraryItems(libListEl); };
                        libListEl._search = true;
                        refsPaneEl.append(searchIn, libListEl);
                        renderLibraryItems(libListEl);
                    }
                }
            }
        }
        function renderLibraryItems(container) {
            container.innerHTML = "";
            const items = (refLibrary && Array.isArray(refLibrary.items)) ? refLibrary.items : [];
            const q = libQuery.trim().toLowerCase();
            const hits = items.filter((c) => {
                if (!q) return true;
                return [c.label, c.name, c.folder, c.concept, c.desc, c.subject_name].some((v) => String(v || "").toLowerCase().includes(q));
            });
            if (!hits.length) {
                container.append(mkEl("div", "padding:8px;color:#7d8796;font-size:11px;", "No RefMods match “" + libQuery + "”."));
                return;
            }
            hits.slice(0, 80).forEach((c) => {
                const missing = (c.channels || []).filter((ch) => !draftRefmods.some((m) => m.file === ch.file));
                const row = mkEl("div", "display:flex;gap:7px;align-items:center;padding:5px;border:1px solid #2a3442;border-radius:5px;background:#141a22;");
                const firstKind = c.channels?.[0]?.kind || "video";
                row.append(thumbBox(c.preview_url, firstKind === "audio" ? "AUD" : "VIS", "#8fb8e8"));
                const info = mkEl("div", "flex:1;min-width:0;display:flex;flex-direction:column;gap:2px;");
                const label = (c.folder ? c.folder + "/" : "") + (c.label || c.name);
                info.append(mkEl("div", "font-weight:bold;color:#e8eaee;font-size:11px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;", label));
                const bits = [];
                if (c.concept) bits.push(c.concept);
                for (const ch of c.channels || []) {
                    const kb = ch.tokens ? (" " + Math.round(Number(ch.tokens) / 100) / 10 + "k tok") : "";
                    const sec = ch.seconds ? (" " + ch.seconds + "s") : "";
                    bits.push(ch.kind + kb + sec);
                }
                if (c.paired) bits.push("look + voice");
                info.append(mkEl("div", "color:#8b98aa;font-size:10px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;", bits.join(" · ")));
                if (c.desc) info.append(mkEl("div", "color:#6f7c8e;font-size:10px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;", c.desc));
                const add = mkBtn(missing.length ? (missing.length === (c.channels || []).length ? "Add" : "Add remaining") : "Added",
                    "Attach this RefMod to the clip");
                add.style.cssText += "font-size:11px;padding:3px 8px;flex-shrink:0;" + (missing.length ? "" : "opacity:0.55;cursor:default;");
                add.disabled = !missing.length;
                add.onclick = () => {
                    if (!missing.length) return;
                    for (const ch of missing) {
                        draftRefmods.push({
                            id: uid("rm"), file: ch.file, label: c.label || baseNameNoExt(ch.file) || "RefMod",
                            kind: ["image", "video", "audio"].includes(ch.kind) ? ch.kind : "video",
                            concept: c.concept || "", subject: c.subject_name || "", weight: 1.0,
                        });
                    }
                    markDirty(); renderRefsPane(); renderRefsSide(); updatePreview();
                };
                row.append(info, add);
                container.append(row);
            });
            if (hits.length > 80) {
                container.append(mkEl("div", "color:#6f7c8e;font-size:10px;", `Showing first 80 of ${hits.length} RefMods — refine the search.`));
            }
        }
        function adaptForeignLibrary(d) {
            // The Fantastic pack's own /minimax_h3/refmods route has the same
            // scan data without our channel/preview wrapper. Used as fallback
            // until this backend is restarted with /h3studio/timeline/refmods.
            const items = [];
            for (const it of (d && Array.isArray(d.items) ? d.items : [])) {
                const channels = [];
                for (const key of ["visual", "audio"]) {
                    const ch = it && it[key];
                    if (!ch || !ch.file) continue;
                    const kind = ch.kind === "audio" ? "audio" : (ch.kind === "image" ? "image" : (key === "audio" ? "audio" : "video"));
                    channels.push(Object.assign({}, ch, { kind }));
                }
                if (!channels.length) continue;
                const previewUrl = it.preview
                    ? "/minimax_h3/refmods/preview?name=" + encodeURIComponent(String(it.preview).replace(/\\/g, "/"))
                    : null;
                items.push({
                    name: String(it.name || channels[0].file),
                    label: String(it.label || String(it.name || channels[0].file).split("/").pop()),
                    folder: String(it.folder || ""),
                    desc: String(it.desc || ""),
                    concept: String(it.concept || "generic"),
                    subject_name: String(it.subject_name || ""),
                    appearance: String(it.appearance || ""),
                    voice_description: String(it.voice_description || ""),
                    retained_attributes: String(it.retained_attributes || ""),
                    paired: !!it.paired, preview: it.preview || null,
                    preview_url: previewUrl, channels,
                });
            }
            items.sort((a, b) => (a.folder || "").toLowerCase().localeCompare((b.folder || "").toLowerCase()) ||
                (a.label || "").toLowerCase().localeCompare((b.label || "").toLowerCase()));
            return { installed: true, roots: Array.isArray(d.roots) ? d.roots : [], items };
        }
        async function ensureLibrary(force = false) {
            if (!force && (refLibrary?.loading || (refLibrary && (refLibrary.items?.length || refLibrary.error)))) return;
            refLibrary = { loading: true, installed: true, items: [], error: "" };
            if (pane === "refs" && document.body.contains(modal)) renderRefsPane();
            async function getJson(url) {
                const p = (api && api.fetchApi) ? api.fetchApi(url) : fetch(url);
                const res = await p;
                if (!res || !res.ok) throw new Error("HTTP " + (res ? res.status : "network"));
                return res.json();
            }
            try {
                let d = null;
                try {
                    d = await getJson("/h3studio/timeline/refmods?t=" + Date.now());
                } catch (ownErr) {
                    try {
                        const alt = await getJson("/minimax_h3/refmods?t=" + Date.now());
                        if (alt && Array.isArray(alt.items)) d = adaptForeignLibrary(alt);
                        else throw ownErr;
                    } catch (altErr) {
                        if (altErr && altErr.message) ownErr = altErr;
                        throw ownErr;
                    }
                }
                refLibrary = {
                    loading: false,
                    installed: !!d.installed,
                    items: Array.isArray(d.items) ? d.items : [],
                    error: d.error || (d.installed ? "" : "RefMod library unavailable"),
                };
            } catch (e) {
                refLibrary = { loading: false, installed: false, items: [],
                    error: "RefMod library unavailable: " + (e.message || e) };
            }
            if (!document.body.contains(modal)) return;
            if (pane === "refs") renderRefsPane();
            renderRefsSide();
            updatePreview();
        }
        function applyPane(focus = true) {
            promptFieldsEl.style.display = pane === "prompt" ? "flex" : "none";
            refsPaneEl.style.display = pane === "refs" ? "flex" : "none";
            btnRefs.textContent = `Media & RefMods (${draftRefs.length + draftVideos.length + draftAudios.length + draftRefmods.length})`;
            btnRefs.style.background = pane === "refs" ? "#2f4a63" : "";
            btnRefs.style.borderColor = pane === "refs" ? "#5aa9e6" : "";
            btnMode.style.display = (pane === "prompt" && !isTalkingHeads) ? "" : "none";
            btnClear.style.display = pane === "prompt" ? "" : "none";
            if (pane === "refs") {
                renderRefsPane();
            } else if (focus) {
                requestAnimationFrame(focusArea);
            }
        }

        // ---- cards + side rail -------------------------------------------
        function card({ title, subtitle, thumbPath, thumbSrc, color, tag, clickable, onInsert }) {
            const c = mkEl("div",
                "display:flex;gap:7px;align-items:center;padding:5px;border-radius:5px;border:1px solid #2a3442;background:" +
                (clickable ? "#1a2029" : "#161b22") + ";cursor:" + (clickable ? "pointer" : "default") + ";");
            if (clickable) c.title = "Click to insert " + (tag || title);
            const src = thumbSrc || (thumbPath ? mediaSrc(thumbPath) : "");
            c.append(thumbBox(src, color ? "●" : "◇", color || "#8fb8e8"));
            const info = mkEl("div", "min-width:0;display:flex;flex-direction:column;gap:2px;flex:1;");
            info.append(mkEl("div", "font-weight:bold;color:#e8eaee;font-size:11px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;", title));
            info.append(mkEl("div", "color:#8794a6;font-size:10px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;", subtitle || ""));
            if (tag) info.append(mkEl("span", "color:#9fd3ff;font-family:monospace;font-size:10px;", tag));
            c.append(info);
            if (clickable) c.onclick = () => { if (onInsert) onInsert(); else insertIntoPrompt(tag || title); };
            return c;
        }
        function buildStaticSide() {
            mediaEl.innerHTML = "";
            speakersEl.innerHTML = "";
            tagEl.innerHTML = "";
            const sideTracks = (isTalkingHeads && talkingDraft) ? talkingDraft.ic_audio_tracks : state.ic_audio_tracks;
            const sideSpeakers = (isTalkingHeads && talkingDraft) ? talkingDraft.speakers : state.speakers;
            mediaEl.append(mkEl("div", "color:#9fc3ea;font-weight:bold;font-size:11px;", "IC ANCHORS (aligned guides — not prompt refs)"));
            const videoActive = state.ic_video.filter((c) => c.start < clip.end && (c.end == null || c.end > clip.start));
            if (videoActive.length) {
                for (const c of videoActive.slice(0, 4)) {
                    mediaEl.append(card({
                        title: "IC Video_0 · " + (c.kind === "image" ? "static image (infinite)" : "control video"),
                        subtitle: `${c.label || c.source || "anchor"} · ${c.start}..${c.end == null ? "∞" : c.end}f · aligned guide, no text tag`,
                        color: "#7eb0ef", clickable: false,
                    }));
                }
            } else mediaEl.append(mkEl("div", "color:#637082;font-size:10px;", "No IC Video under this prompt block."));
            const audioActive = sideTracks.reduce((n, tr) => n + tr.clips.filter((c) => c.start < clip.end && c.end > clip.start).length, 0);
            const voiceCount = sideSpeakers.filter((s) => s.voice).length;
            if (audioActive || voiceCount) {
                mediaEl.append(card({
                    title: "IC Audio_0 · mixed anchor",
                    subtitle: `${audioActive} active IC Audio clip(s) + ${voiceCount} speaker voice(s) are mixed per window`,
                    color: "#69b79c", clickable: false,
                }));
            } else mediaEl.append(mkEl("div", "color:#637082;font-size:10px;", "No IC Audio under this prompt block."));

            if (sideSpeakers.length) {
                speakersEl.append(mkEl("div", "color:#9fc3ea;font-weight:bold;font-size:11px;margin-top:2px;",
                    isTalkingHeads ? "CAST SPEAKERS (click to insert into prompt)" : "SPEAKERS (click to insert ID)"));
                for (let i = 0; i < sideSpeakers.length; i++) {
                    const sp = sideSpeakers[i];
                    const row = mkEl("div", "display:flex;gap:4px;flex-wrap:wrap;align-items:center;");
                    const b = mkBtn(`(S${i}) ${sp.name}`, `Insert (S${i}) ${sp.name}: at the caret`);
                    b.style.cssText += "font-size:10px;padding:1px 6px;color:" + sp.color + ";";
                    b.onclick = () => insertIntoPrompt(`(S${i}) ${sp.name}: `);
                    row.append(b);
                    if (isTalkingHeads) {
                        const cardB = mkBtn("cast line", "Insert this speaker's appearance/description into subject_definitions");
                        cardB.style.cssText += "font-size:10px;padding:1px 6px;";
                        cardB.onclick = () => {
                            const desc = (sp.description || "").trim() ||
                                ("the on-camera speaker, consistent appearance in the static frame");
                            insertIntoSection("subject_definitions", `(S${i}) ${sp.name}: ${desc}.`);
                        };
                        row.append(cardB);
                        const dlgB = mkBtn("dialogue", "Insert a lip-synced dialogue block for this speaker");
                        dlgB.style.cssText += "font-size:10px;padding:1px 6px;";
                        dlgB.onclick = () => insertIntoSection("detailed_description",
                            `(S${i}) ${sp.name} says: <d></d>`, "");
                        row.append(dlgB);
                    }
                    speakersEl.append(row);
                }
            }

            tagEl.append(mkEl("div", "color:#9fc3ea;font-weight:bold;font-size:11px;margin-top:2px;", "DELIVERY TAGS (insert at caret)"));
            for (const g of DELIVERY_TAG_GROUPS) {
                tagEl.append(mkEl("div", "color:#8b98aa;font-size:10px;margin-top:2px;", g.group));
                const wrap = mkEl("div", "display:flex;gap:4px;flex-wrap:wrap;");
                for (const [tag, what, wrapSel, closeOverride, labelOverride] of g.tags) {
                    const label = labelOverride ||
                        (String(tag).replace(/^<|>$/g, "").replace(/\[Russian\]\s*$/, "").trim() || tag);
                    const b = mkBtn(label, what);
                    b.style.cssText += "font-size:10px;padding:1px 5px;font-family:monospace;";
                    const isWrap = wrapSel === true;
                    const close = closeOverride || (isWrap ? "</" + tag.slice(1) : "");
                    b.onclick = () => insertIntoPrompt(tag, close);
                    wrap.append(b);
                }
                tagEl.append(wrap);
            }
        }
        function renderRefsSide() {
            refsSideEl.innerHTML = "";
            const s = refSummary();
            const m = s.mediaTags;
            if (s.own) {
                refsSideEl.append(mkEl("div", "color:#9fc3ea;font-weight:bold;font-size:11px;", "PROMPT MEDIA (this clip · click to insert)"));
                draftRefs.slice(0, MAX_REFS).forEach((r, i) => {
                    refsSideEl.append(card({
                        title: `<Picture ${i + 1}> · ${r.label}`, subtitle: (r.path || "").split(/[\\/]/).pop(),
                        thumbPath: r.path, color: "#e0a94c", tag: `<Picture ${i + 1}>`,
                        clickable: true, onInsert: () => insertIntoPrompt(`<Picture ${i + 1}>`),
                    }));
                });
                draftVideos.forEach((v, i) => {
                    const tag = m.videos[i] || `<Video ${i + 1}>`;
                    refsSideEl.append(card({
                        title: `${tag} · ${v.label}`, subtitle: (v.path || "").split(/[\\/]/).pop() + (v.audio ? " + soundtrack" : ""),
                        color: "#4cc3e0", tag: tag + (m.videoAudios[i] ? " " + m.videoAudios[i] : ""),
                        clickable: true, onInsert: () => insertIntoPrompt(tag),
                    }));
                });
                draftAudios.forEach((a, i) => {
                    const tag = m.audios[i] || `<Audio ${i + 1}>`;
                    refsSideEl.append(card({
                        title: `${tag} · ${a.label}`, subtitle: (a.path || "").split(/[\\/]/).pop(),
                        color: "#b48ce8", tag, clickable: true, onInsert: () => insertIntoPrompt(tag),
                    }));
                });
                if (!draftRefs.length && !draftVideos.length && !draftAudios.length) {
                    refsSideEl.append(mkEl("div", "color:#637082;font-size:10px;", "No prompt pictures/videos/audio refs (RefMods only)."));
                }
                if (draftRefmods.length) {
                    refsSideEl.append(mkEl("div", "color:#9fc3ea;font-weight:bold;font-size:11px;margin-top:3px;", "REFMODS (this clip · click to insert)"));
                    const kindColor = { image: "#e0a94c", video: "#4cc3e0", audio: "#b48ce8" };
                    draftRefmods.forEach((rm, i) => {
                        const tag = s.tags[i];
                        const k = refmodKind(rm);
                        const found = lookupRefmod(rm.file);
                        const previewUrl = found?.card?.preview_url || null;
                        refsSideEl.append(card({
                            title: `${tag || "off"} · ${rm.label}`, thumbSrc: previewUrl,
                            subtitle: `${k} · ${rm.concept || "generic"}${rm.subject ? " · " + rm.subject : ""}${Number(rm.weight) !== 1 ? " · ×" + rm.weight : ""}`,
                            color: kindColor[k] || "#8fb8e8", tag: tag || "",
                            clickable: !!tag, onInsert: () => insertIntoPrompt(tag),
                        }));
                    });
                }
            } else {
                refsSideEl.append(mkEl("div", "color:#9fc3ea;font-weight:bold;font-size:11px;", "PICTURES (timeline fallback · click to insert)"));
                const glob = s.fallback.slice(0, MAX_REFS);
                if (glob.length) {
                    glob.forEach((r, i) => {
                        refsSideEl.append(card({
                            title: `<Picture ${i + 1}> · ${r.label}`, subtitle: r.sub,
                            thumbPath: r.path, color: r.color, tag: `<Picture ${i + 1}>`,
                            clickable: true, onInsert: () => insertIntoPrompt(`<Picture ${i + 1}>`),
                        }));
                    });
                } else {
                    refsSideEl.append(mkEl("div", "color:#637082;font-size:10px;line-height:1.4;",
                        "No prompt media and no shared scene/speaker/shared pictures. Add prompt media in Media & RefMods or shared assets in Timeline settings."));
                }
                refsSideEl.append(mkEl("div", "color:#6f7c8e;font-size:10px;line-height:1.4;",
                    "This clip has no own prompt media/RefMods, so shared timeline scene / speaker crops / shared pictures are used as fallback."));
            }
        }

        // ---- live preview, stats, issues ---------------------------------
        function renderHighlighted(text) {
            previewEl.textContent = "";
            if (!text) {
                previewEl.append(mkEl("span", "color:#5f6b7c;font-style:italic;", "(empty prompt — the node will auto-build one from the global prompt and active speakers/voices)"));
                return;
            }
            let last = 0, m;
            TAG_SPLIT_RE.lastIndex = 0;
            while ((m = TAG_SPLIT_RE.exec(text))) {
                if (m.index > last) previewEl.append(document.createTextNode(text.slice(last, m.index)));
                let kind = "tag";
                if (m[1]) kind = "section";
                else if (m[2]) kind = "dialogue";
                else if (m[3]) kind = /^<\/(Picture|Video|Audio|Subject)/.test(m[3]) ? "tag" : (m[3].match(/<(\w+)/) || [])[1].toLowerCase();
                else if (m[4]) kind = "speaker";
                else if (m[5]) kind = "shot";
                else if (m[6]) kind = "tag";
                else if (m[7]) kind = "dialogue";
                const sp = document.createElement("span");
                sp.style.cssText = TAG_STYLE[kind] || TAG_STYLE.tag;
                sp.textContent = m[0];
                previewEl.append(sp);
                last = m.index + m[0].length;
                if (m[0].length === 0) TAG_SPLIT_RE.lastIndex++;
            }
            if (last < text.length) previewEl.append(document.createTextNode(text.slice(last)));
        }
        function updatePreview() {
            if (!document.body.contains(modal)) return;
            const text = currentText();
            renderHighlighted(text);
            const words = text.trim() ? text.trim().split(/\s+/).length : 0;
            const sections = mode === "sections"
                ? SECTION_KEYS.filter((k) => !off[k] && String(vals[k] || "").trim()).length
                : new Set((text.match(/^[a-z_]+:/gm) || [])).size;
            const s = refSummary();
            statsEl.textContent = `${words} words · ${text.length} chars · ${sections} section(s) · ${s.picsAvailable} pic · ${s.videoCount} vid · ${s.audioCount} aud · ${s.active} RefMod · clip ${((clip.end - clip.start) / FPS).toFixed(2)}s`;
            issuesEl.innerHTML = "";
            const addIssue = (kind, msg) => {
                const colors = { warn: ["#3a2c18", "#f0c674"], info: ["#1b2836", "#9fc3ea"], ok: ["#173325", "#7fd6a6"] };
                const [bg, col] = colors[kind] || colors.info;
                issuesEl.append(mkEl("div", `padding:4px 6px;border-radius:4px;background:${bg};color:${col};`, msg));
            };
            if (isTalkingHeads) {
                if (!text.trim()) {
                    addIssue("info", "Empty prompt: the node auto-builds the prompt from the global prompt and the active speakers / voices.");
                } else {
                    if (words < 8) addIssue("info", "Short Talking Heads prompt: describe the action, lip-sync and dialogue for this segment.");
                    const opens = (text.match(/<d>/g) || []).length, closes = (text.match(/<\/d>/g) || []).length;
                    if (opens !== closes) addIssue("warn", "Unbalanced <d>...</d> dialogue tags.");
                }
            } else if (!text.trim()) {
                addIssue("info", "Empty prompt: the node auto-builds the prompt from the global prompt and the speakers active in this window.");
            } else {
                if (mode === "sections") {
                    if (!String(vals.summary || "").trim()) addIssue("warn", "summary is empty — add a one-paragraph summary of the target clip.");
                    if (!String(vals.detailed_description || "").trim()) addIssue("warn", "detailed_description is empty — H3 expects shot-by-shot action, camera and lighting.");
                    else if (words < 40) addIssue("info", `detailed_description is short (${words} words total). H3 prompts usually describe the shot in detail.`);
                } else {
                    if (!/detailed_description\s*:/i.test(text)) addIssue("warn", "No detailed_description: label found. Raw text is sent verbatim to the model.");
                    else if (!/summary\s*:/i.test(text)) addIssue("warn", "No summary: label found.");
                }
                const maxTag = (label) => [...text.matchAll(new RegExp("<" + label + " (\\d+)>", "g"))].reduce((m, x) => Math.max(m, Number(x[1])), 0);
                const usedPic = maxTag("Picture"), usedVid = maxTag("Video"), usedAud = maxTag("Audio");
                if (usedPic > s.maxPic) {
                    addIssue("warn", `<Picture ${usedPic}> is used but only ${s.maxPic} picture ref(s) are available on this clip` +
                        (s.own ? " (clip refs)." : " (timeline fallback)."));
                }
                if (usedVid > s.maxVideo) {
                    addIssue("warn", `<Video ${usedVid}> is used but this clip has only ${s.maxVideo} video reference(s) (prompt videos + video RefMods).`);
                }
                if (usedAud > s.maxAudio) {
                    addIssue("warn", `<Audio ${usedAud}> is used but this clip has only ${s.maxAudio} audio reference(s) (prompt audio tracks + video soundtracks + voice RefMods).`);
                }
                if (s.own && (s.picsAvailable || s.videoCount || s.audioCount || s.active) && !/<(Picture|Video|Audio) \d+>/.test(text)) {
                    addIssue("info", `Prompt media: ${s.picsAvailable} picture(s), ${s.videoCount} video(s), ${s.audioCount} audio ref(s), ${s.active} active RefMod(s). Insert their tags where the prompt should cite them (optional).`);
                }
                const opens = (text.match(/<d>/g) || []).length, closes = (text.match(/<\/d>/g) || []).length;
                if (opens !== closes) addIssue("warn", "Unbalanced <d>…</d> dialogue tags.");
                if (!/<d>/.test(text) && /\bDialogue\s*:/i.test(text)) addIssue("info", "Dialogue found without a <d>…</d> wrapper — wrap spoken lines in <d>…</d>.");
            }
        }

        // ---- unsaved changes guard ---------------------------------------
        let dialogEl = null;
        function closeDialog() {
            if (dialogEl) { dialogEl.remove(); dialogEl = null; }
            dialogOpen = false;
        }
        function showUnsavedDialog() {
            if (dialogOpen) return;
            dialogOpen = true;
            dialogEl = mkEl("div", "position:absolute;inset:0;background:rgba(8,10,14,0.72);display:flex;align-items:center;justify-content:center;z-index:20;");
            const cardEl = mkEl("div", "width:min(430px,90%);background:#1b212a;border:1px solid #3b4656;border-radius:8px;padding:16px 18px;display:flex;flex-direction:column;gap:10px;box-shadow:0 14px 40px rgba(0,0,0,0.55);");
            cardEl.append(mkEl("div", "font-weight:bold;font-size:14px;color:#f2f5fa;", "Unsaved prompt changes"));
            cardEl.append(mkEl("div", "color:#a9b4c4;font-size:12px;line-height:1.45;", "Save your edits to this clip before closing the editor?"));
            const row = mkEl("div", "display:flex;gap:7px;justify-content:flex-end;flex-wrap:wrap;");
            const bStay = mkBtn("Cancel", "Keep editing");
            const bDiscard = mkBtn("Discard changes", "Close without saving");
            const bSave = mkBtn("Save prompt", "Save changes and close");
            bSave.style.cssText += "background:#245846;border-color:#3fa886;font-weight:bold;";
            bStay.onclick = closeDialog;
            bDiscard.onclick = () => { closeDialog(); closeModal(); };
            bSave.onclick = () => { closeDialog(); doSave(); };
            row.append(bStay, bDiscard, bSave);
            cardEl.append(row);
            dialogEl.append(cardEl);
            box.append(dialogEl);
            setTimeout(() => { try { bStay.focus(); } catch (e) {} }, 0);
        }
        function requestClose() {
            if (dirty) showUnsavedDialog();
            else closeModal();
        }
        function doSave() {
            if (isTalkingHeads && talkingDraft) {
                state.global_prompt = String(talkingDraft.global_prompt || "");
                state.scene = cleanPath(talkingDraft.scene || "");
                state.ic_audio_tracks = JSON.parse(JSON.stringify(talkingDraft.ic_audio_tracks || []));
                state.speakers = JSON.parse(JSON.stringify(talkingDraft.speakers || []));
                state.refs = JSON.parse(JSON.stringify(talkingDraft.refs || []));
                try { rebuildSpeakers(); loadScene(); } catch (e) { /* ignore */ }
            }
            clip.prompt = currentText();
            clip.prompt_view = mode;
            clip.refs = draftRefs.map((r) => ({ id: r.id, label: r.label, path: r.path }));
            clip.videos = draftVideos.map((v) => {
                const secRaw = Number(v.seconds ?? 8);
                const sec = Number.isFinite(secRaw) ? clamp(secRaw, 0.2, 15) : 8;
                const msRaw = Number(v.max_short ?? 384);
                const ms = Number.isFinite(msRaw) ? clamp(Math.round(msRaw), 0, 4096) : 384;
                return { id: v.id, label: v.label, path: v.path, audio: v.audio || "", seconds: sec, max_short: ms };
            });
            clip.audios = draftAudios.map((a) => ({ id: a.id, label: a.label, path: a.path }));
            clip.refmods = draftRefmods.map((m) => ({
                id: m.id, file: m.file, label: m.label, kind: refmodKind(m),
                concept: m.concept || "", subject: m.subject || "", weight: Number(m.weight),
            }));
            dirty = false;
            closeModal();
            commit(true);
        }

        // ---- mode toggle / clear / copy ----------------------------------
        function toggleMode() {
            if (isTalkingHeads) return;
            if (mode === "sections") {
                if (sectionsDirty) rawValue = composePromptSections(vals, off);
                mode = "raw";
                btnMode.textContent = "Sections";
                btnMode.title = "Switch back to structured H3 sections";
            } else {
                const p = parsePromptSections(rawValue);
                for (const k of SECTION_KEYS) { vals[k] = p.structured ? (p.vals[k] || "") : ""; off[k] = false; }
                if (!p.structured && rawValue.trim()) vals.detailed_description = rawValue;
                unstructuredRaw = !!(rawValue.trim() && !p.structured);
                sectionsDirty = false;
                mode = "sections";
                btnMode.textContent = "Raw text";
                btnMode.title = "Switch to raw prompt text";
            }
            if (pane !== "prompt") { pane = "prompt"; applyPane(false); }
            renderPromptFields(true);
            updatePreview();
        }
        btnRefs.onclick = () => { pane = pane === "refs" ? "prompt" : "refs"; applyPane(); };
        btnClear.onclick = () => {
            if (clearTimer) {
                clearTimeout(clearTimer); clearTimer = null;
                btnClear.textContent = "Clear prompt";
                for (const k of SECTION_KEYS) { vals[k] = ""; off[k] = false; }
                rawValue = "";
                sectionsDirty = false;
                unstructuredRaw = false;
                renderPromptFields(true);
                markDirty();
                return;
            }
            btnClear.textContent = "Confirm clear";
            clearTimer = setTimeout(() => { clearTimer = null; if (btnClear.isConnected) btnClear.textContent = "Clear prompt"; }, 2600);
        };
        async function copyPrompt() {
            const text = currentText();
            let ok = false;
            try {
                if (navigator.clipboard?.writeText) { await navigator.clipboard.writeText(text); ok = true; }
            } catch (e) { ok = false; }
            if (!ok) {
                try {
                    const ta = document.createElement("textarea");
                    ta.value = text; ta.style.cssText = "position:fixed;left:-9999px;top:0;";
                    document.body.append(ta); ta.select();
                    ok = document.execCommand("copy");
                    ta.remove();
                } catch (e) { ok = false; }
            }
            if (!ok) {
                // Select the preview so the user can copy manually with Ctrl+C.
                try {
                    const range = document.createRange();
                    range.selectNodeContents(previewEl);
                    const sel = window.getSelection();
                    sel.removeAllRanges(); sel.addRange(range);
                } catch (e) { /* ignore */ }
            }
            const old = "Copy prompt";
            btnCopy.textContent = ok ? "Copied ✓" : "Select preview → Ctrl+C";
            btnCopy.title = ok ? "Prompt copied to clipboard" : "Clipboard unavailable — preview text is selected, press Ctrl+C to copy";
            setTimeout(() => { if (btnCopy.isConnected) { btnCopy.textContent = old; btnCopy.title = "Copy the composed prompt text"; } }, 2000);
        }

        // ---- event wiring -------------------------------------------------
        for (const t of ["pointerdown", "mousedown", "wheel", "contextmenu"]) {
            overlay.addEventListener(t, (e) => e.stopPropagation());
        }
        overlay.addEventListener("mousedown", (e) => {
            if (e.target === overlay) requestClose();
        });
        overlay.addEventListener("focusin", (e) => {
            if (e.target && e.target.tagName === "TEXTAREA") lastFocus = e.target;
        });
        btnMode.onclick = toggleMode;
        btnCopy.onclick = copyPrompt;
        btnCancel.onclick = requestClose;
        btnSave.onclick = doSave;
        btnClose.onclick = requestClose;

        modalKeyHandler = (e) => {
            const isSave = (e.ctrlKey || e.metaKey) && (e.key === "Enter" || e.key.toLowerCase() === "s");
            if (isSave) {
                e.preventDefault(); e.stopImmediatePropagation();
                if (dialogOpen) { closeDialog(); doSave(); } else doSave();
            } else if (e.key === "Escape") {
                e.preventDefault(); e.stopImmediatePropagation();
                if (dialogOpen) closeDialog();
                else requestClose();
            }
        };
        window.addEventListener("keydown", modalKeyHandler, true);

        buildStaticSide();
        refsSideEl.append(mkEl("div", "color:#9fc3ea;font-weight:bold;font-size:11px;", "PICTURES"));
        side.append(mediaEl, refsSideEl, speakersEl, tagEl,
            mkEl("div", "color:#9fc3ea;font-weight:bold;font-size:11px;margin-top:2px;", "PROMPT PREVIEW"),
            previewEl,
            mkEl("div", "color:#9fc3ea;font-weight:bold;font-size:11px;margin-top:2px;", "HINTS & CHECKS"),
            issuesEl);
        renderPromptFields();
        renderRefsSide();
        applyPane(false);
        updatePreview();
        ensureLibrary();
        setTimeout(() => { if (pane === "prompt") focusArea(); }, 0);
    }
    btnEditPrompt.onclick = () => { const p = selectedPrompt(); if (p) openPromptModal(p); };

    // -------------------------------------------------------------- toolbar
    function addPromptClip(mode) {
        const arr = state.prompts;
        const selP = selectedPrompt();
        const selIdx = selP ? arr.indexOf(selP) : -1;
        if (mode === "prepend" && (!selP || selIdx === 0)) {
            if (!arr.length) openInsertDialog(0, "append");
            else openInsertDialog(-1, "prependStart");
            return;
        }
        const hasNext = selP && selIdx >= 0 && selIdx < arr.length - 1;
        if (hasNext) {
            const donor = insertDonor(selIdx);
            if (!donor) {
                statusText.style.color = "#ffcf8a";
                statusText.textContent = "Insert blocked: both neighbouring clips are length-locked (or the donor has no room). Unlock one to insert here.";
                return;
            }
            const key = mode === "extend" ? "prepend+extend" : mode === "prepend" ? "prepend+cut" : "cut+cut";
            if (insertPromptBetween(selIdx, key, donor.defaultFrames)) {
                const c = selectedPrompt();
                info.textContent = (mode === "extend" ? "Added extend" : mode === "prepend" ? "Added prepend" : "Added hard cut") +
                    " (inserted between clips)";
                if (c) statusText.textContent = "Inserted " + c.label + " (" + key + ", " + fmtFramesSec(c.end - c.start) + ", 17k+5) between clips; timeline now " + fmtFramesSec(promptTrackEnd()) + ".";
            }
            return;
        }
        const clip = appendPromptClip(mode === "extend" ? "extend" : "cut", defaultClipFrames(), mode === "prepend");
        info.textContent = (mode === "extend" ? "Added extend" : mode === "prepend" ? "Added prepend" : "Added hard cut") + " at the end";
        statusText.textContent = "Added " + clip.label + " (" + clip.join + (clip.prepend ? "+prepend" : "") + ", " + fmtFramesSec(clip.end - clip.start) + ", 17k+5) after the last clip; timeline now " + fmtFramesSec(promptTrackEnd()) + ".";
    }
    btnAddCut.onclick = () => addPromptClip("cut");
    btnAddExtend.onclick = () => addPromptClip("extend");
    btnAddPrepend.onclick = () => addPromptClip("prepend");

    async function queueSelected(mode) {
        const ids = selectedPromptIds();
        if (!ids.length) { alert("Select one or more prompt clips first (Ctrl/Shift+click)."); return; }
        const labels = ids.map((id) => state.prompts.find((p) => p.id === id)?.label || id).join(", ");
        state.run = { mode, ids, nonce: mode === "regenerate" ? uid("rg") : "" };
        commit(true);
        statusText.style.color = "#c8d0db";
        statusText.textContent = (mode === "regenerate" ? "Queueing regenerate: " : "Queueing generate: ") + labels;
        try {
            const appObj = window.app || app;
            if (!appObj || typeof appObj.queuePrompt !== "function") throw new Error("ComfyUI queuePrompt is not available");
            await appObj.queuePrompt(0, 1);
        } catch (e) {
            statusText.style.color = "#ff9a9a";
            statusText.textContent = "Queue failed: " + (e?.message || e);
            // keep state.run in the widget so a manual Run still honors the selection
            return;
        }
        // The queued prompt captured the selected run scope; restore default for later runs.
        state.run = { mode: "all", ids: [], nonce: "" };
        syncToWidget(false);
        commit(true);
        pollProject(true);
    }
    function upscaleGraphState() {
        const appObj = window.app || app;
        const nodes = (appObj?.graph?._nodes) || [];
        const upNodes = nodes.filter((n) => n?.type === "H3StudioPlanUpsampler");
        if (!upNodes.length) return { available: false, active: false, mode: "" };
        let mode = "";
        for (const n of upNodes) {
            const w = n.widgets?.find((x) => x.name === "mode");
            const v = String(w?.value || "2k").toLowerCase();
            if (v === "2k_addguide") mode = "2k_addguide";
            else if (v === "2k_ic" && mode !== "2k_addguide") mode = "2k_ic";
            else if (!mode) mode = "2k";
        }
        const active = !!String(state.upscale?.mode || "").trim();
        return { available: true, active, mode };
    }
    function upscaleModeLabel(mode) {
        return mode === "2k_ic" ? "2K IC" : (mode === "2k_addguide" ? "2K AddGuide" : "2K");
    }
    function refreshUpscaleButton(syncState = false) {
        const st = upscaleGraphState();
        btnNodeUpscale.disabled = !st.available;
        btnNodeUpscale.classList.toggle("active", !!(st.available && st.active));
        btnNodeUpscale.textContent = !st.available ? "Upscale: N/A"
            : st.active ? "Upscale: ON (" + upscaleModeLabel(st.mode) + ")" : "Upscale: OFF";
        btnNodeUpscale.title = !st.available
            ? "Upscale is available in Tela H3 Studio workflows (Stage 2 / Upscale frame)."
            : (st.active
                ? "Stage 2 (Upscale) frame is ACTIVE (Group Mute un-muted it, mode " + st.mode + "). Click to mute the whole frame and run base only."
                : "Stage 2 (Upscale) frame is MUTED by H3StudioGroupMute (mode " + st.mode + "). Click to un-mute the whole frame.");
        if (syncState && st.available) {
            const want = st.active ? st.mode : "";
            const cur = String((state.upscale && state.upscale.mode) || "");
            if (cur !== want) {
                state.upscale = { mode: want, nonce: want ? uid("up") : "" };
                return true;
            }
        }
        return false;
    }
    function toggleUpscaleBypass() {
        const st = upscaleGraphState();
        if (!st.available) {
            statusText.style.color = "#ffcf8a";
            statusText.textContent = "Upscale blocked: current workflow has no H3StudioPlanUpsampler. Open a Tela H3 Studio workflow.";
            return;
        }
        const turnOn = !st.active;
        state.upscale = { mode: turnOn ? st.mode : "", nonce: turnOn ? uid("up") : "" };
        commit(true);
        try { applyH3GroupMutes(window.app?.rootGraph || window.app?.graph || app.graph); } catch (e) { /* ignore */ }
        refreshUpscaleButton(false);
        statusText.style.color = "#c8d0db";
        statusText.textContent = turnOn
            ? "Upscale ON (" + upscaleModeLabel(st.mode) + "): Stage 2 frame un-muted by H3StudioGroupMute; ready to refine existing base takes."
            : "Upscale OFF: Stage 2 frame muted by H3StudioGroupMute; workflow runs base flow only.";
    }
    btnGenSel.onclick = () => queueSelected("selected");
    btnRegenSel.onclick = () => queueSelected("regenerate");
    btnNodeUpscale.onclick = (ev) => { try { ev.stopPropagation(); } catch (e) {} toggleUpscaleBypass(); };

    btnSplit.onclick = () => {
        if (cutMode) { splitTakeAtPlayheadCut(); return; }
        const p = selectedPrompt(); if (!p) return;
        if (p.edit_locked) {
            statusText.style.color = "#ffcf8a";
            statusText.textContent = "Split blocked: \"" + p.label + "\" is locked. Unlock it first.";
            return;
        }
        if (p.length_locked) {
            statusText.style.color = "#ffcf8a";
            statusText.textContent = "Split blocked: \"" + p.label + "\" has locked length. Unlock it first.";
            return;
        }
        const len = p.end - p.start;
        if (len < H3_FRAME_BASE) return;
        // Both halves must be H3-legal (17k+5). Two legal clips always total
        // 5f more than the legal parent (L+5 mod 17), so a split expands by
        // the smallest legal amount and never leaves a non-grid duration.
        const leftLen = snapH3Length(Math.max(H3_FRAME_BASE, Math.floor(len / 2)));
        const rightLen = snapH3Length(Math.max(H3_FRAME_BASE, len - leftLen));
        const oldTrackEnd = promptTrackEnd();
        const oldPrepend = !!p.prepend;
        const dist = distributeTakePartsForPromptSplit(p, leftLen, rightLen);
        const p2 = { ...p, id: uid("pr"), label: p.label + "b", start: p.start + leftLen, end: p.start + leftLen + rightLen,
                     join: "extend", prepend: oldPrepend, length_locked: false, edit_locked: false, prompt_view: "",
                     refs: (p.refs || []).map((r) => ({ ...r })),
                     videos: (p.videos || []).map((v) => ({ ...v })),
                     audios: (p.audios || []).map((a) => ({ ...a })),
                     refmods: (p.refmods || []).map((m) => ({ ...m })) };
        p.end = p.start + leftLen; p.prepend = false;
        if (p.take_parts != null) {
            p.gen_length = leftLen; p.take_parts = dist ? dist.left : null;
            p2.gen_length = rightLen; p2.take_parts = dist ? dist.right : null;
        } else {
            p.gen_length = leftLen; p.take_parts = null;
            p2.gen_length = rightLen; p2.take_parts = null;
        }
        selectedPartId = null;
        const i = state.prompts.indexOf(p);
        state.prompts.splice(i + 1, 0, p2);
        retilePrompts();
        selectOnlyPrompt(p2.id);
        sel = { type: "prompt", id: p2.id };
        commit(true);
        statusText.style.color = "#c8d0db";
        const newTrackEnd = promptTrackEnd();
        statusText.textContent = `Split "${p.label}" into ${fmtFramesSec(leftLen)} + ${fmtFramesSec(rightLen)} (H3 17k+5); prompt track ${fmtFramesSec(oldTrackEnd)} -> ${fmtFramesSec(newTrackEnd)} (+${fmtFramesSec(newTrackEnd - oldTrackEnd)}).`;
    };
    btnDel.onclick = () => {
        if (cutMode && selectedPrompt()) { deleteSelectedTakePartCut(); return; }
        const p = selectedPrompt();
        if (p) {
            if (p.edit_locked) {
                statusText.style.color = "#ffcf8a";
                statusText.textContent = "Delete blocked: \"" + (p.label || p.id) + "\" is locked. Unlock it first.";
                return;
            }
            if (!window.confirm('Delete segment "' + (p.label || p.id) + '"?\n\nIts time will be removed; remaining clips keep their durations.\nYou can undo this with Undo / Ctrl+Z.')) return;
            const arr = state.prompts;
            const i = arr.indexOf(p);
            if (i < 0) return;
            const label = p.label || p.id;
            arr.splice(i, 1);
            if (arr.length) {
                // Preserve every remaining clip's own duration: delete removes
                // the time instead of lengthening the previous clip.
                retilePrompts();
                const pick = arr[Math.min(i, arr.length - 1)];
                selectOnlyPrompt(pick.id);
            } else {
                sel = null; promptSel = new Set();
                syncDuration(state);
            }
            commit(true);
            statusText.style.color = "#e8eaee";
            statusText.textContent = "Deleted " + label + " - its time was removed; remaining clip durations stay unchanged; timeline now " + fmtFramesSec(state.duration_frames) + ".";
            return;
        }
        const iv = selectedIcv();
        if (iv) {
            if (!window.confirm('Delete IC Video clip "' + (iv.label || iv.id) + '"?\n\nYou can undo this with Undo / Ctrl+Z.')) return;
            state.ic_video = state.ic_video.filter((c) => c !== iv); sel = null; commit(true); return;
        }
        const ac = selectedAudio();
        if (ac) {
            if (!window.confirm('Delete IC Audio clip "' + (ac.clip.label || ac.clip.audio || "audio") + '"?\n\nYou can undo this with Undo / Ctrl+Z.')) return;
            ac.track.clips = ac.track.clips.filter((c) => c !== ac.clip);
            if (!ac.track.clips.length) state.ic_audio_tracks = state.ic_audio_tracks.filter((tr) => tr !== ac.track);
            sel = null; commit(true);
        }
    };
    btnAddIcv.onclick = () => {
        const dur = Math.max(1, state.duration_frames);
        const f = clamp(Math.round(playhead), 0, Math.max(0, dur - 1));
        if (addIcvAt(f)) return;
        const gaps = icvFreeGaps();
        if (gaps.length) addIcvAt(gaps[0][0]);
    };
    btnAddAc.onclick = () => {
        let tr = selectedAudio()?.track || state.ic_audio_tracks[0];
        if (!tr) {
            tr = { id: uid("at"), name: nextAudioTrackName(), clips: [] };
            state.ic_audio_tracks.push(tr);
        }
        addAudioClipToTrack(tr, clamp(Math.round(playhead), 0, Math.max(0, state.duration_frames - 1)));
    };
    btnAddSp.onclick = () => {
        const sp = { id: uid("sp"), name: "Speaker " + (state.speakers.length + 1), color: PALETTE[state.speakers.length % PALETTE.length], voice: "", image: "", description: "", crop: null };
        state.speakers.push(sp); activeSpeakerId = sp.id; commit(true); rebuildSpeakers();
    };
    btnAddRef.onclick = () => {
        if (state.refs.length + state.speakers.length + (state.scene ? 1 : 0) >= MAX_REFS) { alert("H3 supports at most 9 reference pictures total (scene + speakers + refs)."); return; }
        state.refs.push({ id: uid("rf"), label: "Ref " + (state.refs.length + 1), path: "" });
        commit(true); rebuildSpeakers();
    };
    btnExport.onclick = () => {
        const blob = new Blob([JSON.stringify(state, null, 1)], { type: "application/json" });
        const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "h3_timeline.json";
        document.body.appendChild(a); a.click(); setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500);
    };
    btnImport.onclick = () => importFile.click();
    importFile.onchange = () => {
        const f = importFile.files && importFile.files[0]; if (!f) return;
        const rd = new FileReader();
        rd.onload = () => {
            try {
                stopPreview();
                state = normState(String(rd.result || ""));
                resetHistory();
                sel = null; promptSel = new Set(); selectedPartId = null;
                activeSpeakerId = state.speakers[0]?.id || null;
                view.start = 0;
                commit(true);
                rebuildSpeakers(); loadScene(); ensureAllMediaLimits(); scheduleSpeakerTurns();
                statusText.style.color = "#e8eaee";
                statusText.textContent = "Timeline imported.";
            } catch (e) { alert("Import failed: " + e); }
            importFile.value = "";
        };
        rd.readAsText(f);
    };

    // ------------------------------------------------------- panel bindings
    // Edits apply while typing (Enter commits and leaves numeric/text inputs)
    // instead of waiting for blur only, so dragging and typing feel immediate.
    const liveBind = (inp, getter, apply) => {
        const run = (force) => {
            const target = getter();
            if (!target) return;
            if (inp.type === "number" && String(inp.value).trim() === "") { if (force) refreshFields(); return; }
            if (!apply(target, inp.value)) { if (force) refreshFields(); return; }
            commit(true);
        };
        inp.oninput = () => run(false);
        inp.onchange = () => run(true);
        inp.onkeydown = (e) => {
            e.stopPropagation();
            if (e.key === "Enter" && inp.tagName === "INPUT") { e.preventDefault(); inp.blur(); }
        };
        inp.addEventListener("pointerdown", (e) => e.stopPropagation());
    };
    liveBind(gPrompt, () => true, (_, v) => { state.global_prompt = v; return true; });
    icAudioMode.onchange = () => {
        state.audio_mode = icAudioMode.value === "resample" ? "resample" : "exact";
        commit(true);
    };
    const ctrlTarget = () => {
        if (!state.controlnet || typeof state.controlnet !== "object" || Array.isArray(state.controlnet)) {
            state.controlnet = { mode: "hed", in_ref: false, in_latent: true,
                                 in_controlnet: true, anchor_audio: false };
        }
        const c = state.controlnet;
        if (!["hed", "canny", "raw"].includes(c.mode)) c.mode = "hed";
        const flags = controlFlagsFrom(c);
        c.in_ref = !!flags.in_ref;
        c.in_latent = !!flags.in_latent;
        c.in_controlnet = !!flags.in_controlnet;
        delete c.ic_role;
        c.anchor_audio = !!c.anchor_audio;
        return c;
    };
    liveBind(ctrlMode, ctrlTarget, (c, v) => {
        c.mode = ["hed", "canny", "raw"].includes(String(v)) ? String(v) : "hed";
        return true;
    });
    const bindCtrlFlag = (el, key) => {
        el.addEventListener("pointerdown", (e) => e.stopPropagation());
        el.onchange = () => {
            const c = ctrlTarget();
            c[key] = !!el.checked;
            commit(true);
        };
    };
    bindCtrlFlag(ctrlInRef, "in_ref");
    bindCtrlFlag(ctrlInLatent, "in_latent");
    bindCtrlFlag(ctrlInControlnet, "in_controlnet");
    ctrlAudioAnchor.addEventListener("pointerdown", (e) => e.stopPropagation());
    ctrlAudioAnchor.onchange = () => {
        const c = ctrlTarget();
        c.anchor_audio = !!ctrlAudioAnchor.checked;
        commit(true);
    };
    sceneIn.onchange = () => { state.scene = cleanPath(sceneIn.value); sceneIn.value = state.scene; commit(true); loadScene(); };
    sceneIn.onkeydown = (e) => { e.stopPropagation(); if (e.key === "Enter") { e.preventDefault(); sceneIn.blur(); } };
    liveBind(pLabel, selectedPrompt, (p, v) => { p.label = v.trim() || p.label; return true; });
    liveBind(pJoin, selectedPrompt, (p, v) => {
        if (state.prompts[0]?.id === p.id) return false;
        p.join = v === "extend" ? "extend" : "cut"; return true;
    });
    pEditLock.onpointerdown = (e) => e.stopPropagation();
    pEditLock.onchange = () => {
        const p = selectedPrompt(); if (!p) return;
        p.edit_locked = !!pEditLock.checked;
        commit(true);
    };
    btnLock.onclick = togglePromptEditLock;
    btnTrim.onclick = () => {
        trimMode = !trimMode;
        btnTrim.classList.toggle("active", trimMode);
        btnTrim.textContent = trimMode ? "Trim: ON" : "Trim";
        statusText.style.color = trimMode ? "#bfe9d8" : "#8fa0b4";
        statusText.textContent = trimMode
            ? "Trim mode ON: trimming the selected clip changes only its length; all other clips keep their lengths and following clips shift (total timeline changes)."
            : "Trim mode OFF: boundary moves behave as a roll edit (the neighbour absorbs the length change).";
    };
    btnCutMode.onclick = () => {
        cutMode = !cutMode;
        updateCutModeUi();
        statusText.style.color = cutMode ? "#bfe9d8" : "#8fa0b4";
        statusText.textContent = cutMode
            ? "Cut mode ON: Split cuts the selected take part at the playhead, drag clip edges trims first/last part, Delete removes ONLY the selected part. Take files and generation geometry are never changed; cuts survive regeneration."
            : "Cut mode OFF: normal prompt editing (prompt-level Split/Trim/Delete operate on generation clips).";
        drawAll();
    };
    btnSnapCuts.onclick = () => {
        snapCuts = !snapCuts;
        updateCutModeUi();
        statusText.style.color = snapCuts ? "#bfe9d8" : "#8fa0b4";
        statusText.textContent = snapCuts
            ? "Snap cuts ON: cut points snap to the clip's legal anchor grid (root/cut 17k+5, extend 17k local frames)."
            : "Snap cuts OFF: cuts are frame-accurate for playback (an off-grid clip before an extend is blocked at planning with the nearest legal cut).";
    };
    btnCutReset.onclick = () => {
        const p = selectedPrompt();
        if (!p) {
            statusText.style.color = "#ffcf8a";
            statusText.textContent = "Reset cuts: select a prompt clip first.";
            return;
        }
        if (p.edit_locked) {
            statusText.style.color = "#ffcf8a";
            statusText.textContent = "Reset cuts blocked: \"" + (p.label || p.id) + "\" is locked. Unlock it first.";
            return;
        }
        if (p.take_parts == null) {
            statusText.style.color = "#8fa0b4";
            statusText.textContent = "Reset cuts: \"" + (p.label || p.id) + "\" already plays the full take.";
            return;
        }
        resetTakeCuts(p);
        commit(true);
        statusText.style.color = "#e8eaee";
        statusText.textContent = "Reset cuts: \"" + (p.label || p.id) + "\" restored to full [0.." + _takeGenLength(p) + ") playback.";
    };
    function splitTakeAtPlayheadCut() {
        const p = selectedPrompt();
        if (!p) {
            statusText.style.color = "#ffcf8a";
            statusText.textContent = "Cut Split: select a prompt clip first.";
            return false;
        }
        if (p.edit_locked) {
            statusText.style.color = "#ffcf8a";
            statusText.textContent = "Split blocked: \"" + (p.label || p.id) + "\" is locked. Unlock it first.";
            return false;
        }
        const parts = activePartList(p);
        const played = takePlayedLength(p);
        if (!parts.length || played <= 0) {
            statusText.style.color = "#ffcf8a";
            statusText.textContent = "Cut Split: \"" + (p.label || p.id) + "\" is NO OUTPUT (all parts deleted). Reset cuts / Undo restores playback first.";
            return false;
        }
        const localOut = playhead - p.start;
        if (!(localOut >= 0 && localOut < played)) {
            statusText.style.color = "#ffcf8a";
            statusText.textContent = "Cut Split: move the playhead inside the selected clip (\"" + (p.label || p.id) + "\" spans " + p.start + ".." + p.end + "f).";
            return false;
        }
        const mapped = takeOutputToContent(p, localOut);
        if (!mapped || !mapped.part) {
            statusText.style.color = "#ffcf8a";
            statusText.textContent = "Cut Split: playhead is not over an active take part.";
            return false;
        }
        const partId = p.take_parts == null ? null : mapped.part.id;
        const res = splitPartAt(p, partId, mapped.content);
        if (!res) {
            statusText.style.color = "#ffcf8a";
            const legal = takeLegalCutFrame(mapped.content, p.join, _takeGenLength(p));
            statusText.textContent = "Cut Split: no legal cut strictly inside part #" +
                (parts.indexOf(mapped.part) + 1) + " at the playhead (nearest legal frame " + legal + "f" +
                (snapCuts ? "; snap cuts ON - move the playhead or toggle Snap cuts OFF" : "") + ").";
            return false;
        }
        commit(true);
        statusText.style.color = "#c8d0db";
        statusText.textContent = "Cut Split: \"" + (p.label || p.id) + "\" split at content " + res.frame + "f (" +
            (snapCuts ? "snapped" : "frame-accurate") + "); played length unchanged, following clips stay put.";
        return true;
    }
    function deleteSelectedTakePartCut() {
        const p = selectedPrompt();
        if (!p) {
            statusText.style.color = "#ffcf8a";
            statusText.textContent = "Cut Delete: select a prompt clip first.";
            return false;
        }
        if (p.edit_locked) {
            statusText.style.color = "#ffcf8a";
            statusText.textContent = "Delete blocked: \"" + (p.label || p.id) + "\" is locked. Unlock it first.";
            return false;
        }
        const parts = activePartList(p);
        if (!parts.length) {
            statusText.style.color = "#ffcf8a";
            statusText.textContent = "Cut Delete: \"" + (p.label || p.id) + "\" has NO OUTPUT already (all parts deleted). Reset cuts / Undo restores.";
            return false;
        }
        let partId = p.take_parts == null ? null : selectedPartId;
        if (p.take_parts != null && (!partId || !parts.some((x) => x.id === partId))) {
            const mapped = takeOutputToContent(p, playhead - p.start);
            partId = (mapped && mapped.part) ? mapped.part.id : parts[0].id;
        }
        const targetPart = p.take_parts == null ? null : parts.find((x) => x.id === partId);
        const ok = deletePart(p, partId);
        if (!ok) {
            statusText.style.color = "#ffcf8a";
            statusText.textContent = "Cut Delete: no take part selected.";
            return false;
        }
        commit(true);
        const left = activePartList(p);
        statusText.style.color = "#e8eaee";
        statusText.textContent = left.length
            ? "Cut Delete: removed take part" + (targetPart ? " " + targetPart.start + ".." + targetPart.end + "f" : "") +
              "; \"" + (p.label || p.id) + "\" keeps " + left.length + " part(s); take file untouched. Following clips shifted."
            : "Cut Delete: last take part removed - \"" + (p.label || p.id) + "\" is NO OUTPUT (0f). Take file untouched; Reset cuts / Undo restores.";
        return true;
    }
    function distributeTakePartsForPromptSplit(p, leftLen, rightLen) {
        if (p.take_parts == null) return null;
        const gl = _takeGenLength(p);
        const parts = normTakeParts(p.take_parts, gl) || [];
        const leftParts = [], rightParts = [];
        for (const part of parts) {
            if (part.start < leftLen) {
                const e = Math.min(part.end, leftLen);
                if (e > part.start) leftParts.push({ id: part.id, start: part.start, end: e });
            }
            if (part.end > leftLen) {
                const s = Math.max(part.start, leftLen) - leftLen;
                const e = Math.min(part.end, leftLen + rightLen) - leftLen;
                if (e > s) rightParts.push({ id: uid("pt"), start: s, end: e });
            }
        }
        return {
            left: canonicalTakeParts(leftParts, leftLen),
            right: canonicalTakeParts(rightParts, rightLen),
        };
    }
    btnUndo.onclick = () => undo();
    btnRedo.onclick = () => redo();
    pLock.onpointerdown = (e) => e.stopPropagation();
    pLock.onchange = () => {
        const p = selectedPrompt(); if (!p) return;
        p.length_locked = !!pLock.checked;
        commit(true);
    };
    pPrepend.onpointerdown = (e) => e.stopPropagation();
    pPrepend.onchange = () => {
        const p = selectedPrompt(); if (!p) return;
        p.prepend = !!pPrepend.checked;
        commit(true);
    };
    liveBind(pSegMode, selectedPrompt, (p, v) => {
        const m = String(v || "").toLowerCase();
        p.mode = m === "talking_heads" ? "talking_heads" : "normal";
        return true;
    });
    liveBind(pStart, selectedPrompt, (p, v) => {
        if (!Number.isFinite(Number(v)) || promptTrimBlocked(p, "start")) return false;
        setPromptBoundary(p, "start", int(v, p.start), true);
        pStart.value = String(p.start);
        return true;
    });
    liveBind(pEnd, selectedPrompt, (p, v) => {
        if (!Number.isFinite(Number(v)) || promptTrimBlocked(p, "end")) return false;
        setPromptBoundary(p, "end", int(v, p.end), true);
        pEnd.value = String(p.end);
        return true;
    });
    liveBind(pDur, selectedPrompt, (p, v) => {
        const d = Number(v); if (!Number.isFinite(d) || d <= 0 || promptTrimBlocked(p, "end")) return false;
        setPromptBoundary(p, "end", p.start + Math.round(d * FPS), true);
        pDur.value = ((p.end - p.start) / FPS).toFixed(3);
        return true;
    });
    liveBind(ivLabel, selectedIcv, (c, v) => { c.label = v.trim() || c.label; return true; });
    liveBind(ivKind, selectedIcv, (c, v) => {
        const kind = v === "image" ? "image" : "video";
        if (kind === "image") {
            c.kind = "image";
            // An infinite still ends the IC Video track; drop later clips
            // exactly like the backend normalizer does.
            c.end = null;
            state.ic_video = state.ic_video.filter((x) => x === c || x.start < c.start);
        } else {
            c.kind = "video";
            if (c.source) probeMediaMaxFrames(c.source, "video");
            if (c.end == null) {
                const b = icvBounds(c);
                let maxLen = Math.max(1, Math.min(b.nextStart, MAX_ANCHOR_FRAME) - c.start);
                const lim = mediaMaxFrames(c.source, "video");
                if (lim > 0) maxLen = Math.min(maxLen, Math.max(1, lim - (Number(c.source_in) || 0)));
                c.end = c.start + Math.max(1, Math.min(defaultClipFrames(), maxLen));
            }
        }
        return true;
    });
    liveBind(ivSource, selectedIcv, (c, v) => {
        c.source = cleanPath(v);
        if (c.kind === "video" && c.source) probeMediaMaxFrames(c.source, "video");
        return true;
    });
    liveBind(ivStart, selectedIcv, (c, v) => {
        if (!Number.isFinite(Number(v))) return false;
        setClipBoundary(c, "icv", "start", int(v, c.start), true); return true;
    });
    liveBind(ivIn, selectedIcv, (c, v) => {
        let si = Math.max(0, int(v, 0));
        const lim = mediaMaxFrames(c.source, "video");
        if (lim > 0) {
            si = Math.min(si, Math.max(0, lim - 1));
            if (c.end != null && c.end - c.start > lim - si) {
                c.end = c.start + Math.max(1, lim - si);
            }
        }
        c.source_in = si; return true;
    });
    liveBind(ivMaxShort, selectedIcv, (c, v) => {
        c.max_short = clamp(int(v, 0), 0, 4096); return true;
    });
    liveBind(ivEnd, selectedIcv, (c, v) => {
        if (c.end == null) return true;
        if (!Number.isFinite(Number(v))) return false;
        setClipBoundary(c, "icv", "end", int(v, c.end), true); return true;
    });
    liveBind(acLabel, selectedAudio, (a, v) => { a.clip.label = v.trim() || a.clip.label; return true; });
    liveBind(acPath, selectedAudio, (a, v) => {
        a.clip.audio = cleanPath(v);
        if (a.clip.audio) probeMediaMaxFrames(a.clip.audio, "audio");
        return true;
    });
    acTrack.onchange = () => {
        const ac = selectedAudio(); if (!ac) return;
        const target = state.ic_audio_tracks.find((tr) => tr.id === acTrack.value);
        if (!target) return;
        if (moveAudioClipToTrack(ac.clip, target, true)) {
            sel = { type: "audio", id: ac.clip.id };
            commit(true);
        } else {
            refreshFields();
            statusText.style.color = "#ffcf8a";
            statusText.textContent = "No free gap on that IC Audio track for this clip (same-track overlaps are not allowed).";
        }
    };
    btnAcNewTrack.onclick = () => {
        const ac = selectedAudio(); if (!ac) return;
        moveAudioClipToNewTrack(ac.clip);
        sel = { type: "audio", id: ac.clip.id };
        commit(true);
    };
    btnAcDelTrack.onclick = () => {
        const ac = selectedAudio(); if (!ac) return;
        deleteAudioTrack(ac.track);
    };
    liveBind(acStart, selectedAudio, (a, v) => {
        if (!Number.isFinite(Number(v))) return false;
        setClipBoundary(a.clip, "audio", "start", int(v, a.clip.start), true); return true;
    });
    liveBind(acEnd, selectedAudio, (a, v) => {
        if (!Number.isFinite(Number(v))) return false;
        setClipBoundary(a.clip, "audio", "end", int(v, a.clip.end), true); return true;
    });
    liveBind(acIn, selectedAudio, (a, v) => {
        let si = Math.max(0, int(v, 0));
        const lim = mediaMaxFrames(a.clip.audio, "audio");
        if (lim > 0) {
            si = Math.min(si, Math.max(0, lim - 1));
            if (a.clip.end - a.clip.start > lim - si) {
                a.clip.end = a.clip.start + Math.max(1, lim - si);
            }
        }
        a.clip.source_in = si; return true;
    });
    liveBind(acVol, selectedAudio, (a, v) => {
        const n = Number(v); if (!Number.isFinite(n)) return false;
        a.clip.volume = clamp(n, 0, 4); return true;
    });

    window.addEventListener("keydown", (ev) => {
        if (ev.key === "Escape" && editorOverlay.style.display === "flex" && !modal) {
            ev.preventDefault();
            closeEditor();
            return;
        }
        if (modal || (!editorOpen && !nodeHovered)) return;
        const t = ev.target;
        if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT" || t.isContentEditable)) return;
        const ctrl = ev.ctrlKey || ev.metaKey;
        if (!ctrl || ev.altKey) return;
        const k = String(ev.key || "").toLowerCase();
        if (k === "z") {
            ev.preventDefault(); ev.stopPropagation();
            if (ev.shiftKey) redo(); else undo();
        } else if (k === "y") {
            ev.preventDefault(); ev.stopPropagation();
            redo();
        }
    }, true);
    // ------------------------------------------------------------- widget glue
    const widget = node.addDOMWidget("h3_timeline", "div", nodeCard, { hideOnZoom: false });
    widget.serialize = false;
    if (widget.options) widget.options.serialize = false;
    widget.computeLayoutSize = () => ({ minHeight: 500, minWidth: 360 });
    Object.defineProperty(widget, "width", { configurable: true, get: () => undefined, set: () => {} });
    try {
        const ro = new ResizeObserver(() => { drawNodeTimeline(); drawAll(); });
        ro.observe(canvas);
        ro.observe(nodeStage);
        ro.observe(nodeTimelineCanvas);
    } catch (e) { /* older browsers */ }
    function fitNodeSize() {
        if (!node.size) return;
        const w = clamp(Number(node.size[0]) || 460, 420, 560);
        const h = clamp(Number(node.size[1]) || 520, 500, 640);
        if (Math.abs((Number(node.size[0]) || 0) - w) > 0.5 || Math.abs((Number(node.size[1]) || 0) - h) > 0.5) {
            try { node.setSize([w, h]); } catch (e) { /* ignore */ }
        }
    }
    fitNodeSize();
    node.obvpmStaticOutput = (slot) => {
        try {
            if (slot === 2) return !!String(state.upscale?.mode || "").trim();
        } catch (e) { /* ignore */ }
        return undefined;
    };
    node.__h3_timeline = {
        refresh: () => {
            try { fitNodeSize(); } catch (e) { /* ignore */ }
            snapDimWidgets();
            stopPreview();
            state = normState(dataWidget.value);
            try { refreshUpscaleButton(false); } catch (e) { /* ignore */ }
            resetHistory();
            sel = null; promptSel = new Set(); selectedPartId = null; activeSpeakerId = state.speakers[0]?.id || null;
            previewTakes = []; previewCardKey = ""; previewIcvKey = ""; previewLastMode = ""; previewLastTakeKey = "";
            splitTakeKey = ""; splitIcvKey = ""; nodePrevTakeKey = ""; nodePrevIcvKey = "";
            try { nodePrevVideo.pause(); nodePrevVideo.removeAttribute("src"); nodePrevVideo.load?.(); } catch (e) { /* ignore */ }
            try { nodePrevIcvVideo.pause(); nodePrevIcvVideo.removeAttribute("src"); nodePrevIcvVideo.load?.(); } catch (e) { /* ignore */ }
            resetView(); commit(true); syncNodeParams(); rebuildSpeakers(); loadScene(); ensureAllMediaLimits(); pollProject(false);
        },
        getState: () => state,
        undo: () => undo(),
        redo: () => redo(),
        getHistory: () => ({ undo: undoStack.length, redo: redoStack.length }),
        refreshProject: () => pollProject(true),
        openEditor: () => openEditor(),
        closeEditor: () => closeEditor(),
        setPreviewMode: (m) => { setPreviewMode(m === "split" ? "split" : "single"); drawAll(); },
        _debug: {
            get layout() { return layout; },
            getEditor: () => ({ open: editorOpen, mode: previewMode, splitPct, panelTab, ctxMenuOpen: ctxMenu.style.display === "flex" }),
            getNodePreview: () => ({ badge: nodeBadge.textContent, cardBadge: nodePrevCardBadge.textContent, time: nodeTime.textContent, timelineTotal: nodeTimelineTotal.textContent, timelineCanvas: !!nodeTimelineCanvas }),
            getSelection: () => ({ sel: sel ? { ...sel } : null, promptSel: [...promptSel] }),
            getPreview: () => ({ playing, playhead, mode: previewLastMode, takes: previewTakes.slice(), cardKey: previewCardKey, raf: previewRaf, lastTs: previewLastTs }),
            getPreviewMedia: () => ({
                video: { paused: prevVideo.paused, ct: prevVideo.currentTime, src: prevVideo.getAttribute('src') || '' },
                icv: { paused: prevIcvVideo.paused, ct: prevIcvVideo.currentTime, src: prevIcvVideo.getAttribute('src') || '', display: prevIcvVideo.style.display },
                cardDisplay: prevCard.style.display,
                audio: previewAudioNodes.map((x) => ({ paused: x.el.paused, ct: x.el.currentTime, src: x.el.getAttribute('src') || '' })),
            }),
            getDrag: () => (drag ? { ...drag } : null),
            getMagnet: () => magnet,
            getAddHandles: () => (layout.addHandles || []).map((h) => ({ ...h })),
            hitClient: (x, y) => hitAt({ clientX: x, clientY: y }),
            canvasRect: () => canvas.getBoundingClientRect(),
            setPlayhead: (f) => { playhead = suggestPreviewFrame(f); syncPreviewFrame(true); drawAll(); },
        },
    };
    dataWidget.onConfigure = () => { try { node.__h3_timeline?.refresh(); } catch (e) {} };
    // Width/height are Tela-safe multiples of 32 from the moment the node loads.
    snapDimWidgets();
    // initial view: useful zoom (not squeezed whole timeline unless short)
    resetHistory();
    resetView();
    try { refreshUpscaleButton(false); } catch (e) { /* ignore */ }
    rebuildSpeakers(); syncNodeParams(); loadScene(); drawAll(); refreshFields(); ensureAllMediaLimits(); pollProject(false); fetchPreviewManifest(true); scheduleSpeakerTurns();
}

app.registerExtension({
    name: "h3studio.timeline",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "H3StudioTimeline") return;
        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated?.apply(this, arguments);
            try { buildTimeline(this); } catch (err) { console.error("[h3-timeline] widget build FAILED:", err); }
            return r;
        };
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = onConfigure?.apply(this, arguments);
            try { this.__h3_timeline?.refresh(); } catch (err) { /* ignore */ }
            return r;
        };
    },
});


// ---- H3 Studio Group Mute -------------------------------------------------
// Browser-side frame muting, same idea as obvpm's Mute Group If: this node
// mutes every node inside the visual Frame it sits in while its `mute` input
// resolves to true (false with invert). Only nodes it muted are restored.
const H3_GROUP_MUTE_TYPE = "H3StudioGroupMute";
const H3_GROUP_MUTE_FLAG = "h3studio_group_muted";
const H3_GM_NEVER = 2;
const H3_GM_BYPASS = 4;

function h3GmLinkOf(graph, id) {
    const links = graph?.links;
    if (!links || id == null) return null;
    return typeof links.get === "function" ? links.get(id) : links[id];
}
function h3GmCentre(node) {
    const r = node.boundingRect;
    if (r && r.length >= 4 && (r[2] || r[3])) return [r[0] + r[2] / 2, r[1] + r[3] / 2];
    const title = (typeof LiteGraph !== "undefined" && LiteGraph.NODE_TITLE_HEIGHT) || 30;
    return [node.pos[0] + node.size[0] / 2, node.pos[1] - title + (node.size[1] + title) / 2];
}
function h3GmInside([x, y], b) {
    return !!b && x >= b[0] && x <= b[0] + b[2] && y >= b[1] && y <= b[1] + b[3];
}
function h3GmFrame(g) { return g?._bounding ?? g?.bounding; }
function h3GmGroupOf(graph, node) {
    const c = h3GmCentre(node);
    let best = null;
    for (const g of graph._groups ?? graph.groups ?? []) {
        const b = h3GmFrame(g);
        if (!h3GmInside(c, b)) continue;
        if (!best || b[2] * b[3] < h3GmFrame(best)[2] * h3GmFrame(best)[3]) best = g;
    }
    return best;
}
function h3GmSourcesOf(graph, ctl, out = new Set()) {
    const stack = [ctl];
    while (stack.length) {
        const n = stack.pop();
        for (const slot of n.inputs ?? []) {
            const l = h3GmLinkOf(graph, slot.link);
            const src = l ? (graph.getNodeById?.(l.origin_id) ?? (graph._nodes ?? []).find((x) => x.id === l.origin_id)) : null;
            if (src && !out.has(src)) { out.add(src); stack.push(src); }
        }
    }
    return out;
}
function h3GmTimelineUpscaleOn(src) {
    try {
        const st = src.__h3_timeline?.getState?.();
        if (st) return !!String(st.upscale?.mode || "").trim();
    } catch (e) { /* ignore */ }
    try {
        const w = src.widgets?.find((x) => x.name === "timeline_data");
        const st = JSON.parse(String(w?.value || "{}"));
        return !!String(st?.upscale?.mode || "").trim();
    } catch (e) { return undefined; }
}
function h3GmWantsMute(graph, ctl) {
    const slot = (ctl.inputs ?? []).find((i) => i.name === "mute");
    let val;
    if (slot && slot.link != null) {
        const l = h3GmLinkOf(graph, slot.link);
        const src = l ? (graph.getNodeById?.(l.origin_id) ?? (graph._nodes ?? []).find((x) => x.id === l.origin_id)) : null;
        if (src) {
            if (src.type === "H3StudioTimeline") val = h3GmTimelineUpscaleOn(src);
            else {
                const w = src.widgets?.find((x) => x.name === "value") || src.widgets?.[0];
                if (typeof w?.value === "boolean") val = w.value;
                else if (typeof w?.value === "number") val = !!w.value;
                else if (typeof w?.value === "string") val = ["1", "true", "on", "yes"].includes(w.value.trim().toLowerCase());
            }
        }
    } else {
        const w = ctl.widgets?.find((x) => x.name === "mute");
        if (typeof w?.value === "boolean") val = w.value;
    }
    if (typeof val !== "boolean") return undefined;
    const inv = !!ctl.widgets?.find((x) => x.name === "invert")?.value;
    return inv ? !val : val;
}
function applyH3GroupMutes(root) {
    const appObj = (typeof app !== "undefined") ? app : null;
    let graph = root || appObj?.rootGraph || appObj?.graph;
    if (graph && !graph._nodes && !graph.nodes && graph.graph) graph = graph.graph;
    if (!graph) return false;
    const all = graph._nodes ?? graph.nodes ?? [];
    const ctls = all.filter((n) => n?.type === H3_GROUP_MUTE_TYPE);
    if (!ctls.length) return false;
    const muteSet = new Set();
    const keep = new Set();
    for (const ctl of ctls) {
        if (ctl.mode === H3_GM_NEVER || ctl.mode === H3_GM_BYPASS) continue;
        h3GmSourcesOf(graph, ctl, keep);
        const grp = h3GmGroupOf(graph, ctl);
        if (!grp) continue;
        const b = h3GmFrame(grp);
        if (h3GmWantsMute(graph, ctl) !== true) continue;
        for (const n of all) {
            if (n === ctl || n.type === H3_GROUP_MUTE_TYPE || keep.has(n)) continue;
            if (h3GmInside(h3GmCentre(n), b)) muteSet.add(n);
        }
    }
    let changed = false;
    for (const n of all) {
        if (n.type === H3_GROUP_MUTE_TYPE) continue;
        const mute = muteSet.has(n);
        if (mute && n.mode === 0) {
            n.mode = H3_GM_NEVER;
            (n.properties ??= {})[H3_GROUP_MUTE_FLAG] = true;
            changed = true;
        } else if (!mute && n.properties?.[H3_GROUP_MUTE_FLAG]) {
            if (n.mode === H3_GM_NEVER) n.mode = 0;
            delete n.properties[H3_GROUP_MUTE_FLAG];
            changed = true;
        }
    }
    if (changed) { try { graph.setDirtyCanvas?.(true, true); } catch (e) { /* ignore */ } }
    return changed;
}

let h3GroupMuteTimer = null;
app.registerExtension({
    name: "h3studio.group_mute",
    setup() {
        try {
            const orig = app.graphToPrompt;
            if (typeof orig === "function" && !orig.__h3GroupMute) {
                const wrapped = async function (...args) {
                    try { applyH3GroupMutes(app.rootGraph || app.graph); } catch (e) { /* ignore */ }
                    return orig.apply(this, args);
                };
                wrapped.__h3GroupMute = true;
                app.graphToPrompt = wrapped;
            }
        } catch (e) { /* ignore */ }
        const tick = () => { try { applyH3GroupMutes(app.rootGraph || app.graph); } catch (e) { /* ignore */ } };
        if (!h3GroupMuteTimer) {
            h3GroupMuteTimer = setInterval(tick, 300);
            window.addEventListener("pointerup", () => setTimeout(tick, 30), true);
            window.addEventListener("keyup", () => setTimeout(tick, 30), true);
            setTimeout(tick, 150);
        }
    },
});


// ---- Tela Engine Installer node -------------------------------------------
// No inputs/outputs: a standalone utility card placed in every Tela workflow.
// Buttons run install.py in the background and poll /tela/installer/status.
const TELA_INSTALLER_API = "/tela/installer";
let telaInstallerCssDone = false;

function ensureTelaInstallerCss() {
    if (telaInstallerCssDone) return;
    telaInstallerCssDone = true;
    const st = document.createElement("style");
    st.id = "tela-installer-css";
    st.textContent = `
.telainst-card { display:flex!important; flex-direction:column; gap:6px; width:100%; height:100%; box-sizing:border-box; padding:8px 9px; background:linear-gradient(180deg,#141b24,#0f141b); border:1px solid #273445; border-radius:10px; font:11px/1.3 "Segoe UI",system-ui,sans-serif; color:#dbe4ee; user-select:none; overflow:hidden; }
.telainst-head { display:flex; align-items:center; gap:6px; min-width:0; }
.telainst-dot { width:8px; height:8px; border-radius:50%; background:#fbbf24; flex:0 0 auto; box-shadow:0 0 0 2px rgba(251,191,36,.12); }
.telainst-title { font-weight:700; font-size:11px; letter-spacing:.02em; color:#dbe4ee; white-space:nowrap; }
.telainst-state { margin-left:auto; font-weight:700; font-size:11px; color:#fbbf24; white-space:nowrap; }
.telainst-detail { color:#9fb0c4; font-size:11px; line-height:1.35; min-height:30px; max-height:30px; overflow:hidden; display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; word-break:break-word; }
.telainst-track { height:9px; flex:0 0 auto; border-radius:999px; background:#0b1017; border:1px solid #273445; overflow:hidden; }
.telainst-fill { height:100%; width:0%; border-radius:999px; background:linear-gradient(90deg,#2563eb,#60a5fa); transition:width .18s ease; }
.telainst-fill.done { background:linear-gradient(90deg,#15803d,#4ade80); }
.telainst-fill.err { background:linear-gradient(90deg,#b91c1c,#f87171); }
.telainst-actions { display:flex; align-items:center; gap:5px; min-width:0; }
.telainst-actions .h3tl-btn { height:26px; padding:2px 7px; font-size:10px; flex:0 0 auto; }
.telainst-cuda { height:26px!important; padding:2px 4px!important; font-size:10px; flex:1 1 auto; min-width:58px; max-width:104px; }
`;
    document.head.appendChild(st);
}

function fmtInstallerSize(bytes) {
    const n = Number(bytes) || 0;
    if (n >= 1024 * 1024) return (n / (1024 * 1024)).toFixed(1) + " MB";
    if (n >= 1024) return (n / 1024).toFixed(0) + " KB";
    return Math.round(n) + " B";
}

function telaInstallerPhaseLabel(phase) {
    switch (String(phase || "").toLowerCase()) {
        case "starting": return "Starting";
        case "resolving": return "Resolving";
        case "downloading": return "Downloading";
        case "verifying": return "Verifying";
        case "extracting": return "Extracting";
        case "copying": return "Copying";
        case "done": return "Finishing";
        default: return "Installing";
    }
}

function buildTelaInstaller(node) {
    try { ensureTimelineEditorCss(); } catch (e) { /* ignore */ }
    ensureTelaInstallerCss();
    const card = mkEl("div");
    card.className = "telainst-card";
    const head = mkEl("div");
    head.className = "telainst-head";
    const dot = mkEl("span");
    dot.className = "telainst-dot";
    const title = mkEl("span", "", "Tela engine");
    title.className = "telainst-title";
    const stateEl = mkEl("span", "", "Checking…");
    stateEl.className = "telainst-state";
    head.append(dot, title, stateEl);
    const detail = mkEl("div", "", "Checking installed engine…");
    detail.className = "telainst-detail";
    const track = mkEl("div");
    track.className = "telainst-track";
    const fill = mkEl("div");
    fill.className = "telainst-fill";
    track.append(fill);
    const actions = mkEl("div");
    actions.className = "telainst-actions";
    const btnInstall = mkBtn("Install Tela", "Run install.py: copies a local Tela install if found, otherwise downloads the latest release.");
    btnInstall.classList.add("primary");
    const btnForce = mkBtn("--force reinstall", "Run install.py --download --force: replaces bin/ with the latest Tela release.");
    btnForce.classList.add("warn");
    const cudaSel = mkSelect([["cu134", "CUDA 13.4 · cu134"], ["cu128", "CUDA 12.8 · cu128"]]);
    cudaSel.classList.add("telainst-cuda");
    cudaSel.title = "CUDA build to download with install.py --cuda (use cu128 for older drivers).";
    cudaSel.onpointerdown = (e) => e.stopPropagation();
    cudaSel.onmousedown = (e) => e.stopPropagation();
    actions.append(btnInstall, btnForce, cudaSel);
    card.append(head, detail, track, actions);

    const widget = node.addDOMWidget("tela_engine_installer", "div", card, { hideOnZoom: false });
    widget.serialize = false;
    if (widget.options) widget.options.serialize = false;
    widget.computeLayoutSize = () => ({ minHeight: 125, minWidth: 330 });
    try {
        const sw = Number(node.size?.[0]) || 0;
        const sh = Number(node.size?.[1]) || 0;
        if (sw < 340 || sh < 170) node.setSize([Math.max(360, sw), Math.max(170, sh)]);
    } catch (e) { /* ignore */ }

    let alive = true;
    let timer = null;
    let refreshing = false;
    let lastBusy = false;
    let lastStatus = null;

    function applyStatus(st) {
        if (!st || typeof st !== "object") return;
        lastStatus = st;
        const busy = !!st.busy;
        const installed = !!st.installed;
        const phase = String(st.phase || "idle");
        const error = phase === "error" || st.ok === false;
        const pct = clamp(Number(st.percent) || 0, 0, 100);
        lastBusy = busy;

        let stateText = "Not installed";
        let stateColor = "#fbbf24";
        let fillClass = "telainst-fill";
        if (busy) {
            stateText = telaInstallerPhaseLabel(phase) + " " + Math.round(pct) + "%";
            stateColor = "#60a5fa";
        } else if (error) {
            stateText = "Error";
            stateColor = "#f87171";
            fillClass += " err";
        } else if (installed) {
            stateText = "Installed";
            stateColor = "#34d399";
            fillClass += " done";
        }
        stateEl.textContent = stateText;
        stateEl.style.color = stateColor;
        dot.style.background = stateColor;

        let text = "";
        if (busy) {
            text = st.message || (telaInstallerPhaseLabel(phase) + "…");
        } else if (error) {
            text = st.message || "Install failed";
        } else if (installed) {
            const parts = [];
            if (st.dll_count) parts.push(st.dll_count + " DLL" + (st.dll_count === 1 ? "" : "s"));
            if (st.total_bytes) parts.push(fmtInstallerSize(st.total_bytes));
            if (st.bin_dir) parts.push(st.bin_dir);
            text = parts.length ? parts.join(" · ") : "Tela engine ready";
        } else {
            text = "Click Install Tela. Expected: " + (st.bin_dir || "bin/tela.dll");
        }
        detail.textContent = text;
        detail.style.color = error ? "#fca5a5" : (busy ? "#cbd5e1" : "");

        let width = pct;
        if (!busy && !error && installed) width = 100;
        if (!busy && !error && !installed) width = 0;
        fill.style.width = width.toFixed(1) + "%";
        fill.className = fillClass;

        btnInstall.disabled = busy || installed;
        btnForce.disabled = busy;
        cudaSel.disabled = busy;
        const logs = Array.isArray(st.log) ? st.log.slice(-8) : [];
        card.title = logs.length ? logs.join("\n") : "";
    }

    async function refreshStatus(showError = false) {
        if (refreshing) return;
        refreshing = true;
        try {
            const res = await api.fetchApi(TELA_INSTALLER_API + "/status?t=" + Date.now());
            if (!res.ok) throw new Error("HTTP " + res.status);
            applyStatus(await res.json());
        } catch (e) {
            if (showError || !lastStatus) {
                stateEl.textContent = "Unavailable";
                stateEl.style.color = "#f87171";
                dot.style.background = "#f87171";
                detail.textContent = "Installer backend unavailable — restart ComfyUI after updating the pack.";
                detail.style.color = "#fca5a5";
            }
        } finally {
            refreshing = false;
        }
    }

    async function startInstall(force) {
        if (lastBusy) return;
        btnInstall.disabled = true;
        btnForce.disabled = true;
        cudaSel.disabled = true;
        stateEl.textContent = force ? "Starting reinstall…" : "Starting…";
        stateEl.style.color = "#60a5fa";
        detail.style.color = "#cbd5e1";
        detail.textContent = force ? "Preparing --force reinstall…" : "Starting install.py…";
        try {
            const res = await api.fetchApi(TELA_INSTALLER_API + "/start", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    force: !!force,
                    cuda: cudaSel.value || "cu134",
                }),
            });
            let data = null;
            try { data = await res.json(); } catch (e) { data = null; }
            if (!res.ok) {
                const msg = (data && (data.error || data.message)) || ("HTTP " + res.status);
                lastBusy = false;
                stateEl.textContent = "Error";
                stateEl.style.color = "#f87171";
                detail.textContent = msg;
                detail.style.color = "#fca5a5";
                btnInstall.disabled = !!(lastStatus && lastStatus.installed);
                btnForce.disabled = false;
                cudaSel.disabled = false;
                return;
            }
            if (data && typeof data === "object") applyStatus(data);
            await refreshStatus(true);
            if (alive) {
                clearTimeout(timer);
                timer = setTimeout(poll, 250);
            }
        } catch (e) {
            lastBusy = false;
            stateEl.textContent = "Error";
            stateEl.style.color = "#f87171";
            detail.textContent = String(e && e.message ? e.message : e);
            detail.style.color = "#fca5a5";
            btnInstall.disabled = false;
            btnForce.disabled = false;
            cudaSel.disabled = false;
        }
    }

    btnInstall.onclick = () => startInstall(false);
    btnForce.onclick = () => startInstall(true);

    async function poll() {
        if (!alive) return;
        await refreshStatus();
        if (!alive) return;
        timer = setTimeout(poll, lastBusy ? 350 : 2000);
    }

    node.__tela_installer = {
        refresh: () => refreshStatus(true),
        status: () => lastStatus,
        dispose: () => {
            alive = false;
            clearTimeout(timer);
        },
    };
    poll();
}

app.registerExtension({
    name: "tela.engine_installer",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "TelaH3EngineInstaller") return;
        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated?.apply(this, arguments);
            try { buildTelaInstaller(this); } catch (err) { console.error("[tela-installer] widget build FAILED:", err); }
            return r;
        };
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = onConfigure?.apply(this, arguments);
            try { this.__tela_installer?.refresh(); } catch (err) { /* ignore */ }
            return r;
        };
        const onRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            try { this.__tela_installer?.dispose?.(); } catch (err) { /* ignore */ }
            return onRemoved?.apply(this, arguments);
        };
    },
});
