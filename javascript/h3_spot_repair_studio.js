(function () {
    "use strict";

    const TABS = ["txt2img", "img2img"];
    const API_BASE = "/h3/spot_repair";
    const MAX_UNDO_STEPS = 30;
    const MAX_UPLOAD_BYTES = 1024 * 1024 * 1024;
    const BRIDGE_OVERLAP_FRAMES = 44; // 22f left + 22f right
    const BRIDGE_TARGETS = [56, 73, 90, 107, 124, 141, 158, 175, 192, 209]; // 17k + 5
    const VALID_LATENT_SUFFIX_RE = /\.h3(?:full|cont)\.safetensors$/i;
    const EMPTY_PICKER_RE = /^no recent (?:h3 )?latents\b/i;
    const EMBEDDED_LATENT_NAME_RE = /([A-Za-z0-9._-]+\.h3(?:full|cont)\.safetensors)\b/i;

    const PRESETS = [
        {
            id: "repair",
            label: "Fix Glitch (3D Latent)",
            hint: "Refines the masked area inside [In, Out] directly in latent space.",
            defaults: { strength: 0.65, steps: 4, growPx: 6, featherPx: 8, temporalFade: 3 },
        },
        {
            id: "audio_repair",
            label: "Replace Audio (Audio-Only)",
            hint: "Re-generates ONLY audio inside [In, Out] to match the video; video stays untouched (no mask needed).",
            defaults: { strength: 1.0, steps: 8, growPx: 0, featherPx: 0, temporalFade: 0 },
        },
        {
            id: "controlnet",
            label: "Replace / Remove (ControlNet)",
            hint: "Swaps or removes masked objects while following unmasked motion.",
            defaults: { strength: 0.88, steps: 6, growPx: 10, featherPx: 10, temporalFade: 4 },
        },
        {
            id: "bridge_bg_lock",
            label: "Stretch / Insert (Bridge)",
            hint: "Re-times or expands the gap between Left cut and Right resume.",
            defaults: { strength: 0.85, steps: 6, growPx: 8, featherPx: 10, temporalFade: 4 },
        },
    ];

    const TOOLS = [
        { id: "sam_text", label: "SAM3 Text", title: "Segment an object from a text prompt on the current frame" },
        { id: "sam_click", label: "SAM3 Click", title: "Click canvas to include (+) or exclude (−) points with SAM3" },
        { id: "brush", label: "Brush", title: "Paint edit mask directly on the current frame" },
        { id: "box", label: "Box", title: "Drag a rectangle to mask an area (also seeds SAM3)" },
        { id: "eraser", label: "Eraser", title: "Erase mask pixels on the current frame" },
    ];

    function clamp(val, lo, hi) {
        const n = Number(val);
        if (!Number.isFinite(n)) return lo;
        return Math.min(hi, Math.max(lo, n));
    }

    function safeBasename(raw) {
        const s = String(raw || "").trim();
        if (!s) return "clip";
        const parts = s.split(/[\\/]/);
        return parts[parts.length - 1] || "clip";
    }

    function fmtSec(frames, fps) {
        const rate = Number.isFinite(fps) && fps > 0 ? fps : 24;
        return `${(Math.max(0, Number(frames) || 0) / rate).toFixed(2)}s`;
    }

    function fmtSignedFrames(delta) {
        const d = Math.round(Number(delta) || 0);
        if (d > 0) return `+${d}f`;
        return `${d}f`;
    }

    function fmtSignedSec(delta, fps) {
        const rate = Number.isFinite(fps) && fps > 0 ? fps : 24;
        const sec = (Number(delta) || 0) / rate;
        const sign = sec > 0 ? "+" : "";
        return `${sign}${sec.toFixed(2)}s`;
    }

    function computeBridgeMath(leftCut, rightStart, targetFrames, fps) {
        const left = Math.max(0, Math.round(Number(leftCut) || 0));
        const right = Math.max(0, Math.round(Number(rightStart) || 0));
        const target = Math.max(BRIDGE_OVERLAP_FRAMES, Math.round(Number(targetFrames) || 90));
        const origGap = Math.max(0, right - left);
        const newMiddle = Math.max(0, target - BRIDGE_OVERLAP_FRAMES);
        const deltaFrames = newMiddle - origGap;
        const validSpan = right > left;
        const label = validSpan
            ? `Gap ${origGap}f (${fmtSec(origGap, fps)}) \u2192 Stretch to ${target}f (${fmtSignedFrames(deltaFrames)} / ${fmtSignedSec(deltaFrames, fps)}, ${newMiddle}f middle)`
            : `Select a Right resume frame after Left cut (f${left}).`;
        return {
            leftCut: left,
            rightStart: right,
            targetFrames: target,
            overlapFrames: BRIDGE_OVERLAP_FRAMES,
            origGap,
            newMiddle,
            deltaFrames,
            validSpan,
            label,
        };
    }

    function stripDataUrlPrefix(raw) {
        const s = String(raw || "");
        const idx = s.indexOf(",");
        if (s.startsWith("data:") && idx !== -1) {
            return s.slice(idx + 1);
        }
        return s;
    }

    function toPngDataUrl(raw) {
        const s = String(raw || "").trim();
        if (!s) return "";
        if (s.startsWith("data:image/")) return s;
        return `data:image/png;base64,${s}`;
    }

    function el(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined && text !== null) node.textContent = String(text);
        return node;
    }

    function setBtnDisabled(btn, disabled) {
        if (!btn) return;
        btn.disabled = Boolean(disabled);
        btn.setAttribute("aria-disabled", disabled ? "true" : "false");
    }

    function isEditableTarget(target) {
        if (!target || target.nodeType !== 1) return false;
        const tag = target.tagName;
        if (tag === "TEXTAREA" || tag === "SELECT") return true;
        if (tag === "INPUT") {
            const type = String(target.type || "text").toLowerCase();
            return type !== "checkbox" && type !== "radio" && type !== "button" && type !== "range";
        }
        return Boolean(target.isContentEditable);
    }

    function isValidLatentFilename(raw) {
        const name = safeBasename(raw);
        if (!name || name === "clip") return false;
        if (!VALID_LATENT_SUFFIX_RE.test(name)) return false;
        const stem = name.replace(VALID_LATENT_SUFFIX_RE, "");
        return stem.length > 0;
    }

    function readRecentLatentValue(tab) {
        const root = document.getElementById(`${tab}_h3_recent_latent`);
        if (!root) return "";
        const select = root.querySelector("select");
        if (select && typeof select.value === "string") {
            const v = select.value.trim();
            if (v && v.toLowerCase() !== "none" && !EMPTY_PICKER_RE.test(v)) return v;
        }
        const input = root.querySelector("input");
        if (input && typeof input.value === "string") {
            const v = input.value.trim();
            if (v && v.toLowerCase() !== "none" && !EMPTY_PICKER_RE.test(v)) return v;
        }
        return "";
    }

    function extractLatentBasenameFromText(raw) {
        const text = String(raw || "").trim();
        if (!text) return "";
        const m = EMBEDDED_LATENT_NAME_RE.exec(text);
        if (!m || !m[1]) return "";
        const candidate = safeBasename(m[1]);
        return isValidLatentFilename(candidate) ? candidate : "";
    }

    function readFallbackSourceFileName(tab) {
        const ids = [`${tab}_h3_trim_source`, `${tab}_h3_hires_source_latent`];
        for (const id of ids) {
            const root = document.getElementById(id);
            if (!root) continue;
            const nodes = root.querySelectorAll(
                "a[download], .file-preview a, table .filename, td.filename, .filename, .file-preview .label, input[type='text']"
            );
            for (const node of nodes) {
                if (node.closest && node.closest(".upload-container")) continue;
                const raw = node.tagName === "INPUT"
                    ? node.value
                    : (node.getAttribute("download") || node.textContent || "");
                const found = extractLatentBasenameFromText(raw);
                if (found) return found;
            }
        }
        return "";
    }

    async function fetchJson(url, opts) {
        const resp = await fetch(url, opts);
        let data = null;
        try {
            data = await resp.json();
        } catch {
            data = null;
        }
        if (!resp.ok) {
            const detail = (data && (data.error || data.detail || data.message)) || `Request failed (${resp.status})`;
            const err = new Error(String(detail));
            err.status = resp.status;
            err.data = data;
            throw err;
        }
        return data || {};
    }

    function makeDefaultState() {
        return {
            open: false,
            tab: "txt2img",
            lastTriggerEl: null,
            busy: false,
            busyLabel: "",
            capabilities: {
                sam3_available: false,
                sam3_text_available: false,
                fun_controlnet_models: [],
                default_fps: 24,
            },
            clip: {
                path: "",
                basename: "clip",
                width: 640,
                height: 384,
                frames: 73,
                fps: 24,
                valid_left_cuts: [],
                valid_right_starts: [],
                has_mp4: false,
                has_audio: false,
                armed_job: null,
            },
            mode: "repair",
            tool: "brush",
            samPointLabel: 1,
            samPrompt: "",
            samStatus: "",
            samPoints: new Map(), // frame -> [{x,y,label}]
            lastBox: null, // [x1,y1,x2,y2] normalized 0..1
            brushSize: 28,
            trackingMode: "static",
            currentFrame: 0,
            inFrame: 0,
            outFrame: 72,
            targetFrames: 90,
            leftCut: 0,
            rightStart: 0,
            lockBackground: true,
            strength: 0.65,
            steps: 4,
            growPx: 6,
            featherPx: 8,
            temporalFade: 3,
            invert: false,
            pinAudio: true,
            peekClean: false,
            playing: false,
            playTimer: null,
            keyframes: new Map(), // frame -> HTMLCanvasElement (clip WxH, white alpha mask)
            undoStacks: new Map(), // frame -> Array<ImageData|null>
            redoStacks: new Map(), // frame -> Array<ImageData|null>
            frameImgCache: new Map(), // frame -> HTMLImageElement
            frameRequestSeq: 0,
            hoverPos: null, // {x, y} in clip px
            dragMode: null, // "brush" | "eraser" | "box" | "timeline_in" | "timeline_out" | "timeline_head"
            dragStart: null,
            dragCurrent: null,
            lastBrushPt: null,
            statusKind: "info", // "info" | "ok" | "warn" | "error"
            statusText: "",
            filmstripMode: "first",
            loadGen: 0,
            loadingClip: false,
        };
    }

    const state = makeDefaultState();
    let dom = null;
    let resizeObs = null;
    let hydratedTabs = new Set();
    let syncQueued = false;
    let dragDepth = 0;

    const armedBadges = {
        txt2img: null,
        img2img: null,
    };

    function getMaskDims() {
        return {
            w: Math.max(16, Math.round(state.clip.width || 640)),
            h: Math.max(16, Math.round(state.clip.height || 384)),
        };
    }

    function createMaskCanvas() {
        const { w, h } = getMaskDims();
        const c = document.createElement("canvas");
        c.width = w;
        c.height = h;
        return c;
    }

    function ensureFrameMaskCanvas(frame) {
        let c = state.keyframes.get(frame);
        const { w, h } = getMaskDims();
        if (!c || c.width !== w || c.height !== h) {
            c = createMaskCanvas();
            state.keyframes.set(frame, c);
        }
        return c;
    }

    function hasAnyNonZeroAlpha(canvas) {
        if (!canvas) return false;
        const ctx = canvas.getContext("2d", { willReadFrequently: true });
        if (!ctx) return false;
        const data = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
        for (let i = 3; i < data.length; i += 4) {
            if (data[i] > 8) return true;
        }
        return false;
    }

    function pushUndoSnapshot(frame) {
        let stack = state.undoStacks.get(frame);
        if (!stack) {
            stack = [];
            state.undoStacks.set(frame, stack);
        }
        const existing = state.keyframes.get(frame);
        if (existing) {
            const ctx = existing.getContext("2d", { willReadFrequently: true });
            stack.push(ctx ? ctx.getImageData(0, 0, existing.width, existing.height) : null);
        } else {
            stack.push(null);
        }
        if (stack.length > MAX_UNDO_STEPS) {
            stack.shift();
        }
        state.redoStacks.set(frame, []);
        updateUndoRedoButtons();
    }

    function restoreMaskSnapshot(frame, snapshot) {
        if (!snapshot) {
            state.keyframes.delete(frame);
            return;
        }
        const c = ensureFrameMaskCanvas(frame);
        const ctx = c.getContext("2d");
        if (ctx) {
            ctx.putImageData(snapshot, 0, 0);
        }
    }

    function undoCurrentFrame() {
        const frame = state.currentFrame;
        const stack = state.undoStacks.get(frame);
        if (!stack || stack.length === 0) return false;

        let redo = state.redoStacks.get(frame);
        if (!redo) {
            redo = [];
            state.redoStacks.set(frame, redo);
        }
        const cur = state.keyframes.get(frame);
        if (cur) {
            const ctx = cur.getContext("2d", { willReadFrequently: true });
            redo.push(ctx ? ctx.getImageData(0, 0, cur.width, cur.height) : null);
        } else {
            redo.push(null);
        }
        const prev = stack.pop();
        restoreMaskSnapshot(frame, prev);
        renderMaskOverlay();
        renderTimeline();
        updateUndoRedoButtons();
        return true;
    }

    function redoCurrentFrame() {
        const frame = state.currentFrame;
        const redo = state.redoStacks.get(frame);
        if (!redo || redo.length === 0) return false;

        let stack = state.undoStacks.get(frame);
        if (!stack) {
            stack = [];
            state.undoStacks.set(frame, stack);
        }
        const cur = state.keyframes.get(frame);
        if (cur) {
            const ctx = cur.getContext("2d", { willReadFrequently: true });
            stack.push(ctx ? ctx.getImageData(0, 0, cur.width, cur.height) : null);
        } else {
            stack.push(null);
        }
        const next = redo.pop();
        restoreMaskSnapshot(frame, next);
        renderMaskOverlay();
        renderTimeline();
        updateUndoRedoButtons();
        return true;
    }

    function clearCurrentFrameMask() {
        const frame = state.currentFrame;
        const hadMask = state.keyframes.has(frame);
        const hadPts = (state.samPoints.get(frame) || []).length > 0;
        if (!hadMask && !hadPts) return;
        if (hadMask) {
            pushUndoSnapshot(frame);
            state.keyframes.delete(frame);
        }
        state.samPoints.delete(frame);
        renderMaskOverlay();
        renderPreviewOverlay();
        renderTimeline();
        updateUndoRedoButtons();
        setStatus("info", `Cleared mask on f${frame}.`);
    }

    function sortedKeyframeIndices() {
        return Array.from(state.keyframes.keys()).sort((a, b) => a - b);
    }

    function resolveMaskForFrame(frame) {
        if (state.keyframes.has(frame)) {
            return { canvas: state.keyframes.get(frame), source: "keyframe", fromFrame: frame };
        }
        const keys = sortedKeyframeIndices();
        if (keys.length === 0) {
            return { canvas: null, source: "none", fromFrame: null };
        }
        if (state.trackingMode === "static") {
            let best = keys[0];
            let bestDist = Math.abs(best - frame);
            for (const k of keys) {
                const d = Math.abs(k - frame);
                if (d < bestDist) {
                    best = k;
                    bestDist = d;
                }
            }
            return { canvas: state.keyframes.get(best), source: "inherited", fromFrame: best };
        }
        // In keyframes/sam3 mode, hold the latest earlier keyframe, or fall back to first upcoming.
        let prev = null;
        for (const k of keys) {
            if (k <= frame) prev = k;
        }
        const pick = prev !== null ? prev : keys[0];
        return { canvas: state.keyframes.get(pick), source: "inherited", fromFrame: pick };
    }

    function serializeMaskCanvasToBase64(maskCanvas) {
        const { w, h } = getMaskDims();
        const out = document.createElement("canvas");
        out.width = w;
        out.height = h;
        const ctx = out.getContext("2d");
        ctx.fillStyle = "#000000";
        ctx.fillRect(0, 0, w, h);
        if (maskCanvas) {
            ctx.drawImage(maskCanvas, 0, 0, w, h);
        }
        // Normalize any partial alpha pixels to crisp white luminance where painted.
        const img = ctx.getImageData(0, 0, w, h);
        const d = img.data;
        for (let i = 0; i < d.length; i += 4) {
            const lum = d[i];
            d[i] = lum;
            d[i + 1] = lum;
            d[i + 2] = lum;
            d[i + 3] = 255;
        }
        ctx.putImageData(img, 0, 0);
        return stripDataUrlPrefix(out.toDataURL("image/png"));
    }

    function buildKeyframesPayload() {
        const payload = {};
        const keys = sortedKeyframeIndices();
        for (const k of keys) {
            const c = state.keyframes.get(k);
            if (!c) continue;
            payload[String(k)] = serializeMaskCanvasToBase64(c);
        }
        return payload;
    }

    function decodeMaskBase64ToCanvas(b64) {
        return new Promise((resolve, reject) => {
            const url = toPngDataUrl(b64);
            if (!url) {
                reject(new Error("Empty mask image returned by server."));
                return;
            }
            const img = new Image();
            img.onload = () => {
                const c = createMaskCanvas();
                const ctx = c.getContext("2d", { willReadFrequently: true });
                ctx.drawImage(img, 0, 0, c.width, c.height);
                const id = ctx.getImageData(0, 0, c.width, c.height);
                const d = id.data;
                for (let i = 0; i < d.length; i += 4) {
                    const lum = Math.max(d[i], d[i + 1], d[i + 2]);
                    const alpha = d[i + 3];
                    const maskVal = Math.round((lum * alpha) / 255);
                    if (maskVal > 20) {
                        d[i] = 255;
                        d[i + 1] = 255;
                        d[i + 2] = 255;
                        d[i + 3] = maskVal;
                    } else {
                        d[i] = 0;
                        d[i + 1] = 0;
                        d[i + 2] = 0;
                        d[i + 3] = 0;
                    }
                }
                ctx.putImageData(id, 0, 0);
                resolve(c);
            };
            img.onerror = () => reject(new Error("Could not decode returned mask PNG."));
            img.src = url;
        });
    }

    function setStatus(kind, text) {
        state.statusKind = kind || "info";
        state.statusText = String(text || "");
        if (!dom) return;
        const bar = dom.statusBar;
        const msg = dom.statusText;
        bar.dataset.kind = state.statusKind;
        msg.textContent = state.statusText;
        bar.hidden = !state.statusText;
    }

    function setBusy(busy, label) {
        state.busy = Boolean(busy);
        state.busyLabel = busy ? String(label || "Working...") : "";
        if (!dom) return;
        const hasClip = Boolean(state.clip.path);
        dom.applyBtn.disabled = state.busy || !hasClip;
        dom.applyBtn.textContent = state.busy ? (state.busyLabel || "Working...") : "Apply to H3";
        if (dom.loadFileBtn) {
            setBtnDisabled(dom.loadFileBtn, state.busy && !state.loadingClip);
        }
        if (dom.emptyLoadBtn) {
            setBtnDisabled(dom.emptyLoadBtn, state.busy && !state.loadingClip);
        }
        updateSamControlsState();
    }

    function updateUndoRedoButtons() {
        if (!dom) return;
        const f = state.currentFrame;
        const u = state.undoStacks.get(f);
        const r = state.redoStacks.get(f);
        setBtnDisabled(dom.undoBtn, !u || u.length === 0);
        setBtnDisabled(dom.redoBtn, !r || r.length === 0);
        const hasMask = state.keyframes.has(f) || (state.samPoints.get(f) || []).length > 0;
        setBtnDisabled(dom.clearFrameBtn, !hasMask);
    }

    function updateSamControlsState() {
        if (!dom) return;
        const avail = Boolean(state.capabilities.sam3_available);
        const hasClip = Boolean(state.clip.path);
        const textAvail = avail && state.capabilities.sam3_text_available !== false;
        const busy = state.busy;

        setBtnDisabled(dom.toolButtons.sam_text, !textAvail || busy || !hasClip);
        setBtnDisabled(dom.toolButtons.sam_click, !avail || busy || !hasClip);
        dom.samTextInput.disabled = !textAvail || busy || !hasClip;
        setBtnDisabled(dom.samSegmentBtn, !textAvail || busy || !hasClip);
        setBtnDisabled(dom.samIncBtn, !avail || busy || !hasClip);
        setBtnDisabled(dom.samExcBtn, !avail || busy || !hasClip);
        setBtnDisabled(dom.trackModeButtons.sam3, !avail || busy || !hasClip);
        setBtnDisabled(dom.samTrackBtn, !avail || busy || !hasClip);

        dom.samDisabledNote.hidden = avail;
        if (!avail) {
            dom.samDisabledNote.textContent = "SAM3 not installed \u2014 use Brush/Box or Keyframes";
            if (state.tool === "sam_text" || state.tool === "sam_click") {
                state.tool = "brush";
                syncToolButtons();
            }
            if (state.trackingMode === "sam3") {
                state.trackingMode = "static";
                syncTrackingButtons();
            }
        }
        dom.samStatusLine.textContent = state.samStatus || (avail ? "Ready to segment or track inside [In, Out]." : "");
        dom.samStatusLine.hidden = !dom.samStatusLine.textContent;
    }

    function syncToolButtons() {
        if (!dom) return;
        for (const [id, btn] of Object.entries(dom.toolButtons)) {
            const active = state.tool === id;
            btn.classList.toggle("is-active", active);
            btn.setAttribute("aria-pressed", active ? "true" : "false");
        }
        const isSamClick = state.tool === "sam_click";
        dom.samClickRow.hidden = !isSamClick;
        dom.samIncBtn.classList.toggle("is-active", state.samPointLabel === 1);
        dom.samExcBtn.classList.toggle("is-active", state.samPointLabel === 0);
        dom.samIncBtn.setAttribute("aria-pressed", state.samPointLabel === 1 ? "true" : "false");
        dom.samExcBtn.setAttribute("aria-pressed", state.samPointLabel === 0 ? "true" : "false");

        const isBrushOrEraser = state.tool === "brush" || state.tool === "eraser";
        dom.brushSizeRow.hidden = !isBrushOrEraser;
        dom.previewCanvas.style.cursor = state.tool === "box"
            ? "crosshair"
            : state.tool === "sam_click"
                ? "cell"
                : isBrushOrEraser
                    ? "none"
                    : "default";
        renderPreviewOverlay();
    }

    function syncTrackingButtons() {
        if (!dom) return;
        for (const [id, btn] of Object.entries(dom.trackModeButtons)) {
            const active = state.trackingMode === id;
            btn.classList.toggle("is-active", active);
            btn.setAttribute("aria-pressed", active ? "true" : "false");
        }
        dom.samTrackBtn.hidden = state.trackingMode !== "sam3";
    }

    function syncPresetUI() {
        if (!dom) return;
        for (const [id, btn] of Object.entries(dom.presetButtons)) {
            const active = state.mode === id;
            btn.classList.toggle("is-active", active);
            btn.setAttribute("aria-pressed", active ? "true" : "false");
        }

        const isControl = state.mode === "controlnet";
        const isBridge = state.mode === "bridge_bg_lock";

        dom.presetHint.textContent = (PRESETS.find((p) => p.id === state.mode) || PRESETS[0]).hint;

        dom.controlPanel.hidden = !isControl;
        if (isControl) {
            const models = Array.isArray(state.capabilities.fun_controlnet_models)
                ? state.capabilities.fun_controlnet_models
                : [];
            if (models.length > 0) {
                const modelName = safeBasename(models[0]);
                dom.controlBadge.dataset.state = "ready";
                dom.controlBadge.title = modelName;
                while (dom.controlBadge.firstChild) {
                    dom.controlBadge.removeChild(dom.controlBadge.firstChild);
                }
                dom.controlBadge.appendChild(el("span", "h3-sr-model-prefix", "Ready: "));
                const nameSpan = el("span", "h3-sr-model-name", modelName);
                nameSpan.title = modelName;
                dom.controlBadge.appendChild(nameSpan);
            } else {
                dom.controlBadge.dataset.state = "fallback";
                dom.controlBadge.removeAttribute("title");
                dom.controlBadge.textContent = "Fun ControlNet not found \u2014 falls back to high-strength 3D latent";
            }
        }

        dom.bridgePanel.hidden = !isBridge;
        if (isBridge) {
            populateBridgeSelects();
            updateBridgeDeltaReadout();
        }
        if (dom.setInBtn) {
            dom.setInBtn.textContent = isBridge ? "Set Left [" : "Set In [";
            dom.setInBtn.title = isBridge
                ? "Snap Left cut (17k+5) to current frame ([)"
                : "Set In frame to current frame ([)";
        }
        if (dom.setOutBtn) {
            dom.setOutBtn.textContent = isBridge ? "Set Right ]" : "Set Out ]";
            dom.setOutBtn.title = isBridge
                ? "Snap Right resume (17\u00b7m) to current frame (])"
                : "Set Out frame to current frame (])";
        }
        if (dom.tlHandleIn) {
            dom.tlHandleIn.title = isBridge
                ? "Drag to snap Left cut (17k+5)"
                : "Drag to set In frame";
        }
        if (dom.tlHandleOut) {
            dom.tlHandleOut.title = isBridge
                ? "Drag to snap Right resume (17\u00b7m)"
                : "Drag to set Out frame";
        }

        // Update modal data-mode for subtle accent tinting (e.g. amber for Stretch).
        dom.modal.dataset.mode = state.mode;
    }

    function populateBridgeSelects() {
        if (!dom) return;
        const fps = state.clip.fps || 24;
        const maxF = Math.max(0, (state.clip.frames || 1) - 1);
        const leftOpts = Array.isArray(state.clip.valid_left_cuts) && state.clip.valid_left_cuts.length > 0
            ? state.clip.valid_left_cuts
            : [clamp(state.inFrame, 0, maxF)];
        const rightOpts = Array.isArray(state.clip.valid_right_starts) && state.clip.valid_right_starts.length > 0
            ? state.clip.valid_right_starts
            : [clamp(state.outFrame, 0, maxF)];

        if (!leftOpts.includes(state.leftCut)) {
            state.leftCut = closestValue(leftOpts, state.inFrame);
        }
        if (!rightOpts.includes(state.rightStart)) {
            const later = rightOpts.filter((v) => v > state.leftCut);
            state.rightStart = closestValue(later.length > 0 ? later : rightOpts, state.outFrame);
        }

        fillSelect(dom.leftCutSelect, leftOpts, state.leftCut, (v) => `f${v} (${fmtSec(v, fps)})`);
        fillSelect(dom.rightStartSelect, rightOpts, state.rightStart, (v) => `f${v} (${fmtSec(v, fps)})`);

        const origGap = Math.max(0, state.rightStart - state.leftCut);
        if (!BRIDGE_TARGETS.includes(state.targetFrames)) {
            state.targetFrames = chooseDefaultBridgeTarget(origGap);
        }
        fillSelect(dom.targetFramesSelect, BRIDGE_TARGETS, state.targetFrames, (v) => {
            const mid = v - BRIDGE_OVERLAP_FRAMES;
            return `${v}f (${mid}f middle \u00b7 ${fmtSec(mid, fps)})`;
        });
    }

    function closestValue(arr, target) {
        if (!arr || arr.length === 0) return target;
        let best = arr[0];
        let dist = Math.abs(best - target);
        for (const v of arr) {
            const d = Math.abs(v - target);
            if (d < dist) {
                best = v;
                dist = d;
            }
        }
        return best;
    }

    function chooseDefaultBridgeTarget(origGap) {
        const needed = Math.max(90, origGap + BRIDGE_OVERLAP_FRAMES);
        for (const t of BRIDGE_TARGETS) {
            if (t >= needed) return t;
        }
        return BRIDGE_TARGETS[BRIDGE_TARGETS.length - 1];
    }

    function fillSelect(selectEl, values, selected, labelFn) {
        while (selectEl.firstChild) {
            selectEl.removeChild(selectEl.firstChild);
        }
        for (const val of values) {
            const opt = document.createElement("option");
            opt.value = String(val);
            opt.textContent = labelFn(val);
            if (Number(val) === Number(selected)) {
                opt.selected = true;
            }
            selectEl.appendChild(opt);
        }
    }

    function updateBridgeDeltaReadout() {
        if (!dom) return;
        const info = computeBridgeMath(state.leftCut, state.rightStart, state.targetFrames, state.clip.fps);
        dom.bridgeDeltaText.textContent = info.label;
        dom.bridgeDeltaText.dataset.valid = info.validSpan ? "true" : "false";
    }

    function syncControlValues() {
        if (!dom) return;
        dom.brushSizeSlider.value = String(state.brushSize);
        dom.brushSizeVal.textContent = `${state.brushSize}px`;

        dom.growSlider.value = String(state.growPx);
        dom.growVal.textContent = `${state.growPx > 0 ? "+" : ""}${state.growPx}px`;

        dom.featherSlider.value = String(state.featherPx);
        dom.featherVal.textContent = `${state.featherPx}px`;

        dom.temporalFadeSlider.value = String(state.temporalFade);
        dom.temporalFadeVal.textContent = `${state.temporalFade}f`;

        dom.invertCheck.checked = Boolean(state.invert);

        dom.strengthSlider.value = String(state.strength);
        dom.strengthVal.textContent = Number(state.strength).toFixed(2);

        dom.stepsSlider.value = String(state.steps);
        dom.stepsVal.textContent = `${state.steps}`;

        dom.pinAudioCheck.checked = Boolean(state.pinAudio);
        dom.pinAudioCheck.disabled = !state.clip.has_audio;
        dom.pinAudioNote.textContent = state.clip.has_audio
            ? "Keep original audio track unchanged"
            : "No audio track detected in clip";

        dom.lockBgCheck.checked = Boolean(state.lockBackground);
        dom.inInput.value = String(state.inFrame);
        dom.outInput.value = String(state.outFrame);
        const maxF = Math.max(0, (state.clip.frames || 1) - 1);
        dom.inInput.max = String(maxF);
        dom.outInput.max = String(maxF);
    }

    function fitStageSize() {
        if (!dom || !state.open) return;
        const wrap = dom.canvasWrap;
        const rect = wrap.getBoundingClientRect();
        if (rect.width < 10 || rect.height < 10) return;
        const { w, h } = getMaskDims();
        const pad = 16;
        const availW = Math.max(40, rect.width - pad * 2);
        const availH = Math.max(40, rect.height - pad * 2);
        const scale = Math.min(availW / w, availH / h);
        const dispW = Math.max(40, Math.round(w * scale));
        const dispH = Math.max(40, Math.round(h * scale));
        dom.canvasStage.style.width = `${dispW}px`;
        dom.canvasStage.style.height = `${dispH}px`;
    }

    function syncCanvasDimensions() {
        if (!dom) return;
        const { w, h } = getMaskDims();
        for (const c of [dom.videoCanvas, dom.maskCanvas, dom.previewCanvas]) {
            if (c.width !== w) c.width = w;
            if (c.height !== h) c.height = h;
        }
        fitStageSize();
    }

    function renderVideoPlaceholder(frame) {
        if (!dom) return;
        const ctx = dom.videoCanvas.getContext("2d");
        const { w, h } = getMaskDims();
        ctx.fillStyle = "#0b0f16";
        ctx.fillRect(0, 0, w, h);
        ctx.strokeStyle = "#1f2937";
        ctx.lineWidth = 2;
        ctx.strokeRect(1, 1, w - 2, h - 2);
        ctx.fillStyle = "#64748b";
        ctx.font = `${Math.max(12, Math.round(h * 0.045))}px ui-sans-serif, system-ui, sans-serif`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(`Frame ${frame} \u00b7 loading\u2026`, w / 2, h / 2);
    }

    function drawFrameImage(img) {
        if (!dom || !img) return;
        const ctx = dom.videoCanvas.getContext("2d");
        const { w, h } = getMaskDims();
        ctx.clearRect(0, 0, w, h);
        ctx.drawImage(img, 0, 0, w, h);
    }

    function loadAndRenderFrame(frame) {
        const maxF = Math.max(0, (state.clip.frames || 1) - 1);
        const f = clamp(Math.round(frame), 0, maxF);
        state.currentFrame = f;

        const cached = state.frameImgCache.get(f);
        if (cached && cached.complete && cached.naturalWidth > 0) {
            drawFrameImage(cached);
        } else if (state.clip.path) {
            const seq = ++state.frameRequestSeq;
            if (!cached) {
                renderVideoPlaceholder(f);
            }
            const img = new Image();
            img.onload = () => {
                state.frameImgCache.set(f, img);
                if (state.open && state.currentFrame === f && seq <= state.frameRequestSeq) {
                    drawFrameImage(img);
                }
            };
            img.onerror = () => {
                if (state.open && state.currentFrame === f) {
                    const ctx = dom.videoCanvas.getContext("2d");
                    const { w, h } = getMaskDims();
                    ctx.fillStyle = "#0b0f16";
                    ctx.fillRect(0, 0, w, h);
                    ctx.fillStyle = "#94a3b8";
                    ctx.font = `${Math.max(12, Math.round(h * 0.045))}px ui-sans-serif, system-ui, sans-serif`;
                    ctx.textAlign = "center";
                    ctx.textBaseline = "middle";
                    ctx.fillText(`Frame ${f} preview unavailable`, w / 2, h / 2);
                }
            };
            img.src = `${API_BASE}/frame?path=${encodeURIComponent(state.clip.path)}&frame=${encodeURIComponent(String(f))}`;
        }

        renderHud();
        renderMaskOverlay();
        renderPreviewOverlay();
        renderTimeline();
        updateUndoRedoButtons();
    }

    function renderHud() {
        if (!dom) return;
        const f = state.currentFrame;
        const total = Math.max(1, state.clip.frames || 1);
        dom.hudFrame.textContent = `f${f} / ${total} (${fmtSec(f, state.clip.fps)})`;

        const outside = f < state.inFrame || f > state.outFrame;
        const resolved = resolveMaskForFrame(f);
        if (outside) {
            dom.hudSource.dataset.kind = "outside";
            dom.hudSource.textContent = "Outside [In, Out]";
        } else if (resolved.source === "keyframe") {
            dom.hudSource.dataset.kind = "keyframe";
            dom.hudSource.textContent = "\u25cf Keyframe";
        } else if (resolved.source === "inherited") {
            dom.hudSource.dataset.kind = "inherited";
            dom.hudSource.textContent = `\u25c7 Inherited (f${resolved.fromFrame})`;
        } else {
            dom.hudSource.dataset.kind = "empty";
            dom.hudSource.textContent = "No mask yet";
        }
        dom.hudPeek.classList.toggle("is-peeking", Boolean(state.peekClean));
    }

    function renderMaskOverlay() {
        if (!dom) return;
        const ctx = dom.maskCanvas.getContext("2d");
        const { w, h } = getMaskDims();
        ctx.clearRect(0, 0, w, h);

        dom.maskCanvas.style.opacity = state.peekClean ? "0" : "1";

        const resolved = resolveMaskForFrame(state.currentFrame);
        const maskCanvas = resolved.canvas;

        if (!state.invert) {
            if (!maskCanvas) return;
            ctx.save();
            ctx.drawImage(maskCanvas, 0, 0, w, h);
            ctx.globalCompositeOperation = "source-in";
            ctx.fillStyle = "rgba(239, 68, 68, 0.45)";
            ctx.fillRect(0, 0, w, h);
            ctx.restore();
        } else {
            ctx.save();
            ctx.fillStyle = "rgba(239, 68, 68, 0.45)";
            ctx.fillRect(0, 0, w, h);
            if (maskCanvas) {
                ctx.globalCompositeOperation = "destination-out";
                ctx.drawImage(maskCanvas, 0, 0, w, h);
            }
            ctx.restore();
        }
    }

    function renderPreviewOverlay() {
        if (!dom) return;
        const ctx = dom.previewCanvas.getContext("2d");
        const { w, h } = getMaskDims();
        ctx.clearRect(0, 0, w, h);

        // Draw SAM3 points for the current frame.
        const pts = state.samPoints.get(state.currentFrame) || [];
        for (const p of pts) {
            const px = p.x * w;
            const py = p.y * h;
            const r = Math.max(5, Math.min(10, Math.round(Math.min(w, h) * 0.015)));
            ctx.save();
            ctx.beginPath();
            ctx.arc(px, py, r, 0, Math.PI * 2);
            ctx.fillStyle = p.label === 1 ? "rgba(34, 197, 94, 0.9)" : "rgba(239, 68, 68, 0.9)";
            ctx.fill();
            ctx.lineWidth = 2;
            ctx.strokeStyle = "#f8fafc";
            ctx.stroke();
            ctx.fillStyle = "#0b0f16";
            ctx.font = `bold ${Math.round(r * 1.4)}px ui-monospace, monospace`;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(p.label === 1 ? "+" : "\u2212", px, py + 0.5);
            ctx.restore();
        }

        // Draw active box drag rectangle.
        if (state.dragMode === "box" && state.dragStart && state.dragCurrent) {
            const x = Math.min(state.dragStart.x, state.dragCurrent.x);
            const y = Math.min(state.dragStart.y, state.dragCurrent.y);
            const bw = Math.abs(state.dragCurrent.x - state.dragStart.x);
            const bh = Math.abs(state.dragCurrent.y - state.dragStart.y);
            ctx.save();
            ctx.fillStyle = "rgba(56, 189, 248, 0.18)";
            ctx.fillRect(x, y, bw, bh);
            ctx.strokeStyle = "#38bdf8";
            ctx.lineWidth = 2;
            ctx.setLineDash([6, 4]);
            ctx.strokeRect(x, y, bw, bh);
            ctx.restore();
        }

        // Draw brush / eraser live ring cursor.
        if (state.hoverPos && (state.tool === "brush" || state.tool === "eraser")) {
            const r = Math.max(2, state.brushSize / 2);
            ctx.save();
            ctx.beginPath();
            ctx.arc(state.hoverPos.x, state.hoverPos.y, r, 0, Math.PI * 2);
            ctx.strokeStyle = state.tool === "eraser" ? "rgba(248, 250, 252, 0.95)" : "rgba(56, 189, 248, 0.95)";
            ctx.lineWidth = 1.75;
            ctx.setLineDash(state.tool === "eraser" ? [4, 3] : []);
            ctx.stroke();
            ctx.restore();
        }
    }

    function clientToClipPoint(clientX, clientY) {
        const rect = dom.previewCanvas.getBoundingClientRect();
        const { w, h } = getMaskDims();
        if (rect.width <= 0 || rect.height <= 0) return { x: 0, y: 0 };
        const x = clamp(((clientX - rect.left) / rect.width) * w, 0, w);
        const y = clamp(((clientY - rect.top) / rect.height) * h, 0, h);
        return { x, y };
    }

    function stampBrushStroke(canvas, fromPt, toPt, sizePx, erase) {
        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        ctx.save();
        ctx.globalCompositeOperation = erase ? "destination-out" : "source-over";
        ctx.strokeStyle = "#ffffff";
        ctx.fillStyle = "#ffffff";
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.lineWidth = Math.max(2, sizePx);
        ctx.beginPath();
        ctx.moveTo(fromPt.x, fromPt.y);
        ctx.lineTo(toPt.x, toPt.y);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(toPt.x, toPt.y, Math.max(1, sizePx / 2), 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
    }

    function fillMaskRect(canvas, ptA, ptB) {
        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        const x = Math.min(ptA.x, ptB.x);
        const y = Math.min(ptA.y, ptB.y);
        const bw = Math.abs(ptB.x - ptA.x);
        const bh = Math.abs(ptB.y - ptA.y);
        if (bw < 2 || bh < 2) return false;
        ctx.save();
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(x, y, bw, bh);
        ctx.restore();
        return true;
    }

    function renderTimeline() {
        if (!dom) return;
        const total = Math.max(1, state.clip.frames || 1);
        const maxF = Math.max(0, total - 1);
        const denom = Math.max(1, maxF);

        const inPct = clamp((state.inFrame / denom) * 100, 0, 100);
        const outPct = clamp((state.outFrame / denom) * 100, 0, 100);
        const headPct = clamp((state.currentFrame / denom) * 100, 0, 100);

        dom.tlDimLeft.style.width = `${inPct}%`;
        dom.tlDimRight.style.left = `${outPct}%`;
        dom.tlDimRight.style.width = `${Math.max(0, 100 - outPct)}%`;

        dom.tlActiveSpan.style.left = `${inPct}%`;
        dom.tlActiveSpan.style.width = `${Math.max(0, outPct - inPct)}%`;

        dom.tlHandleIn.style.left = `${inPct}%`;
        dom.tlHandleOut.style.left = `${outPct}%`;
        dom.tlPlayhead.style.left = `${headPct}%`;

        const spanLen = Math.max(0, state.outFrame - state.inFrame + 1);
        dom.spanSummary.textContent = `Active span: f${state.inFrame} \u2013 f${state.outFrame} (${spanLen}f \u00b7 ${fmtSec(spanLen, state.clip.fps)})`;
        dom.inInput.value = String(state.inFrame);
        dom.outInput.value = String(state.outFrame);

        dom.tlTickStart.textContent = "f0";
        dom.tlTickMid.textContent = `f${Math.round(maxF / 2)}`;
        dom.tlTickEnd.textContent = `f${maxF}`;

        // Render keyframe diamonds.
        while (dom.tlKeyframes.firstChild) {
            dom.tlKeyframes.removeChild(dom.tlKeyframes.firstChild);
        }
        for (const k of sortedKeyframeIndices()) {
            const pct = clamp((k / denom) * 100, 0, 100);
            const dot = el("button", "h3-sr-kf-diamond", "");
            dot.type = "button";
            dot.style.left = `${pct}%`;
            dot.title = `Jump to keyframe f${k}`;
            dot.setAttribute("aria-label", `Keyframe frame ${k}`);
            if (k === state.currentFrame) {
                dot.classList.add("is-current");
            }
            dot.addEventListener("click", (e) => {
                e.stopPropagation();
                stopPlayback();
                loadAndRenderFrame(k);
            });
            dom.tlKeyframes.appendChild(dot);
        }
    }

    function updateFilmstrip() {
        if (!dom) return;
        if (!state.clip.path) {
            dom.tlFilmstrip.removeAttribute("src");
            dom.tlFilmstrip.hidden = true;
            return;
        }
        dom.tlFilmstrip.hidden = false;
        dom.tlFilmstrip.src = `${API_BASE}/filmstrip?path=${encodeURIComponent(state.clip.path)}&mode=${encodeURIComponent(state.filmstripMode)}`;
    }

    function setSpanBounds(nextIn, nextOut) {
        const maxF = Math.max(0, (state.clip.frames || 1) - 1);
        let a = clamp(Math.round(nextIn), 0, maxF);
        let b = clamp(Math.round(nextOut), 0, maxF);
        if (a > b) {
            b = a;
        }
        state.inFrame = a;
        state.outFrame = b;
        if (state.mode === "bridge_bg_lock") {
            const leftOpts = state.clip.valid_left_cuts || [];
            const rightOpts = state.clip.valid_right_starts || [];
            if (leftOpts.includes(a)) state.leftCut = a;
            if (rightOpts.includes(b)) state.rightStart = b;
            syncPresetUI();
        }
        renderHud();
        renderTimeline();
    }

    function snapBridgeLeftCut(rawFrame) {
        const leftOpts = Array.isArray(state.clip.valid_left_cuts) ? state.clip.valid_left_cuts : [];
        if (leftOpts.length === 0) {
            return clamp(Math.round(rawFrame), 0, Math.max(0, state.rightStart - 1));
        }
        const earlier = leftOpts.filter((v) => v < state.rightStart);
        return closestValue(earlier.length > 0 ? earlier : leftOpts, rawFrame);
    }

    function snapBridgeRightStart(rawFrame) {
        const rightOpts = Array.isArray(state.clip.valid_right_starts) ? state.clip.valid_right_starts : [];
        if (rightOpts.length === 0) {
            return clamp(Math.round(rawFrame), state.leftCut + 1, Math.max(0, (state.clip.frames || 1) - 1));
        }
        const later = rightOpts.filter((v) => v > state.leftCut);
        return closestValue(later.length > 0 ? later : rightOpts, rawFrame);
    }

    function applyBridgeCutPoint(side, rawFrame, { preview = true } = {}) {
        if (side === "left") {
            const snapped = snapBridgeLeftCut(rawFrame);
            state.leftCut = snapped;
            state.inFrame = snapped;
            if (dom && dom.leftCutSelect) {
                dom.leftCutSelect.value = String(snapped);
            }
            updateBridgeDeltaReadout();
            renderTimeline();
            renderHud();
            if (preview && state.clip.path) {
                loadAndRenderFrame(Math.max(0, snapped - 1));
            }
            return snapped;
        }
        const snapped = snapBridgeRightStart(rawFrame);
        state.rightStart = snapped;
        state.outFrame = snapped;
        if (dom && dom.rightStartSelect) {
            dom.rightStartSelect.value = String(snapped);
        }
        updateBridgeDeltaReadout();
        renderTimeline();
        renderHud();
        if (preview && state.clip.path) {
            loadAndRenderFrame(snapped);
        }
        return snapped;
    }

    function setInFromCurrentFrame() {
        if (!state.clip.path) return;
        stopPlayback();
        if (state.mode === "bridge_bg_lock") {
            applyBridgeCutPoint("left", state.currentFrame, { preview: true });
            return;
        }
        setSpanBounds(state.currentFrame, Math.max(state.currentFrame, state.outFrame));
    }

    function setOutFromCurrentFrame() {
        if (!state.clip.path) return;
        stopPlayback();
        if (state.mode === "bridge_bg_lock") {
            applyBridgeCutPoint("right", state.currentFrame, { preview: true });
            return;
        }
        setSpanBounds(Math.min(state.inFrame, state.currentFrame), state.currentFrame);
    }

    function togglePlayback() {
        if (state.playing) {
            stopPlayback();
            return;
        }
        const total = Math.max(1, state.clip.frames || 1);
        if (total <= 1) return;
        state.playing = true;
        dom.playBtn.textContent = "Pause";
        dom.playBtn.classList.add("is-playing");
        const fps = Math.max(4, Math.min(60, state.clip.fps || 24));
        const intervalMs = Math.round(1000 / fps);
        state.playTimer = window.setInterval(() => {
            if (!state.open) {
                stopPlayback();
                return;
            }
            const lo = state.inFrame;
            const hi = state.outFrame;
            const inRange = state.currentFrame >= lo && state.currentFrame <= hi && hi > lo;
            let next = state.currentFrame + 1;
            if (inRange && next > hi) {
                next = lo;
            } else if (next >= total) {
                next = 0;
            }
            loadAndRenderFrame(next);
        }, intervalMs);
    }

    function stopPlayback() {
        if (state.playTimer !== null) {
            window.clearInterval(state.playTimer);
            state.playTimer = null;
        }
        state.playing = false;
        if (dom) {
            dom.playBtn.textContent = "Play";
            dom.playBtn.classList.remove("is-playing");
        }
    }

    function stepFrame(delta) {
        stopPlayback();
        loadAndRenderFrame(state.currentFrame + delta);
    }

    async function runSamSegmentAction(opts) {
        if (!state.clip.path || !state.capabilities.sam3_available || state.busy) return;
        const frame = state.currentFrame;
        const textVal = (opts && typeof opts.text === "string" ? opts.text : state.samPrompt).trim();
        const pts = opts && Array.isArray(opts.points)
            ? opts.points
            : (state.samPoints.get(frame) || []);
        const box = opts && Array.isArray(opts.box) ? opts.box : state.lastBox;

        if (!textVal && pts.length === 0 && !box) {
            state.samStatus = "Enter a text prompt, click a point, or draw a box first.";
            updateSamControlsState();
            return;
        }

        setBusy(true, "Segmenting\u2026");
        state.samStatus = `Segmenting frame f${frame}\u2026`;
        updateSamControlsState();
        try {
            const resp = await fetchJson(`${API_BASE}/sam_segment`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    path: state.clip.path,
                    frame,
                    text: textVal || null,
                    points: pts.length > 0 ? pts : null,
                    box: box || null,
                }),
            });
            const decoded = await decodeMaskBase64ToCanvas(resp.mask_b64);
            pushUndoSnapshot(frame);
            state.keyframes.set(frame, decoded);
            const pct = Number.isFinite(resp.coverage_pct) ? resp.coverage_pct.toFixed(1) : "?";
            state.samStatus = `f${frame} segmented (${pct}% area).`;
            setStatus("ok", `SAM3 segmented f${frame} (${pct}% area).`);
            renderHud();
            renderMaskOverlay();
            renderTimeline();
            updateUndoRedoButtons();
        } catch (err) {
            state.samStatus = err.message || "SAM3 segmentation failed.";
            setStatus("error", err.message || "SAM3 segmentation failed.");
        } finally {
            setBusy(false);
        }
    }

    async function runSamTrackAction() {
        if (!state.clip.path || !state.capabilities.sam3_available || state.busy) return;
        const seedFrame = clamp(state.currentFrame, state.inFrame, state.outFrame);
        const textVal = state.samPrompt.trim();
        const seedPts = state.samPoints.get(seedFrame) || state.samPoints.get(state.currentFrame) || [];
        if (!textVal && seedPts.length === 0 && !state.lastBox) {
            state.samStatus = "Provide a text prompt, seed click, or box before tracking.";
            updateSamControlsState();
            return;
        }

        setBusy(true, "Tracking\u2026");
        state.samStatus = `Tracking f${state.inFrame} \u2192 f${state.outFrame}\u2026`;
        updateSamControlsState();
        try {
            const resp = await fetchJson(`${API_BASE}/sam_track`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    path: state.clip.path,
                    in_frame: state.inFrame,
                    out_frame: state.outFrame,
                    text: textVal || null,
                    seed_frame: seedFrame,
                    seed_points: seedPts.length > 0 ? seedPts : null,
                    seed_box: state.lastBox || null,
                    step: 1,
                }),
            });
            const kfObj = resp.keyframes && typeof resp.keyframes === "object" ? resp.keyframes : {};
            const entries = Object.entries(kfObj);
            if (entries.length === 0) {
                state.samStatus = "No tracked masks returned.";
                setStatus("warn", "SAM3 tracking returned no keyframes.");
                return;
            }
            for (const [kStr, b64] of entries) {
                const kf = Number.parseInt(kStr, 10);
                if (!Number.isFinite(kf)) continue;
                const decoded = await decodeMaskBase64ToCanvas(b64);
                pushUndoSnapshot(kf);
                state.keyframes.set(kf, decoded);
            }
            state.trackingMode = "sam3";
            syncTrackingButtons();
            const count = Array.isArray(resp.tracked_frames) ? resp.tracked_frames.length : entries.length;
            const pct = Number.isFinite(resp.coverage_pct) ? resp.coverage_pct.toFixed(1) : "?";
            state.samStatus = `Tracked ${count} frames (${pct}% avg area).`;
            setStatus("ok", `SAM3 tracked ${count} frames across f${state.inFrame}\u2013f${state.outFrame}.`);
            renderHud();
            renderMaskOverlay();
            renderTimeline();
            updateUndoRedoButtons();
        } catch (err) {
            state.samStatus = err.message || "SAM3 tracking failed.";
            setStatus("error", err.message || "SAM3 tracking failed.");
        } finally {
            setBusy(false);
        }
    }

    async function runApplyAction() {
        if (state.busy) return;
        if (!state.clip.path) {
            setStatus("warn", "Load a .h3full or .h3cont file first.");
            return;
        }
        const isBridge = state.mode === "bridge_bg_lock";
        if (isBridge && state.rightStart <= state.leftCut) {
            setStatus("error", "Choose a Right resume frame after Left cut before applying Stretch / Insert.");
            return;
        }
        const keyframes = buildKeyframesPayload();
        const inF = isBridge ? state.leftCut : state.inFrame;
        const outF = isBridge ? state.rightStart : state.outFrame;

        setBusy(true, "Applying\u2026");
        setStatus("info", "Saving Spot-Repair job\u2026");
        try {
            const resp = await fetchJson(`${API_BASE}/apply`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    tab: state.tab,
                    path: state.clip.path,
                    mode: state.mode,
                    in_frame: inF,
                    out_frame: outF,
                    target_frames: isBridge ? state.targetFrames : null,
                    strength: Number(state.strength),
                    steps: Math.round(Number(state.steps)),
                    grow_px: Math.round(Number(state.growPx)),
                    feather_px: Math.round(Number(state.featherPx)),
                    temporal_fade: Math.round(Number(state.temporalFade)),
                    invert: Boolean(state.invert),
                    pin_audio: Boolean(state.pinAudio),
                    lock_background: Boolean(state.lockBackground),
                    tracking_mode: state.trackingMode,
                    keyframes: state.mode === "audio_repair" ? {} : keyframes,
                }),
            });

            renderArmedBadge(state.tab, {
                armed: Boolean(resp.armed !== false),
                mode: resp.mode || state.mode,
                summary: resp.summary || `${safeBasename(resp.basename || state.clip.basename)} armed`,
                basename: safeBasename(resp.basename || state.clip.basename),
                fallback_note: resp.fallback_note || null,
            });

            if (isBridge) {
                const syncBtn = document.getElementById(`${state.tab}_h3_sr_sync_bridge`);
                if (syncBtn && !syncBtn.disabled) {
                    syncBtn.click();
                }
            }

            if (resp.fallback_note) {
                setStatus("warn", String(resp.fallback_note));
            }
            closeModal({ restoreFocus: true });
        } catch (err) {
            setStatus("error", err.message || "Failed to apply Spot-Repair job.");
        } finally {
            setBusy(false);
        }
    }

    function renderArmedBadge(tab, info) {
        const container = document.getElementById(`${tab}_h3_spot_repair_badge`);
        armedBadges[tab] = info && info.armed ? info : null;
        if (!container) return;

        while (container.firstChild) {
            container.removeChild(container.firstChild);
        }
        if (!info || !info.armed) {
            container.hidden = true;
            container.classList.remove("is-armed");
            return;
        }

        container.hidden = false;
        container.classList.add("is-armed");

        const pill = el("div", "h3-sr-armed-pill");
        pill.dataset.mode = info.mode || "repair";

        const dot = el("span", "h3-sr-armed-dot", "");
        const tag = el(
            "span",
            "h3-sr-armed-tag",
            info.mode === "bridge_bg_lock"
                ? "Stretch"
                : info.mode === "controlnet"
                    ? "ControlNet"
                    : info.mode === "audio_repair"
                        ? "Audio Repair"
                        : "Spot-Repair"
        );
        const rawSummary = String(info.summary || safeBasename(info.basename) || "").trim();
        const cleanedSummary = rawSummary
            .replace(/^(?:Spot-Repair|Audio\s+Repair|Stretch(?:\s+Bridge)?|ControlNet)\s*[:·—–-]?\s*/i, "")
            .trim() || safeBasename(info.basename);
        const summary = el("span", "h3-sr-armed-summary", cleanedSummary);

        const editBtn = el("button", "h3-sr-armed-btn", "Edit");
        editBtn.type = "button";
        editBtn.title = "Re-open Spot-Repair & Stretch Studio";
        editBtn.addEventListener("click", (e) => {
            e.preventDefault();
            openStudio(tab, editBtn);
        });

        const clearBtn = el("button", "h3-sr-armed-btn h3-sr-armed-clear", "Clear");
        clearBtn.type = "button";
        clearBtn.title = "Clear armed Spot-Repair job";
        clearBtn.addEventListener("click", async (e) => {
            e.preventDefault();
            clearBtn.disabled = true;
            try {
                await fetchJson(`${API_BASE}/clear`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ tab }),
                });
                renderArmedBadge(tab, { armed: false });
            } catch {
                clearBtn.disabled = false;
            }
        });

        pill.appendChild(dot);
        pill.appendChild(tag);
        pill.appendChild(summary);
        pill.appendChild(editBtn);
        pill.appendChild(clearBtn);
        container.appendChild(pill);

        if (info.fallback_note) {
            const note = el("span", "h3-sr-armed-fallback", String(info.fallback_note));
            container.appendChild(note);
        }
    }

    async function hydrateStatus(tab) {
        if (hydratedTabs.has(tab)) return;
        const container = document.getElementById(`${tab}_h3_spot_repair_badge`);
        if (!container) return;
        hydratedTabs.add(tab);
        try {
            const data = await fetchJson(`${API_BASE}/status?tab=${encodeURIComponent(tab)}`);
            renderArmedBadge(tab, data);
        } catch {
            // Silently ignore if backend routes are not mounted yet.
        }
    }

    async function refreshStatus(tab) {
        try {
            const data = await fetchJson(`${API_BASE}/status?tab=${encodeURIComponent(tab)}`);
            renderArmedBadge(tab, data);
        } catch {
            // Silently ignore if backend routes are not mounted yet.
        }
    }

    function onGlobalKeyDown(e) {
        if (!state.open) return;

        if (e.key === "Escape") {
            e.preventDefault();
            e.stopPropagation();
            if (typeof e.stopImmediatePropagation === "function") e.stopImmediatePropagation();
            closeModal({ restoreFocus: true });
            return;
        }

        const mod = e.ctrlKey || e.metaKey;
        const keyLower = String(e.key || "").toLowerCase();
        const editingText = isEditableTarget(e.target);

        if (mod && (keyLower === "z" || keyLower === "y")) {
            // Never let undo/redo leak to Forge, SAM3, or Prompt Enhancer underneath.
            e.stopPropagation();
            if (typeof e.stopImmediatePropagation === "function") e.stopImmediatePropagation();
            if (!editingText) {
                e.preventDefault();
                if (keyLower === "y" || (keyLower === "z" && e.shiftKey)) {
                    redoCurrentFrame();
                } else {
                    undoCurrentFrame();
                }
            }
            return;
        }

        if (editingText) {
            return;
        }

        if (e.key === "\\") {
            e.preventDefault();
            e.stopPropagation();
            if (typeof e.stopImmediatePropagation === "function") e.stopImmediatePropagation();
            if (!e.repeat && !state.peekClean) {
                state.peekClean = true;
                renderMaskOverlay();
                renderHud();
            }
            return;
        }

        if (e.key === " " || e.code === "Space") {
            if (!state.clip.path) return;
            e.preventDefault();
            e.stopPropagation();
            if (typeof e.stopImmediatePropagation === "function") e.stopImmediatePropagation();
            togglePlayback();
            return;
        }

        if (e.key === ",") {
            if (!state.clip.path) return;
            e.preventDefault();
            e.stopPropagation();
            if (typeof e.stopImmediatePropagation === "function") e.stopImmediatePropagation();
            stepFrame(-1);
            return;
        }

        if (e.key === ".") {
            if (!state.clip.path) return;
            e.preventDefault();
            e.stopPropagation();
            if (typeof e.stopImmediatePropagation === "function") e.stopImmediatePropagation();
            stepFrame(1);
            return;
        }

        if (e.key === "ArrowLeft") {
            if (!state.clip.path) return;
            e.preventDefault();
            e.stopPropagation();
            if (typeof e.stopImmediatePropagation === "function") e.stopImmediatePropagation();
            stepFrame(e.shiftKey ? -17 : -1);
            return;
        }

        if (e.key === "ArrowRight") {
            if (!state.clip.path) return;
            e.preventDefault();
            e.stopPropagation();
            if (typeof e.stopImmediatePropagation === "function") e.stopImmediatePropagation();
            stepFrame(e.shiftKey ? 17 : 1);
            return;
        }

        if (e.key === "[") {
            if (!state.clip.path) return;
            e.preventDefault();
            e.stopPropagation();
            if (typeof e.stopImmediatePropagation === "function") e.stopImmediatePropagation();
            setInFromCurrentFrame();
            return;
        }

        if (e.key === "]") {
            if (!state.clip.path) return;
            e.preventDefault();
            e.stopPropagation();
            if (typeof e.stopImmediatePropagation === "function") e.stopImmediatePropagation();
            setOutFromCurrentFrame();
        }
    }

    function onGlobalKeyUp(e) {
        if (!state.open) return;
        if (e.key === "\\" && state.peekClean) {
            e.preventDefault();
            e.stopPropagation();
            state.peekClean = false;
            renderMaskOverlay();
            renderHud();
        }
    }

    function clearDragHighlight() {
        dragDepth = 0;
        if (dom && dom.modal) {
            dom.modal.classList.remove("is-drag-over");
        }
    }

    function onWindowBlur() {
        clearDragHighlight();
        if (state.open && state.peekClean) {
            state.peekClean = false;
            renderMaskOverlay();
            renderHud();
        }
    }

    function makeSliderRow(labelText, min, max, step, value, onInput) {
        const row = el("div", "h3-sr-slider-row");
        const head = el("div", "h3-sr-slider-head");
        const label = el("label", "h3-sr-label", labelText);
        const valEl = el("span", "h3-sr-val", String(value));
        const slider = el("input", "h3-sr-range");
        slider.type = "range";
        slider.min = String(min);
        slider.max = String(max);
        slider.step = String(step);
        slider.value = String(value);
        const id = `h3-sr-rng-${labelText.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`;
        slider.id = id;
        label.setAttribute("for", id);
        slider.addEventListener("input", () => onInput(slider.value));
        head.appendChild(label);
        head.appendChild(valEl);
        row.appendChild(head);
        row.appendChild(slider);
        return { row, slider, valEl };
    }

    function makeCheckRow(id, labelText, checked, onChange) {
        const wrap = el("label", "h3-sr-check");
        wrap.setAttribute("for", id);
        const input = el("input", "h3-sr-checkbox");
        input.type = "checkbox";
        input.id = id;
        input.checked = Boolean(checked);
        input.addEventListener("change", () => onChange(Boolean(input.checked)));
        const span = el("span", "h3-sr-check-text", labelText);
        wrap.appendChild(input);
        wrap.appendChild(span);
        return { wrap, input };
    }

    function buildModalDom() {
        if (dom) return dom;

        const modal = el("div", "h3-sr-modal");
        modal.id = "h3-spot-repair-modal";
        modal.setAttribute("role", "dialog");
        modal.setAttribute("aria-modal", "true");
        modal.setAttribute("aria-label", "H3 Spot-Repair and Stretch Studio");
        modal.hidden = true;

        const backdrop = el("div", "h3-sr-backdrop");
        backdrop.addEventListener("click", (e) => {
            if (e.target === backdrop) {
                closeModal({ restoreFocus: true });
            }
        });

        const shell = el("div", "h3-sr-shell");

        // 1. Top Bar
        const topbar = el("header", "h3-sr-topbar");

        const brand = el("div", "h3-sr-brand");
        const brandPill = el("span", "h3-sr-brand-pill", "H3");
        const title = el("h2", "h3-sr-title", "Spot-Repair & Stretch Studio");
        const clipChip = el("span", "h3-sr-clip-chip");
        clipChip.id = "h3-sr-clip-chip";
        const clipName = el("span", "h3-sr-clip-name", "clip");
        const clipMeta = el("span", "h3-sr-clip-meta", "");
        clipChip.appendChild(clipName);
        clipChip.appendChild(clipMeta);
        brand.appendChild(brandPill);
        brand.appendChild(title);
        brand.appendChild(clipChip);

        const loadFileBtn = el("button", "h3-sr-btn h3-sr-btn-sm h3-sr-load-file-btn", "Load file\u2026");
        loadFileBtn.type = "button";
        loadFileBtn.id = "h3-sr-load-file";
        loadFileBtn.title = "Load a local .h3full.safetensors or .h3cont.safetensors file";

        const fileInput = document.createElement("input");
        fileInput.type = "file";
        fileInput.id = "h3-sr-file-input";
        fileInput.accept = ".safetensors";
        fileInput.hidden = true;

        loadFileBtn.addEventListener("click", () => {
            if (!state.busy || state.loadingClip) fileInput.click();
        });
        fileInput.addEventListener("change", () => {
            const file = fileInput.files && fileInput.files[0];
            fileInput.value = "";
            if (file) handleUploadFile(file);
        });

        brand.appendChild(loadFileBtn);
        brand.appendChild(fileInput);

        const presetsGroup = el("div", "h3-sr-presets");
        presetsGroup.setAttribute("role", "group");
        presetsGroup.setAttribute("aria-label", "Edit mode preset");
        const presetButtons = {};
        for (const p of PRESETS) {
            const btn = el("button", "h3-sr-preset-btn", p.label);
            btn.type = "button";
            btn.dataset.preset = p.id;
            btn.title = p.hint;
            btn.addEventListener("click", () => {
                state.mode = p.id;
                state.strength = p.defaults.strength;
                state.steps = p.defaults.steps;
                state.growPx = p.defaults.growPx;
                state.featherPx = p.defaults.featherPx;
                state.temporalFade = p.defaults.temporalFade;
                if (p.id === "bridge_bg_lock") {
                    populateBridgeSelects();
                    state.inFrame = state.leftCut;
                    state.outFrame = state.rightStart;
                }
                syncControlValues();
                syncPresetUI();
                renderTimeline();
                renderHud();
            });
            presetButtons[p.id] = btn;
            presetsGroup.appendChild(btn);
        }

        const actions = el("div", "h3-sr-actions");
        const cancelBtn = el("button", "h3-sr-btn h3-sr-btn-ghost", "Cancel");
        cancelBtn.type = "button";
        cancelBtn.id = "h3-sr-cancel-btn";
        cancelBtn.addEventListener("click", () => closeModal({ restoreFocus: true }));

        const applyBtn = el("button", "h3-sr-btn h3-sr-btn-primary", "Apply to H3");
        applyBtn.type = "button";
        applyBtn.id = "h3-sr-apply-btn";
        applyBtn.addEventListener("click", () => runApplyAction());

        actions.appendChild(cancelBtn);
        actions.appendChild(applyBtn);

        topbar.appendChild(brand);
        topbar.appendChild(presetsGroup);
        topbar.appendChild(actions);

        // Flexible inline status banner (never clips errors)
        const statusBar = el("div", "h3-sr-status-bar");
        statusBar.id = "h3-sr-status-bar";
        statusBar.hidden = true;
        const statusText = el("span", "h3-sr-status-text", "");
        statusText.id = "h3-sr-status-text";
        statusBar.appendChild(statusText);

        // 2. Main 3-Column Body
        const body = el("div", "h3-sr-body");

        // Left Rail: Mask Tools & Tracking
        const leftRail = el("aside", "h3-sr-rail h3-sr-rail-left");

        const toolsCard = el("section", "h3-sr-card");
        toolsCard.appendChild(el("div", "h3-sr-card-title", "Mask Tools"));

        const toolGrid = el("div", "h3-sr-tool-grid");
        const toolButtons = {};
        for (const t of TOOLS) {
            const btn = el("button", "h3-sr-tool-btn", t.label);
            btn.type = "button";
            btn.dataset.tool = t.id;
            btn.title = t.title;
            btn.addEventListener("click", () => {
                if (btn.disabled) return;
                state.tool = t.id;
                syncToolButtons();
                if (t.id === "sam_text" && !samTextInput.disabled) {
                    samTextInput.focus();
                }
            });
            toolButtons[t.id] = btn;
            toolGrid.appendChild(btn);
        }
        toolsCard.appendChild(toolGrid);

        // SAM3 Text prompt row
        const samTextWrap = el("div", "h3-sr-sam-text-wrap");
        const samTextLabel = el("label", "h3-sr-label", "SAM3 Text Prompt");
        samTextLabel.setAttribute("for", "h3-sr-sam-text-input");
        const samTextRow = el("div", "h3-sr-sam-text-row");
        const samTextInput = el("input", "h3-sr-input");
        samTextInput.type = "text";
        samTextInput.id = "h3-sr-sam-text-input";
        samTextInput.placeholder = "e.g. left hand";
        samTextInput.addEventListener("input", () => {
            state.samPrompt = samTextInput.value;
        });
        samTextInput.addEventListener("keydown", (e) => {
            if (e.key === "Enter") {
                e.preventDefault();
                runSamSegmentAction({ text: samTextInput.value });
            }
        });
        const samSegmentBtn = el("button", "h3-sr-btn h3-sr-btn-accent", "Segment");
        samSegmentBtn.type = "button";
        samSegmentBtn.id = "h3-sr-sam-segment-btn";
        samSegmentBtn.addEventListener("click", () => runSamSegmentAction({ text: samTextInput.value }));
        samTextRow.appendChild(samTextInput);
        samTextRow.appendChild(samSegmentBtn);
        samTextWrap.appendChild(samTextLabel);
        samTextWrap.appendChild(samTextRow);
        toolsCard.appendChild(samTextWrap);

        // SAM3 Click toggle row
        const samClickRow = el("div", "h3-sr-seg-row");
        samClickRow.id = "h3-sr-sam-click-row";
        const samIncBtn = el("button", "h3-sr-seg-btn is-include", "+ Include");
        samIncBtn.type = "button";
        samIncBtn.addEventListener("click", () => {
            state.samPointLabel = 1;
            syncToolButtons();
        });
        const samExcBtn = el("button", "h3-sr-seg-btn is-exclude", "\u2212 Exclude");
        samExcBtn.type = "button";
        samExcBtn.addEventListener("click", () => {
            state.samPointLabel = 0;
            syncToolButtons();
        });
        samClickRow.appendChild(samIncBtn);
        samClickRow.appendChild(samExcBtn);
        toolsCard.appendChild(samClickRow);

        // Brush Size slider
        const brushRow = makeSliderRow("Brush Size", 4, 120, 2, state.brushSize, (v) => {
            state.brushSize = clamp(Math.round(Number(v)), 4, 120);
            syncControlValues();
            renderPreviewOverlay();
        });
        brushRow.row.classList.add("h3-sr-brush-row");
        toolsCard.appendChild(brushRow.row);

        // Undo / Redo / Clear Frame row
        const editActions = el("div", "h3-sr-btn-row");
        const undoBtn = el("button", "h3-sr-btn h3-sr-btn-sm", "Undo");
        undoBtn.type = "button";
        undoBtn.title = "Undo mask change (Ctrl+Z)";
        undoBtn.addEventListener("click", () => undoCurrentFrame());

        const redoBtn = el("button", "h3-sr-btn h3-sr-btn-sm", "Redo");
        redoBtn.type = "button";
        redoBtn.title = "Redo mask change (Ctrl+Shift+Z)";
        redoBtn.addEventListener("click", () => redoCurrentFrame());

        const clearFrameBtn = el("button", "h3-sr-btn h3-sr-btn-sm h3-sr-btn-danger-ghost", "Clear Frame");
        clearFrameBtn.type = "button";
        clearFrameBtn.addEventListener("click", () => clearCurrentFrameMask());

        editActions.appendChild(undoBtn);
        editActions.appendChild(redoBtn);
        editActions.appendChild(clearFrameBtn);
        toolsCard.appendChild(editActions);

        const samDisabledNote = el("div", "h3-sr-notice h3-sr-notice-muted", "");
        samDisabledNote.id = "h3-sr-sam-disabled-note";
        samDisabledNote.hidden = true;
        toolsCard.appendChild(samDisabledNote);

        // Tracking Card
        const trackCard = el("section", "h3-sr-card");
        trackCard.appendChild(el("div", "h3-sr-card-title", "Tracking Mode"));

        const trackSeg = el("div", "h3-sr-seg-row");
        const trackModeButtons = {};
        const trackModes = [
            ["static", "Static", "Hold one mask across [In, Out]"],
            ["keyframes", "Keys", "Keyframes \u2014 paint multiple frames across [In, Out]"],
            ["sam3", "SAM3", "SAM3 Track \u2014 auto-propagate mask across [In, Out]"],
        ];
        for (const [id, lbl, tip] of trackModes) {
            const btn = el("button", "h3-sr-seg-btn", lbl);
            btn.type = "button";
            btn.dataset.track = id;
            btn.title = tip;
            btn.addEventListener("click", () => {
                if (btn.disabled) return;
                state.trackingMode = id;
                syncTrackingButtons();
                renderHud();
                renderMaskOverlay();
            });
            trackModeButtons[id] = btn;
            trackSeg.appendChild(btn);
        }
        trackCard.appendChild(trackSeg);

        const samTrackBtn = el("button", "h3-sr-btn h3-sr-btn-accent h3-sr-btn-full", "Track In \u2192 Out");
        samTrackBtn.type = "button";
        samTrackBtn.id = "h3-sr-sam-track-btn";
        samTrackBtn.addEventListener("click", () => runSamTrackAction());
        trackCard.appendChild(samTrackBtn);

        const samStatusLine = el("div", "h3-sr-sam-status", "");
        samStatusLine.id = "h3-sr-sam-status";
        trackCard.appendChild(samStatusLine);

        leftRail.appendChild(toolsCard);
        leftRail.appendChild(trackCard);

        // Center Canvas
        const center = el("main", "h3-sr-center");
        const hud = el("div", "h3-sr-hud");
        const hudFrame = el("span", "h3-sr-hud-pill h3-sr-mono", "f0 / 73 (0.00s)");
        hudFrame.id = "h3-sr-hud-frame";
        const hudSource = el("span", "h3-sr-hud-pill h3-sr-hud-source", "No mask yet");
        hudSource.id = "h3-sr-hud-source";
        const hudPeek = el("span", "h3-sr-hud-pill h3-sr-hud-hint", "Hold \\ to peek");
        hud.appendChild(hudFrame);
        hud.appendChild(hudSource);
        hud.appendChild(hudPeek);

        const canvasWrap = el("div", "h3-sr-canvas-wrap");
        const canvasStage = el("div", "h3-sr-canvas-stage");
        canvasStage.id = "h3-sr-canvas-stage";
        const videoCanvas = el("canvas", "h3-sr-canvas h3-sr-video-canvas");
        videoCanvas.id = "h3-sr-video-canvas";
        const maskCanvas = el("canvas", "h3-sr-canvas h3-sr-mask-canvas");
        maskCanvas.id = "h3-sr-mask-canvas";
        const previewCanvas = el("canvas", "h3-sr-canvas h3-sr-preview-canvas");
        previewCanvas.id = "h3-sr-preview-canvas";

        canvasStage.appendChild(videoCanvas);
        canvasStage.appendChild(maskCanvas);
        canvasStage.appendChild(previewCanvas);
        canvasWrap.appendChild(canvasStage);

        const emptyState = el("div", "h3-sr-empty-state");
        emptyState.id = "h3-sr-empty-state";
        emptyState.hidden = true;
        const emptyTitle = el("div", "h3-sr-empty-title", "Drop a .h3full / .h3cont file here or click Load file\u2026");
        const emptySub = el("div", "h3-sr-empty-sub", "Supports saved MiniMax H3 latent checkpoints (.h3full.safetensors, .h3cont.safetensors).");
        const emptyLoadBtn = el("button", "h3-sr-btn h3-sr-btn-accent", "Load file\u2026");
        emptyLoadBtn.type = "button";
        emptyLoadBtn.id = "h3-sr-empty-load-file";
        emptyLoadBtn.addEventListener("click", () => {
            if (!state.busy || state.loadingClip) fileInput.click();
        });
        emptyState.appendChild(emptyTitle);
        emptyState.appendChild(emptySub);
        emptyState.appendChild(emptyLoadBtn);
        canvasWrap.appendChild(emptyState);

        center.appendChild(hud);
        center.appendChild(canvasWrap);

        // Pointer interaction on preview canvas
        previewCanvas.addEventListener("pointerdown", (e) => {
            if (e.button !== 0 || state.busy) return;
            const pt = clientToClipPoint(e.clientX, e.clientY);
            state.hoverPos = pt;
            if (state.tool === "sam_click") {
                if (!state.capabilities.sam3_available) return;
                const { w, h } = getMaskDims();
                const normPt = {
                    x: Number(clamp(pt.x / w, 0, 1).toFixed(4)),
                    y: Number(clamp(pt.y / h, 0, 1).toFixed(4)),
                    label: state.samPointLabel === 0 ? 0 : 1,
                };
                const list = state.samPoints.get(state.currentFrame) || [];
                list.push(normPt);
                state.samPoints.set(state.currentFrame, list);
                renderPreviewOverlay();
                runSamSegmentAction({ points: list });
                return;
            }
            if (state.tool === "brush" || state.tool === "eraser") {
                previewCanvas.setPointerCapture(e.pointerId);
                state.dragMode = state.tool;
                state.lastBrushPt = pt;
                pushUndoSnapshot(state.currentFrame);
                const mc = ensureFrameMaskCanvas(state.currentFrame);
                stampBrushStroke(mc, pt, pt, state.brushSize, state.tool === "eraser");
                renderHud();
                renderMaskOverlay();
                renderTimeline();
                return;
            }
            if (state.tool === "box") {
                previewCanvas.setPointerCapture(e.pointerId);
                state.dragMode = "box";
                state.dragStart = pt;
                state.dragCurrent = pt;
                renderPreviewOverlay();
            }
        });

        previewCanvas.addEventListener("pointermove", (e) => {
            const pt = clientToClipPoint(e.clientX, e.clientY);
            state.hoverPos = pt;
            if (state.dragMode === "brush" || state.dragMode === "eraser") {
                const mc = ensureFrameMaskCanvas(state.currentFrame);
                stampBrushStroke(mc, state.lastBrushPt || pt, pt, state.brushSize, state.dragMode === "eraser");
                state.lastBrushPt = pt;
                renderMaskOverlay();
            } else if (state.dragMode === "box") {
                state.dragCurrent = pt;
            }
            renderPreviewOverlay();
        });

        const endCanvasPointer = (e) => {
            if (state.dragMode === "box" && state.dragStart && state.dragCurrent) {
                const { w, h } = getMaskDims();
                const x1 = Math.min(state.dragStart.x, state.dragCurrent.x);
                const y1 = Math.min(state.dragStart.y, state.dragCurrent.y);
                const x2 = Math.max(state.dragStart.x, state.dragCurrent.x);
                const y2 = Math.max(state.dragStart.y, state.dragCurrent.y);
                if (x2 - x1 >= 3 && y2 - y1 >= 3) {
                    pushUndoSnapshot(state.currentFrame);
                    const mc = ensureFrameMaskCanvas(state.currentFrame);
                    fillMaskRect(mc, state.dragStart, state.dragCurrent);
                    state.lastBox = [
                        Number((x1 / w).toFixed(4)),
                        Number((y1 / h).toFixed(4)),
                        Number((x2 / w).toFixed(4)),
                        Number((y2 / h).toFixed(4)),
                    ];
                    renderHud();
                    renderMaskOverlay();
                    renderTimeline();
                }
            } else if (state.dragMode === "eraser") {
                const mc = state.keyframes.get(state.currentFrame);
                if (mc && !hasAnyNonZeroAlpha(mc)) {
                    state.keyframes.delete(state.currentFrame);
                    renderHud();
                    renderTimeline();
                }
            }
            if (e && previewCanvas.hasPointerCapture && e.pointerId !== undefined) {
                try {
                    if (previewCanvas.hasPointerCapture(e.pointerId)) {
                        previewCanvas.releasePointerCapture(e.pointerId);
                    }
                } catch {
                    // ignore
                }
            }
            state.dragMode = null;
            state.dragStart = null;
            state.dragCurrent = null;
            state.lastBrushPt = null;
            renderPreviewOverlay();
            updateUndoRedoButtons();
        };

        previewCanvas.addEventListener("pointerup", endCanvasPointer);
        previewCanvas.addEventListener("pointercancel", endCanvasPointer);
        previewCanvas.addEventListener("pointerleave", () => {
            if (!state.dragMode) {
                state.hoverPos = null;
                renderPreviewOverlay();
            }
        });

        // Right Rail: Refinement, Engine & Contextual Preset Panel
        const rightRail = el("aside", "h3-sr-rail h3-sr-rail-right");

        const presetCard = el("section", "h3-sr-card");
        presetCard.appendChild(el("div", "h3-sr-card-title", "Engine Mode"));
        const presetHint = el("div", "h3-sr-hint", "");
        presetCard.appendChild(presetHint);

        // ControlNet contextual panel
        const controlPanel = el("div", "h3-sr-context-panel");
        controlPanel.id = "h3-sr-controlnet-panel";
        controlPanel.hidden = true;
        const controlBadge = el("div", "h3-sr-notice", "");
        controlBadge.id = "h3-sr-controlnet-badge";
        controlPanel.appendChild(controlBadge);
        presetCard.appendChild(controlPanel);

        // Stretch / Insert (Bridge) contextual panel
        const bridgePanel = el("div", "h3-sr-context-panel h3-sr-bridge-panel");
        bridgePanel.id = "h3-sr-bridge-panel";
        bridgePanel.hidden = true;

        const bridgeGrid = el("div", "h3-sr-select-grid");
        const leftCutWrap = el("div", "h3-sr-field");
        const leftCutLabel = el("label", "h3-sr-label", "Left cut");
        leftCutLabel.setAttribute("for", "h3-sr-left-cut");
        const leftCutSelect = el("select", "h3-sr-select");
        leftCutSelect.id = "h3-sr-left-cut";
        leftCutSelect.addEventListener("change", () => {
            stopPlayback();
            state.leftCut = Number.parseInt(leftCutSelect.value, 10) || 0;
            state.inFrame = state.leftCut;
            updateBridgeDeltaReadout();
            renderTimeline();
            renderHud();
            if (state.clip.path) {
                loadAndRenderFrame(Math.max(0, state.leftCut - 1));
            }
        });
        leftCutWrap.appendChild(leftCutLabel);
        leftCutWrap.appendChild(leftCutSelect);

        const rightStartWrap = el("div", "h3-sr-field");
        const rightStartLabel = el("label", "h3-sr-label", "Right resume");
        rightStartLabel.setAttribute("for", "h3-sr-right-start");
        const rightStartSelect = el("select", "h3-sr-select");
        rightStartSelect.id = "h3-sr-right-start";
        rightStartSelect.addEventListener("change", () => {
            stopPlayback();
            state.rightStart = Number.parseInt(rightStartSelect.value, 10) || 0;
            state.outFrame = state.rightStart;
            updateBridgeDeltaReadout();
            renderTimeline();
            renderHud();
            if (state.clip.path) {
                loadAndRenderFrame(state.rightStart);
            }
        });
        rightStartWrap.appendChild(rightStartLabel);
        rightStartWrap.appendChild(rightStartSelect);

        bridgeGrid.appendChild(leftCutWrap);
        bridgeGrid.appendChild(rightStartWrap);
        bridgePanel.appendChild(bridgeGrid);

        const targetWrap = el("div", "h3-sr-field");
        const targetLabel = el("label", "h3-sr-label", "Target Bridge frames (17k+5)");
        targetLabel.setAttribute("for", "h3-sr-target-frames");
        const targetFramesSelect = el("select", "h3-sr-select");
        targetFramesSelect.id = "h3-sr-target-frames";
        targetFramesSelect.addEventListener("change", () => {
            state.targetFrames = Number.parseInt(targetFramesSelect.value, 10) || 90;
            updateBridgeDeltaReadout();
        });
        targetWrap.appendChild(targetLabel);
        targetWrap.appendChild(targetFramesSelect);
        bridgePanel.appendChild(targetWrap);

        const bridgeDeltaText = el("div", "h3-sr-bridge-delta", "");
        bridgeDeltaText.id = "h3-sr-bridge-delta";
        bridgePanel.appendChild(bridgeDeltaText);

        const lockBgCheck = makeCheckRow(
            "h3-sr-lock-bg",
            "Lock static background",
            state.lockBackground,
            (checked) => {
                state.lockBackground = checked;
            }
        );
        bridgePanel.appendChild(lockBgCheck.wrap);
        bridgePanel.appendChild(
            el("div", "h3-sr-tip", "Best on locked/static cameras; uncheck if camera pans.")
        );
        presetCard.appendChild(bridgePanel);

        // Mask Refinement card
        const refineCard = el("section", "h3-sr-card");
        refineCard.appendChild(el("div", "h3-sr-card-title", "Mask Refinement"));

        const growRow = makeSliderRow("Grow / Shrink px", -24, 32, 1, state.growPx, (v) => {
            state.growPx = clamp(Math.round(Number(v)), -24, 32);
            syncControlValues();
        });
        const featherRow = makeSliderRow("Edge Feather px", 0, 32, 1, state.featherPx, (v) => {
            state.featherPx = clamp(Math.round(Number(v)), 0, 32);
            syncControlValues();
        });
        const fadeRow = makeSliderRow("Temporal Fade f", 0, 12, 1, state.temporalFade, (v) => {
            state.temporalFade = clamp(Math.round(Number(v)), 0, 12);
            syncControlValues();
        });
        const invertCheck = makeCheckRow("h3-sr-invert", "Invert Mask", state.invert, (checked) => {
            state.invert = checked;
            renderMaskOverlay();
        });

        refineCard.appendChild(growRow.row);
        refineCard.appendChild(featherRow.row);
        refineCard.appendChild(fadeRow.row);
        refineCard.appendChild(invertCheck.wrap);

        // Generation card
        const genCard = el("section", "h3-sr-card");
        genCard.appendChild(el("div", "h3-sr-card-title", "Generation Controls"));

        const strengthRow = makeSliderRow("Denoise strength", 0.15, 1.0, 0.01, state.strength, (v) => {
            state.strength = clamp(Number(v), 0.15, 1.0);
            syncControlValues();
        });
        const stepsRow = makeSliderRow("Refine steps", 1, 8, 1, state.steps, (v) => {
            state.steps = clamp(Math.round(Number(v)), 1, 8);
            syncControlValues();
        });
        const pinAudioCheck = makeCheckRow("h3-sr-pin-audio", "Pin audio", state.pinAudio, (checked) => {
            state.pinAudio = checked;
        });
        const pinAudioNote = el("div", "h3-sr-tip", "");

        genCard.appendChild(strengthRow.row);
        genCard.appendChild(stepsRow.row);
        genCard.appendChild(pinAudioCheck.wrap);
        genCard.appendChild(pinAudioNote);

        rightRail.appendChild(presetCard);
        rightRail.appendChild(refineCard);
        rightRail.appendChild(genCard);

        body.appendChild(leftRail);
        body.appendChild(center);
        body.appendChild(rightRail);

        // 3. Bottom Timeline
        const timeline = el("div", "h3-sr-timeline");
        timeline.setAttribute("role", "region");
        timeline.setAttribute("aria-label", "Clip timeline");

        const transport = el("div", "h3-sr-transport");
        const playBtn = el("button", "h3-sr-btn h3-sr-btn-sm h3-sr-play-btn", "Play");
        playBtn.type = "button";
        playBtn.title = "Play / Pause (Space)";
        playBtn.addEventListener("click", () => togglePlayback());

        const prevBtn = el("button", "h3-sr-btn h3-sr-btn-sm", "< Frame");
        prevBtn.type = "button";
        prevBtn.title = "Previous frame (,)";
        prevBtn.addEventListener("click", () => stepFrame(-1));

        const nextBtn = el("button", "h3-sr-btn h3-sr-btn-sm", "Frame >");
        nextBtn.type = "button";
        nextBtn.title = "Next frame (.)";
        nextBtn.addEventListener("click", () => stepFrame(1));

        const setInBtn = el("button", "h3-sr-btn h3-sr-btn-sm h3-sr-set-bound-btn", "Set In [");
        setInBtn.type = "button";
        setInBtn.id = "h3-sr-set-in-btn";
        setInBtn.title = "Set In frame to current frame ([)";
        setInBtn.addEventListener("click", () => setInFromCurrentFrame());

        const setOutBtn = el("button", "h3-sr-btn h3-sr-btn-sm h3-sr-set-bound-btn", "Set Out ]");
        setOutBtn.type = "button";
        setOutBtn.id = "h3-sr-set-out-btn";
        setOutBtn.title = "Set Out frame to current frame (])";
        setOutBtn.addEventListener("click", () => setOutFromCurrentFrame());

        const spanSummary = el("span", "h3-sr-span-summary h3-sr-mono", "Active span: f0 \u2013 f72");

        const rangeInputs = el("div", "h3-sr-range-inputs");
        const inLbl = el("label", "h3-sr-inline-label", "In");
        inLbl.setAttribute("for", "h3-sr-in-frame");
        const inInput = el("input", "h3-sr-num");
        inInput.type = "number";
        inInput.id = "h3-sr-in-frame";
        inInput.min = "0";
        inInput.addEventListener("change", () => {
            const val = Number.parseInt(inInput.value, 10);
            if (!Number.isFinite(val)) return;
            if (state.mode === "bridge_bg_lock") {
                applyBridgeCutPoint("left", val, { preview: true });
            } else {
                setSpanBounds(val, Math.max(val, state.outFrame));
            }
        });

        const outLbl = el("label", "h3-sr-inline-label", "Out");
        outLbl.setAttribute("for", "h3-sr-out-frame");
        const outInput = el("input", "h3-sr-num");
        outInput.type = "number";
        outInput.id = "h3-sr-out-frame";
        outInput.min = "0";
        outInput.addEventListener("change", () => {
            const val = Number.parseInt(outInput.value, 10);
            if (!Number.isFinite(val)) return;
            if (state.mode === "bridge_bg_lock") {
                applyBridgeCutPoint("right", val, { preview: true });
            } else {
                setSpanBounds(Math.min(state.inFrame, val), val);
            }
        });

        rangeInputs.appendChild(inLbl);
        rangeInputs.appendChild(inInput);
        rangeInputs.appendChild(outLbl);
        rangeInputs.appendChild(outInput);

        transport.appendChild(playBtn);
        transport.appendChild(prevBtn);
        transport.appendChild(nextBtn);
        transport.appendChild(setInBtn);
        transport.appendChild(setOutBtn);
        transport.appendChild(spanSummary);
        transport.appendChild(rangeInputs);

        // Track
        const tlTrack = el("div", "h3-sr-tl-track");
        tlTrack.id = "h3-sr-tl-track";

        const tlFilmstrip = document.createElement("img");
        tlFilmstrip.className = "h3-sr-tl-filmstrip";
        tlFilmstrip.alt = "Clip timeline filmstrip";
        tlFilmstrip.draggable = false;
        tlFilmstrip.addEventListener("load", () => {
            tlFilmstrip.hidden = false;
        });
        tlFilmstrip.addEventListener("error", () => {
            tlFilmstrip.hidden = true;
        });

        const tlDimLeft = el("div", "h3-sr-tl-dim h3-sr-tl-dim-left");
        const tlDimRight = el("div", "h3-sr-tl-dim h3-sr-tl-dim-right");
        const tlActiveSpan = el("div", "h3-sr-tl-active");
        const tlKeyframes = el("div", "h3-sr-tl-keyframes");
        const tlHandleIn = el("div", "h3-sr-tl-handle h3-sr-tl-handle-in");
        tlHandleIn.title = "Drag to set In frame";
        const tlHandleOut = el("div", "h3-sr-tl-handle h3-sr-tl-handle-out");
        tlHandleOut.title = "Drag to set Out frame";
        const tlPlayhead = el("div", "h3-sr-tl-playhead");

        tlTrack.appendChild(tlFilmstrip);
        tlTrack.appendChild(tlDimLeft);
        tlTrack.appendChild(tlDimRight);
        tlTrack.appendChild(tlActiveSpan);
        tlTrack.appendChild(tlKeyframes);
        tlTrack.appendChild(tlHandleIn);
        tlTrack.appendChild(tlHandleOut);
        tlTrack.appendChild(tlPlayhead);

        const tlTicks = el("div", "h3-sr-tl-ticks h3-sr-mono");
        const tlTickStart = el("span", "", "f0");
        const tlTickMid = el("span", "", "f36");
        const tlTickEnd = el("span", "", "f72");
        tlTicks.appendChild(tlTickStart);
        tlTicks.appendChild(tlTickMid);
        tlTicks.appendChild(tlTickEnd);

        const frameFromTrackClientX = (clientX) => {
            const rect = tlTrack.getBoundingClientRect();
            const maxF = Math.max(0, (state.clip.frames || 1) - 1);
            if (rect.width <= 0) return 0;
            const frac = clamp((clientX - rect.left) / rect.width, 0, 1);
            return Math.round(frac * maxF);
        };

        const bindHandleDrag = (node, mode) => {
            node.addEventListener("pointerdown", (e) => {
                e.preventDefault();
                e.stopPropagation();
                stopPlayback();
                node.setPointerCapture(e.pointerId);
                state.dragMode = mode;
            });
            node.addEventListener("pointermove", (e) => {
                if (state.dragMode !== mode) return;
                const f = frameFromTrackClientX(e.clientX);
                if (state.mode === "bridge_bg_lock") {
                    if (mode === "timeline_in") {
                        applyBridgeCutPoint("left", f, { preview: true });
                    } else {
                        applyBridgeCutPoint("right", f, { preview: true });
                    }
                    return;
                }
                if (mode === "timeline_in") {
                    setSpanBounds(Math.min(f, state.outFrame), state.outFrame);
                } else {
                    setSpanBounds(state.inFrame, Math.max(f, state.inFrame));
                }
            });
            const end = (e) => {
                if (state.dragMode === mode) {
                    state.dragMode = null;
                    try {
                        if (node.hasPointerCapture && node.hasPointerCapture(e.pointerId)) {
                            node.releasePointerCapture(e.pointerId);
                        }
                    } catch {
                        // ignore
                    }
                }
            };
            node.addEventListener("pointerup", end);
            node.addEventListener("pointercancel", end);
        };

        bindHandleDrag(tlHandleIn, "timeline_in");
        bindHandleDrag(tlHandleOut, "timeline_out");

        tlTrack.addEventListener("wheel", (e) => {
            if (!state.clip.path) return;
            e.preventDefault();
            e.stopPropagation();
            stopPlayback();
            const rawDelta = Math.abs(e.deltaY) >= Math.abs(e.deltaX) ? e.deltaY : e.deltaX;
            if (!rawDelta) return;
            const step = e.shiftKey ? 17 : 1;
            stepFrame(rawDelta > 0 ? step : -step);
        }, { passive: false });

        tlTrack.addEventListener("pointerdown", (e) => {
            if (e.target === tlHandleIn || e.target === tlHandleOut) return;
            stopPlayback();
            tlTrack.setPointerCapture(e.pointerId);
            state.dragMode = "timeline_head";
            loadAndRenderFrame(frameFromTrackClientX(e.clientX));
        });
        tlTrack.addEventListener("pointermove", (e) => {
            if (state.dragMode !== "timeline_head") return;
            loadAndRenderFrame(frameFromTrackClientX(e.clientX));
        });
        const endHeadDrag = (e) => {
            if (state.dragMode === "timeline_head") {
                state.dragMode = null;
                try {
                    if (tlTrack.hasPointerCapture && tlTrack.hasPointerCapture(e.pointerId)) {
                        tlTrack.releasePointerCapture(e.pointerId);
                    }
                } catch {
                    // ignore
                }
            }
        };
        tlTrack.addEventListener("pointerup", endHeadDrag);
        tlTrack.addEventListener("pointercancel", endHeadDrag);

        timeline.appendChild(transport);
        timeline.appendChild(tlTrack);
        timeline.appendChild(tlTicks);

        shell.appendChild(topbar);
        shell.appendChild(statusBar);
        shell.appendChild(body);
        shell.appendChild(timeline);
        backdrop.appendChild(shell);
        modal.appendChild(backdrop);

        const isFileDragEvent = (e) => {
            if (!e || !e.dataTransfer) return false;
            const types = e.dataTransfer.types;
            if (!types) return false;
            return Array.from(types).includes("Files");
        };
        modal.addEventListener("dragenter", (e) => {
            if (!state.open || !isFileDragEvent(e)) return;
            e.preventDefault();
            dragDepth += 1;
            modal.classList.add("is-drag-over");
        });
        modal.addEventListener("dragover", (e) => {
            if (!state.open || !isFileDragEvent(e)) return;
            e.preventDefault();
            e.dataTransfer.dropEffect = "copy";
            modal.classList.add("is-drag-over");
        });
        modal.addEventListener("dragleave", (e) => {
            if (!state.open || !isFileDragEvent(e)) return;
            e.preventDefault();
            dragDepth = Math.max(0, dragDepth - 1);
            if (dragDepth === 0) {
                modal.classList.remove("is-drag-over");
            }
        });
        modal.addEventListener("drop", (e) => {
            if (!state.open) return;
            e.preventDefault();
            e.stopPropagation();
            clearDragHighlight();
            const dt = e.dataTransfer;
            const file = dt && dt.files && dt.files[0];
            if (file) {
                handleUploadFile(file);
            }
        });

        document.body.appendChild(modal);

        dom = {
            modal,
            shell,
            clipChip,
            clipName,
            clipMeta,
            loadFileBtn,
            fileInput,
            emptyState,
            emptyLoadBtn,
            presetButtons,
            presetHint,
            cancelBtn,
            applyBtn,
            statusBar,
            statusText,
            toolButtons,
            samTextInput,
            samSegmentBtn,
            samClickRow,
            samIncBtn,
            samExcBtn,
            brushSizeRow: brushRow.row,
            brushSizeSlider: brushRow.slider,
            brushSizeVal: brushRow.valEl,
            undoBtn,
            redoBtn,
            clearFrameBtn,
            samDisabledNote,
            trackModeButtons,
            samTrackBtn,
            samStatusLine,
            hudFrame,
            hudSource,
            hudPeek,
            canvasWrap,
            canvasStage,
            videoCanvas,
            maskCanvas,
            previewCanvas,
            controlPanel,
            controlBadge,
            bridgePanel,
            leftCutSelect,
            rightStartSelect,
            targetFramesSelect,
            bridgeDeltaText,
            lockBgCheck: lockBgCheck.input,
            growSlider: growRow.slider,
            growVal: growRow.valEl,
            featherSlider: featherRow.slider,
            featherVal: featherRow.valEl,
            temporalFadeSlider: fadeRow.slider,
            temporalFadeVal: fadeRow.valEl,
            invertCheck: invertCheck.input,
            strengthSlider: strengthRow.slider,
            strengthVal: strengthRow.valEl,
            stepsSlider: stepsRow.slider,
            stepsVal: stepsRow.valEl,
            pinAudioCheck: pinAudioCheck.input,
            pinAudioNote,
            playBtn,
            setInBtn,
            setOutBtn,
            spanSummary,
            inInput,
            outInput,
            tlTrack,
            tlFilmstrip,
            tlDimLeft,
            tlDimRight,
            tlActiveSpan,
            tlKeyframes,
            tlHandleIn,
            tlHandleOut,
            tlPlayhead,
            tlTickStart,
            tlTickMid,
            tlTickEnd,
        };

        if (typeof window.ResizeObserver === "function") {
            resizeObs = new window.ResizeObserver(() => fitStageSize());
            resizeObs.observe(canvasWrap);
        } else {
            window.addEventListener("resize", fitStageSize);
        }

        return dom;
    }

    function resetClipRuntimeState() {
        stopPlayback();
        state.keyframes = new Map();
        state.undoStacks = new Map();
        state.redoStacks = new Map();
        state.samPoints = new Map();
        state.frameImgCache = new Map();
        state.lastBox = null;
        state.hoverPos = null;
        state.dragMode = null;
        state.dragStart = null;
        state.dragCurrent = null;
        state.lastBrushPt = null;
        state.peekClean = false;
        state.samStatus = "";
        state.samPrompt = "";
        if (dom) {
            dom.samTextInput.value = "";
        }
    }

    function enterEmptyClipState() {
        resetClipRuntimeState();
        state.clip = {
            path: "",
            basename: "No clip loaded",
            width: 640,
            height: 384,
            frames: 1,
            fps: state.capabilities.default_fps || 24,
            valid_left_cuts: [],
            valid_right_starts: [],
            has_mp4: false,
            has_audio: false,
            armed_job: null,
        };
        state.inFrame = 0;
        state.outFrame = 0;
        state.currentFrame = 0;
        state.leftCut = 0;
        state.rightStart = 0;
        state.pinAudio = false;
        if (dom) {
            dom.clipName.textContent = "No clip loaded";
            dom.clipMeta.textContent = "";
            dom.clipChip.removeAttribute("title");
            dom.canvasStage.hidden = true;
            dom.emptyState.hidden = false;
            dom.tlFilmstrip.removeAttribute("src");
            dom.tlFilmstrip.hidden = true;
            syncControlValues();
            syncToolButtons();
            syncTrackingButtons();
            syncPresetUI();
            renderHud();
            renderTimeline();
            updateUndoRedoButtons();
            updateSamControlsState();
        }
    }

    function applyInspectedClip(inspected) {
        resetClipRuntimeState();

        const frames = Math.max(1, Number(inspected.frames) || 1);
        const fps = Number(inspected.fps) || state.capabilities.default_fps || 24;
        const width = Math.max(16, Number(inspected.width) || 640);
        const height = Math.max(16, Number(inspected.height) || 384);
        const basename = safeBasename(inspected.basename || inspected.path || "clip");

        state.clip = {
            path: String(inspected.path || ""),
            basename,
            width,
            height,
            frames,
            fps,
            valid_left_cuts: Array.isArray(inspected.valid_left_cuts) ? inspected.valid_left_cuts : [],
            valid_right_starts: Array.isArray(inspected.valid_right_starts) ? inspected.valid_right_starts : [],
            has_mp4: Boolean(inspected.has_mp4),
            has_audio: Boolean(inspected.has_audio),
            armed_job: inspected.armed_job || null,
        };

        const maxF = Math.max(0, frames - 1);
        state.inFrame = Math.min(maxF, Math.max(0, Math.round(maxF * 0.25)));
        state.outFrame = Math.max(state.inFrame, Math.min(maxF, Math.round(maxF * 0.75)));
        state.currentFrame = Math.round((state.inFrame + state.outFrame) / 2);
        state.pinAudio = Boolean(state.clip.has_audio);

        // Seed Stretch cut points from backend valid cuts if available.
        if (state.clip.valid_left_cuts.length > 0) {
            state.leftCut = closestValue(state.clip.valid_left_cuts, state.inFrame);
        } else {
            state.leftCut = state.inFrame;
        }
        if (state.clip.valid_right_starts.length > 0) {
            const later = state.clip.valid_right_starts.filter((v) => v > state.leftCut);
            state.rightStart = closestValue(later.length > 0 ? later : state.clip.valid_right_starts, state.outFrame);
        } else {
            state.rightStart = state.outFrame;
        }
        state.targetFrames = chooseDefaultBridgeTarget(Math.max(0, state.rightStart - state.leftCut));

        // If an armed job exists on this clip, hydrate its mode & key params.
        const armed = inspected.armed_job;
        if (armed && typeof armed === "object") {
            if (
                armed.mode === "repair"
                || armed.mode === "audio_repair"
                || armed.mode === "controlnet"
                || armed.mode === "bridge_bg_lock"
            ) {
                state.mode = armed.mode;
            }
            if (Number.isFinite(Number(armed.in_frame))) state.inFrame = clamp(armed.in_frame, 0, maxF);
            if (Number.isFinite(Number(armed.out_frame))) state.outFrame = clamp(armed.out_frame, state.inFrame, maxF);
            if (state.mode === "bridge_bg_lock") {
                state.leftCut = state.inFrame;
                state.rightStart = state.outFrame;
            }
            if (Number.isFinite(Number(armed.strength))) state.strength = clamp(armed.strength, 0.15, 1.0);
            if (Number.isFinite(Number(armed.steps))) state.steps = clamp(Math.round(armed.steps), 1, 8);
            if (Number.isFinite(Number(armed.target_frames))) state.targetFrames = Number(armed.target_frames);
            if (typeof armed.lock_background === "boolean") state.lockBackground = armed.lock_background;
            if (typeof armed.invert === "boolean") state.invert = armed.invert;
        }

        dom.clipName.textContent = basename;
        dom.clipMeta.textContent = `\u00b7 ${width}\u00d7${height} \u00b7 ${frames}f`;
        dom.clipChip.title = `${basename} \u00b7 ${width}\u00d7${height} \u00b7 ${frames}f`;
        dom.emptyState.hidden = true;
        dom.canvasStage.hidden = false;

        syncCanvasDimensions();
        syncControlValues();
        syncToolButtons();
        syncTrackingButtons();
        syncPresetUI();
        updateSamControlsState();
        updateFilmstrip();
        loadAndRenderFrame(state.currentFrame);
    }

    async function handleUploadFile(file) {
        if (!file || (state.busy && !state.loadingClip)) return;
        const displayName = safeBasename(file.name);
        if (!isValidLatentFilename(displayName)) {
            setStatus(
                "error",
                `Unsupported file "${displayName}". Choose a .h3full.safetensors or .h3cont.safetensors file.`
            );
            return;
        }
        if (Number(file.size) <= 0) {
            setStatus("error", `File "${displayName}" is empty.`);
            return;
        }
        if (Number(file.size) > MAX_UPLOAD_BYTES) {
            setStatus("error", `File "${displayName}" exceeds the 1 GiB upload limit.`);
            return;
        }

        const myGen = ++state.loadGen;
        state.loadingClip = true;
        setBusy(true, "Loading\u2026");
        setStatus("info", `Loading ${displayName}...`);
        try {
            const inspected = await fetchJson(`${API_BASE}/upload`, {
                method: "POST",
                headers: {
                    "Content-Type": "application/octet-stream",
                    "X-H3-Filename": encodeURIComponent(displayName),
                    "X-H3-Tab": state.tab,
                },
                body: file,
            });
            if (myGen !== state.loadGen) return;
            applyInspectedClip(inspected);
            setStatus("ok", `Loaded ${safeBasename(inspected.basename || displayName)}.`);
        } catch (err) {
            if (myGen !== state.loadGen) return;
            setStatus("error", err.message || `Could not load ${displayName}.`);
        } finally {
            if (myGen === state.loadGen) {
                state.loadingClip = false;
                setBusy(false);
            }
        }
    }

    async function openStudio(tab, triggerEl) {
        buildModalDom();
        clearDragHighlight();
        resetClipRuntimeState();

        const myGen = ++state.loadGen;
        state.open = true;
        state.tab = tab === "img2img" ? "img2img" : "txt2img";
        state.lastTriggerEl = triggerEl || document.activeElement || null;

        dom.modal.hidden = false;
        dom.modal.classList.add("is-open");
        document.body.classList.add("h3-sr-modal-open");

        window.addEventListener("keydown", onGlobalKeyDown, true);
        window.addEventListener("keyup", onGlobalKeyUp, true);
        window.addEventListener("blur", onWindowBlur);

        state.loadingClip = true;
        setStatus("info", "Inspecting saved latent\u2026");
        setBusy(true, "Loading\u2026");
        dom.clipName.textContent = "Loading\u2026";
        dom.clipMeta.textContent = "";
        dom.clipChip.removeAttribute("title");
        dom.canvasStage.hidden = true;
        dom.emptyState.hidden = true;

        try {
            const capsPromise = fetchJson(`${API_BASE}/capabilities`).catch(() => ({
                sam3_available: false,
                sam3_text_available: false,
                fun_controlnet_models: [],
                default_fps: 24,
            }));
            const initialSource = readRecentLatentValue(state.tab) || readFallbackSourceFileName(state.tab);
            const inspectPromise = fetchJson(`${API_BASE}/inspect`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ path: initialSource, tab: state.tab }),
            }).then(
                (data) => ({ ok: true, data }),
                (err) => ({ ok: false, err })
            );

            const [caps, inspectRes] = await Promise.all([capsPromise, inspectPromise]);

            state.capabilities = {
                sam3_available: Boolean(caps.sam3_available),
                sam3_text_available: caps.sam3_text_available !== false && Boolean(caps.sam3_available),
                fun_controlnet_models: Array.isArray(caps.fun_controlnet_models) ? caps.fun_controlnet_models : [],
                default_fps: Number(caps.default_fps) || 24,
            };

            if (myGen !== state.loadGen) return;

            if (inspectRes.ok) {
                applyInspectedClip(inspectRes.data);
                setStatus("", "");
            } else {
                const err = inspectRes.err;
                enterEmptyClipState();
                if (!initialSource && (err.status === 400 || err.status === 404)) {
                    setStatus("", "");
                } else if (err.status === 400 || err.status === 404) {
                    setStatus("warn", err.message || "Drop a .h3full / .h3cont file here or click Load file\u2026");
                } else {
                    setStatus("error", err.message || "Could not inspect latent clip.");
                }
            }
        } catch (err) {
            if (myGen !== state.loadGen) return;
            enterEmptyClipState();
            setStatus("error", err.message || "Could not inspect latent clip.");
        } finally {
            if (myGen === state.loadGen) {
                state.loadingClip = false;
                setBusy(false);
                if (dom && state.open) {
                    if (state.clip.path) {
                        dom.cancelBtn.focus();
                    } else if (dom.loadFileBtn) {
                        dom.loadFileBtn.focus();
                    }
                }
            }
        }
    }

    function closeModal(opts) {
        if (!state.open) return;
        stopPlayback();
        clearDragHighlight();
        state.open = false;
        state.loadGen += 1;
        state.loadingClip = false;
        setBusy(false);
        state.peekClean = false;

        window.removeEventListener("keydown", onGlobalKeyDown, true);
        window.removeEventListener("keyup", onGlobalKeyUp, true);
        window.removeEventListener("blur", onWindowBlur);

        if (dom) {
            dom.modal.classList.remove("is-open");
            dom.modal.hidden = true;
        }
        document.body.classList.remove("h3-sr-modal-open");

        if (opts && opts.restoreFocus && state.lastTriggerEl && typeof state.lastTriggerEl.focus === "function") {
            try {
                state.lastTriggerEl.focus();
            } catch {
                // ignore focus errors on detached Gradio buttons
            }
        }
    }

    if (!window.__h3SpotRepairDelegated) {
        window.__h3SpotRepairDelegated = true;
        document.addEventListener("click", (e) => {
            const target = e.target && e.target.nodeType === 1 ? e.target : e.target?.parentElement;
            if (!target || typeof target.closest !== "function") return;
            const btn = target.closest("#txt2img_h3_route_spot_repair, #img2img_h3_route_spot_repair");
            if (!btn || btn.disabled) return;
            e.preventDefault();
            const tab = btn.id.startsWith("img2img_") ? "img2img" : "txt2img";
            openStudio(tab, btn);
        });
    }

    let qrToastTimer = null;
    const qrBoundTargets = new WeakSet();
    const qrDepthByEl = new Map();

    function showQrToast(kind, message) {
        let toast = document.getElementById("h3-sr-qr-toast");
        if (!toast) {
            toast = el("div", "h3-drop-toast");
            toast.id = "h3-sr-qr-toast";
            toast.setAttribute("role", "status");
            toast.setAttribute("aria-live", "polite");
            document.body.appendChild(toast);
        }
        toast.dataset.kind = kind || "info";
        toast.textContent = String(message || "");
        toast.classList.add("is-visible");
        if (qrToastTimer !== null) {
            window.clearTimeout(qrToastTimer);
        }
        qrToastTimer = window.setTimeout(() => {
            toast.classList.remove("is-visible");
            qrToastTimer = null;
        }, 3400);
    }

    function clearQrDropHighlights() {
        for (const node of qrDepthByEl.keys()) {
            qrDepthByEl.set(node, 0);
            node.classList.remove("h3-qr-drop-active");
        }
    }

    function isFileDrag(e) {
        if (!e || !e.dataTransfer || !e.dataTransfer.types) return false;
        return Array.from(e.dataTransfer.types).includes("Files");
    }

    async function handleQuickRouteDrop(tab, file) {
        if (!file) return;
        const displayName = safeBasename(file.name);
        if (!isValidLatentFilename(displayName)) {
            showQrToast(
                "warn",
                `Drop a .h3full.safetensors or .h3cont.safetensors file here (ignored "${displayName}").`
            );
            return;
        }
        if (Number(file.size) <= 0) {
            showQrToast("warn", `File "${displayName}" is empty.`);
            return;
        }
        if (Number(file.size) > MAX_UPLOAD_BYTES) {
            showQrToast("warn", `File "${displayName}" exceeds the 1 GiB upload limit.`);
            return;
        }

        showQrToast("info", `Adding ${displayName} to Recent latents\u2026`);
        try {
            const resp = await fetchJson(`${API_BASE}/upload`, {
                method: "POST",
                headers: {
                    "Content-Type": "application/octet-stream",
                    "X-H3-Filename": encodeURIComponent(displayName),
                    "X-H3-Tab": tab,
                    "X-H3-Add-Recent": "1",
                },
                body: file,
            });
            const refreshBtn = document.getElementById(`${tab}_h3_recent_refresh`);
            if (refreshBtn && !refreshBtn.disabled) {
                refreshBtn.click();
            }
            showQrToast("ok", `Added ${safeBasename(resp.basename || displayName)} to Recent latents.`);
        } catch (err) {
            showQrToast("warn", err.message || `Could not add ${displayName}.`);
        }
    }

    function attachQrDropListeners(node, tab) {
        if (!node || qrBoundTargets.has(node) || node.dataset.h3QrDropBound === "1") return;
        qrBoundTargets.add(node);
        node.dataset.h3QrDropBound = "1";
        qrDepthByEl.set(node, 0);

        node.addEventListener("dragenter", (e) => {
            if (!isFileDrag(e)) return;
            e.preventDefault();
            e.stopPropagation();
            const next = (qrDepthByEl.get(node) || 0) + 1;
            qrDepthByEl.set(node, next);
            node.classList.add("h3-qr-drop-active");
        });
        node.addEventListener("dragover", (e) => {
            if (!isFileDrag(e)) return;
            e.preventDefault();
            e.stopPropagation();
            e.dataTransfer.dropEffect = "copy";
            node.classList.add("h3-qr-drop-active");
        });
        node.addEventListener("dragleave", (e) => {
            if (!isFileDrag(e)) return;
            e.preventDefault();
            e.stopPropagation();
            const next = Math.max(0, (qrDepthByEl.get(node) || 0) - 1);
            qrDepthByEl.set(node, next);
            if (next === 0) {
                node.classList.remove("h3-qr-drop-active");
            }
        });
        node.addEventListener("drop", (e) => {
            if (!isFileDrag(e)) return;
            e.preventDefault();
            e.stopPropagation();
            qrDepthByEl.set(node, 0);
            node.classList.remove("h3-qr-drop-active");
            const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
            if (file) {
                handleQuickRouteDrop(tab, file);
            }
        });
    }

    function bindQuickRouteDropTargets() {
        for (const tab of TABS) {
            const row = document.getElementById(`${tab}_h3_quick_route_row`);
            if (row) {
                attachQrDropListeners(row, tab);
            }
            const picker = document.getElementById(`${tab}_h3_recent_latent`);
            if (picker && !(row && row.contains(picker))) {
                attachQrDropListeners(picker, tab);
            }
            const tabRoot = document.getElementById(`tab_${tab}`);
            if (tabRoot) {
                for (const extraRow of tabRoot.querySelectorAll(".h3-quick-route")) {
                    attachQrDropListeners(extraRow, tab);
                }
            }
        }
    }

    if (!window.__h3QrDropBlurBound) {
        window.__h3QrDropBlurBound = true;
        window.addEventListener("blur", clearQrDropHighlights);
    }

    function syncBadges() {
        syncQueued = false;
        bindQuickRouteDropTargets();
        for (const tab of TABS) {
            hydrateStatus(tab);
            for (const suffix of ["h3_trim_audio_repair", "h3_trim_clear_repair"]) {
                const btn = document.getElementById(`${tab}_${suffix}`);
                if (btn && !btn.dataset.h3SrWired) {
                    btn.dataset.h3SrWired = "1";
                    btn.addEventListener("click", () => {
                        window.setTimeout(() => refreshStatus(tab), 350);
                    });
                }
            }
            const container = document.getElementById(`${tab}_h3_spot_repair_badge`);
            if (container && armedBadges[tab] && !container.firstChild) {
                renderArmedBadge(tab, armedBadges[tab]);
            }
        }
    }

    function scheduleSync() {
        if (syncQueued) return;
        syncQueued = true;
        window.requestAnimationFrame(syncBadges);
    }

    if (typeof window.onUiLoaded === "function") {
        window.onUiLoaded(scheduleSync);
    }
    if (typeof window.onUiUpdate === "function") {
        window.onUiUpdate(scheduleSync);
    }
    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", scheduleSync);
    } else {
        scheduleSync();
    }

    globalThis.__h3SpotRepairStudio = {
        open: openStudio,
        close: () => closeModal({ restoreFocus: true }),
        isOpen: () => Boolean(state.open),
        computeBridgeMath,
        getStateSnapshot: () => ({
            open: state.open,
            tab: state.tab,
            clipLoaded: Boolean(state.clip.path),
            basename: state.clip.basename,
            mode: state.mode,
            tool: state.tool,
            trackingMode: state.trackingMode,
            currentFrame: state.currentFrame,
            inFrame: state.inFrame,
            outFrame: state.outFrame,
            leftCut: state.leftCut,
            rightStart: state.rightStart,
            targetFrames: state.targetFrames,
            lockBackground: state.lockBackground,
            peekClean: state.peekClean,
            keyframeCount: state.keyframes.size,
            sam3Available: state.capabilities.sam3_available,
        }),
    };
})();
