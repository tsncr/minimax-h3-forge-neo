(function () {
    "use strict";

    const MAX_JSON_BYTES = 2 * 1024 * 1024;
    const MAX_MOOV_BYTES = 16 * 1024 * 1024;
    const MAX_TOP_BOXES = 256;
    const MAX_CHILD_BOXES = 256;
    const RECONSTRUCT_KEYS = ["frames", "seed", "steps", "width", "height", "sampler", "include_audio"];
    const INFOTEXT_MARKERS = ["Steps: ", "H3 Frames: ", "Negative prompt: "];

    const utf8Decoder = new TextDecoder("utf-8", { fatal: false });
    const utf16beDecoder = new TextDecoder("utf-16be", { fatal: false });

    function readType(view, offset) {
        return String.fromCharCode(
            view.getUint8(offset),
            view.getUint8(offset + 1),
            view.getUint8(offset + 2),
            view.getUint8(offset + 3)
        );
    }

    function parseBoxHeader(view, relOffset, absPos, totalLimit) {
        if (relOffset + 8 > view.byteLength || absPos + 8 > totalLimit) return null;
        const size = view.getUint32(relOffset, false);
        const type = readType(view, relOffset + 4);
        let headerLen = 8;
        let boxEnd;
        if (size === 0) {
            boxEnd = totalLimit;
        } else if (size === 1) {
            if (relOffset + 16 > view.byteLength || absPos + 16 > totalLimit) return null;
            const hi = view.getUint32(relOffset + 8, false);
            const lo = view.getUint32(relOffset + 12, false);
            const large = hi * 4294967296 + lo;
            if (!Number.isSafeInteger(large) || large < 16) return null;
            headerLen = 16;
            boxEnd = absPos + large;
        } else {
            if (size < 8) return null;
            boxEnd = absPos + size;
        }
        if (boxEnd > totalLimit || boxEnd <= absPos) return null;
        return { type, dataStart: absPos + headerLen, boxEnd };
    }

    function iterBoxes(view, start, end, budget) {
        const boxes = [];
        let pos = Math.max(0, start);
        const limit = Math.min(view.byteLength, end);
        let count = 0;
        while (pos + 8 <= limit && count < MAX_CHILD_BOXES) {
            if (budget) {
                if (budget.remaining <= 0) break;
                budget.remaining -= 1;
            }
            const box = parseBoxHeader(view, pos, pos, limit);
            if (!box) break;
            boxes.push(box);
            pos = box.boxEnd;
            count += 1;
        }
        return boxes;
    }

    function decodeIlstData(view, bytes, start, end, budget) {
        const children = iterBoxes(view, start, end, budget);
        for (const box of children) {
            if (box.type !== "data") continue;
            if (box.boxEnd - box.dataStart < 8) continue;
            const payloadLen = box.boxEnd - (box.dataStart + 8);
            if (payloadLen <= 0 || payloadLen > MAX_JSON_BYTES) continue;
            const typeIndicator = view.getUint32(box.dataStart, false);
            const payload = bytes.subarray(box.dataStart + 8, box.boxEnd);
            let text = "";
            if (typeIndicator === 1) {
                text = utf8Decoder.decode(payload).trim();
            } else if (typeIndicator === 2) {
                text = utf16beDecoder.decode(payload).trim();
            } else {
                continue;
            }
            if (text) return text;
        }
        return null;
    }

    function decodeQtString(view, bytes, start, end) {
        if (end - start < 4) return null;
        const length = view.getUint16(start, false);
        const textStart = start + 4;
        const textEnd = textStart + length;
        if (length === 0 || length > MAX_JSON_BYTES || textEnd > end) return null;
        const text = utf8Decoder.decode(bytes.subarray(textStart, textEnd)).trim();
        return text || null;
    }

    function scanIlst(view, bytes, start, end, budget) {
        let comment = null;
        let description = null;
        const items = iterBoxes(view, start, end, budget);
        for (const item of items) {
            if (item.type === "\u00a9cmt" && comment === null) {
                comment = decodeIlstData(view, bytes, item.dataStart, item.boxEnd, budget);
            } else if (item.type === "\u00a9des" && description === null) {
                description = decodeIlstData(view, bytes, item.dataStart, item.boxEnd, budget);
            }
        }
        return { comment, description };
    }

    function scanMeta(view, bytes, start, end, budget) {
        const offsets = end - start >= 4 ? [start + 4, start] : [start];
        let descFallback = null;
        for (const offset of offsets) {
            let sawIlst = false;
            const children = iterBoxes(view, offset, end, budget);
            for (const box of children) {
                if (box.type !== "ilst") continue;
                sawIlst = true;
                const { comment, description } = scanIlst(view, bytes, box.dataStart, box.boxEnd, budget);
                if (comment) return { comment, description: description || descFallback };
                if (description && descFallback === null) descFallback = description;
            }
            if (sawIlst) return { comment: null, description: descFallback };
        }
        return { comment: null, description: descFallback };
    }

    function parseMoovBytes(bytes) {
        const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
        const budget = { remaining: MAX_CHILD_BOXES * 4 };
        let descFallback = null;
        let qtFallback = null;
        const moovChildren = iterBoxes(view, 0, bytes.byteLength, budget);
        for (const child of moovChildren) {
            if (child.type !== "udta") continue;
            const udtaChildren = iterBoxes(view, child.dataStart, child.boxEnd, budget);
            for (const item of udtaChildren) {
                if (item.type === "meta") {
                    const { comment, description } = scanMeta(view, bytes, item.dataStart, item.boxEnd, budget);
                    if (comment) return comment;
                    if (description && descFallback === null) descFallback = description;
                } else if (item.type === "\u00a9cmt" && qtFallback === null) {
                    qtFallback = decodeQtString(view, bytes, item.dataStart, item.boxEnd);
                }
            }
        }
        return descFallback || qtFallback;
    }

    async function readMp4CommentFromFile(file) {
        if (!file || typeof file.slice !== "function" || typeof file.size !== "number") {
            return null;
        }
        let pos = 0;
        let count = 0;
        while (pos + 8 <= file.size && count < MAX_TOP_BOXES) {
            const headEnd = Math.min(file.size, pos + 16);
            const headBuf = await file.slice(pos, headEnd).arrayBuffer();
            const box = parseBoxHeader(new DataView(headBuf), 0, pos, file.size);
            if (!box) return null;
            if (box.type === "moov") {
                const moovSize = box.boxEnd - box.dataStart;
                if (moovSize > 0 && moovSize <= MAX_MOOV_BYTES) {
                    const moovBuf = await file.slice(box.dataStart, box.boxEnd).arrayBuffer();
                    const comment = parseMoovBytes(new Uint8Array(moovBuf));
                    if (comment) return comment;
                }
            }
            pos = box.boxEnd;
            count += 1;
        }
        return null;
    }

    function looksLikeInfotext(text) {
        return typeof text === "string" && INFOTEXT_MARKERS.some((marker) => text.includes(marker));
    }

    function isFiniteNumber(value) {
        return typeof value === "number" && Number.isFinite(value);
    }

    function isSafeInt(value) {
        return typeof value === "number" && Number.isSafeInteger(value);
    }

    function singleLine(value) {
        return String(value).replace(/[\r\n]+/g, " ").trim().replace(/\s+/g, " ");
    }

    const EXTRA_INFOTEXT_FIELDS = [
        ["video_hires", "H3 2-Stage"],
        ["temporal_desmear", "H3 De-Smear"],
        ["attention_mode", "H3 Attention"],
        ["continuation", "H3 Continuation"],
    ];

    function reconstructInfotext(obj) {
        if (!obj || typeof obj !== "object" || Array.isArray(obj)) return null;
        if (typeof obj.prompt !== "string") return null;
        if (!RECONSTRUCT_KEYS.some((key) => Object.prototype.hasOwnProperty.call(obj, key))) {
            return null;
        }
        const parts = [];
        if (isFiniteNumber(obj.steps)) parts.push(`Steps: ${obj.steps}`);
        if (typeof obj.sampler === "string") {
            const sampler = singleLine(obj.sampler);
            if (sampler) parts.push(`Sampler: ${sampler}`);
        }
        if (typeof obj.scheduler === "string") {
            const scheduler = singleLine(obj.scheduler);
            if (scheduler) parts.push(`Schedule type: ${scheduler}`);
        }
        if (isFiniteNumber(obj.cfg)) parts.push(`CFG scale: ${obj.cfg}`);
        if (isSafeInt(obj.seed)) parts.push(`Seed: ${obj.seed}`);
        if (isSafeInt(obj.width) && isSafeInt(obj.height) && obj.width > 0 && obj.height > 0) {
            parts.push(`Size: ${obj.width}x${obj.height}`);
        }
        if (isSafeInt(obj.frames) && obj.frames > 0) {
            parts.push(`H3 Frames: ${obj.frames}`);
        }
        if (isSafeInt(obj.fps) && obj.fps > 0) {
            parts.push(`H3 FPS: ${obj.fps}`);
        }
        if (typeof obj.include_audio === "boolean") {
            parts.push(`H3 Audio: ${obj.include_audio ? "True" : "False"}`);
        }
        if (isSafeInt(obj.frames) && obj.frames > 1) {
            parts.push("H3 Output: Video");
        } else if (isSafeInt(obj.frames) && obj.frames === 1) {
            parts.push("H3 Output: Still image");
        }
        for (const [jsonKey, infoKey] of EXTRA_INFOTEXT_FIELDS) {
            const val = obj[jsonKey];
            if (typeof val === "string") {
                let cleaned = singleLine(val);
                if (cleaned) {
                    if (/[,:"]/.test(cleaned)) {
                        cleaned = JSON.stringify(cleaned);
                    }
                    parts.push(`${infoKey}: ${cleaned}`);
                }
            }
        }
        if (!parts.length) return null;
        const lines = [obj.prompt];
        if (typeof obj.negative_prompt === "string" && obj.negative_prompt.trim()) {
            lines.push(`Negative prompt: ${obj.negative_prompt}`);
        }
        lines.push(parts.join(", "));
        return lines.join("\n");
    }

    function extractJsonInfotext(text) {
        if (typeof text !== "string") return null;
        if (text.length > MAX_JSON_BYTES) return null;
        let obj;
        try {
            obj = JSON.parse(text.replace(/^\uFEFF/, ""));
        } catch {
            return null;
        }
        if (!obj || typeof obj !== "object" || Array.isArray(obj)) return null;
        if (typeof obj.infotext === "string" && obj.infotext.trim()) {
            return obj.infotext;
        }
        return reconstructInfotext(obj);
    }

    function fileKind(file) {
        if (!file) return null;
        const name = String(file.name || "").toLowerCase();
        const type = String(file.type || "").toLowerCase();
        if (name.endsWith(".mp4") || type === "video/mp4") return "mp4";
        if (name.endsWith(".json") || type === "application/json") return "json";
        return null;
    }

    function singleSupportedFile(dataTransfer) {
        if (!dataTransfer) return null;
        if (dataTransfer.files && dataTransfer.files.length > 0) {
            if (dataTransfer.files.length !== 1) return null;
            const file = dataTransfer.files[0];
            const kind = fileKind(file);
            return kind ? { file, kind } : null;
        }
        if (dataTransfer.items && dataTransfer.items.length === 1) {
            const item = dataTransfer.items[0];
            if (item.kind !== "file") return null;
            const type = String(item.type || "").toLowerCase();
            if (type === "video/mp4") return { file: null, kind: "mp4" };
            if (type === "application/json") return { file: null, kind: "json" };
        }
        return null;
    }

    function findPromptTextarea(target) {
        const el = target && target.nodeType === 1 ? target : target?.parentElement;
        if (!el || typeof el.closest !== "function") return null;
        const container = el.closest("#txt2img_prompt, #img2img_prompt");
        if (!container) return null;
        if (el.tagName === "TEXTAREA") return el;
        return container.querySelector("textarea");
    }

    function setTextareaValue(textarea, value) {
        const setter = Object.getOwnPropertyDescriptor(
            window.HTMLTextAreaElement.prototype,
            "value"
        )?.set;
        if (setter) {
            setter.call(textarea, value);
        } else {
            textarea.value = value;
        }
        textarea.dispatchEvent(new Event("input", { bubbles: true }));
        textarea.dispatchEvent(new Event("change", { bubbles: true }));
        if (typeof window.updateInput === "function") {
            window.updateInput(textarea);
        }
    }

    globalThis.__h3DropInfotext = {
        readMp4CommentFromFile,
        extractJsonInfotext,
        reconstructInfotext,
        looksLikeInfotext,
        fileKind,
        findPromptTextarea,
    };

    if (typeof window === "undefined" || !window.document) return;
    if (window.__h3DropInfotextInstalled) return;
    window.__h3DropInfotextInstalled = true;

    let activeDragEl = null;
    let toastTimer = null;

    function setDragHighlight(el) {
        if (activeDragEl === el) return;
        clearDragHighlight();
        if (el && el.classList) {
            el.classList.add("h3-drop-active");
            activeDragEl = el;
        }
    }

    function clearDragHighlight() {
        if (activeDragEl && activeDragEl.classList) {
            activeDragEl.classList.remove("h3-drop-active");
        }
        activeDragEl = null;
    }

    function showDropToast(message, kind) {
        if (typeof window === "undefined" || !window.document || !window.document.body) return;
        let toast = window.document.getElementById("h3-drop-toast");
        if (!toast) {
            toast = window.document.createElement("div");
            toast.id = "h3-drop-toast";
            toast.className = "h3-drop-toast";
            toast.setAttribute("role", "status");
            toast.setAttribute("aria-live", "polite");
            window.document.body.appendChild(toast);
        }
        toast.textContent = message;
        toast.dataset.kind = kind || "info";
        toast.classList.add("is-visible");
        if (toastTimer !== null) {
            window.clearTimeout(toastTimer);
        }
        toastTimer = window.setTimeout(() => {
            toast.classList.remove("is-visible");
            toastTimer = null;
        }, 3000);
    }

    window.document.addEventListener("dragover", (e) => {
        const target = e.composedPath ? e.composedPath()[0] : e.target;
        const textarea = findPromptTextarea(target);
        if (!textarea) {
            clearDragHighlight();
            return;
        }
        const match = singleSupportedFile(e.dataTransfer);
        if (!match) {
            clearDragHighlight();
            return;
        }
        e.stopImmediatePropagation();
        e.preventDefault();
        setDragHighlight(textarea);
        if (e.dataTransfer) {
            e.dataTransfer.dropEffect = "copy";
        }
    }, true);

    window.document.addEventListener("dragleave", (e) => {
        if (!activeDragEl) return;
        const related = e.relatedTarget;
        if (!related || !activeDragEl.contains(related)) {
            clearDragHighlight();
        }
    }, true);

    window.document.addEventListener("dragend", () => {
        clearDragHighlight();
    }, true);

    window.document.addEventListener("drop", async (e) => {
        clearDragHighlight();
        const target = e.composedPath ? e.composedPath()[0] : e.target;
        const textarea = findPromptTextarea(target);
        if (!textarea) return;
        const match = singleSupportedFile(e.dataTransfer);
        if (!match || !match.file) return;

        e.stopImmediatePropagation();
        e.preventDefault();

        if (match.kind === "json" && match.file.size > MAX_JSON_BYTES) {
            console.warn("[MiniMax H3] skipped oversized JSON metadata file (>2 MB)");
            showDropToast("Skipped oversized JSON metadata file (>2 MB).", "warn");
            return;
        }

        try {
            if (match.kind === "mp4") {
                const comment = await readMp4CommentFromFile(match.file);
                if (looksLikeInfotext(comment)) {
                    setTextareaValue(textarea, comment);
                    showDropToast("H3 metadata extracted from MP4.", "ok");
                } else {
                    showDropToast("No H3 metadata found in dropped MP4.", "warn");
                }
            } else if (match.kind === "json") {
                const raw = await match.file.text();
                const extracted = extractJsonInfotext(raw);
                if (extracted) {
                    setTextareaValue(textarea, extracted);
                    showDropToast("H3 metadata extracted from JSON.", "ok");
                } else {
                    showDropToast("No H3 metadata found in dropped JSON.", "warn");
                }
            }
        } catch (err) {
            console.warn("[MiniMax H3] could not read dropped metadata:", err);
            showDropToast("Could not read metadata from dropped file.", "warn");
        }
    }, true);
})();
