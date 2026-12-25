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
            const size = view.getUint32(pos, false);
            const type = readType(view, pos + 4);
            let headerLen = 8;
            let boxEnd;
            if (size === 0) {
                boxEnd = limit;
            } else if (size === 1) {
                if (pos + 16 > limit) break;
                const hi = view.getUint32(pos + 8, false);
                const lo = view.getUint32(pos + 12, false);
                const large = hi * 4294967296 + lo;
                if (!Number.isSafeInteger(large) || large < 16) break;
                headerLen = 16;
                boxEnd = pos + large;
            } else {
                if (size < 8) break;
                boxEnd = pos + size;
            }
            if (boxEnd > limit || boxEnd <= pos) break;
            boxes.push({ type, dataStart: pos + headerLen, boxEnd });
            pos = boxEnd;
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

    function readMp4CommentFromBuffer(input) {
        const bytes = input instanceof Uint8Array
            ? input
            : new Uint8Array(input);
        if (!bytes.byteLength) return null;
        const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
        const budget = { remaining: MAX_TOP_BOXES };
        const top = iterBoxes(view, 0, bytes.byteLength, budget);
        for (const box of top) {
            if (box.type !== "moov") continue;
            const moovSize = box.boxEnd - box.dataStart;
            if (moovSize <= 0 || moovSize > MAX_MOOV_BYTES) continue;
            const cmt = parseMoovBytes(bytes.subarray(box.dataStart, box.boxEnd));
            if (cmt) return cmt;
        }
        return null;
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
            if (headBuf.byteLength < 8) return null;
            const view = new DataView(headBuf);
            const size = view.getUint32(0, false);
            const type = readType(view, 4);
            let headerLen = 8;
            let boxEnd;
            if (size === 0) {
                boxEnd = file.size;
            } else if (size === 1) {
                if (headBuf.byteLength < 16) return null;
                const hi = view.getUint32(8, false);
                const lo = view.getUint32(12, false);
                const large = hi * 4294967296 + lo;
                if (!Number.isSafeInteger(large) || large < 16) return null;
                headerLen = 16;
                boxEnd = pos + large;
            } else {
                if (size < 8) return null;
                boxEnd = pos + size;
            }
            if (boxEnd > file.size || boxEnd <= pos) return null;
            const dataStart = pos + headerLen;
            if (type === "moov") {
                const moovSize = boxEnd - dataStart;
                if (moovSize > 0 && moovSize <= MAX_MOOV_BYTES) {
                    const moovBuf = await file.slice(dataStart, boxEnd).arrayBuffer();
                    const comment = parseMoovBytes(new Uint8Array(moovBuf));
                    if (comment) return comment;
                }
            }
            pos = boxEnd;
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
        readMp4CommentFromBuffer,
        extractJsonInfotext,
        reconstructInfotext,
        looksLikeInfotext,
        fileKind,
        findPromptTextarea,
    };

    if (typeof window === "undefined" || !window.document) return;
    if (window.__h3DropInfotextInstalled) return;
    window.__h3DropInfotextInstalled = true;

    window.document.addEventListener("dragover", (e) => {
        const target = e.composedPath ? e.composedPath()[0] : e.target;
        if (!findPromptTextarea(target)) return;
        const match = singleSupportedFile(e.dataTransfer);
        if (!match) return;
        e.stopImmediatePropagation();
        e.preventDefault();
        if (e.dataTransfer) {
            e.dataTransfer.dropEffect = "copy";
        }
    }, true);

    window.document.addEventListener("drop", async (e) => {
        const target = e.composedPath ? e.composedPath()[0] : e.target;
        const textarea = findPromptTextarea(target);
        if (!textarea) return;
        const match = singleSupportedFile(e.dataTransfer);
        if (!match || !match.file) return;

        e.stopImmediatePropagation();
        e.preventDefault();

        if (match.kind === "json" && match.file.size > MAX_JSON_BYTES) {
            console.warn("[MiniMax H3] skipped oversized JSON metadata file:", match.file.name);
            return;
        }

        try {
            if (match.kind === "mp4") {
                const comment = await readMp4CommentFromFile(match.file);
                if (looksLikeInfotext(comment)) {
                    setTextareaValue(textarea, comment);
                }
            } else if (match.kind === "json") {
                const raw = await match.file.text();
                const extracted = extractJsonInfotext(raw);
                if (extracted) {
                    setTextareaValue(textarea, extracted);
                }
            }
        } catch (err) {
            console.warn("[MiniMax H3] could not read dropped metadata:", err);
        }
    }, true);
})();
