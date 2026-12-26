(function () {
    "use strict";

    const SLOTS = [
        { tab: "txt2img", frameId: "txt2img_h3_start_frame", scaleId: "txt2img_h3_start_frame_scale" },
        { tab: "txt2img", frameId: "txt2img_h3_last_frame", scaleId: "txt2img_h3_end_frame_scale" },
        { tab: "img2img", frameId: "img2img_h3_last_frame", scaleId: "img2img_h3_end_frame_scale" },
        { tab: "txt2img", frameId: "txt2img_h3_start_latent_preview", alwaysCrop: true },
        { tab: "txt2img", frameId: "txt2img_h3_end_latent_preview", alwaysCrop: true },
        { tab: "img2img", frameId: "img2img_h3_start_latent_preview", alwaysCrop: true },
        { tab: "img2img", frameId: "img2img_h3_end_latent_preview", alwaysCrop: true },
    ];

    function computeCropOverlay(natW, natH, targetW, targetH) {
        if (
            !Number.isFinite(natW) || !Number.isFinite(natH)
            || !Number.isFinite(targetW) || !Number.isFinite(targetH)
            || natW <= 0 || natH <= 0 || targetW <= 0 || targetH <= 0
        ) {
            return null;
        }
        const imgAspect = natW / natH;
        const targetAspect = targetW / targetH;
        if (imgAspect > targetAspect) {
            const keepFrac = targetAspect / imgAspect;
            const keepW = natH * targetAspect;
            const cropPx = Math.round(natW - keepW);
            if (cropPx < 1) {
                return { axis: "none", cropFrac: 0, keepFrac: 1, cropPx: 0 };
            }
            return { axis: "x", cropFrac: (1 - keepFrac) / 2, keepFrac, cropPx };
        }
        const keepFrac = imgAspect / targetAspect;
        const keepH = natW / targetAspect;
        const cropPx = Math.round(natH - keepH);
        if (cropPx < 1) {
            return { axis: "none", cropFrac: 0, keepFrac: 1, cropPx: 0 };
        }
        return { axis: "y", cropFrac: (1 - keepFrac) / 2, keepFrac, cropPx };
    }

    function computeContainedRect(boxW, boxH, natW, natH, objectFit) {
        if (
            !Number.isFinite(boxW) || !Number.isFinite(boxH)
            || !Number.isFinite(natW) || !Number.isFinite(natH)
            || boxW <= 0 || boxH <= 0 || natW <= 0 || natH <= 0
        ) {
            return { left: 0, top: 0, width: Math.max(0, boxW || 0), height: Math.max(0, boxH || 0) };
        }
        const fit = String(objectFit || "contain").toLowerCase();
        if (fit === "fill") {
            return { left: 0, top: 0, width: boxW, height: boxH };
        }
        if (fit === "none") {
            return { left: (boxW - natW) / 2, top: (boxH - natH) / 2, width: natW, height: natH };
        }
        if (fit === "cover") {
            const scale = Math.max(boxW / natW, boxH / natH);
            const width = natW * scale;
            const height = natH * scale;
            return { left: (boxW - width) / 2, top: (boxH - height) / 2, width, height };
        }
        let scale = Math.min(boxW / natW, boxH / natH);
        if (fit === "scale-down") {
            scale = Math.min(1, scale);
        }
        const width = natW * scale;
        const height = natH * scale;
        return {
            left: (boxW - width) / 2,
            top: (boxH - height) / 2,
            width,
            height,
        };
    }

    globalThis.__h3FrameCrop = {
        SLOTS,
        computeCropOverlay,
        computeContainedRect,
    };

    if (typeof window === "undefined" || !window.document) return;

    let syncQueued = false;
    let resizeObserver = null;
    const observedHosts = new WeakSet();
    const boundInputs = new WeakSet();

    function readDimension(id) {
        const root = document.getElementById(id);
        if (!root) return 0;
        const input = root.querySelector('input[type="number"]')
            || root.querySelector('input[type="range"]')
            || root.querySelector("input");
        if (!input) return 0;
        const val = parseFloat(input.value);
        return Number.isFinite(val) && val > 0 ? val : 0;
    }

    function bindDimensionInputs(tab) {
        for (const suffix of ["width", "height"]) {
            const root = document.getElementById(`${tab}_${suffix}`);
            if (!root) continue;
            const inputs = root.querySelectorAll("input");
            for (const input of inputs) {
                if (boundInputs.has(input)) continue;
                boundInputs.add(input);
                input.addEventListener("input", scheduleSync);
                input.addEventListener("change", scheduleSync);
            }
        }
    }

    function isCropSelected(scaleId) {
        const root = document.getElementById(scaleId);
        if (!root) return false;
        const checked = root.querySelector('input[type="radio"]:checked');
        if (checked) {
            const raw = String(checked.value || "").toLowerCase();
            if (raw.includes("crop")) return true;
            if (raw.includes("just resize") || raw === "resize" || raw === "stretch") return false;
            const label = checked.closest("label");
            if (label) {
                return String(label.textContent || "").toLowerCase().includes("crop");
            }
        }
        const selectedLabel = root.querySelector("label.selected");
        if (selectedLabel) {
            return String(selectedLabel.textContent || "").toLowerCase().includes("crop");
        }
        return false;
    }

    function bindScaleInputs(scaleId) {
        const root = document.getElementById(scaleId);
        if (!root) return;
        const radios = root.querySelectorAll('input[type="radio"]');
        for (const radio of radios) {
            if (boundInputs.has(radio)) continue;
            boundInputs.add(radio);
            radio.addEventListener("change", scheduleSync);
        }
    }

    function isVisible(el) {
        if (!el) return false;
        if (el.hidden || el.hasAttribute("hidden")) return false;
        if (el.classList.contains("hide") || el.classList.contains("hidden")) return false;
        const style = window.getComputedStyle(el);
        return style.display !== "none" && style.visibility !== "hidden";
    }

    function ensureOverlay(host) {
        let overlay = host.querySelector(":scope > .h3-crop-overlay");
        if (overlay) return overlay;
        overlay = document.createElement("div");
        overlay.className = "h3-crop-overlay";
        overlay.setAttribute("aria-hidden", "true");

        const shadeA = document.createElement("div");
        shadeA.className = "h3-crop-shade is-first";
        const shadeB = document.createElement("div");
        shadeB.className = "h3-crop-shade is-second";
        const keep = document.createElement("div");
        keep.className = "h3-crop-keep";
        const badge = document.createElement("span");
        badge.className = "h3-crop-badge";

        overlay.appendChild(shadeA);
        overlay.appendChild(shadeB);
        overlay.appendChild(keep);
        overlay.appendChild(badge);
        host.appendChild(overlay);
        return overlay;
    }

    function hideOverlaysIn(frameEl) {
        if (!frameEl) return;
        const overlays = frameEl.querySelectorAll(".h3-crop-overlay");
        for (const overlay of overlays) {
            if (overlay.style.display !== "none") {
                overlay.style.display = "none";
            }
        }
    }

    function observeHost(host) {
        if (typeof window.ResizeObserver !== "function") return;
        if (!resizeObserver) {
            resizeObserver = new window.ResizeObserver(scheduleSync);
        }
        if (!observedHosts.has(host)) {
            observedHosts.add(host);
            resizeObserver.observe(host);
        }
    }

    function setStyleIfChanged(el, prop, value) {
        if (el.style[prop] !== value) {
            el.style[prop] = value;
        }
    }

    function syncSlot(slot) {
        const frameEl = document.getElementById(slot.frameId);
        if (!frameEl) return;
        bindDimensionInputs(slot.tab);
        if (slot.scaleId) {
            bindScaleInputs(slot.scaleId);
        }

        const cropEnabled = slot.alwaysCrop ? true : isCropSelected(slot.scaleId);
        if (!isVisible(frameEl) || !cropEnabled) {
            hideOverlaysIn(frameEl);
            return;
        }
        const img = frameEl.querySelector("img");
        if (img && !img.dataset.h3CropImgBound) {
            img.dataset.h3CropImgBound = "1";
            img.addEventListener("load", scheduleSync);
            img.addEventListener("error", scheduleSync);
        }
        if (!img || !img.complete || img.naturalWidth <= 0 || img.naturalHeight <= 0) {
            hideOverlaysIn(frameEl);
            return;
        }

        const targetW = readDimension(`${slot.tab}_width`);
        const targetH = readDimension(`${slot.tab}_height`);
        const crop = computeCropOverlay(img.naturalWidth, img.naturalHeight, targetW, targetH);
        if (!crop || crop.axis === "none") {
            hideOverlaysIn(frameEl);
            return;
        }

        const host = img.parentElement;
        if (!host) return;
        if (window.getComputedStyle(host).position === "static" && !host.classList.contains("h3-crop-host")) {
            host.classList.add("h3-crop-host");
        }
        observeHost(host);

        const imgRect = img.getBoundingClientRect();
        const hostRect = host.getBoundingClientRect();
        if (imgRect.width <= 0 || imgRect.height <= 0) {
            hideOverlaysIn(frameEl);
            return;
        }
        const objectFit = window.getComputedStyle(img).objectFit;
        const inner = computeContainedRect(imgRect.width, imgRect.height, img.naturalWidth, img.naturalHeight, objectFit);

        const px = (n) => `${Math.round(n * 100) / 100}px`;
        const overlay = ensureOverlay(host);
        setStyleIfChanged(overlay, "display", "block");
        setStyleIfChanged(overlay, "left", px((imgRect.left - hostRect.left - host.clientLeft) + inner.left));
        setStyleIfChanged(overlay, "top", px((imgRect.top - hostRect.top - host.clientTop) + inner.top));
        setStyleIfChanged(overlay, "width", px(inner.width));
        setStyleIfChanged(overlay, "height", px(inner.height));

        const shadeA = overlay.querySelector(".h3-crop-shade.is-first");
        const shadeB = overlay.querySelector(".h3-crop-shade.is-second");
        const keep = overlay.querySelector(".h3-crop-keep");
        const badge = overlay.querySelector(".h3-crop-badge");
        const cropPct = `${crop.cropFrac * 100}%`;
        const keepPct = `${crop.keepFrac * 100}%`;

        let nextA;
        let nextB;
        let nextKeep;
        let nextBadge;
        if (crop.axis === "x") {
            nextA = `left: 0px; top: 0px; width: ${cropPct}; height: 100%;`;
            nextB = `right: 0px; top: 0px; width: ${cropPct}; height: 100%;`;
            nextKeep = `left: ${cropPct}; top: 0px; width: ${keepPct}; height: 100%;`;
            nextBadge = `Crop L/R −${crop.cropPx}px`;
        } else {
            nextA = `left: 0px; top: 0px; width: 100%; height: ${cropPct};`;
            nextB = `left: 0px; bottom: 0px; width: 100%; height: ${cropPct};`;
            nextKeep = `left: 0px; top: ${cropPct}; width: 100%; height: ${keepPct};`;
            nextBadge = `Crop T/B −${crop.cropPx}px`;
        }
        const sig = `${crop.axis}:${cropPct}:${keepPct}`;
        if (overlay.dataset.h3CropSig !== sig) {
            overlay.dataset.h3CropSig = sig;
            shadeA.style.cssText = nextA;
            shadeB.style.cssText = nextB;
            keep.style.cssText = nextKeep;
        }
        if (badge.textContent !== nextBadge) {
            badge.textContent = nextBadge;
        }
    }

    function syncAll() {
        syncQueued = false;
        for (const slot of SLOTS) {
            syncSlot(slot);
        }
    }

    function scheduleSync() {
        if (syncQueued) return;
        syncQueued = true;
        window.requestAnimationFrame(syncAll);
    }

    window.addEventListener("resize", scheduleSync);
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
})();
