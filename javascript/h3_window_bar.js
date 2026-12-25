(function () {
    "use strict";

    const TABS = ["txt2img", "img2img"];
    const MAX_WINDOWS = 12;
    const SEPARATOR_RE = /^\s*---+\s*$/m;
    const mounted = new Map();
    let syncQueued = false;

    function countInlineWindows(text) {
        if (!text) return 0;
        const parts = text.split(SEPARATOR_RE).map((s) => s.trim()).filter(Boolean);
        return parts.length;
    }

    function ensureAccordionOpen(id) {
        const acc = document.getElementById(id);
        if (!acc) return null;
        const btn = acc.querySelector(":scope > button.label-wrap");
        if (!btn) return acc;
        const body = acc.querySelector(":scope > div:not(.label-wrap)");
        const bodyOpen = body ? window.getComputedStyle(body).display !== "none" : false;
        const expanded = btn.getAttribute("aria-expanded") === "true"
            || btn.classList.contains("open")
            || acc.classList.contains("open")
            || bodyOpen;
        if (!expanded) {
            btn.click();
        }
        return acc;
    }

    function insertWindowSeparator(textarea) {
        if (!textarea) return;
        const raw = textarea.value || "";
        const trimmed = raw.replace(/\s+$/, "");
        const next = trimmed ? `${trimmed}\n\n---\n\n` : "";
        if (!trimmed) {
            textarea.focus();
            return;
        }
        const setter = Object.getOwnPropertyDescriptor(
            window.HTMLTextAreaElement.prototype,
            "value"
        )?.set;
        if (setter) {
            setter.call(textarea, next);
        } else {
            textarea.value = next;
        }
        textarea.dispatchEvent(new Event("input", { bubbles: true }));
        textarea.dispatchEvent(new Event("change", { bubbles: true }));
        if (typeof window.updateInput === "function") {
            window.updateInput(textarea);
        }
        textarea.focus();
        textarea.setSelectionRange(next.length, next.length);
        textarea.scrollTop = textarea.scrollHeight;
    }

    function isDirectlyShown(el) {
        if (!el) return false;
        if (el.hidden || el.hasAttribute("hidden")) return false;
        if (el.classList.contains("hide") || el.classList.contains("hidden")) return false;
        if (el.style && (el.style.display === "none" || el.style.visibility === "hidden")) return false;
        const style = window.getComputedStyle(el);
        return style.display !== "none" && style.visibility !== "hidden";
    }

    function buildUtilStrip(tab, textarea) {
        const bar = document.createElement("div");
        bar.id = `${tab}_h3_window_bar`;
        bar.className = "h3-bar-util";

        const badge = document.createElement("span");
        badge.className = "h3-win-badge";
        badge.textContent = "H3";
        badge.title = "MiniMax H3 Start / End stitching and inline continuation windows";

        const countEl = document.createElement("span");
        countEl.className = "h3-win-count";
        countEl.textContent = "1 window";

        const addBtn = document.createElement("button");
        addBtn.type = "button";
        addBtn.className = "h3-win-btn h3-win-add";
        addBtn.textContent = "+ Add window (---)";
        addBtn.title = "Insert a --- separator at the end of the prompt to add another continuation window";
        addBtn.addEventListener("click", (e) => {
            e.preventDefault();
            insertWindowSeparator(textarea);
            updateTab(tab);
        });

        const speedBtn = document.createElement("button");
        speedBtn.type = "button";
        speedBtn.className = "h3-win-btn h3-win-settings";
        speedBtn.textContent = "Speed ▾";
        speedBtn.title = "Expand and jump to 2-Stage Latent Upscale and Veda Sparse Attention options";
        speedBtn.addEventListener("click", (e) => {
            e.preventDefault();
            ensureAccordionOpen(`${tab}_h3_panel`);
            const target = ensureAccordionOpen(`${tab}_h3_accel`);
            if (target) {
                setTimeout(() => {
                    target.scrollIntoView({ behavior: "smooth", block: "center" });
                }, 60);
            }
        });

        const settingsBtn = document.createElement("button");
        settingsBtn.type = "button";
        settingsBtn.className = "h3-win-btn h3-win-settings";
        settingsBtn.textContent = "Finer options ▾";
        settingsBtn.title = "Expand and jump to Windows, Overlap, Crossfade, and Next window prompts";
        settingsBtn.addEventListener("click", (e) => {
            e.preventDefault();
            ensureAccordionOpen(`${tab}_h3_panel`);
            const target = ensureAccordionOpen(`${tab}_h3_continuation`);
            if (target) {
                setTimeout(() => {
                    target.scrollIntoView({ behavior: "smooth", block: "center" });
                }, 60);
            }
        });

        const spacer = document.createElement("span");
        spacer.className = "h3-win-spacer";

        bar.appendChild(badge);
        bar.appendChild(countEl);
        bar.appendChild(addBtn);
        bar.appendChild(spacer);
        bar.appendChild(speedBtn);
        bar.appendChild(settingsBtn);

        return { util: bar, countEl, textarea, addBtn, lastText: null, lastActive: null };
    }

    function updateTab(tab) {
        const entry = mounted.get(tab);
        if (!entry) return;
        const { promptBar, countEl, textarea, addBtn } = entry;
        const active = isDirectlyShown(promptBar);
        if (!active) {
            entry.lastActive = false;
            return;
        }
        const text = textarea.value || "";
        if (entry.lastActive === true && entry.lastText === text) {
            return;
        }
        entry.lastActive = true;
        entry.lastText = text;

        const n = countInlineWindows(text);
        let label = "1 window";
        let stateClass = "h3-win-count";
        let title = "Single clip. Click + Add window (---) or write --- on its own line to chain windows.";

        if (n > MAX_WINDOWS) {
            label = `${n} windows (max ${MAX_WINDOWS})`;
            stateClass = "h3-win-count is-warn";
            title = `Found ${n} inline windows; Forge Neo clamps auto-detected windows to ${MAX_WINDOWS}.`;
        } else if (n > 1) {
            label = `${n} windows (---)`;
            stateClass = "h3-win-count is-multi";
            title = `Will auto-chain ${n} clean-latent continuation windows from this prompt.`;
        }

        if (countEl.textContent !== label) {
            countEl.textContent = label;
        }
        if (countEl.className !== stateClass) {
            countEl.className = stateClass;
        }
        if (countEl.title !== title) {
            countEl.title = title;
        }
        addBtn.disabled = !(text.trim().length > 0 && n < MAX_WINDOWS);
    }

    function mountTabs() {
        for (const tab of TABS) {
            const promptWrap = document.getElementById(`${tab}_prompt`);
            if (!promptWrap) continue;
            const textarea = promptWrap.querySelector("textarea");
            if (!textarea) continue;
            const promptBar = document.getElementById(`${tab}_h3_prompt_bar`);
            if (!promptBar) continue;

            const promptRow = document.getElementById(`${tab}_prompt_row`);
            const hasRow = Boolean(promptRow && promptRow.parentElement);
            const anchor = hasRow ? promptRow : promptWrap;
            const wantTarget = hasRow ? "row" : "wrap";

            if (promptBar.dataset.h3Relocated !== "row" && promptBar.dataset.h3Relocated !== wantTarget) {
                anchor.insertAdjacentElement("afterend", promptBar);
                promptBar.dataset.h3Relocated = wantTarget;
            }

            const existing = mounted.get(tab);
            if (existing && existing.promptBar === promptBar && document.body.contains(existing.util)) {
                continue;
            }
            if (existing && existing.util && existing.util.parentElement) {
                existing.util.remove();
            }
            const stale = document.getElementById(`${tab}_h3_window_bar`);
            if (stale) stale.remove();

            const parts = buildUtilStrip(tab, textarea);
            promptBar.insertBefore(parts.util, promptBar.firstChild);

            if (!textarea.dataset.h3WinBound) {
                textarea.dataset.h3WinBound = "1";
                textarea.addEventListener("input", () => updateTab(tab));
                textarea.addEventListener("change", () => updateTab(tab));
            }
            mounted.set(tab, { ...parts, promptBar });
        }
    }

    function syncAll() {
        syncQueued = false;
        mountTabs();
        for (const tab of TABS) {
            updateTab(tab);
        }
    }

    function scheduleSync() {
        if (syncQueued) return;
        syncQueued = true;
        window.requestAnimationFrame(syncAll);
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
})();
