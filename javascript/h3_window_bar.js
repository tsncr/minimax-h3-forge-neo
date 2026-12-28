(function () {
    "use strict";

    const TABS = ["txt2img", "img2img"];
    // Keep in sync with forge_h3/extend.py (MAX_WINDOWS, PROMPT_SEPARATOR).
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
        const body = btn.nextElementSibling;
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

    function makeAccordionJumpButton(tab, label, title, accordionId) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "h3-win-btn h3-win-settings";
        btn.textContent = label;
        btn.title = title;
        btn.addEventListener("click", (e) => {
            e.preventDefault();
            ensureAccordionOpen(`${tab}_h3_panel`);
            const target = ensureAccordionOpen(accordionId);
            if (target) {
                setTimeout(() => {
                    target.scrollIntoView({ behavior: "smooth", block: "center" });
                }, 60);
            }
        });
        return btn;
    }

    const AUTO_REFRESH_COOLDOWN_MS = 1200;
    const AUTO_REFRESH_DEBOUNCE_MS = 80;
    const refreshState = new Map();
    const observedTrimNodes = new WeakSet();
    const observedAccNodes = new WeakMap();
    const QUICK_ROUTE_TOOLTIPS = {
        refresh: "Refresh recent saved H3 latents (.h3full / .h3cont)",
        start: "Route selected recent latent (or latest saved if blank) to Start anchor",
        end: "Route selected recent latent (or latest saved if blank) to End anchor",
        from_latent: "Route selected recent latent (or latest saved if blank) to 2-Stage From latent",
        trim: "Route selected recent latent (or latest saved if blank) to Trim / Salvage / Splice and open the panel",
        edit: "Route selected recent latent (or latest saved if blank) to the Window Prompt Editor and open it",
    };

    function getRefreshEntry(tab) {
        let state = refreshState.get(tab);
        if (!state) {
            state = { lastTriggerMs: 0, timer: null, lastStatusText: "" };
            refreshState.set(tab, state);
        }
        return state;
    }

    function scheduleRecentRefresh(tab) {
        const state = getRefreshEntry(tab);
        if (state.timer !== null) {
            window.clearTimeout(state.timer);
            state.timer = null;
        }
        const elapsed = Date.now() - state.lastTriggerMs;
        const delay = elapsed >= AUTO_REFRESH_COOLDOWN_MS
            ? AUTO_REFRESH_DEBOUNCE_MS
            : Math.max(AUTO_REFRESH_DEBOUNCE_MS, AUTO_REFRESH_COOLDOWN_MS - elapsed);
        state.timer = window.setTimeout(() => {
            state.timer = null;
            const refreshBtn = document.getElementById(`${tab}_h3_recent_refresh`);
            if (!refreshBtn || refreshBtn.disabled) return;
            state.lastTriggerMs = Date.now();
            refreshBtn.click();
        }, delay);
    }

    function isAccordionExpanded(acc) {
        if (!acc) return false;
        const btn = acc.querySelector(":scope > button.label-wrap");
        const body = btn ? btn.nextElementSibling : null;
        const bodyOpen = body ? window.getComputedStyle(body).display !== "none" : false;
        return Boolean(
            (btn && (btn.getAttribute("aria-expanded") === "true" || btn.classList.contains("open")))
            || acc.classList.contains("open")
            || bodyOpen
        );
    }

    function observeAutoRefreshForTab(tab) {
        if (typeof window.MutationObserver !== "function") return;
        for (const statusId of [`${tab}_h3_trim_status`, `${tab}_h3_edit_status`]) {
            const statusNode = document.getElementById(statusId);
            if (!statusNode || observedTrimNodes.has(statusNode)) continue;
            observedTrimNodes.add(statusNode);
            const nodeState = { lastText: (statusNode.textContent || "").trim() };
            const statusObs = new window.MutationObserver(() => {
                const nextText = (statusNode.textContent || "").trim();
                if (!nextText || nextText === nodeState.lastText) return;
                nodeState.lastText = nextText;
                scheduleRecentRefresh(tab);
            });
            statusObs.observe(statusNode, { childList: true, subtree: true, characterData: true });
        }
        for (const accId of [`${tab}_h3_panel`, `${tab}_h3_trim_acc`]) {
            const acc = document.getElementById(accId);
            if (!acc || observedAccNodes.has(acc)) continue;
            const accState = { open: isAccordionExpanded(acc) };
            observedAccNodes.set(acc, accState);
            const accObs = new window.MutationObserver(() => {
                const nowOpen = isAccordionExpanded(acc);
                const opened = !accState.open && nowOpen;
                accState.open = nowOpen;
                if (opened) {
                    scheduleRecentRefresh(tab);
                }
            });
            accObs.observe(acc, { attributes: true, attributeFilter: ["class", "open", "aria-expanded"] });
            const btn = acc.querySelector(":scope > button.label-wrap");
            if (btn) {
                accObs.observe(btn, { attributes: true, attributeFilter: ["class", "aria-expanded"] });
            }
        }
    }

    function applyQuickRouteTooltips(tab) {
        const map = [
            [`${tab}_h3_recent_refresh`, QUICK_ROUTE_TOOLTIPS.refresh],
            [`${tab}_h3_route_start`, QUICK_ROUTE_TOOLTIPS.start],
            [`${tab}_h3_route_end`, QUICK_ROUTE_TOOLTIPS.end],
            [`${tab}_h3_route_from_latent`, QUICK_ROUTE_TOOLTIPS.from_latent],
            [`${tab}_h3_route_trim`, QUICK_ROUTE_TOOLTIPS.trim],
            [`${tab}_h3_route_edit`, QUICK_ROUTE_TOOLTIPS.edit],
        ];
        for (const [id, tip] of map) {
            const btn = document.getElementById(id);
            if (btn && !btn.title) {
                btn.title = tip;
            }
        }
    }

    function openTrimAccordions(tab) {
        ensureAccordionOpen(`${tab}_h3_panel`);
        ensureAccordionOpen(`${tab}_h3_continuation`);
        const trimAcc = ensureAccordionOpen(`${tab}_h3_trim_acc`);
        if (trimAcc) {
            setTimeout(() => {
                trimAcc.scrollIntoView({ behavior: "smooth", block: "center" });
            }, 60);
        }
    }

    function openEditorAccordions(tab) {
        ensureAccordionOpen(`${tab}_h3_panel`);
        ensureAccordionOpen(`${tab}_h3_continuation`);
        ensureAccordionOpen(`${tab}_h3_trim_acc`);
        const editorAcc = ensureAccordionOpen(`${tab}_h3_latent_editor_acc`);
        if (editorAcc) {
            setTimeout(() => {
                editorAcc.scrollIntoView({ behavior: "smooth", block: "start" });
            }, 80);
        }
    }

    function insertWindowSeparator(textarea) {
        if (!textarea) return;
        const raw = textarea.value || "";
        const trimmed = raw.replace(/\s+$/, "");
        if (!trimmed) {
            textarea.focus();
            return;
        }
        const insertion = "\n\n---\n\n";
        textarea.focus();
        textarea.setSelectionRange(trimmed.length, raw.length);
        let inserted = false;
        if (typeof document.execCommand === "function") {
            try {
                inserted = Boolean(document.execCommand("insertText", false, insertion));
            } catch {
                inserted = false;
            }
        }
        if (!inserted) {
            if (typeof textarea.setRangeText === "function") {
                textarea.setRangeText(insertion, trimmed.length, raw.length, "end");
            } else {
                const next = `${trimmed}${insertion}`;
                const setter = Object.getOwnPropertyDescriptor(
                    window.HTMLTextAreaElement.prototype,
                    "value"
                )?.set;
                if (setter) {
                    setter.call(textarea, next);
                } else {
                    textarea.value = next;
                }
            }
            textarea.dispatchEvent(new Event("input", { bubbles: true }));
        }
        textarea.dispatchEvent(new Event("change", { bubbles: true }));
        if (typeof window.updateInput === "function") {
            window.updateInput(textarea);
        }
        const endPos = (textarea.value || "").length;
        textarea.setSelectionRange(endPos, endPos);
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

        const speedBtn = makeAccordionJumpButton(
            tab,
            "Speed ▾",
            "Expand and jump to 2-Stage Latent Upscale and Veda Sparse Attention options",
            `${tab}_h3_accel`
        );
        const settingsBtn = makeAccordionJumpButton(
            tab,
            "Finer options ▾",
            "Expand and jump to Windows, Overlap, Crossfade, and Next window prompts",
            `${tab}_h3_continuation`
        );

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
            applyQuickRouteTooltips(tab);
            observeAutoRefreshForTab(tab);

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

    if (!window.__h3QuickRouteTrimDelegated) {
        window.__h3QuickRouteTrimDelegated = true;
        document.addEventListener("click", (e) => {
            const target = e.target && e.target.nodeType === 1 ? e.target : e.target?.parentElement;
            if (!target || typeof target.closest !== "function") return;
            const btn = target.closest(
                "#txt2img_h3_route_trim, #img2img_h3_route_trim, #txt2img_h3_route_edit, #img2img_h3_route_edit"
            );
            if (!btn || btn.disabled) return;
            const tab = btn.id.startsWith("img2img_") ? "img2img" : "txt2img";
            if (btn.id.endsWith("_h3_route_edit")) {
                openEditorAccordions(tab);
            } else {
                openTrimAccordions(tab);
            }
        });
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
