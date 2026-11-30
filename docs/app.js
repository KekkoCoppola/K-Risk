/**
 * K-Risk · Prototipo interattivo della tesi.
 * Applicazione web statica: schede nell'ordine della procedura, tour interattivo,
 * italiano e inglese, galleria con ricerca per titolo, scheda della soglia di probabilità.
 * Tutti i testi stanno in i18n.js; la struttura in data.js.
 */
(function () {
  "use strict";

  // ---- localStorage protetto: la pagina funziona anche se lo storage è bloccato ----
  function storageGet(key) {
    try { return window.localStorage.getItem(key); } catch (e) { return null; }
  }
  function storageSet(key, value) {
    try { window.localStorage.setItem(key, value); } catch (e) { /* storage non disponibile */ }
  }

  document.addEventListener("DOMContentLoaded", function () {
    var D = window.KRISK_DATA;
    var I = window.KRISK_I18N;
    if (!D || !I || !I.translations) {
      console.error("K-Risk: data.js o i18n.js non caricati.");
      return;
    }

    var state = {
      lang: storageGet("krisk_lang") === "en" ? "en" : "it",
      theme: storageGet("krisk_theme") === "dark" ? "dark" : "light",
      tab: D.tabs[0].id,
      thr: D.threshold.initial,
      gallery: ""
    };

    // ---- Formattazione dei numeri per lingua ----
    function fmtNum(raw, lang) {
      var neg = raw.charAt(0) === "-";
      var s = neg ? raw.slice(1) : raw;
      var parts = s.split(".");
      var intPart = parts[0];
      var dec = parts.length > 1 ? parts[1] : null;
      if (intPart.length > 3) {
        intPart = intPart.replace(/\B(?=(\d{3})+(?!\d))/g, lang === "it" ? "." : ",");
      }
      var out = dec !== null ? intPart + (lang === "it" ? "," : ".") + dec : intPart;
      return (neg ? "−" : "") + out;
    }
    function fmt(str) {
      return String(str).replace(/\{\{(-?\d+(?:\.\d+)?)\}\}/g, function (m, n) {
        return fmtNum(n, state.lang);
      });
    }
    function t(key) {
      var dict = I.translations[state.lang];
      if (!dict || dict[key] === undefined) {
        console.warn("K-Risk: chiave i18n mancante: " + key);
        return key;
      }
      return fmt(dict[key]);
    }
    // Cella: "i:chiave" = testo tradotto; altrimenti testo neutro con token e `codice`
    function cell(c) {
      if (typeof c !== "string") return "";
      if (c.indexOf("i:") === 0) return t(c.slice(2));
      return fmt(c).replace(/`([^`]+)`/g, "<code>$1</code>");
    }
    function stripTags(html) {
      var div = document.createElement("div");
      div.innerHTML = html;
      return div.textContent || "";
    }

    // ---- Tema ----
    function applyTheme() {
      document.body.classList.toggle("light-mode", state.theme === "light");
    }
    var themeBtn = document.getElementById("btn-theme-toggle");
    if (themeBtn) {
      themeBtn.addEventListener("click", function () {
        state.theme = state.theme === "light" ? "dark" : "light";
        storageSet("krisk_theme", state.theme);
        applyTheme();
      });
    }

    // ---- Lingua ----
    var FLAG_UK = '<svg class="flag-icon" width="20" height="14" viewBox="0 0 60 40" aria-hidden="true"><clipPath id="uk-flag-clip"><rect width="60" height="40" rx="3"/></clipPath><g clip-path="url(#uk-flag-clip)"><path d="M0 0v40h60V0z" fill="#012169"/><path d="M0 0l60 40m0-40L0 40" stroke="#fff" stroke-width="8"/><path d="M0 0l60 40m0-40L0 40" stroke="#c8102e" stroke-width="4"/><path d="M30 0v40M0 20h60" stroke="#fff" stroke-width="12"/><path d="M30 0v40M0 20h60" stroke="#c8102e" stroke-width="8"/></g></svg>';
    var FLAG_IT = '<svg class="flag-icon" width="20" height="14" viewBox="0 0 60 40" aria-hidden="true"><clipPath id="it-flag-clip"><rect width="60" height="40" rx="3"/></clipPath><g clip-path="url(#it-flag-clip)"><rect width="20" height="40" x="0" fill="#009246"/><rect width="20" height="40" x="20" fill="#ffffff"/><rect width="20" height="40" x="40" fill="#ce2b37"/></g></svg>';

    var langBtn = document.getElementById("btn-lang-toggle");
    if (langBtn) {
      langBtn.addEventListener("click", function () {
        state.lang = state.lang === "it" ? "en" : "it";
        storageSet("krisk_lang", state.lang);
        renderAll();
      });
    }

    function translateStatic() {
      document.documentElement.lang = state.lang;
      document.title = t("ui_page_title");
      var meta = document.querySelector('meta[name="description"]');
      if (meta) meta.setAttribute("content", stripTags(t("ui_page_description")));
      document.querySelectorAll("[data-i18n]").forEach(function (el) {
        el.innerHTML = t(el.getAttribute("data-i18n"));
      });
      document.querySelectorAll("[data-i18n-title]").forEach(function (el) {
        el.setAttribute("title", stripTags(t(el.getAttribute("data-i18n-title"))));
      });
      document.querySelectorAll("[data-i18n-aria]").forEach(function (el) {
        el.setAttribute("aria-label", stripTags(t(el.getAttribute("data-i18n-aria"))));
      });
      document.querySelectorAll("[data-i18n-placeholder]").forEach(function (el) {
        el.setAttribute("placeholder", stripTags(t(el.getAttribute("data-i18n-placeholder"))));
      });
      var flag = document.getElementById("lang-flag-target");
      if (flag) flag.innerHTML = state.lang === "it" ? FLAG_UK : FLAG_IT;
    }

    // ---- Testata: barra dei livelli KDIGO (Tabella 3.1) ----
    function renderLevels() {
      var labels = document.getElementById("levels-labels");
      var track = document.getElementById("levels-track");
      if (!labels || !track) return;
      labels.innerHTML = D.levels.map(function (l) {
        return '<span class="label-item">' + cell(l.label) + " · " + cell(l.n) + "</span>";
      }).join("");
      track.innerHTML = D.levels.map(function (l) {
        return '<div class="segment-block ' + l.cls + '" style="flex: ' + l.w + ';" title="' +
          stripTags(cell(l.label)) + ": " + stripTags(cell(l.n)) + '"></div>';
      }).join("");
    }

    // ---- Navigazione ----
    function pad(n) { return (n < 10 ? "0" : "") + n; }
    function tabIndex(id) {
      for (var i = 0; i < D.tabs.length; i++) if (D.tabs[i].id === id) return i;
      return 0;
    }

    var navShell = document.getElementById("nav-shell");
    var navBar = document.getElementById("nav-target");
    var navPrevBtn = document.getElementById("nav-scroll-prev");
    var navNextBtn = document.getElementById("nav-scroll-next");

    function updateNavScrollUI() {
      if (!navBar || !navShell) return;
      var maxScroll = Math.max(0, navBar.scrollWidth - navBar.clientWidth);
      var overflows = maxScroll > 2;
      var canLeft = overflows && navBar.scrollLeft > 2;
      var canRight = overflows && navBar.scrollLeft < maxScroll - 2;
      navShell.classList.toggle("is-scrollable", overflows);
      navShell.classList.toggle("can-scroll-left", canLeft);
      navShell.classList.toggle("can-scroll-right", canRight);
      if (navPrevBtn) {
        navPrevBtn.hidden = !overflows;
        navPrevBtn.disabled = !canLeft;
      }
      if (navNextBtn) {
        navNextBtn.hidden = !overflows;
        navNextBtn.disabled = !canRight;
      }
    }

    function scrollNavToTab(id, smooth) {
      if (!navBar) return;
      var col = navBar.querySelector('.nav-step-col[data-tab="' + id + '"]');
      if (!col) return;
      var maxScroll = Math.max(0, navBar.scrollWidth - navBar.clientWidth);
      if (maxScroll <= 0) {
        updateNavScrollUI();
        return;
      }
      var targetLeft = Math.max(0, Math.min(maxScroll, col.offsetLeft - (navBar.clientWidth - col.offsetWidth) / 2));
      if (typeof navBar.scrollTo === "function") {
        navBar.scrollTo({ left: targetLeft, behavior: smooth ? "smooth" : "auto" });
      } else {
        navBar.scrollLeft = targetLeft;
      }
      updateNavScrollUI();
    }

    function renderNav() {
      if (!navBar) return;
      navBar.innerHTML = D.tabs.map(function (tab, i) {
        var active = tab.id === state.tab ? " active" : "";
        return '<div class="nav-step-col' + active + '" data-tab="' + tab.id + '">' +
          '<span class="nav-step-index">' + pad(i) + "</span>" +
          '<button class="pill-nav-item pipeline-step-btn' + active + '" data-tab="' + tab.id +
          '" role="tab" aria-selected="' + (active ? "true" : "false") + '">' + t(tab.nav) + "</button></div>";
      }).join("");
      navBar.querySelectorAll("[data-tab]").forEach(function (el) {
        el.addEventListener("click", function (e) {
          e.stopPropagation();
          switchTab(el.getAttribute("data-tab"), false);
        });
      });
      window.requestAnimationFrame(function () {
        scrollNavToTab(state.tab, false);
        updateNavScrollUI();
      });
    }

    if (navBar) {
      navBar.addEventListener("wheel", function (e) {
        if (e.deltaY !== 0 && navBar.scrollWidth > navBar.clientWidth) {
          e.preventDefault();
          navBar.scrollLeft += e.deltaY;
        }
      }, { passive: false });
      navBar.addEventListener("scroll", updateNavScrollUI, { passive: true });
      if (typeof window.ResizeObserver === "function") {
        new window.ResizeObserver(updateNavScrollUI).observe(navBar);
      }
    }
    if (navPrevBtn && navBar) {
      navPrevBtn.addEventListener("click", function () {
        var step = Math.max(180, Math.round(navBar.clientWidth * 0.65));
        navBar.scrollBy({ left: -step, behavior: "smooth" });
      });
    }
    if (navNextBtn && navBar) {
      navNextBtn.addEventListener("click", function () {
        var step = Math.max(180, Math.round(navBar.clientWidth * 0.65));
        navBar.scrollBy({ left: step, behavior: "smooth" });
      });
    }
    window.addEventListener("resize", updateNavScrollUI);
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(updateNavScrollUI);
    }

    function switchTab(id, scrollTop) {
      state.tab = id;
      document.querySelectorAll(".nav-step-col, .pill-nav-item").forEach(function (el) {
        var on = el.getAttribute("data-tab") === id;
        el.classList.toggle("active", on);
        if (el.classList.contains("pill-nav-item")) el.setAttribute("aria-selected", on ? "true" : "false");
      });
      scrollNavToTab(id, true);
      document.querySelectorAll(".tab-pane").forEach(function (p) {
        p.classList.toggle("active", p.id === id);
      });
      renderTour();
      if (scrollTop) {
        var top = document.querySelector(".main-content");
        if (top) top.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    }

    // ---- Blocchi di contenuto ----
    function renderTable(id) {
      var tb = D.tables[id];
      if (!tb) return "";
      var numCols = tb.numCols || [];
      var head = "<thead><tr>" + tb.head.map(function (h, i) {
        return "<th" + (numCols.indexOf(i) >= 0 ? ' class="num"' : "") + ">" + cell(h) + "</th>";
      }).join("") + "</tr></thead>";
      var body = "<tbody>" + tb.rows.map(function (r, ri) {
        if (!Array.isArray(r)) {
          return '<tr class="group-row"><td colspan="' + tb.head.length + '">' + cell(r.group) + "</td></tr>";
        }
        var total = tb.totalLast && ri === tb.rows.length - 1 ? ' class="total-row"' : "";
        return "<tr" + total + ">" + r.map(function (c, i) {
          return "<td" + (numCols.indexOf(i) >= 0 ? ' class="num"' : "") + ">" + cell(c) + "</td>";
        }).join("") + "</tr>";
      }).join("") + "</tbody>";
      return '<div class="card thesis-table"><div class="table-caption"><strong>' + t("ui_table") + " " +
        tb.num + ".</strong> " + t(tb.cap) + '</div><div class="table-container"><table class="data-table">' +
        head + body + "</table></div></div>";
    }

    function figureCaption(f) {
      return "<strong>" + t("ui_figure") + " " + f.num + ".</strong> " + t(f.cap);
    }
    function renderFigure(id) {
      var f = D.figures[id];
      if (!f) return "";
      return '<figure class="card thesis-figure" data-fig="' + id + '">' +
        '<div class="tour-chart-wrapper fig-zoom" data-fig="' + id + '" title="' + stripTags(t("ui_zoom")) + '">' +
        '<img src="' + f.src + '" alt="' + stripTags(t("ui_figure") + " " + f.num + ". " + t(f.title)) + '" class="tour-chart-img" loading="lazy">' +
        '<div class="tour-chart-overlay-tip">' + t("ui_zoom") + "</div></div>" +
        '<figcaption class="fig-caption">' + figureCaption(f) + "</figcaption></figure>";
    }

    function renderFlow(b) {
      return '<figure class="card thesis-figure flow-figure"><ol class="flow-list">' +
        b.flow.map(function (k) { return "<li>" + t(k) + "</li>"; }).join("") +
        '</ol><figcaption class="fig-caption"><strong>' + t("ui_figure") + " " + b.num + ".</strong> " +
        t(b.cap) + "</figcaption></figure>";
    }

    function renderBlock(b) {
      if (b.h) return '<h3 class="block-h">' + t(b.h) + "</h3>";
      if (b.p) return '<p class="prose">' + t(b.p) + "</p>";
      if (b.note) return '<div class="callout">' + t(b.note) + "</div>";
      if (b.list) {
        var tag = b.ordered ? "ol" : "ul";
        return "<" + tag + ' class="prose-list">' + b.list.map(function (k) {
          return "<li>" + t(k) + "</li>";
        }).join("") + "</" + tag + ">";
      }
      if (b.details) return '<details class="c5-box"><summary>' + t(b.details) + "</summary>" + b.body.map(renderBlock).join("") + "</details>";
      if (b.table) return renderTable(b.table);
      if (b.fig) return renderFigure(b.fig);
      if (b.flow) return renderFlow(b);
      if (b.sim) return '<div class="card sim-card" id="sim-target"></div>';
      if (b.gallery) {
        return '<div class="gallery-toolbar"><div class="gallery-search-row">' +
          '<input type="search" id="gallery-search-input" class="gallery-search-input" data-i18n-placeholder="ui_gallery_search" placeholder="' +
          stripTags(t("ui_gallery_search")) + '" value="' + state.gallery.replace(/"/g, "&quot;") + '"></div></div>' +
          '<div id="gallery-grid-target" class="gallery-grid"></div>';
      }
      return "";
    }

    function renderTabs() {
      var target = document.getElementById("tabs-target");
      if (!target) return;
      target.innerHTML = D.tabs.map(function (tab, i) {
        var active = tab.id === state.tab ? " active" : "";
        return '<section id="' + tab.id + '" class="tab-pane' + active + '" role="tabpanel">' +
          '<div class="section-header"><div class="section-titles"><h2><span class="tab-idx">' + pad(i) +
          "</span> " + t(tab.h2) + '</h2><p class="tab-ref">' + t("ui_in_thesis") + " " + t(tab.ref) +
          '</p></div></div><div class="tab-body">' + tab.blocks.map(renderBlock).join("") + "</div></section>";
      }).join("");

      target.querySelectorAll(".fig-zoom").forEach(function (el) {
        el.addEventListener("click", function () { openFigure(el.getAttribute("data-fig")); });
      });
      var search = document.getElementById("gallery-search-input");
      if (search) {
        search.addEventListener("input", function (e) {
          state.gallery = e.target.value;
          renderGallery();
        });
      }
      renderGallery();
      renderSim();
    }

    // ---- Galleria con ricerca per titolo ----
    function normalize(s) {
      return s.toLowerCase().normalize("NFD").replace(/[̀-ͯ]/g, "");
    }
    function renderGallery() {
      var grid = document.getElementById("gallery-grid-target");
      if (!grid) return;
      var q = normalize(state.gallery.trim());
      var items = D.gallery.filter(function (id) {
        var f = D.figures[id];
        var title = t("ui_figure") + " " + f.num + " " + stripTags(t(f.title));
        return !q || normalize(title).indexOf(q) >= 0;
      });
      if (!items.length) {
        grid.innerHTML = '<div class="gallery-empty">' + t("ui_gallery_empty") + "</div>";
        return;
      }
      grid.innerHTML = items.map(function (id) {
        var f = D.figures[id];
        return '<div class="gallery-card" data-fig="' + id + '" tabindex="0" role="button">' +
          '<div class="gallery-card-thumb-wrapper"><img src="' + f.src + '" alt="' +
          stripTags(t("ui_figure") + " " + f.num + ". " + t(f.title)) + '" class="gallery-card-img" loading="lazy"></div>' +
          '<div class="gallery-card-body"><div class="gallery-card-header-row"><span class="gallery-card-tag">' +
          t("ui_figure") + " " + f.num + '</span></div><h4 class="gallery-card-title">' + t(f.title) +
          '</h4><div class="gallery-card-footer"><span>' + t("ui_zoom") + "</span></div></div></div>";
      }).join("");
      grid.querySelectorAll(".gallery-card").forEach(function (card) {
        card.addEventListener("click", function () { openFigure(card.getAttribute("data-fig")); });
        card.addEventListener("keydown", function (e) {
          if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openFigure(card.getAttribute("data-fig")); }
        });
      });
    }

    // ---- Scheda della soglia di probabilità (solo valori riportati dalla tesi) ----
    function thrValue(i) { return (D.threshold.start + i * D.threshold.step).toFixed(3); }
    function inRanges(v, ranges) {
      var x = parseFloat(v);
      return ranges.some(function (r) { return x >= parseFloat(r[0]) - 1e-9 && x <= parseFloat(r[1]) + 1e-9; });
    }
    function rfBeats(v) { return D.threshold.rfNotWorse.indexOf(v) < 0; }

    function renderSim() {
      var box = document.getElementById("sim-target");
      if (!box) return;
      var th = D.threshold;
      var strip = "";
      for (var i = 0; i < th.count; i++) {
        var v = thrValue(i);
        strip += '<button type="button" class="thr-cell ' + (rfBeats(v) ? "yes" : "nw") + (i === state.thr ? " active" : "") +
          '" data-i="' + i + '" title="' + fmtNum(v, state.lang) + '" aria-label="' + fmtNum(v, state.lang) + '"></button>';
      }
      box.innerHTML = '<h3 class="block-h">' + t("ut_sim_h") + '</h3><p class="prose">' + t("ut_sim_p") + "</p>" +
        '<div class="interactive-slider-box"><div class="slider-controls">' +
        '<label class="slider-label" for="thr-slider">' + t("ut_sim_label") + "</label>" +
        '<input type="range" min="0" max="' + (th.count - 1) + '" step="1" value="' + state.thr + '" class="slider-input" id="thr-slider">' +
        '<span class="slider-val-display" id="thr-display"></span></div>' +
        '<div class="thr-strip" id="thr-strip">' + strip + "</div>" +
        '<div class="thr-legend"><span><i class="thr-dot yes"></i>' + t("ut_sim_legend_yes") + "</span>" +
        '<span><i class="thr-dot nw"></i>' + t("ut_sim_legend_nw") + "</span></div></div>" +
        '<div class="sim-out" id="thr-out"></div>';

      var slider = document.getElementById("thr-slider");
      slider.addEventListener("input", function (e) { state.thr = parseInt(e.target.value, 10); updateSim(); });
      box.querySelectorAll(".thr-cell").forEach(function (c) {
        c.addEventListener("click", function () {
          state.thr = parseInt(c.getAttribute("data-i"), 10);
          slider.value = String(state.thr);
          updateSim();
        });
      });
      updateSim();
    }

    function simCard(title, body, cls) {
      return '<div class="sim-item ' + (cls || "") + '"><div class="sim-item-title">' + title +
        '</div><div class="sim-item-body">' + body + "</div></div>";
    }

    function updateSim() {
      var out = document.getElementById("thr-out");
      var disp = document.getElementById("thr-display");
      if (!out) return;
      var th = D.threshold;
      var v = thrValue(state.thr);
      if (disp) disp.textContent = fmtNum(v, state.lang);
      document.querySelectorAll(".thr-cell").forEach(function (c) {
        c.classList.toggle("active", parseInt(c.getAttribute("data-i"), 10) === state.thr);
      });

      var beats = rfBeats(v);
      var html = '<div class="sim-grid">' +
        simCard(t("ut_sim_all_title"), t(beats ? "ut_sim_all_yes" : "ut_sim_all_nw"), beats ? "ok" : "warn") +
        simCard(t("ut_sim_dia_title"), t(inRanges(v, th.diabetesRanges) ? "ut_sim_dia_yes" : "ut_sim_dia_no"),
          inRanges(v, th.diabetesRanges) ? "ok" : "neutral") +
        simCard(t("ut_sim_nodia_title"), t(beats ? "ut_sim_nodia_yes" : "ut_sim_nodia_no"), beats ? "ok" : "neutral") +
        "</div>";

      var p = th.points[v];
      var values = "";
      if (p && p.notes) values += p.notes.map(function (k) { return '<p class="prose">' + t(k) + "</p>"; }).join("");
      if (p && p.col) {
        var tb = D.tables.t4_2;
        var rows = tb.rows.map(function (r) {
          if (!Array.isArray(r)) return '<tr class="group-row"><td colspan="2">' + cell(r.group) + "</td></tr>";
          return "<tr><td>" + cell(r[0]) + '</td><td class="num">' + cell(r[p.col]) + "</td></tr>";
        }).join("");
        values += '<div class="table-caption">' + t("ut_sim_tab_src") + '</div><div class="table-container"><table class="data-table"><thead><tr><th></th><th class="num">' +
          cell(tb.head[p.col]) + "</th></tr></thead><tbody>" + rows + "</tbody></table></div>";
      }
      if (p && p.test) values += simCard(t("ut_sim_test_title"), t(p.test), "ok");
      html += '<div class="sim-values"><div class="sim-item-title">' + t("ut_sim_values") + "</div>" +
        (values || '<p class="prose muted">' + t("ut_sim_none") + "</p>") + "</div>";
      out.innerHTML = html;
    }

    // ---- Lightbox ----
    var modal = document.getElementById("chart-lightbox-modal");
    var modalImg = document.getElementById("lightbox-img");
    var modalCap = document.getElementById("lightbox-caption");
    function openFigure(id) {
      var f = D.figures[id];
      if (!f || !modal || !modalImg) return;
      modalImg.src = f.src;
      modalImg.alt = stripTags(t("ui_figure") + " " + f.num + ". " + t(f.title));
      if (modalCap) modalCap.innerHTML = figureCaption(f);
      modal.classList.add("active");
      modal.setAttribute("aria-hidden", "false");
    }
    function closeModal() {
      if (!modal) return;
      modal.classList.remove("active");
      modal.setAttribute("aria-hidden", "true");
    }
    var closeBtn = document.getElementById("lightbox-close-btn");
    if (closeBtn) closeBtn.addEventListener("click", closeModal);
    if (modal) modal.addEventListener("click", function (e) { if (e.target === modal) closeModal(); });
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && modal && modal.classList.contains("active")) closeModal();
    });

    // ---- Tour interattivo: le schede in sequenza ----
    function renderTour() {
      var i = tabIndex(state.tab);
      var counter = document.getElementById("tour-counter");
      var prev = document.getElementById("tour-prev-btn");
      var next = document.getElementById("tour-next-btn");
      if (counter) counter.textContent = t("ui_counter").replace("{n}", String(i + 1)).replace("{tot}", String(D.tabs.length));
      if (prev) prev.disabled = i === 0;
      if (next) next.disabled = i === D.tabs.length - 1;
    }
    var prevBtn = document.getElementById("tour-prev-btn");
    var nextBtn = document.getElementById("tour-next-btn");
    if (prevBtn) prevBtn.addEventListener("click", function () {
      var i = tabIndex(state.tab);
      if (i > 0) switchTab(D.tabs[i - 1].id, true);
    });
    if (nextBtn) nextBtn.addEventListener("click", function () {
      var i = tabIndex(state.tab);
      if (i < D.tabs.length - 1) switchTab(D.tabs[i + 1].id, true);
    });

    // ---- Avvio ----
    function renderAll() {
      translateStatic();
      renderLevels();
      renderNav();
      renderTabs();
      renderTour();
    }
    applyTheme();
    renderAll();
  });
})();
