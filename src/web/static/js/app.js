// ═══════════════════════════════════════════════════════════════
// FORECAST BENCHMARK — Application Logic (professional UI)
// ═══════════════════════════════════════════════════════════════

function initialTheme() {
    try {
        var q = new URLSearchParams(location.search).get('theme');
        if (q === 'dark' || q === 'light') return q;
    } catch(e) {}
    var saved = localStorage.getItem('theme');
    if (saved) return saved;
    // Primera visita: respeta la preferencia del sistema.
    if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) return 'dark';
    return 'light';
}

var App = {
    theme: initialTheme(),
    lang: localStorage.getItem('lang') || 'es',
    i18n: {},
    listening: false,
    recognition: null,
    messages: [],
    data: null,          // cached {comparativa, validacion}
    forecast: null,      // cached forecast payload
    charts: {},          // registry of live Chart instances by id

    // ── Init ──────────────────────────────────────────────────
    async init() {
        document.documentElement.className = this.theme;
        this.highlightNav();
        this.updateThemeBtn();
        this.updateLangBtns();
        var ok = await this.loadI18n();
        if (ok) this.applyI18n();
        this.pollStatus();
        this.loadPipeline();
        this.loadChatHistory();
    },

    // ── Navigation ────────────────────────────────────────────
    highlightNav() {
        var page = document.body.getAttribute('data-page') || 'home';
        var el = document.getElementById('nav-' + page);
        if (el) el.classList.add('active');
    },
    page() { return document.body.getAttribute('data-page') || 'home'; },

    // ── Theme ─────────────────────────────────────────────────
    toggleTheme() {
        this.theme = this.theme === 'light' ? 'dark' : 'light';
        localStorage.setItem('theme', this.theme);
        document.documentElement.className = this.theme;
        this.updateThemeBtn();
        this.rerenderCharts();   // recolor charts for new theme
    },
    updateThemeBtn() {
        var lbl = document.getElementById('theme-label');
        if (lbl) lbl.textContent = this.theme === 'light' ? '🌙 Oscuro' : '☀️ Claro';
        var s = document.getElementById('settings-theme-label');
        if (s) s.textContent = this.theme === 'light' ? '🌙' : '☀️';
    },

    // ── i18n ──────────────────────────────────────────────────
    async loadI18n() {
        try {
            var r = await fetch('/api/i18n/' + this.lang);
            if (!r.ok) throw new Error('HTTP ' + r.status);
            var d = await r.json();
            this.i18n = d.keys || {};
            return true;
        } catch(e) { console.warn('i18n:', e); return false; }
    },
    applyI18n() {
        var els = document.querySelectorAll('[data-i18n]');
        for (var i = 0; i < els.length; i++) {
            var k = els[i].getAttribute('data-i18n');
            if (this.i18n[k]) els[i].textContent = this.i18n[k];
        }
    },
    setLang(l) {
        this.lang = l;
        localStorage.setItem('lang', l);
        document.cookie = 'lang=' + l + ';path=/;max-age=31536000';
        this.updateLangBtns();
        var self = this;
        this.loadI18n().then(function(ok) { if (ok) self.applyI18n(); });
    },
    updateLangBtns() {
        var es = document.getElementById('btn-lang-es');
        var en = document.getElementById('btn-lang-en');
        if (es) es.className = this.lang === 'es' ? 'active' : '';
        if (en) en.className = this.lang === 'en' ? 'active' : '';
    },

    // ── Server status pill ────────────────────────────────────
    async pollStatus() {
        var el = document.getElementById('pipeline-status');
        try {
            var r = await fetch('/health');
            var d = await r.json();
            if (!el) return;
            if (d.pipeline_ready) {
                el.innerHTML = '<span class="status-dot"></span>' + this.tr('status.ready', 'Pipeline listo');
            } else {
                el.innerHTML = '<span class="status-dot warming"></span>' + this.tr('status.warming', 'Entrenando modelos…');
                var self = this;
                setTimeout(function(){ self.pollStatus(); }, 2500);
            }
        } catch(e) {
            if (el) el.innerHTML = '<span class="status-dot warming"></span>' + this.tr('status.offline', 'Sin conexión');
        }
    },
    tr(key, fallback) { return this.i18n[key] || fallback; },

    // ── Pipeline Data ─────────────────────────────────────────
    async loadPipeline() {
        var page = this.page();
        if (page === 'forecast') { updateForecast(7); return; }
        if (page === 'eda' || page === 'reportes' || page === 'settings') return;
        try {
            var r = await fetch('/api/pipeline');
            if (!r.ok) throw new Error('Pipeline HTTP ' + r.status);
            this.data = await r.json();
            this.renderCurrentPage();
        } catch(e) {
            console.error('Pipeline:', e);
            this.showToast('No se pudieron cargar los datos. El pipeline puede estar entrenando (espera ~15 s y recarga).', 'error');
        }
    },
    renderCurrentPage() {
        if (!this.data) return;
        var d = this.data, page = this.page();
        if (page === 'home') renderHome(d.comparativa, d.validacion);
        if (page === 'comparativa') renderComparativa(d.validacion);
        if (page === 'validacion') renderValidacion(d.validacion);
    },
    rerenderCharts() {
        // Re-run the page render so Chart.js picks up new theme colors.
        if (this.data) this.renderCurrentPage();
        if (this.page() === 'forecast' && this.forecast) drawForecast(this.forecast);
    },

    // ── Chat ──────────────────────────────────────────────────
    loadChatHistory() {
        try {
            var s = sessionStorage.getItem('chat_history');
            if (s) this.messages = JSON.parse(s);
        } catch(e) {}
        this.renderChat();
    },
    sendMessage() {
        var inp = document.getElementById('chat-input');
        if (!inp) return;
        var t = inp.value.trim();
        if (!t) return;
        inp.value = '';
        this.ask(t);
    },
    async ask(text) {
        this.messages.push({role: 'user', content: text});
        this.renderChat(true);
        try {
            var r = await fetch('/api/chat?q=' + encodeURIComponent(text) + '&lang=' + this.lang);
            if (!r.ok) throw new Error('HTTP ' + r.status);
            var d = await r.json();
            this.messages.push({role: 'assistant', content: d.response || 'Sin respuesta'});
        } catch(e) {
            this.messages.push({role: 'assistant', content: 'Error de conexión con el servidor.'});
            console.error('Chat error:', e);
        }
        this.renderChat();
        try { sessionStorage.setItem('chat_history', JSON.stringify(this.messages.slice(-30))); } catch(e) {}
    },
    renderChat(typing) {
        var c = document.getElementById('chat-messages');
        if (!c) return;
        if (!this.messages.length && !typing) {
            c.innerHTML = '<div class="chat-empty"><span class="ic">✦</span>' +
                this.tr('chat.empty', 'Pregúntame sobre las métricas, los modelos o la validación.') + '</div>';
            return;
        }
        var h = '';
        for (var i = Math.max(0, this.messages.length - 20); i < this.messages.length; i++) {
            var m = this.messages[i];
            h += '<div class="chat-msg ' + m.role + '"><div class="msg-content">' + escapeHtml(m.content) + '</div></div>';
        }
        if (typing) h += '<div class="chat-msg assistant"><div class="typing"><span></span><span></span><span></span></div></div>';
        c.innerHTML = h;
        c.scrollTop = c.scrollHeight;
    },
    clearChat() {
        this.messages = [];
        sessionStorage.removeItem('chat_history');
        this.renderChat();
    },
    toggleChat() {
        var p = document.getElementById('chat-panel');
        if (p) p.style.display = p.style.display === 'none' ? '' : 'none';
    },

    // ── Voice ─────────────────────────────────────────────────
    startVoice() {
        var SR = window.SpeechRecognition || window.webkitSpeechRecognition;
        if (!SR) { this.showToast('Reconocimiento de voz no soportado. Usa Chrome o Edge.', 'error'); return; }
        if (this.listening) { this.stopVoice(); return; }
        try {
            this.recognition = new SR();
            this.recognition.lang = this.lang === 'es' ? 'es-ES' : 'en-US';
            this.recognition.interimResults = false;
            var self = this;
            this.recognition.onresult = function(e) { self.ask(e.results[0][0].transcript); };
            this.recognition.onerror = function() { self.listening = false; self.updateMicBtn(); };
            this.recognition.onend = function() { self.listening = false; self.updateMicBtn(); };
            this.recognition.start();
            this.listening = true;
            this.updateMicBtn();
        } catch(e) { this.showToast('Error al acceder al micrófono. Verifica permisos.', 'error'); }
    },
    stopVoice() { if (this.recognition) this.recognition.stop(); this.listening = false; this.updateMicBtn(); },
    updateMicBtn() {
        var b = document.getElementById('mic-btn');
        if (!b) return;
        if (this.listening) { b.textContent = '⏹'; b.classList.add('recording'); }
        else { b.textContent = '🎤'; b.classList.remove('recording'); }
    },

    // ── Toast ─────────────────────────────────────────────────
    showToast(msg, type) {
        var old = document.querySelector('.toast');
        if (old) old.remove();
        var icons = {error: '⚠️', success: '✓', info: 'ℹ️'};
        var t = document.createElement('div');
        t.className = 'toast ' + (type || 'success');
        t.innerHTML = '<span class="t-ic">' + (icons[type] || icons.success) + '</span><span>' + escapeHtml(msg) + '</span>';
        document.body.appendChild(t);
        setTimeout(function() { t.remove(); }, 5200);
    }
};

document.addEventListener('DOMContentLoaded', function() { App.init(); });

// ═══════════════════════════════════════════════════════════════
// CHART THEMING
// ═══════════════════════════════════════════════════════════════
function cssVar(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
function chartTheme() {
    return {
        text: cssVar('--text2') || '#5b6b82',
        grid: cssVar('--grid-line') || '#eaeff4',
        surface: cssVar('--card') || '#fff',
        border: cssVar('--border') || '#e6ebf1',
        c1: cssVar('--chart-1') || '#0d9f6e',
        c2: cssVar('--chart-2') || '#6366f1',
        c3: cssVar('--chart-3') || '#f59e0b',
        c4: cssVar('--chart-4') || '#0ea5e9',
        rose: cssVar('--rose') || '#e11d48'
    };
}
function schoolColor(esc, t) {
    if (esc === 'machine_learning') return t.c2;
    if (esc === 'estadistica') return t.c4;
    if (esc === 'hibrido') return t.c3;
    return t.c1;
}
function baseChartOpts(t) {
    return {
        responsive: true, maintainAspectRatio: false,
        plugins: {
            legend: { labels: { color: t.text, font: { family: 'Inter, sans-serif', size: 11 }, usePointStyle: true, pointStyle: 'circle', boxWidth: 8 } },
            tooltip: {
                backgroundColor: t.surface, titleColor: cssVar('--text'), bodyColor: t.text,
                borderColor: t.border, borderWidth: 1, padding: 11, cornerRadius: 10,
                titleFont: { weight: '700', size: 12 }, bodyFont: { size: 12 }, boxPadding: 5, usePointStyle: true
            }
        },
        scales: {
            x: { grid: { color: t.grid, drawBorder: false }, ticks: { color: t.text, font: { size: 10.5 } }, border: { display: false } },
            y: { grid: { color: t.grid, drawBorder: false }, ticks: { color: t.text, font: { size: 10.5 } }, border: { display: false } }
        }
    };
}
function destroyChart(id) { if (App.charts[id]) { App.charts[id].destroy(); delete App.charts[id]; } }
function mkChart(id, cfg) {
    var el = document.getElementById(id);
    if (!el) return;
    destroyChart(id);
    App.charts[id] = new Chart(el, cfg);
}

// ═══════════════════════════════════════════════════════════════
// PAGE RENDERERS
// ═══════════════════════════════════════════════════════════════
function renderHome(comp, val) {
    var ranking = val.ranking_unificado || [];
    var g = val.ganador || {}, top1 = ranking[0] || {};

    // winner spotlight
    var ws = document.getElementById('winner-slot');
    if (ws) {
        ws.innerHTML =
            '<div class="winner-card"><div class="winner-left">' +
                '<div class="winner-tag">🏆 ' + App.tr('home.winner_tag', 'Modelo ganador') + '</div>' +
                '<div class="winner-name">' + esc(g.nombre || top1.nombre || '—') + '</div>' +
                '<div class="winner-chips">' +
                    '<span class="chip">' + schoolIcon(g.escuela) + ' ' + schoolLabel(g.escuela) + '</span>' +
                    '<span class="chip">' + esc(prettyFamily(top1.familia)) + '</span>' +
                '</div>' +
            '</div><div class="winner-stats">' +
                winStat(fmt(top1.score_compuesto, 3), 'Score') +
                winStat(fmt(top1.r2, 4), 'R²') +
                winStat(fmt(top1.mae, 2), 'MAE kg') +
                winStat(fmt(top1.mape_pct, 1) + '%', 'MAPE') +
            '</div></div>';
    }

    setText('m-school', schoolLabel(g.escuela));
    setText('m-r2', fmt(top1.r2, 4));
    setText('m-mae', fmt(top1.mae, 2));
    setText('m-total', String(ranking.length));

    // top 5 table
    var top = ranking.slice(0, 5);
    var rows = top.map(function(x, i) {
        return '<tr' + (i === 0 ? ' class="is-top"' : '') + '>' +
            '<td>' + medal(i + 1) + '</td>' +
            '<td class="name">' + esc(x.nombre) + '</td>' +
            '<td>' + schoolBadge(x.escuela) + '</td>' +
            '<td class="num">' + fmt(x.mae, 2) + '</td>' +
            '<td class="num">' + fmt(x.r2, 4) + '</td>' +
            '<td>' + scoreBar(x.score_compuesto) + '</td></tr>';
    }).join('');
    var w = document.getElementById('home-top5-wrapper');
    if (w) w.innerHTML = '<table class="data-table"><thead><tr><th>#</th><th>Modelo</th><th>Escuela</th><th class="num">MAE</th><th class="num">R²</th><th>Score</th></tr></thead><tbody>' + rows + '</tbody></table>';

    // home scores mini chart
    var t = chartTheme();
    mkChart('homeScoresChart', {
        type: 'bar',
        data: {
            labels: top.map(function(x){ return truncate(x.nombre, 16); }),
            datasets: [{
                data: top.map(function(x){ return x.score_compuesto; }),
                backgroundColor: top.map(function(x){ return schoolColor(x.escuela, t); }),
                borderRadius: 6, borderSkipped: false, maxBarThickness: 46
            }]
        },
        options: Object.assign(baseChartOpts(t), {
            plugins: { legend: { display: false }, tooltip: baseChartOpts(t).plugins.tooltip },
            scales: { x: baseChartOpts(t).scales.x, y: Object.assign({}, baseChartOpts(t).scales.y, { beginAtZero: true, suggestedMax: 1 }) }
        })
    });

    // dataset info
    var ds = val.dataset || {};
    var cds = (comp && comp.dataset) || {};
    var feats = (comp && comp.features_usadas) || [];
    var di = document.getElementById('home-dataset');
    if (di) {
        di.innerHTML =
            '<div class="info-grid">' +
                infoCell(App.tr('ds.total', 'Días totales'), ds.n_total || cds.filas_utilizables || '—') +
                infoCell(App.tr('ds.train', 'Entrenamiento'), ds.n_train || '—') +
                infoCell(App.tr('ds.test', 'Prueba'), ds.n_test || '—') +
                infoCell(App.tr('ds.avg', 'Prom. diario'), cds.kg_promedio_diario ? fmt(cds.kg_promedio_diario, 1) + ' <small>kg</small>' : '—') +
                infoCell(App.tr('ds.range', 'Rango'), '<span style="font-size:13px">' + (ds.fecha_inicio || '?') + ' → ' + (ds.fecha_fin || '?') + '</span>') +
            '</div>' +
            (feats.length ? '<div style="margin-top:14px"><div class="section-desc" style="margin-bottom:8px">' + App.tr('ds.features', 'Features de ingeniería') + ' (' + feats.length + ')</div><div class="feature-tags">' +
                feats.map(function(f){ return '<span class="ft">' + esc(f) + '</span>'; }).join('') + '</div></div>' : '');
    }
}

function renderComparativa(val) {
    var ranking = val.ranking_unificado || [];
    var t = chartTheme();

    // ranking table
    var rows = ranking.map(function(r, i) {
        var me = r.metricas_extra || {};
        return '<tr' + (i === 0 ? ' class="is-top"' : '') + '>' +
            '<td>' + medal(i + 1) + '</td>' +
            '<td class="name">' + esc(r.nombre) + '</td>' +
            '<td>' + schoolBadge(r.escuela) + '</td>' +
            '<td>' + esc(prettyFamily(r.familia)) + '</td>' +
            '<td class="num">' + fmt(r.mae, 2) + '</td>' +
            '<td class="num">' + fmt(r.rmse, 2) + '</td>' +
            '<td class="num">' + fmt(r.r2, 4) + '</td>' +
            '<td class="num">' + fmt(r.mape_pct, 2) + '</td>' +
            '<td class="num">' + fmt(me.mase, 3) + '</td>' +
            '<td class="num">' + fmt(me.theil_u, 3) + '</td>' +
            '<td>' + scoreBar(r.score_compuesto) + '</td></tr>';
    }).join('');
    var w = document.getElementById('ranking-table-wrapper');
    if (w) w.innerHTML = '<table class="data-table"><thead><tr>' +
        ['#','Modelo','Escuela','Familia','MAE','RMSE','R²','MAPE%','MASE','Theil-U','Score']
            .map(function(h, i){ return '<th' + (i >= 4 && i <= 9 ? ' class="num"' : '') + '>' + h + '</th>'; }).join('') +
        '</tr></thead><tbody>' + rows + '</tbody></table>';

    // horizontal bar of scores (all models)
    var ord = ranking.slice().reverse();
    mkChart('scoresChart', {
        type: 'bar',
        data: {
            labels: ord.map(function(r){ return truncate(r.nombre, 26); }),
            datasets: [{
                data: ord.map(function(r){ return r.score_compuesto; }),
                backgroundColor: ord.map(function(r){ return schoolColor(r.escuela, t); }),
                borderRadius: 5, borderSkipped: false
            }]
        },
        options: Object.assign(baseChartOpts(t), {
            indexAxis: 'y',
            plugins: {
                legend: { display: false },
                tooltip: Object.assign(baseChartOpts(t).plugins.tooltip, {
                    callbacks: { label: function(c){ return 'Score: ' + c.parsed.x.toFixed(3); } }
                })
            },
            scales: {
                x: Object.assign({}, baseChartOpts(t).scales.x, { beginAtZero: true, suggestedMax: 1 }),
                y: Object.assign({}, baseChartOpts(t).scales.y, { grid: { display: false } })
            }
        })
    });

    // scatter: MAE (x) vs R2 (y)
    var groups = {};
    ranking.forEach(function(r){
        (groups[r.escuela] = groups[r.escuela] || []).push({ x: r.mae, y: r.r2, m: r.nombre });
    });
    var datasets = Object.keys(groups).map(function(esc){
        return {
            label: schoolLabel(esc),
            data: groups[esc],
            backgroundColor: schoolColor(esc, t),
            borderColor: schoolColor(esc, t),
            pointRadius: 7, pointHoverRadius: 9
        };
    });
    mkChart('scatterChart', {
        type: 'scatter',
        data: { datasets: datasets },
        options: Object.assign(baseChartOpts(t), {
            plugins: {
                legend: { display: false },
                tooltip: Object.assign(baseChartOpts(t).plugins.tooltip, {
                    callbacks: { label: function(c){ return c.raw.m + '  (MAE ' + c.raw.x.toFixed(2) + ', R² ' + c.raw.y.toFixed(3) + ')'; } }
                })
            },
            scales: {
                x: Object.assign({}, baseChartOpts(t).scales.x, { title: { display: true, text: 'MAE (kg) — menor es mejor', color: t.text, font: { size: 11 } } }),
                y: Object.assign({}, baseChartOpts(t).scales.y, { title: { display: true, text: 'R² — mayor es mejor', color: t.text, font: { size: 11 } } })
            }
        })
    });
    var lg = document.getElementById('scatter-legend');
    if (lg) lg.innerHTML = ['machine_learning','estadistica','hibrido'].map(function(e){
        return '<span class="lg"><span class="dot" style="background:' + schoolColor(e, t) + '"></span>' + schoolLabel(e) + '</span>';
    }).join('');
}

function renderValidacion(val) {
    var t = chartTheme();
    var cv = (val.cross_validation && val.cross_validation.por_modelo) || {};
    var names = Object.keys(cv);

    // CV chart: MAE mean + RMSE mean grouped bars
    mkChart('cvChart', {
        type: 'bar',
        data: {
            labels: names.map(function(n){ return truncate(n, 18); }),
            datasets: [
                { label: 'MAE medio', data: names.map(function(n){ return cv[n].mae_mean; }), backgroundColor: t.c1, borderRadius: 5, borderSkipped: false },
                { label: 'RMSE medio', data: names.map(function(n){ return cv[n].rmse_mean; }), backgroundColor: t.c2, borderRadius: 5, borderSkipped: false }
            ]
        },
        options: Object.assign(baseChartOpts(t), {
            plugins: {
                legend: baseChartOpts(t).plugins.legend,
                tooltip: Object.assign(baseChartOpts(t).plugins.tooltip, {
                    callbacks: { afterBody: function(items){
                        var n = names[items[0].dataIndex]; var s = cv[n];
                        return '± ' + (s.mae_std || 0).toFixed(2) + ' (std) · ' + (s.n_folds || 0) + ' folds';
                    } }
                })
            }
        })
    });

    // CV table
    var rows = names.map(function(n){
        var s = cv[n];
        return '<tr><td class="name">' + esc(n) + '</td>' +
            '<td class="num">' + fmt(s.mae_mean, 2) + '</td><td class="num">± ' + fmt(s.mae_std, 2) + '</td>' +
            '<td class="num">' + fmt(s.rmse_mean, 2) + '</td><td class="num">± ' + fmt(s.rmse_std, 2) + '</td>' +
            '<td class="num">' + fmt(s.r2_mean, 3) + '</td><td class="num">± ' + fmt(s.r2_std, 3) + '</td>' +
            '<td class="num">' + (s.n_folds || '—') + '</td></tr>';
    }).join('');
    var w = document.getElementById('cv-table-wrapper');
    if (w) w.innerHTML = '<table class="data-table"><thead><tr>' +
        ['Modelo','MAE μ','MAE σ','RMSE μ','RMSE σ','R² μ','R² σ','Folds']
            .map(function(h,i){ return '<th' + (i >= 1 ? ' class="num"' : '') + '>' + h + '</th>'; }).join('') +
        '</tr></thead><tbody>' + rows + '</tbody></table>';

    // tests
    var tests = val.tests_estadisticos || {};
    document.getElementById('tab-serie').innerHTML = testGrid(tests.serie_original || []);
    document.getElementById('tab-residuos').innerHTML = testGrid(tests.residuos_ganador || []);
    document.getElementById('tab-dm').innerHTML = dmGrid(tests.diebold_mariano || []);
}

function testGrid(arr) {
    if (!arr.length) return emptyState('Sin pruebas disponibles.');
    return '<div class="test-grid">' + arr.map(function(t){
        // "rechaza"/"no rechaza" se refiere a H0 — su bondad depende del test,
        // por eso el chip es neutral/informativo (no rojo=malo).
        var conc = (t.conclusion || '').toLowerCase();
        var rejects = conc.indexOf('rechaza') === 0;   // empieza con "rechaza" (no "no rechaza")
        var chipCls = rejects ? 'badge-hybrid' : 'badge-stat';
        var tag = '<span class="badge ' + chipCls + '">H₀ ' + esc(t.conclusion) + '</span>';
        return '<div class="test-item">' +
            '<div class="t-head"><span class="t-name">' + esc(t.nombre) + '</span>' + tag + '</div>' +
            '<div class="t-stats"><span>stat: <b>' + fmt(t.estadistico, 3) + '</b></span><span>p: <b>' + fmt(t.p_valor, 4) + '</b></span></div>' +
            '<div class="t-interp">' + esc(t.interpretacion || '') + '</div></div>';
    }).join('') + '</div>';
}
function dmGrid(arr) {
    if (!arr.length) return emptyState('Sin comparaciones Diebold-Mariano.');
    return '<div class="test-grid">' + arr.map(function(t){
        return '<div class="test-item">' +
            '<div class="t-head"><span class="t-name">' + esc(t.nombre) + '</span><span class="chip">p ' + fmt(t.p_valor, 4) + '</span></div>' +
            '<div class="t-interp"><b>' + esc(t.conclusion || '') + '</b><br>' + esc(t.interpretacion || '') + '</div></div>';
    }).join('') + '</div>';
}

// ── Forecast ──────────────────────────────────────────────────
async function updateForecast(dias) {
    setText('horizon-value', dias);
    try {
        var r = await fetch('/api/forecast/' + dias);
        App.forecast = await r.json();
        drawForecast(App.forecast);
    } catch(e) { console.error('Forecast:', e); App.showToast('Error al generar el pronóstico.', 'error'); }
}
function drawForecast(d) {
    var t = chartTheme();
    var hist = d.historico || [], fc = d.forecast || [];
    var labels = hist.map(function(h){ return h.fecha; }).concat(fc.map(function(f){ return f.fecha; }));
    var hd = hist.map(function(h){ return h.kg; }).concat(new Array(fc.length).fill(null));
    // bridge: last hist point connects to first forecast
    var fd = new Array(hist.length ? hist.length - 1 : 0).fill(null);
    if (hist.length) fd.push(hist[hist.length - 1].kg);
    fd = fd.concat(fc.map(function(f){ return f.kg; }));

    mkChart('forecastChart', {
        type: 'line',
        data: { labels: labels, datasets: [
            { label: 'Histórico', data: hd, borderColor: t.c1, backgroundColor: hexA(t.c1, 0.10), fill: true, tension: 0.25, pointRadius: 0, borderWidth: 2 },
            { label: 'Pronóstico', data: fd, borderColor: t.rose, backgroundColor: hexA(t.rose, 0.08), fill: true, borderDash: [6,4], tension: 0.25, pointRadius: 3, pointBackgroundColor: t.rose, borderWidth: 2 }
        ]},
        options: Object.assign(baseChartOpts(t), {
            interaction: { intersect: false, mode: 'index' },
            plugins: { legend: { display: false }, tooltip: baseChartOpts(t).plugins.tooltip },
            scales: {
                x: Object.assign({}, baseChartOpts(t).scales.x, { grid: { display: false }, ticks: { color: t.text, maxTicksLimit: 10, font: { size: 10 } } }),
                y: Object.assign({}, baseChartOpts(t).scales.y, { title: { display: true, text: 'kg / día', color: t.text, font: { size: 11 } } })
            }
        })
    });

    // forecast KPIs
    var kpis = document.getElementById('forecast-kpis');
    if (kpis && fc.length) {
        var vals = fc.map(function(f){ return f.kg; });
        var avg = vals.reduce(function(a,b){ return a + b; }, 0) / vals.length;
        var mn = Math.min.apply(null, vals), mx = Math.max.apply(null, vals);
        kpis.innerHTML =
            miniKpi('📅', 'Horizonte', fc.length + ' días') +
            miniKpi('📊', 'Promedio', fmt(avg, 1) + ' kg') +
            miniKpi('🔻', 'Mínimo', fmt(mn, 1) + ' kg') +
            miniKpi('🔺', 'Máximo', fmt(mx, 1) + ' kg');
    }

    // table
    var rows = fc.map(function(f){ return '<tr><td class="name">' + f.fecha + '</td><td class="num">' + fmt(f.kg, 2) + '</td></tr>'; }).join('');
    var w = document.getElementById('forecast-table-wrapper');
    if (w) w.innerHTML = '<table class="data-table"><thead><tr><th>Fecha</th><th class="num">kg previstos</th></tr></thead><tbody>' + rows + '</tbody></table>';
}

// ── Tabs ──────────────────────────────────────────────────────
function switchTab(name, btn) {
    document.querySelectorAll('.tab-content').forEach(function(el){ el.classList.remove('active'); });
    document.querySelectorAll('.segmented .tab').forEach(function(el){ el.classList.remove('active'); });
    var t = document.getElementById('tab-' + name);
    if (t) t.classList.add('active');
    if (btn) btn.classList.add('active');
    else if (window.event && window.event.target) window.event.target.classList.add('active');
}

// ═══════════════════════════════════════════════════════════════
// SMALL RENDER HELPERS
// ═══════════════════════════════════════════════════════════════
function winStat(v, k) { return '<div class="winner-stat"><div class="v">' + v + '</div><div class="k">' + k + '</div></div>'; }
function miniKpi(ic, label, val) {
    return '<div class="metric-card"><div class="metric-top"><span class="metric-label">' + label + '</span><span class="metric-ic">' + ic + '</span></div><div class="metric-value" style="font-size:22px">' + val + '</div></div>';
}
function infoCell(k, v) { return '<div class="info-cell"><div class="k">' + k + '</div><div class="v">' + v + '</div></div>'; }
function medal(n) {
    if (n === 1) return '<span class="rank-medal rank-1">1</span>';
    if (n === 2) return '<span class="rank-medal rank-2">2</span>';
    if (n === 3) return '<span class="rank-medal rank-3">3</span>';
    return '<span class="rank-medal rank-n">' + n + '</span>';
}
function scoreBar(v) {
    var pct = Math.max(0, Math.min(1, v || 0)) * 100;
    return '<div class="score-cell"><div class="score-track"><div class="score-fill" style="width:' + pct.toFixed(1) + '%"></div></div><span class="score-val">' + fmt(v, 3) + '</span></div>';
}
function schoolLabel(e) {
    return { machine_learning: 'Machine Learning', estadistica: 'Estadístico', hibrido: 'Híbrido' }[e] || (e || '—');
}
function schoolIcon(e) { return { machine_learning: '🤖', estadistica: '📐', hibrido: '⚗️' }[e] || '📦'; }
function schoolBadge(e) {
    var cls = { machine_learning: 'badge-ml', estadistica: 'badge-stat', hibrido: 'badge-hybrid' }[e] || 'badge-stat';
    return '<span class="badge ' + cls + '">' + schoolLabel(e) + '</span>';
}
function prettyFamily(f) {
    if (!f) return '—';
    return String(f).replace(/_/g, ' ').replace(/\b\w/g, function(c){ return c.toUpperCase(); });
}
function emptyState(msg) { return '<div class="empty-state"><div class="ic">📭</div>' + esc(msg) + '</div>'; }

// ═══════════════════════════════════════════════════════════════
// UTILITIES
// ═══════════════════════════════════════════════════════════════
function setText(id, text) { var e = document.getElementById(id); if (e) e.textContent = text; }
function fmt(n, d) {
    if (n === null || n === undefined || n === '' || (typeof n === 'number' && isNaN(n))) return '—';
    if (typeof n !== 'number') { var p = parseFloat(n); if (isNaN(p)) return esc(String(n)); n = p; }
    return n.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
}
function truncate(s, n) { s = String(s || ''); return s.length > n ? s.slice(0, n - 1) + '…' : s; }
function esc(s) { return escapeHtml(String(s == null ? '' : s)); }
function escapeHtml(s) {
    return s.replace(/[&<>"']/g, function(c){
        return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
}
function hexA(hex, a) {
    hex = (hex || '').replace('#', '');
    if (hex.length === 3) hex = hex.split('').map(function(c){ return c + c; }).join('');
    if (hex.length !== 6) return 'rgba(13,159,110,' + a + ')';
    var r = parseInt(hex.slice(0,2),16), g = parseInt(hex.slice(2,4),16), b = parseInt(hex.slice(4,6),16);
    return 'rgba(' + r + ',' + g + ',' + b + ',' + a + ')';
}
