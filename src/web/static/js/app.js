// ═══════════════════════════════════════════════════════
// FORECAST BENCHMARK — Application Logic
// ═══════════════════════════════════════════════════════

var App = {
    theme: localStorage.getItem('theme') || 'light',
    lang: localStorage.getItem('lang') || 'es',
    i18n: {},
    listening: false,
    recognition: null,
    messages: [],

    // ── Init ──────────────────────────────────────
    async init() {
        document.documentElement.className = this.theme;
        this.highlightNav();
        this.updateThemeBtn();
        this.updateLangBtns();
        var ok = await this.loadI18n();
        if (ok) this.applyI18n();
        else this.showToast('No se pudo cargar traducciones. Verifica la conexion.', 'error');
        this.loadPipeline();
        this.loadChatHistory();
    },

    // ── Navigation ────────────────────────────────
    highlightNav() {
        var page = document.body.getAttribute('data-page') || 'home';
        var el = document.getElementById('nav-' + page);
        if (el) el.classList.add('active');
    },

    // ── Theme ─────────────────────────────────────
    toggleTheme() {
        this.theme = this.theme === 'light' ? 'dark' : 'light';
        localStorage.setItem('theme', this.theme);
        document.documentElement.className = this.theme;
        this.updateThemeBtn();
    },
    updateThemeBtn() {
        var lbl = document.getElementById('theme-label');
        if (lbl) lbl.textContent = this.theme === 'light' ? '🌙 Oscuro' : '☀️ Claro';
    },

    // ── i18n ──────────────────────────────────────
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
        this.loadI18n().then(function(ok) {
            if (ok) { self.applyI18n(); self.loadPipeline(); }
        });
    },
    updateLangBtns() {
        var es = document.getElementById('btn-lang-es');
        var en = document.getElementById('btn-lang-en');
        if (es) es.className = this.lang === 'es' ? 'active' : '';
        if (en) en.className = this.lang === 'en' ? 'active' : '';
    },

    // ── Pipeline Data ─────────────────────────────
    async loadPipeline() {
        var page = document.body.getAttribute('data-page') || 'home';
        try {
            var r = await fetch('/api/pipeline');
            if (!r.ok) throw new Error('Pipeline HTTP ' + r.status);
            var d = await r.json();
            if (page === 'home' || page === '') renderHome(d.comparativa, d.validacion);
            if (page === 'comparativa') renderComparativa(d.validacion);
            if (page === 'validacion') renderValidacion(d.validacion);
            if (page === 'forecast') updateForecast(7);
        } catch(e) {
            console.error('Pipeline:', e);
            this.showToast('Error cargando datos del pipeline. El servidor puede estar procesando (espera 20s y recarga).', 'error');
        }
    },

    // ── Chat ──────────────────────────────────────
    loadChatHistory() {
        try {
            var s = sessionStorage.getItem('chat_history');
            if (s) this.messages = JSON.parse(s);
            this.renderChat();
        } catch(e) {}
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
        this.messages.push({id: Date.now(), role: 'user', content: text});
        this.renderChat();
        var ld = document.getElementById('chat-loading');
        if (ld) ld.style.display = 'block';
        try {
            var r = await fetch('/api/chat?q=' + encodeURIComponent(text) + '&lang=' + this.lang);
            if (!r.ok) throw new Error('HTTP ' + r.status);
            var d = await r.json();
            this.messages.push({id: Date.now()+1, role: 'assistant', content: d.response || 'Sin respuesta'});
        } catch(e) {
            this.messages.push({id: Date.now()+1, role: 'assistant', content: 'Error de conexion con el servidor. Asegurate de que el backend esta corriendo en el puerto correcto.'});
            console.error('Chat error:', e);
        }
        if (ld) ld.style.display = 'none';
        this.renderChat();
        try { sessionStorage.setItem('chat_history', JSON.stringify(this.messages.slice(-30))); } catch(e) {}
    },
    renderChat() {
        var c = document.getElementById('chat-messages');
        if (!c) return;
        var h = '';
        for (var i = Math.max(0, this.messages.length - 20); i < this.messages.length; i++) {
            var m = this.messages[i];
            h += '<div class="chat-msg ' + m.role + '"><div class="msg-content">' + m.content + '</div></div>';
        }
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

    // ── Voice ─────────────────────────────────────
    startVoice() {
        var SR = window.SpeechRecognition || window.webkitSpeechRecognition;
        if (!SR) {
            this.showToast('Reconocimiento de voz no soportado en este navegador. Usa Chrome o Edge.', 'error');
            return;
        }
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
        } catch(e) {
            this.showToast('Error al acceder al microfono. Verifica permisos del navegador.', 'error');
        }
    },
    stopVoice() {
        if (this.recognition) { this.recognition.stop(); }
        this.listening = false;
        this.updateMicBtn();
    },
    updateMicBtn() {
        var b = document.getElementById('mic-btn');
        if (!b) return;
        if (this.listening) { b.textContent = '⏹'; b.classList.add('recording'); b.title = 'Detener grabacion'; }
        else { b.textContent = '🎤'; b.classList.remove('recording'); b.title = 'Grabar audio'; }
    },

    // ── Toast ─────────────────────────────────────
    showToast(msg, type) {
        var old = document.querySelector('.toast');
        if (old) old.remove();
        var t = document.createElement('div');
        t.className = 'toast ' + (type || 'success');
        t.textContent = msg;
        document.body.appendChild(t);
        setTimeout(function() { t.remove(); }, 5000);
    }
};

// ── DOM Ready ──────────────────────────────────
document.addEventListener('DOMContentLoaded', function() { App.init(); });

// ═══════════════════════════════════════════════════
// PAGE RENDERERS
// ═══════════════════════════════════════════════════

function renderHome(comp, val) {
    var g = val.ganador || {}, r = (val.ranking_unificado || [])[0] || {};
    setText('m-school', g.escuela || '--');
    setText('m-family', g.familia || '--');
    setText('m-r2', (r.r2 || 0).toFixed(4));
    setText('m-mae', (r.mae || 0).toFixed(2));
    setText('m-total', String((val.ranking_unificado || []).length));
    var top = (val.ranking_unificado || []).slice(0, 5);
    injectTable('home-top5-wrapper', 'rt', ['#','Modelo','Escuela','MAE','RMSE','R2','Score'],
        top.map(function(x,i){ return [i+1,x.nombre,x.escuela,x.mae,x.rmse,x.r2,x.score_compuesto]; }));
    var ds = val.dataset || {};
    document.getElementById('home-dataset').innerHTML =
        '<strong>'+(ds.n_total||'?')+'</strong> dias &nbsp;|&nbsp; Train: <strong>'+(ds.n_train||'?')+'</strong> &nbsp;|&nbsp; Test: <strong>'+(ds.n_test||'?')+'</strong><br>'+
        'Rango: '+(ds.fecha_inicio||'?')+' → '+(ds.fecha_fin||'?');
}

function renderComparativa(val) {
    var ranking = val.ranking_unificado || [];
    injectTable('ranking-table-wrapper', 'rkt',
        ['#','Modelo','Escuela','Familia','MAE','RMSE','R2','MAPE%','MASE','Theil','Score'],
        ranking.map(function(r,i){ return [i+1,r.nombre,r.escuela,r.familia,r.mae,r.rmse,r.r2,r.mape_pct,(r.metricas_extra||{}).mase,(r.metricas_extra||{}).theil_u,r.score_compuesto]; }));
    var ctx = document.getElementById('scoresChart');
    if (ctx) new Chart(ctx, {
        type:'bar',
        data:{labels:ranking.map(function(r){return r.nombre.substring(0,28);}).reverse(),
              datasets:[{data:ranking.map(function(r){return r.score_compuesto;}).reverse(),
                         backgroundColor:ranking.map(function(_,i){return i===ranking.length-1?'#059669':'#a7f3d0';}).reverse(),
                         borderRadius:4}]},
        options:{indexAxis:'y',responsive:true,plugins:{legend:{display:false}},
                 scales:{x:{grid:{display:false}},y:{grid:{display:false}}}}
    });
}

function renderValidacion(val) {
    var cv = val.cross_validation?.por_modelo || {};
    injectTable('cv-table-wrapper', 'cvt',
        ['Modelo','MAE mean','MAE std','RMSE mean','RMSE std','R2 mean','R2 std','Folds'],
        Object.entries(cv).map(function(e){ return [e[0],e[1].mae_mean,e[1].mae_std,e[1].rmse_mean,e[1].rmse_std,e[1].r2_mean,e[1].r2_std,e[1].n_folds]; }));
    var ctx = document.getElementById('cvChart');
    if (ctx) new Chart(ctx, {
        type:'bar',data:{labels:Object.keys(cv),
              datasets:[{data:Object.values(cv).map(function(s){return s.mae_mean;}),
                         backgroundColor:['#059669','#10B981','#34D399','#A7F3D0'],borderRadius:4}]},
        options:{responsive:true,plugins:{legend:{display:false}},scales:{x:{grid:{display:false}},y:{grid:{display:false}}}}
    });
    var tests = val.tests_estadisticos || {};
    document.getElementById('tab-serie').innerHTML = renderTests(tests.serie_original||[]);
    document.getElementById('tab-residuos').innerHTML = renderTests(tests.residuos_ganador||[]);
    document.getElementById('tab-dm').innerHTML = (tests.diebold_mariano||[]).map(function(t){
        return '<div class="test-item"><b>'+t.nombre+'</b><br>p = '+t.p_valor+' → '+t.conclusion+'<br><small>'+(t.interpretacion||'')+'</small></div>';
    }).join('');
}
function renderTests(arr) {
    return arr.map(function(t){
        return '<div class="test-item"><b>'+t.nombre+'</b><br>Estadistico: '+t.estadistico+' &nbsp; p = '+t.p_valor+'<br><b>'+t.conclusion+'</b><br><small>'+(t.interpretacion||'')+'</small></div>';
    }).join('');
}

async function updateForecast(dias) {
    setText('horizon-value', dias);
    try {
        var r = await fetch('/api/forecast/' + dias);
        var d = await r.json();
        var hist = d.historico || [], fc = d.forecast || [];
        var labels = hist.map(function(h){return h.fecha;}).concat(fc.map(function(f){return f.fecha;}));
        var hd = hist.map(function(h){return h.kg;}).concat(new Array(fc.length).fill(null));
        var fd = new Array(hist.length).fill(null).concat(fc.map(function(f){return f.kg;}));
        var canvas = document.getElementById('forecastChart');
        var c = Chart.getChart(canvas); if (c) c.destroy();
        if (canvas) new Chart(canvas, {
            type:'line',data:{labels:labels,datasets:[
                {label:'Historico',data:hd,borderColor:'#059669',tension:0.2,pointRadius:0,borderWidth:2},
                {label:'Pronostico',data:fd,borderColor:'#dc2626',borderDash:[6,3],tension:0.2,pointRadius:3,borderWidth:2}
            ]},
            options:{responsive:true,plugins:{legend:{position:'bottom'}},
                     scales:{x:{grid:{display:false}},y:{grid:{color:'#e2e8f0'}}},
                     interaction:{intersect:false,mode:'index'}}
        });
        injectTable('forecast-table-wrapper', 'fct', ['Fecha','kg'], fc.map(function(f){return [f.fecha,f.kg];}));
    } catch(e) { console.error('Forecast:', e); }
}

function switchTab(name) {
    document.querySelectorAll('.tab-content').forEach(function(el){el.classList.remove('active');});
    document.querySelectorAll('.tab').forEach(function(el){el.classList.remove('active');});
    var t = document.getElementById('tab-'+name); if (t) t.classList.add('active');
    if (event && event.target) event.target.classList.add('active');
}

// ═══════════════════════════════════════════════════
// HELPERS
// ═══════════════════════════════════════════════════
function setText(id, text) { var e = document.getElementById(id); if (e) e.textContent = text; }
function injectTable(wrapperId, tableId, headers, rows) {
    var w = document.getElementById(wrapperId);
    if (!w) return;
    w.innerHTML = '<table class="data-table" id="'+tableId+'"><thead><tr>'+headers.map(function(h){return '<th>'+h+'</th>';}).join('')+'</tr></thead><tbody>'+
        rows.map(function(row){return '<tr>'+row.map(function(c){return '<td>'+(typeof c==='number'?c.toFixed(4):c)+'</td>';}).join('')+'</tr>';}).join('')+'</tbody></table>';
}
