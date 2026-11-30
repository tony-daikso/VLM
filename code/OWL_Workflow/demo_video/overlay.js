// Injected into every page (add_init_script): fake mouse cursor + click ripple + caption bar.
// Pure presentation layer for the demo recording; it never touches the site's own DOM/logic.
(() => {
  if (window.__demoOverlay) return;
  const install = () => {
    if (document.getElementById('__demo_cursor')) return;
    const style = document.createElement('style');
    style.textContent = `
      #__demo_cursor{position:fixed;left:0;top:0;width:28px;height:28px;z-index:2147483647;
        pointer-events:none;transform:translate(-3px,-2px);transition:none;
        filter:drop-shadow(0 2px 3px rgba(0,0,0,.55));}
      .__demo_ripple{position:fixed;z-index:2147483646;pointer-events:none;width:44px;height:44px;
        margin:-22px 0 0 -22px;border-radius:50%;border:3px solid rgba(255,200,0,.95);
        background:rgba(255,200,0,.25);animation:__demo_rip .6s ease-out forwards;}
      @keyframes __demo_rip{from{transform:scale(.3);opacity:1}to{transform:scale(1.6);opacity:0}}
      #__demo_caption{position:fixed;left:50%;bottom:28px;transform:translateX(-50%);
        z-index:2147483645;pointer-events:none;max-width:1300px;padding:12px 30px;
        border-radius:12px;background:rgba(10,14,22,.86);color:#fff;
        font:600 27px/1.35 "PingFang TC","Heiti TC","Noto Sans TC",sans-serif;text-align:center;
        box-shadow:0 6px 24px rgba(0,0,0,.45);border:1px solid rgba(255,255,255,.18);
        opacity:0;transition:opacity .35s ease;}
      #__demo_caption.show{opacity:1}
      #__demo_caption .sub{display:block;font-weight:400;font-size:20px;color:#cfd8e3;margin-top:4px}
      #__demo_hl{position:fixed;z-index:2147483644;pointer-events:none;border:3px solid #ffc800;
        border-radius:8px;box-shadow:0 0 0 4px rgba(255,200,0,.25);transition:all .3s ease;opacity:0}
    `;
    document.documentElement.appendChild(style);
    const cur = document.createElement('div');
    cur.id = '__demo_cursor';
    cur.innerHTML = `<svg width="28" height="28" viewBox="0 0 28 28"><path d="M3 2 L3 23 L9 17.5 L13 26 L17 24.3 L13 15.8 L21 15.8 Z"
      fill="#fff" stroke="#000" stroke-width="1.6" stroke-linejoin="round"/></svg>`;
    document.documentElement.appendChild(cur);
    const cap = document.createElement('div');
    cap.id = '__demo_caption';
    document.documentElement.appendChild(cap);
    const hl = document.createElement('div');
    hl.id = '__demo_hl';
    document.documentElement.appendChild(hl);
    const pos = window.__demoPos || { x: 960, y: 540 };
    cur.style.left = pos.x + 'px'; cur.style.top = pos.y + 'px';
  };
  window.__demoOverlay = {
    move(x, y) { install(); const c = document.getElementById('__demo_cursor');
      c.style.left = x + 'px'; c.style.top = y + 'px'; window.__demoPos = { x, y };
      try { sessionStorage.setItem('__demoPos', JSON.stringify({ x, y })); } catch (e) {} },
    ripple(x, y) { install(); const r = document.createElement('div'); r.className = '__demo_ripple';
      r.style.left = x + 'px'; r.style.top = y + 'px'; document.documentElement.appendChild(r);
      setTimeout(() => r.remove(), 700); },
    caption(title, sub) { install(); const c = document.getElementById('__demo_caption');
      if (!title) { c.classList.remove('show'); return; }
      c.innerHTML = title + (sub ? `<span class="sub">${sub}</span>` : ''); c.classList.add('show');
      try { sessionStorage.setItem('__demoCap', JSON.stringify([title, sub || ''])); } catch (e) {} },
    highlight(rect) { install(); const h = document.getElementById('__demo_hl');
      if (!rect) { h.style.opacity = 0; return; }
      Object.assign(h.style, { left: rect.x - 6 + 'px', top: rect.y - 6 + 'px',
        width: rect.width + 12 + 'px', height: rect.height + 12 + 'px', opacity: 1 }); },
  };
  const restore = () => {
    install();
    try { const p = JSON.parse(sessionStorage.getItem('__demoPos') || 'null'); if (p) window.__demoOverlay.move(p.x, p.y);
      const c = JSON.parse(sessionStorage.getItem('__demoCap') || 'null'); if (c) window.__demoOverlay.caption(c[0], c[1]); } catch (e) {}
  };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', restore); else restore();
})();
