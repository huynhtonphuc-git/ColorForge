/* Module bar, shared by every page of the app. Built from the server's list (src/colorforge/modules.py).
   A page may define leavePhoto() (returns a promise of true when it is fine to leave); it is asked before changing module. */
fetch('/api/modules').then(r => r.ok ? r.json() : null).then(list => {
  if (!list) return;
  const nav = document.querySelector('.modules'); nav.innerHTML = '';
  const own = list.find(m => m.url && m.url !== '/' && location.pathname.startsWith(m.url));
  const here = own ? own.id : 'chromeforge';
  for (const m of list) {
    const b = document.createElement('button'); b.title = m.summary + (m.status === 'active' ? '' : '. Coming later'); b.textContent = m.name;
    if (m.id === here) { b.className = 'on'; b.setAttribute('aria-current', 'true'); }
    else if (m.status === 'active') { b.onclick = async () => { if (typeof leavePhoto !== 'function' || await leavePhoto()) location.href = m.url; }; }
    else { b.disabled = true; const e = document.createElement('em'); e.textContent = 'soon'; b.append(' ', e); }
    nav.append(b);
  }
}).catch(() => {});
