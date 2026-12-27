// Reuse the normalized measurements and classification rules in chapter 01's lab.
const train = [[.10,.85,1],[.21,.88,1],[.31,.77,1],[.07,.64,1],[.18,.66,1],[.28,.55,1],
  [.36,.14,0],[.52,.24,0],[.72,.31,0],[.67,.09,0],[.83,.08,0],[.94,.16,0]];
const valid = [[.055,.88,1],[.205,.963,1],[.15,.72,1],[.35,.86,0],[.86,.82,0],[.91,.11,0]];
function showRule(n) {
  const b = [0,-.2][n];
  document.querySelector('#boundary').setAttribute('d', 'M'+(48-180*b)+' 188 L228 '+(8-180*b));
  const group = document.querySelector('#samples');
  group.replaceChildren();
  const scores = [train,valid].map((set, test) => {
    let count=0;
    for(const [x,y,label] of set) {
      const hit = Number(y-x-b > 1e-10) === label;
      count += Number(hit);
      const g=document.createElementNS('http://www.w3.org/2000/svg','g');
      g.setAttribute('transform','translate('+(48+x*180)+' '+(188-y*180)+')');
      g.setAttribute('fill',label ? '#83e2d4' : '#ffce83');
      g.innerHTML=(test ? '<path d="M0 -5.5 L5.5 0 0 5.5 -5.5 0Z"/>' : '<circle r="4.1"/>')
        + (hit ? '' : '<circle r="9" fill="none" stroke="white" stroke-width="1.5"/>');
      group.append(g);
    }
    return count+'/'+set.length;
  });
  document.getElementById('score').textContent='训练 '+scores[0]+'　验证 '+scores[1];
  for(const el of document.querySelectorAll('[data-rule]')) el.setAttribute('aria-pressed',Number(el.dataset.rule)===n);
}
for(const el of document.querySelectorAll('[data-rule]')) el.onclick=()=>showRule(Number(el.dataset.rule));
showRule(0);
const docs = [...document.querySelectorAll('[data-doc]')].map(a=>[a,a.getAttribute('href')]);
function setLanguage(lang) {
  for(const [a,path] of docs) {
    a.href = lang==='zh' ? path.replace('01-introduction/','01-introduction/zh/') : path;
    a.hreflang = lang === 'zh' ? 'zh-CN' : 'en';
    if(a.hasAttribute('download')) a.download='01-introduction-'+lang+'.'+path.split('.').pop();
  }
  for(const button of document.querySelectorAll('[data-lang]')) button.setAttribute('aria-pressed',button.dataset.lang===lang);
}
for(const button of document.querySelectorAll('[data-lang]')) button.onclick=()=>setLanguage(button.dataset.lang);
setLanguage('en');
