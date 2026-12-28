// MLR examples 10.2 and 11.17, chapter 11 notebook F.
// Time in seconds and distance as a fraction of the ramp length.
const ramp = [
  [0,0], [3.663333333333333,.25], [5.0233333333333325,.5],
  [5.873333333333333,2/3], [6.203333333333331,.75], [7.144999999999998,1]
];

// Fit a polynomial including its intercept using a QR factorization.
// Rescale time using only the five training points.
function fitRamp(points, degree) {
  const center = (points[0][0] + points.at(-1)[0]) / 2;
  const scale = points.at(-1)[0] - center;
  const x = points.map(([t]) => (t-center)/scale);
  const y = points.map(([,s]) => s);
  const dot = (a,b) => a.reduce((sum,v,i) => sum+v*b[i],0);
  const q = [], r = [], coefficients = [];
  for (let j=0; j<=degree; j++) {
    let col = x.map(t => t**j);
    r[j] = [];
    for (let i=0; i<j; i++) {
      r[i][j] = dot(q[i],col);
      col = col.map((v,k) => v-r[i][j]*q[i][k]);
    }
    r[j][j] = Math.hypot(...col);
    q[j] = col.map(v => v/r[j][j]);
    coefficients[j] = dot(q[j],y);
  }
  for (let i=degree; i>=0; i--) {
    for (let j=i+1; j<=degree; j++) coefficients[i] -= r[i][j]*coefficients[j];
    coefficients[i] /= r[i][i];
  }
  return t => coefficients.reduceRight((value,c) => value*((t-center)/scale)+c,0);
}

const models = [1,2,3,4].map(degree => {
  const fits = ramp.map((_,k) => fitRamp(ramp.filter((_,i) => i!==k),degree));
  const mse = ramp.reduce((sum,[t,s],i) => sum+(fits[i](t)-s)**2,0)/ramp.length;
  return {fits,mse};
});
const held = document.getElementById('held');
ramp.forEach(([t],i) => held.add(new Option(t.toFixed(3)+' s',i)));
held.value = '1';
let degree = 2;
const degreeButtons = document.querySelectorAll('[data-degree]');
function drawRamp() {
  const k = Number(held.value);
  const {fits,mse} = models[degree-1];
  const predict = fits[k];
  const [time,actual] = ramp[k];
  const predicted = predict(time);
  const curve = Array.from({length:201},(_,i) => {
    const t = ramp.at(-1)[0]*i/200;
    return [t,predict(t)];
  });
  // Preserve even implausible extrapolations when the starting point is omitted.
  const min = Math.min(...curve.map(([,s]) => s));
  const [bottom,top,step] = min < -1 ? [-10,2,2] : min < -.25 ? [-1,1.5,.5] : [-.25,1.25,.25];
  const X = t => 46 + t*27;
  const Y = s => 194 - (s-bottom)*180/(top-bottom);
  const axes = [];
  for (let s=bottom; s<=top; s+=step) {
    axes.push(`<path d="M46 ${Y(s)}H258" stroke="#b7d1e8" opacity="${s === 0 ? .65 : .2}"/>
      <text x="40" y="${Y(s)+4}" text-anchor="end">${s}</text>`);
  }
  for (let t=0; t<=7; t++) {
    axes.push(`<path d="M${X(t)} 14V194" stroke="#b7d1e8" opacity=".2"/>
      <text x="${X(t)}" y="209" text-anchor="middle">${t}</text>`);
  }
  document.getElementById('axes').innerHTML = axes.join('');
  document.getElementById('fit').setAttribute('d','M'+curve.map(([t,s]) => X(t)+','+Y(s)).join('L'));
  const dots = ramp.map(([t,s],i) => i===k ? '' :
    `<circle cx="${X(t)}" cy="${Y(s)}" r="4.6" fill="#83e2d4" stroke="#142942"><title>${t.toFixed(3)} s · ${s.toFixed(3)}</title></circle>`);
  dots.push(`<path d="M${X(time)} ${Y(actual)}V${Y(predicted)}" stroke="#ffce83" stroke-width="2" stroke-dasharray="3 2"/>
    <circle cx="${X(time)}" cy="${Y(predicted)}" r="8" fill="none" stroke="white" stroke-width="1.7"/>
    <path transform="translate(${X(time)} ${Y(actual)})" d="M0 -6L6 0 0 6 -6 0Z" fill="#ffce83" stroke="#142942"/>`);
  document.getElementById('samples').innerHTML = dots.join('');
  document.getElementById('actual').textContent = actual.toFixed(3);
  document.getElementById('predicted').textContent = predicted.toFixed(3);
  document.getElementById('mse').textContent = mse.toFixed(6);
  for (const button of degreeButtons) button.setAttribute('aria-pressed',Number(button.dataset.degree)===degree);
}
held.addEventListener('change',drawRamp);
for (const button of degreeButtons) button.onclick=()=>{
  degree = Number(button.dataset.degree);
  drawRamp();
};
drawRamp();

// Keep the same graph, selection, focus and expanded outline on language changes.
const translations = [];
for (const [key,attr] of [['zh',null], ['zh-aria','aria-label'], ['zh-title','title'], ['zh-content','content']]) {
  for (const el of document.querySelectorAll('[data-'+key+']')) {
    const zh = el.getAttribute('data-'+key);
    const en = attr ? el.getAttribute(attr) : el.textContent;
    translations.push(lang => {
      const text = lang==='zh' ? zh : en;
      if (attr) el.setAttribute(attr,text);
      else el.textContent = text;
    });
  }
}
const docs = [...document.querySelectorAll('[data-doc]')].map(a=>[a,a.getAttribute('href')]);
const langButtons = document.querySelectorAll('[data-lang]');
const languageKey = 'machinelearning-27sp.language';
function setLanguage(lang) {
  document.documentElement.lang = lang==='zh' ? 'zh-CN' : 'en';
  for (const translate of translations) translate(lang);
  for (const [a,path] of docs) {
    a.href = lang==='zh' ? path.replace('01-introduction/','01-introduction/zh/') : path;
    a.hreflang = document.documentElement.lang;
    if (a.hasAttribute('download')) a.download='01-introduction-'+lang+'.'+path.split('.').pop();
  }
  document.getElementById('glossary').href = 'notation.html?lang='+lang+'#c01';
  for (const button of langButtons) button.setAttribute('aria-pressed',button.dataset.lang===lang);
  try { localStorage.setItem(languageKey,lang); } catch {}
}
for (const button of langButtons) button.onclick=()=>{
  const lang = button.dataset.lang;
  setLanguage(lang);
  const url = new URL(location.href);
  url.searchParams.set('lang',lang);
  try { history.replaceState(null,'',url); } catch {}
};
let language = new URLSearchParams(location.search).get('lang');
if (!['en','zh'].includes(language)) {
  try { language=localStorage.getItem(languageKey); } catch {}
}
setLanguage(language==='zh' ? 'zh' : 'en');
