// Simulated force (N) and extension (mm) in the linear elastic range.
const measurements = [[1,2.6],[2,3.5],[3,6.3],[4,7.2],[6,12.7],[7,13.6],[8,16.5],[9,17.7]];
// Least squares through the origin, since extension is relative to zero load.
const slope = measurements.reduce((sum,[f,x])=>sum+f*x,0) /
              measurements.reduce((sum,[f])=>sum+f*f,0);
const plotX = force => 44 + force * 18;
const plotY = extension => 190 - extension * 7.2;
const force = document.getElementById('force');
const samples = document.getElementById('samples');
for (const [f,x] of measurements) {
  const point = document.createElementNS('http://www.w3.org/2000/svg','circle');
  point.setAttribute('cx',plotX(f));
  point.setAttribute('cy',plotY(x));
  point.setAttribute('r',4);
  point.setAttribute('fill','#83e2d4');
  point.setAttribute('stroke','#142942');
  samples.append(point);
}
document.getElementById('fit').setAttribute('d',`M44 190 L224 ${plotY(10*slope)}`);
function predict() {
  const f = force.valueAsNumber;
  const extension = slope*f;
  const x = plotX(f), y = plotY(extension);
  document.getElementById('guides').setAttribute('d',`M44 ${y} H${x} V190`);
  const point = document.getElementById('prediction');
  point.setAttribute('cx',x);
  point.setAttribute('cy',y);
  document.getElementById('force-value').textContent = f+' N';
  document.getElementById('extension').textContent = extension.toFixed(1)+' mm';
  force.setAttribute('aria-valuetext',`${f} 牛顿，预测伸长量 ${extension.toFixed(1)} 毫米`);
}
force.addEventListener('input',predict);
predict();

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
