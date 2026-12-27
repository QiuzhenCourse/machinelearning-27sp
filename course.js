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
// The animation follows observations, independently of the fitted polynomial.
// Smoothly interpolate in squared time to start at rest. Harmonic mean
// tangents preserve the monotonicity of the measured travel fractions.
const lastTime = ramp.at(-1)[0];
const times2 = ramp.map(([t]) => t*t);
const slopes = ramp.slice(1).map(([,s],i) => (s-ramp[i][1])/(times2[i+1]-times2[i]));
const tangents = ramp.map((_,i) => {
  if (!i) return slopes[0];
  if (i===slopes.length) return slopes.at(-1);
  return 2/(1/slopes[i-1] + 1/slopes[i]);
});
function travel(t) {
  const end = ramp.findIndex(([time]) => time>=t);
  if (end<0) return 1;
  if (!end) return 0;
  const i = end-1, width = times2[end]-times2[i];
  const u = (t*t-times2[i])/width;
  const v = 1-u;
  return (1+2*u)*v*v*ramp[i][1] + (1+2*v)*u*u*ramp[end][1]
    + width*u*v*(v*tangents[i]-u*tangents[end]);
}

const byId = id => document.getElementById(id);
const trackLength = Math.hypot(480,72);
const inclineAngle = Math.atan2(72,480)*180/Math.PI;
const along = s => `translate(${19+480*s} ${34+72*s}) rotate(${inclineAngle})`;
const slider = byId('time');
const play = byId('play');
let seconds = 0, startTime = 0, frame = null;
let chart;
const railMarkers = ramp.map(([,s]) => {
  const mark = document.createElementNS('http://www.w3.org/2000/svg','path');
  mark.setAttribute('d','M0 -4V5');
  mark.setAttribute('transform',along(s));
  byId('markers').append(mark);
  return mark;
});
function showMoment(t) {
  seconds = Math.min(lastTime,Math.max(0,t));
  const s = travel(seconds), prediction = chart.predict(seconds);
  const x = chart.X(seconds), y = chart.Y(s), estimateY = chart.Y(prediction);
  byId('ball-position').setAttribute('transform',along(s));
  // No slipping: angle in radians equals distance divided by ball radius.
  byId('ball-spin').setAttribute('transform',`rotate(${s*trackLength/14*180/Math.PI})`);
  byId('rolled').setAttribute('d',`M19 34L${19+480*s} ${34+72*s}`);
  const outside = prediction < -0.0005 || prediction > 1.0005;
  byId('model-flag').setAttribute('visibility',outside ? 'hidden':'visible');
  byId('model-flag').setAttribute('transform',along(prediction));
  byId('range-note').textContent = outside ? (prediction < 0 ? '预测在起点之前' : '预测超出终点') : '';
  byId('time-guide').setAttribute('d',`M${x} 14V194`);
  byId('error-bar').setAttribute('d',`M${x} ${y}V${estimateY}`);
  byId('position-dot').setAttribute('cx',x);
  byId('position-dot').setAttribute('cy',y);
  byId('fit-dot').setAttribute('cx',x);
  byId('fit-dot').setAttribute('cy',estimateY);
  byId('live-ball').textContent = (100*s).toFixed(1)+'%';
  byId('live-model').textContent = (100*prediction).toFixed(1)+'%';
  byId('clock').textContent = seconds.toFixed(3)+' s';
  slider.value = seconds.toFixed(3);
  slider.setAttribute('aria-valuetext',seconds.toFixed(3)+' 秒，已滚过全长的 '+(100*s).toFixed(1)+'%');
}
function pauseMotion() {
  if (frame!==null) cancelAnimationFrame(frame);
  frame = null;
  play.textContent = seconds>=lastTime ? '▶ 再播' : seconds>0 ? '▶ 继续' : '▶ 播放';
}
function advance(now) {
  showMoment((now-startTime)/1000);
  if (seconds>=lastTime) pauseMotion();
  else frame = requestAnimationFrame(advance);
}
function playMotion(restart=false) {
  if (frame!==null) cancelAnimationFrame(frame);
  if (restart || seconds>=lastTime) showMoment(0);
  startTime = performance.now()-seconds*1000;
  play.textContent = 'Ⅱ 暂停';
  frame = requestAnimationFrame(advance);
}
function seek(t) {
  showMoment(t);
  pauseMotion();
}
play.onclick = () => frame===null ? playMotion() : pauseMotion();
byId('restart').onclick = () => playMotion(true);
byId('jump').onclick = () => seek(ramp[Number(held.value)][0]);
slider.addEventListener('pointerdown',pauseMotion);
slider.addEventListener('input',() => seek(slider.valueAsNumber));
document.addEventListener('visibilitychange',() => {
  if (document.hidden) pauseMotion();
});
const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
reduceMotion.addEventListener('change',() => {
  if (reduceMotion.matches) pauseMotion();
});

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
  chart = {X,Y,predict};
  railMarkers.forEach((mark,i) => {
    mark.setAttribute('stroke',i===k ? '#ffce83':'#e2f0fb');
    mark.setAttribute('stroke-width',i===k ? 3:1.5);
  });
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
  showMoment(seconds);
  for (const button of degreeButtons) button.setAttribute('aria-pressed',Number(button.dataset.degree)===degree);
}
held.addEventListener('change',() => {
  drawRamp();
  seek(ramp[Number(held.value)][0]);
});
for (const button of degreeButtons) button.onclick=()=>{
  degree = Number(button.dataset.degree);
  drawRamp();
};
drawRamp();
if (!reduceMotion.matches && !document.hidden) playMotion();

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
