// Rotatable average cortex (WebGL2, no libraries). Page axes: the patient's left is +x, up is +y, the nose is +z.
// createBrain(mesh, {onSelect(zoneIndex), onLost()}) -> null without WebGL2.
function createBrain(M,cb){
 const root=document.createElement('div'),cv=document.createElement('canvas'),over=document.createElement('div');root.id='brain';over.className='over';cv.setAttribute('role','img');root.append(cv,over);
 let gl=null;try{gl=cv.getContext('webgl2',{antialias:true})}catch(e){}
 if(!gl)return null;
 const dec=(b,T)=>{const s=atob(b),u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);return new T(u.buffer)};
 const p=dec(M.p,Int16Array),F=dec(M.f,Uint16Array),su=dec(M.s,Uint8Array),zn=dec(M.z,Uint8Array),ce=dec(M.c,Uint8Array),n=zn.length,S=9,V=new Float32Array(n*S);
 for(let i=0;i<n;i++){for(let k=0;k<3;k++)V[i*S+k]=p[3*i+k]/2e4;V[i*S+6]=su[i]/255;V[i*S+7]=zn[i];V[i*S+8]=ce[i]}
 for(let i=0;i<F.length;i+=3){const [a,b,c]=[F[i]*S,F[i+1]*S,F[i+2]*S],u=[0,1,2].map(k=>V[b+k]-V[a+k]),w=[0,1,2].map(k=>V[c+k]-V[a+k]);
  const m=[u[1]*w[2]-u[2]*w[1],u[2]*w[0]-u[0]*w[2],u[0]*w[1]-u[1]*w[0]];for(const j of [a,b,c])for(let k=0;k<3;k++)V[j+3+k]+=m[k]}
 // a point on the surface for every zone's glyph: the farthest vertex in the direction of the zone's centre
 const mid=Array.from({length:10},()=>[0,0,0,0]);for(let i=0;i<n;i++)if(zn[i]<10){const m=mid[zn[i]];for(let k=0;k<3;k++)m[k]+=V[i*S+k];m[3]++}
 const best=mid.map(()=>[-9,null]);for(let i=0;i<n;i++)if(zn[i]<10){const m=mid[zn[i]],d=(V[i*S]*m[0]+V[i*S+1]*m[1]+V[i*S+2]*m[2])/Math.hypot(m[0],m[1],m[2]);if(d>best[zn[i]][0])best[zn[i]]=[d,[V[i*S],V[i*S+1],V[i*S+2]]]}
 const sh=(t,s)=>{const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);return o},pr=gl.createProgram();
 gl.attachShader(pr,sh(gl.VERTEX_SHADER,`#version 300 es
in vec3 p,n;in float g,z,c;uniform mat3 R;out vec3 N;out float G;flat out int Z,E;
void main(){vec3 q=R*p;N=R*n;G=g;Z=int(z+.5);E=int(c+.5);gl_Position=vec4(q.x*.8,q.y*.8,-q.z*.4,1.);}`));
 gl.attachShader(pr,sh(gl.FRAGMENT_SHADER,`#version 300 es
precision highp float;precision highp int;in vec3 N;in float G;flat in int Z,E;uniform vec3 C[11],D[9];uniform float H[11];uniform int sel,pick;uniform sampler2D ids;out vec4 o;
void main(){if(pick==1){o=vec4(Z>9?0.:float(Z+1)/255.,0,0,1);return;}
 vec3 n=normalize(N),l=normalize(vec3(-.35,.6,.75));float d=max(dot(n,l),0.),b=max(dot(n,normalize(vec3(.8,-.1,.4))),0.);
 vec3 col=E>0&&D[E].x>=0.?D[E]:C[Z];
 if(H[Z]>.5&&mod(gl_FragCoord.x+gl_FragCoord.y,14.)<5.)col*=.68;
 col*=mix(vec3(1.),vec3(.62,.55,.55),smoothstep(.40,.74,G));
 o=vec4(col*(.42+.62*d+.16*b)+.10*pow(max(dot(reflect(-l,n),vec3(0,0,1)),0.),24.),1);
 // outline of the chosen zone: both it and something else within reach on the exact zone picture
 bool in_=false,out_=false;int r=max(1,textureSize(ids,0).x/260);for(int i=-1;i<2;i++)for(int j=-1;j<2;j++){if(int(texelFetch(ids,ivec2(gl_FragCoord.xy)+r*ivec2(i,j),0).r*255.+.5)-1==sel)in_=true;else out_=true;}
 if(in_&&out_)o=vec4(.90,.42,0.,1);}`));
 gl.linkProgram(pr);if(!gl.getProgramParameter(pr,gl.LINK_STATUS))return null;gl.useProgram(pr);
 gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ARRAY_BUFFER,V,gl.STATIC_DRAW);
 gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,F,gl.STATIC_DRAW);
 for(const [name,size,off] of [['p',3,0],['n',3,3],['g',1,6],['z',1,7],['c',1,8]]){const a=gl.getAttribLocation(pr,name);gl.enableVertexAttribArray(a);gl.vertexAttribPointer(a,size,gl.FLOAT,false,S*4,off*4)}
 gl.enable(gl.DEPTH_TEST);const U=k=>gl.getUniformLocation(pr,k),uR=U('R'),uC=U('C[0]'),uD=U('D[0]'),uH=U('H[0]'),uS=U('sel'),uP=U('pick');
 const VIEWS={left:[-Math.PI/2,0],right:[Math.PI/2,0],top:[Math.PI,Math.PI/2],front:[0,0],back:[Math.PI,0]};
 let yaw=-Math.PI/2,pitch=0,goal=null,spin=!matchMedia('(prefers-reduced-motion: reduce)').matches,dirty=true,seen=true,lost=false,labels=[];
 const still=()=>matchMedia('(prefers-reduced-motion: reduce)').matches;
 const mat=()=>{const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);return [[cy,0,sy],[sp*sy,cp,-sp*cy],[-cp*sy,sp,cp*cy]]};
 function paint(pick){const m=mat();gl.viewport(0,0,cv.width,cv.height);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  gl.uniformMatrix3fv(uR,false,[0,1,2].flatMap(c=>m.map(r=>r[c])));gl.uniform1i(uP,pick?1:0);gl.drawElements(gl.TRIANGLES,F.length,gl.UNSIGNED_SHORT,0);return m}
 // the zone numbers go to their own picture without smoothing: a smoothed edge between zones 1 and 9 would read as zone 5
 const fb=gl.createFramebuffer(),rd=gl.createRenderbuffer(),[ids,blank]=[0,1].map(()=>{const x=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,x);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,1,1,0,gl.RGBA,gl.UNSIGNED_BYTE,null);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);return x});let size=0;
 function zones(){const w=cv.width;gl.bindFramebuffer(gl.FRAMEBUFFER,fb);
  if(size!==w){size=w;gl.bindTexture(gl.TEXTURE_2D,ids);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,w,w,0,gl.RGBA,gl.UNSIGNED_BYTE,null);gl.bindRenderbuffer(gl.RENDERBUFFER,rd);gl.renderbufferStorage(gl.RENDERBUFFER,gl.DEPTH_COMPONENT16,w,w);
   gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,ids,0);gl.framebufferRenderbuffer(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,gl.RENDERBUFFER,rd)}
  gl.bindTexture(gl.TEXTURE_2D,blank);paint(true);gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.bindTexture(gl.TEXTURE_2D,ids)}
 function draw(){zones();const m=paint(false),W=cv.clientWidth,kept=[];
  const at=labels.map(l=>{const q=m.map(r=>r[0]*l.p[0]+r[1]*l.p[1]+r[2]*l.p[2]);return {l,x:W/2+q[0]*.4*W,y:W/2-q[1]*.4*W,z:q[2]/Math.hypot(...l.p)}});
  for(const a of at.sort((a,b)=>a.l.rank-b.l.rank||b.z-a.z)){const hw=a.l.w/2+1,hh=a.l.h/2+1,y0=a.y;a.x=Math.min(W-hw,Math.max(hw,a.x));
   const free=()=>!kept.some(k=>Math.abs(k.x-a.x)<k.hw+hw&&Math.abs(k.y-a.y)<k.hh+hh),ok=a.z>.3&&(a.l.shift?[0,1,-1,2,-2]:[0]).some(d=>{a.y=y0+d*hh;return free()});
   a.l.e.style.visibility=ok?'visible':'hidden';if(ok){a.l.e.style.transform=`translate(${a.x-a.l.w/2}px,${a.y-a.l.h/2}px)`;kept.push({x:a.x,y:a.y,hw,hh})}}}
 function measure(){const w=Math.round(Math.min(1400,cv.clientWidth*Math.min(2,window.devicePixelRatio||1)));if(w&&w!==cv.width){cv.width=cv.height=w}for(const l of labels){l.w=l.e.offsetWidth;l.h=l.e.offsetHeight}dirty=true}
 function step(){if(lost)return;requestAnimationFrame(step);if(!seen||!cv.clientWidth)return;
  if(goal){const dy=((goal[0]-yaw)%(2*Math.PI)+3*Math.PI)%(2*Math.PI)-Math.PI,dp=goal[1]-pitch,done=still()||(Math.abs(dy)<.004&&Math.abs(dp)<.004);yaw+=done?dy:dy*.16;pitch+=done?dp:dp*.16;if(done)goal=null;dirty=true}
  else if(spin){yaw+=.004;dirty=true}
  if(dirty){dirty=false;draw()}}
 function zoneAt(x,y){const w=cv.width,px=new Uint8Array(4);zones();gl.bindFramebuffer(gl.FRAMEBUFFER,fb);
  gl.readPixels(Math.floor(x/cv.clientWidth*w),w-1-Math.floor(y/cv.clientHeight*w),1,1,gl.RGBA,gl.UNSIGNED_BYTE,px);gl.bindFramebuffer(gl.FRAMEBUFFER,null);return px[0]-1}
 let from=null,moved=0;const stop=()=>{spin=false;cb.onSpin&&cb.onSpin(false)};
 cv.onpointerdown=e=>{from=[e.clientX,e.clientY];moved=0;goal=null;cv.setPointerCapture(e.pointerId)};
 cv.onpointermove=e=>{if(!from)return;const dx=e.clientX-from[0],dy=e.clientY-from[1];moved+=Math.abs(dx)+Math.abs(dy);if(moved>4)stop();yaw+=dx*.01;pitch=Math.max(-1.57,Math.min(1.57,pitch+dy*.01));from=[e.clientX,e.clientY];dirty=true};
 cv.onpointercancel=()=>{from=null};
 cv.onpointerup=e=>{if(!from)return;from=null;if(moved>6)return;const r=cv.getBoundingClientRect(),z=zoneAt(e.clientX-r.left,e.clientY-r.top);stop();if(z>=0)cb.onSelect(z)};
 cv.addEventListener('webglcontextlost',e=>{e.preventDefault();lost=true;cb.onLost()});
 new ResizeObserver(measure).observe(cv);if(window.IntersectionObserver)new IntersectionObserver(x=>{seen=x[x.length-1].isIntersecting;dirty=true}).observe(cv);
 requestAnimationFrame(step);
 return {el:root,anchors:best.map(b=>b[1]),
  // colors: 11 zone colours; centers: 9 centre colours or null; hatch: 11 flags; labels: [{text,p,cls,rank,shift,tint}]
  update(o){cv.setAttribute('aria-label',o.aria);gl.uniform3fv(uC,o.colors.flat());gl.uniform3fv(uD,o.centers.map(c=>c||[-1,0,0]).flat());gl.uniform1fv(uH,o.hatch);gl.uniform1i(uS,o.selected);
   over.textContent='';labels=o.labels.map(l=>{const e=document.createElement('span');e.className=l.cls;e.textContent=l.text;if(l.tint)e.style.borderLeft='7px solid '+l.tint;over.append(e);return {...l,e,w:0,h:0}});measure()},
  select(i){gl.uniform1i(uS,i);dirty=true},
  view(v){stop();goal=VIEWS[v]},spin(on){goal=null;spin=on;dirty=true},spinning:()=>spin,
  zoneAt,where:()=>Object.fromEntries(labels.filter(l=>l.e.style.visibility==='visible').map(l=>{const r=l.e.getBoundingClientRect(),c=cv.getBoundingClientRect();return [l.text,[r.x+r.width/2-c.x,r.y+r.height/2-c.y]]})),
  settled:()=>!goal&&!dirty}}
