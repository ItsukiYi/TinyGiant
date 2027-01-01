let DATA=[], GROUPS=[], TP=0, TK=0, CACHE_BUST=0, FILTER_PID=null, ONLY_GROUP=false;
let VIEW='photos'; // 'albums' | 'photos' | 'persons' | 'person_photos'
let ALBUM_ROOT=''; // 相册根目录（打开相册时记住，返回时用）
let ASSIGN_MODE=false, ASSIGN_SEL=new Set();  // 批量指定人物/角色模式（统一入口在分类栏）
let NAV_GEN=0; // 导航代次：每次切换视图/目录 +1，过期请求返回时不覆盖当前界面

const PV={el:null,wrap:null,img:null,scale:1,tx:0,ty:0,drag:false,dsx:0,dsy:0,dtx:0,dty:0};

async function load(v){const u=v==='albums'?'/api/data?view=albums':'/api/data';
  const myGen=++NAV_GEN;
  const _g=document.getElementById('grp');if(_g)_g.innerHTML='<div style="padding:48px"><div class="spin"></div></div>';
  const r=await fetch(u);const d=await r.json();
  if(myGen!==NAV_GEN)return; // 已被更新的导航覆盖（如回主页/开其他相册），丢弃过期结果
  DATA=d;
  VIEW=d.view==='albums'?'albums':(d.view==='setup'?'setup':'photos');
  if(VIEW==='albums') ALBUM_ROOT=DATA.dir;
  if(d.pregen_mode) window._pregenMode=d.pregen_mode;
  updatePregenBtn();
  render();updateButtons();updRootCnt()}
function updatePregenBtn(){
  const m=window._pregenMode||'auto';
  const set=(id,on)=>{const el=document.getElementById(id);if(el)el.textContent=on?'✓':''};
  set('pregenAutoChk',m==='auto');set('pregenOnChk',m==='on');set('pregenOffChk',m==='off');
}
async function setPregenMode(mode){
  try{
    const r=await fetch('/api/pregen',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mode})});
    const d=await r.json();
    if(d.ok){window._pregenMode=d.mode;updatePregenBtn()}
    else alert('操作失败: '+d.error)
  }catch(e){alert('请求失败: '+e.message)}
}
// 一次性执行：对当前相册立即生成缩略图（不等下次打开）
async function runPregenNow(){
  if(!GROUPS||!GROUPS.length){alert('请先打开一个相册');return}
  try{
    const r=await fetch('/api/score',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({tasks:['cache']})});
    const d=await r.json();
    if(!d.ok){alert('启动失败: '+(d.error||'未知错误'));return}
    document.getElementById('st').textContent=`缩略图生成中… (0/${TP})`;
    taskPend(`生成缩略图… 0/${TP}`);pollTask();
    pollScores('pregen')
  }catch(e){alert('请求失败: '+e.message)}
}
function updRootCnt(){const rc=document.getElementById('albumRootCnt');if(rc)rc.textContent=(DATA.roots||[]).length?('· '+(DATA.roots||[]).length):''}
function render(){
  if(VIEW==='setup'){renderSetup();return updateButtons()}
  if(VIEW==='albums'){renderAlbums();return updateButtons()}
  if(VIEW==='persons'){renderPersons();return updateButtons()}
  if(VIEW==='person_photos'){renderPersonPhotos();return updateButtons()}
  renderPhotos();updateButtons()}
function _pname(pid){const ps=(DATA.persons||[]).find(x=>x.id===pid);return ps&&ps.name?ps.name:'人物'+pid}
function _rname(rid){const rs=(DATA.roles||[]).find(x=>x.id===rid);return rs&&rs.name?rs.name:'角色'+rid}
function _pcol(pid){const P=['#e74c3c','#3498db','#2ecc71','#f39c12','#9b59b6','#1abc9c','#e67e22','#e91e63','#00bcd4','#f1c40f'];return P[pid%P.length]}
function _rcol(rid){return _pcol(rid+100)}
function renderPhotos(){
  GROUPS=DATA.groups||[];TP=0;GROUPS.forEach(g=>TP+=g.length);
  document.getElementById('dirInput').value=DATA.dir||'';
  // 人物分类栏：筛选 / 改名 / 合并 / 批量指定 / 新建（统一入口）
  let ph='';
  const asg=ASSIGN_MODE;
  ph+='<div class="pbar"><span class="plabel">👤</span>';
  ph+=`<span class="pchip ${FILTER_PID===null&&!ONLY_GROUP&&!asg?'on':''}" onclick="setFilter(null)" style="border-color:#666">全部</span>`;
  (DATA.persons||[]).forEach(ps=>{
    const on=FILTER_PID===ps.id;
    const label=ps.name||('人物'+ps.id);
    const unconf=!ps.name&&!ps.confirmed?'border-style:dashed;':'';
    const act=asg?`assignToPerson(${ps.id})`:`setFilter(${ps.id})`;
    const title=asg?'点此把已选照片指定给该人物':'单击筛选（含其合照） · 双击改名 · 右键合并 · 拖拽合并';
    ph+=`<span class="pchip ${on&&!asg?'on':''}" draggable="${!asg}" onclick="${act}" ondblclick="${asg?'':`renamePerson(${ps.id})`}" oncontextmenu="event.preventDefault();${asg?'':`mergeTo(${ps.id})`}" ondragstart="DRAG_PID=${ps.id}" ondragover="event.preventDefault()" ondrop="mergeDrop(${ps.id})" style="border-color:${ps.color};${on&&!asg?'background:'+ps.color+';':''}${unconf}" title="${title}">${label} ${!ps.name?'🔶':''}<b>${ps.count}</b></span>`;
  });
  // 合照开关：与人物筛选正交（点人物 + 开合照 = 该人参与的合照）
  const gt=DATA.group_total||0;
  ph+=`<span class="pchip ${ONLY_GROUP?'on':''}" onclick="toggleOnlyGroup()" style="border-color:#8e44ad;${ONLY_GROUP?'background:#8e44ad;':''}" title="只看合照（可再叠加人物筛选）">👥 合照 <b>${gt}</b></span>`;
  ph+=`<span class="pchip ${asg?'on':''}" onclick="toggleAssignMode()" style="border-color:#2980b9;${asg?'background:#2980b9;':''}" title="批量指定：开启后点选照片，再点人物完成分配">✎ 指定${asg&&ASSIGN_SEL.size?'('+ASSIGN_SEL.size+')':''}</span>`;
  ph+=`<span class="pchip" onclick="createPerson()" style="border-color:#27ae60" title="新建人物">＋人物</span>`;
  ph+='</div>';
  // 角色栏：批量指定时点角色分配；否则仅双击改名
  ph+='<div class="pbar"><span class="plabel">🎭</span>';
  (DATA.roles||[]).forEach(rl=>{
    const label=rl.name||('角色'+rl.id);
    const act=asg?`assignToRole(${rl.id})`:'void 0';
    ph+=`<span class="pchip" onclick="${act}" ondblclick="renameRole(${rl.id})" style="border-color:${rl.color}" title="${asg?'点此把已选照片指定给该角色':'双击改名'}">${label} <b>${rl.count}</b></span>`;
  });
  ph+=`<span class="pchip" onclick="createRole()" style="border-color:#27ae60" title="新建角色">＋角色</span>`;
  ph+='</div>';
  // 分类栏整体包裹进吸顶容器：滚动照片时固定顶部
  let h=ph?`<div class="pbar-wrap">${ph}</div>`:'';
  GROUPS.forEach((g,gi)=>{
    let vis=g.filter(p=>_passPersonFilter(p)&&_passScoreFilter(p)&&_passTagFilter(p));
    if(vis.length===0) return;
    h+=`<div class="grp"><div class="ghdr">组${gi+1} — ${g.length}张${(FILTER_PID!==null||ONLY_GROUP)?' (筛选'+vis.length+')':''}</div><div class="photos">`;
    g.forEach((p,pi)=>{
      if(!_passPersonFilter(p)) return;
      if(!_passScoreFilter(p)||!_passTagFilter(p)) return;
      if(pi>0 && p.burst!==g[pi-1].burst){
        h+=`</div><div class="sburst">真连拍 ${p.burst+1}</div><div class="photos">`;
      }
      const b=p.has_raw?'<span class="badge b-r">R</span>':'<span class="badge b-n">J</span>';
      const tagMap={'废片':'#c0392b','闭眼':'#e67e22','欠曝':'#8e44ad','过曝':'#8e44ad','无明显差异':'#7f8c8d','wink':'#27ae60'};
      let tagsHtml=(p.tags||[]).map(t=>`<span class="tag" style="background:${tagMap[t]||'#555'}">${t}</span>`).join('');
      if(p.is_group){
        // 显示参与者名单（主脸在前），悬停看全部
        const gp=(p.group_pids||[]);
        const names=gp.map(id=>_pname(id));
        const shown=names.slice(0,2).join('·')+(names.length>2?'+':(names.length===0?'':''));
        tagsHtml=`<span class="tag" style="background:#8e44ad" title="合照参与者：${names.join('、')}">合照 ${shown}</span>`+tagsHtml;
      }
      if(p.merge_pending) tagsHtml='<span class="tag" style="background:#f1c40f">🔶待确认</span>'+tagsHtml;
      const pColor=p.person_id!==null?_pcol(p.person_id):'transparent';
      const rColor=p.role_id!==null?_rcol(p.role_id):'transparent';
      const selCls=p.keep?'sel':'';
      const asel=ASSIGN_SEL.has(p.id)?'asel':'';
      const clickFn=ASSIGN_MODE?`toggleAssignSel(${p.id})`:`toggleKeep(${p.id})`;
      const ctxMenu=ASSIGN_MODE?'event.preventDefault()':`event.preventDefault();openPreviewById(${p.id})`;
      const scoreTitle=`组内排名(百分位) · 对焦:${p.s_sharp??0} 曝光:${p.s_exp??0} 对比度:${p.s_contrast??0} 表情:${p.s_face??0}`;
      h+=`<div class="card ${selCls} ${asel}" onclick="${clickFn}" oncontextmenu="${ctxMenu}" data-id="${p.id}" title="${p.merge_pending?'待确认归属':''}">
        <div class="star ${p.star?'on':''}">★</div>
        <div class="pmark" style="position:absolute;top:0;left:0;width:4px;height:100%;background:${pColor};z-index:6;${p.merge_pending?'opacity:.7':''}"></div>
        <div class="pmark" style="position:absolute;top:0;left:4px;width:3px;height:100%;background:${rColor};z-index:6"></div>
        <div class="score" style="position:absolute;bottom:20px;right:4px;font-size:9px;color:#ddd;background:rgba(0,0,0,.6);padding:1px 4px;border-radius:2px;display:block" title="${scoreTitle}">${p.score}</div>
        <div class="tags" style="position:absolute;top:4px;left:8px;display:flex;gap:2px;z-index:5">${tagsHtml}</div>
        <img class="thumb" src="/thumb?id=${p.id}&v=${CACHE_BUST}" loading="lazy" alt="${p.name}">
        <div class="clabel">${b} ${p.name}</div></div>`;
    });h+=`</div></div>`;
  });
  document.getElementById('grp').innerHTML=h;upd()
}
function _pcol(pid){const P=['#e74c3c','#3498db','#2ecc71','#f39c12','#9b59b6','#1abc9c','#e67e22','#e91e63','#00bcd4','#f1c40f'];return P[pid%P.length]}
// 人物筛选：该人出现过的所有照片（主脸是 TA，或 TA 是合照参与者）
function _matchPerson(p,pid){
  if(pid===null) return true;
  if(p.person_id===pid) return true;
  return !!(p.group_pids&&p.group_pids.includes(pid));
}
// 人物 + 合照开关（正交组合）
function _passPersonFilter(p){
  if(!_matchPerson(p,FILTER_PID)) return false;
  if(ONLY_GROUP && !p.is_group) return false;
  return true;
}
function setFilter(pid){FILTER_PID=pid;render()}
function toggleOnlyGroup(){ONLY_GROUP=!ONLY_GROUP;render()}

// ── 相册列表视图（跨根目录聚合）──────────────
function _albumCard(a){
  const pColors=(a.persons||[]).map(pid=>`<span class="pdot" style="background:${_pcol(pid)}"></span>`).join('');
  const st=a.state||'';
  const archBadge=st==='archived'?'<span class="arch-badge" title="已归档：完成挑选归档，不再浏览">📦 已归档</span>':'';
  const tidyBadge=st==='tidied'?'<span class="tidy-badge" title="已整理：内容已整理过">📋 已整理</span>':'';
  // 两个独立按钮：已整理 / 已归档（已标记的可点击取消，未标记的点击设置）
  const tidyBtn=`<button class="arch-btn ${st==='tidied'?'on':''}" onclick="event.stopPropagation();setFolderState('${a.path.replace(/\\/g,'\\\\\\\\')}','${st==='tidied'?'':'tidied'}')" title="${st==='tidied'?'取消整理':'标记为已整理'}">${st==='tidied'?'取消整理':'📋 整理'}</button>`;
  const archBtn=`<button class="arch-btn ${st==='archived'?'on':''}" onclick="event.stopPropagation();setFolderState('${a.path.replace(/\\/g,'\\\\\\\\')}','${st==='archived'?'':'archived'}')" title="${st==='archived'?'取消归档':'标记为已归档'}">${st==='archived'?'取消归档':'📦 归档'}</button>`;
  return `<div class="acard ${st==='archived'?'arch':''}" onclick="openAlbum('${a.path.replace(/\\/g,'\\\\\\\\')}')">
    <div class="acover">${a.cover_path?`<img src="/thumb?p=${encodeURIComponent(a.cover_path)}&v=${CACHE_BUST}" loading="lazy" onerror="this.style.display='none'">`:'<span class="picon">📷</span>'}</div>
    <div class="ainfo"><div class="aname">${a.name}${tidyBadge}${archBadge}</div>
    <div class="ameta">${a.photo_count}张 · ${a.date||''}</div>
    <div class="adots">${pColors}${tidyBtn}${archBtn}</div></div></div>`;
}
async function setFolderState(path, state){
  try{
    const r=await fetch('/api/archive',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path,state})});
    const d=await r.json();
    if(d.ok){DATA.albums=d.albums;renderAlbums();updateButtons();updRootCnt()}
    else alert('操作失败: '+d.error)
  }catch(e){alert('请求失败: '+e.message)}
}
function _rootName(r){const p=r.replace(/\\/g,'/').replace(/\/$/,'');const i=p.lastIndexOf('/');return i>=0?p.substring(i+1):p}
function renderAlbums(){
  document.getElementById('dirInput').value=DATA.dir||'';
  let albums=DATA.albums||[], roots=DATA.roots||[];
  if(!roots.length && albums.length){
    // 兼容无 roots 的数据（如 /api/scan 直返）：按 album.root 字段归组
    roots=[...new Set(albums.map(a=>a.root))];
  }
  let h='<div class="albums">';
  h+=`<div class="abanner"><h2>📷 ${albums.length} 个相册</h2>`;
  h+=`<button class="btn" style="background:#2980b9;color:#fff" onclick="VIEW='persons';loadPersons()">👤 人物库 (${(DATA.persons||[]).length})</button> `;
  h+=`<button class="btn" style="background:#8e44ad;color:#fff" onclick="VIEW='roles';loadRoles()">🎭 角色库 (${(DATA.roles||[]).length})</button> `;
  h+=`<button class="btn" style="background:#27ae60;color:#fff" onclick="openAlbumPanel()">➕ 添加/管理相册</button></div>`;
  if(!albums.length&&!roots.length){
    h+=`<div class="note" style="padding:24px">还没有相册。点击右上角「➕ 添加/管理相册」，添加照片根目录（如 D:\\0_camera）后会自动检索。</div>`;
  }
  roots.forEach(r=>{
    const subs=albums.filter(a=>a.root===r);
    h+=`<div class="aroot"><div class="aroot-hdr"><span class="aroot-name">📁 ${_rootName(r)}</span><span class="aroot-path" title="${r}">${r}</span><span class="aroot-cnt">${subs.reduce((s,a)=>s+a.photo_count,0)}张 · ${subs.length}个相册</span></div>`;
    if(!subs.length){
      h+=`<div class="note" style="text-align:left;padding:6px 2px">该目录下没有找到符合要求的照片文件夹（直接含 JPG/HIF/HEIC）。</div>`;
    }else{
      h+='<div class="aroot-grid">'+subs.map(_albumCard).join('')+'</div>';
    }
    h+='</div>';
  });
  h+='</div>';
  document.getElementById('grp').innerHTML=h;
  document.getElementById('st').textContent=`${albums.length} 个相册 · ${(DATA.persons||[]).length} 人物 · ${(DATA.roles||[]).length} 角色`;
}

// ── 首次启动引导页 ──────────────────────────────
function renderSetup(){
  document.getElementById('dirInput').value='';
  const h=`<div class="setup">
    <h2>📷 欢迎使用 连拍挑选</h2>
    <p class="setup-sub">添加一个或多个<b>相册根目录</b>（如 <code>D:\\0_camera</code>），程序会自动检索底下的照片文件夹并集中展示，方便统一挑选与管理。之后可在「文件 → 相册管理…」中随时增删。</p>
    <div style="display:flex;gap:6px;margin:16px 0">
      <input id="setupRootInput" type="text" placeholder="D:\\0_camera" style="flex:1;background:#1a1a1a;border:1px solid #444;border-radius:4px;padding:7px 12px;color:#ddd;font-size:13px;outline:none" onkeydown="if(event.key==='Enter')addSetupRoot()">
      <button class="btn" onclick="browseSetupRoot()">浏览…</button>
      <button class="btn" style="background:#2980b9;color:#fff" onclick="addSetupRoot()">添加</button>
    </div>
    <div id="setupRootList" style="margin:6px 0"></div>
    <div class="ma"><button class="btn" style="background:#27ae60;color:#fff" onclick="finishSetup()">开始使用 →</button></div>
  </div>`;
  document.getElementById('grp').innerHTML=h;
  document.getElementById('st').textContent='首次启动 · 添加相册根目录';
  renderSetupRootList();
}
function renderSetupRootList(){
  const el=document.getElementById('setupRootList');if(!el)return;
  const roots=DATA.roots||[];
  el.innerHTML=roots.length
    ? roots.map(r=>`<div class="aroot-row"><span title="${r}">📁 ${r}</span><button class="btn" style="background:#c0392b;color:#fff;padding:2px 10px" onclick="removeSetupRoot('${r.replace(/'/g,"\\'")}')">移除</button></div>`).join('')
    : '<div class="note" style="text-align:left;padding:6px 2px;color:#888">还没有相册根目录。</div>';
}
async function addSetupRoot(){
  const inp=document.getElementById('setupRootInput');const p=(inp.value||'').trim();
  if(!p){alert('请输入目录路径');return}
  const d=await apiAlbums({action:'add',path:p});
  if(!d.ok){alert(d.error||'添加失败');return}
  inp.value='';syncAlbumsData(d);renderSetupRootList();
}
async function browseSetupRoot(){
  try{const r=await fetch('/api/browse',{method:'POST'});const d=await r.json();
    if(d.ok&&d.path)document.getElementById('setupRootInput').value=d.path;
  }catch(e){alert('浏览失败: '+e.message)}
}
async function removeSetupRoot(path){
  const d=await apiAlbums({action:'remove',path});
  if(!d.ok){alert(d.error||'移除失败');return}
  syncAlbumsData(d);renderSetupRootList();
}
function finishSetup(){VIEW='albums';load('albums')}

// ── 相册管理（弹窗）─────────────────────────────
async function apiAlbums(body){
  const r=await fetch('/api/albums',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  return r.json();
}
function syncAlbumsData(d){
  if(d&&d.ok!==false){
    DATA.roots=d.roots||DATA.roots||[];
    DATA.albums=d.albums||DATA.albums||[];
  }
}
function openAlbumPanel(){
  document.getElementById('albumPanel').classList.add('on');
  renderAlbumRootList();
}
function closeAlbumPanel(){document.getElementById('albumPanel').classList.remove('on')}
function renderAlbumRootList(){
  const el=document.getElementById('albumRootList');if(!el)return;
  const roots=DATA.roots||[];
  el.innerHTML=roots.length
    ? roots.map(r=>`<div class="aroot-row"><span title="${r}">📁 ${r}</span><button class="btn" style="background:#c0392b;color:#fff;padding:2px 10px" onclick="removeAlbumRoot('${r.replace(/'/g,"\\'")}')">移除</button></div>`).join('')
    : '<div class="note" style="text-align:left;padding:8px 2px">尚未添加相册根目录。</div>';
}
async function addAlbumRoot(){
  const inp=document.getElementById('albumRootInput');const p=(inp.value||'').trim();
  if(!p){alert('请输入目录路径');return}
  const d=await apiAlbums({action:'add',path:p});
  if(!d.ok){alert(d.error||'添加失败');return}
  inp.value='';syncAlbumsData(d);
  renderAlbumRootList();render();updRootCnt();
}
async function browseAlbumRoot(){
  try{const r=await fetch('/api/browse',{method:'POST'});const d=await r.json();
    if(d.ok&&d.path)document.getElementById('albumRootInput').value=d.path;
  }catch(e){alert('浏览失败: '+e.message)}
}
async function removeAlbumRoot(path){
  const d=await apiAlbums({action:'remove',path});
  if(!d.ok){alert(d.error||'移除失败');return}
  syncAlbumsData(d);
  renderAlbumRootList();render();updRootCnt();
}
async function rescanAlbums(){
  const d=await apiAlbums({action:'rescan'});
  if(!d.ok){alert(d.error||'扫描失败');return}
  syncAlbumsData(d);
  renderAlbumRootList();render();updRootCnt();
}
async function loadPersons(){
  const d=await(await fetch('/api/persons')).json();
  DATA.persons=d.persons||DATA.persons;
  renderPersons();
}
function renderPersons(){
  const persons=DATA.persons||[];
  let h='<div class="albums"><div class="abanner"><h2>👤 人物库 (${persons.length})</h2>';
  h+=`<button class="btn" onclick="VIEW='albums';load()">← 返回相册</button></div>`;
  persons.forEach(p=>{
    h+=`<div class="acard" onclick="openPersonPhotos(${p.id})" oncontextmenu="event.preventDefault();renamePerson(${p.id},'${(p.name||'').replace(/'/g,'')}')">
      <div class="acover" style="background:${p.color}"><span class="picon">${p.name?('👤'):(p.id+'')}</span></div>
      <div class="ainfo"><div class="aname">${p.name||('人物'+p.id)}</div>
      <div class="ameta">${p.count}张</div></div></div>`;
  });
  h+='</div>';
  document.getElementById('grp').innerHTML=h;
  updateButtons();
}
async function openPersonPhotos(pid){
  VIEW='person_photos';
  const d=await(await fetch('/api/person_photos?pid='+pid)).json();
  window._ppData=d;
  renderPersonPhotos();
}
function renderPersonPhotos(){
  const d=window._ppData;
  if(!d)return;
  const title=d.name?(d.name+' (人物'+d.pid+')'):('人物'+d.pid);
  let h=`<div class="albums"><div class="abanner"><h2>👤 ${title} (${d.count}张)</h2>`;
  h+=`<button class="btn" onclick="VIEW='persons';renderPersons()">← 返回人物库</button></div>`;
  (d.photos||[]).forEach(p=>{
    h+=`<div class="acard" onclick="window.open('/preview?p=${encodeURIComponent(p.path)}&v=${CACHE_BUST}', '_blank')">
      <div class="acover"><img src="/thumb?p=${encodeURIComponent(p.path)}&v=${CACHE_BUST}" loading="lazy" onerror="this.style.display='none'"></div>
      <div class="ainfo"><div class="aname">${p.name}</div>
      <div class="ameta">${p.album}</div></div></div>`;
  });
  h+='</div>';
  document.getElementById('grp').innerHTML=h;
  updateButtons();
}
async function loadRoles(){
  const d=await(await fetch('/api/roles')).json();
  DATA.roles=d.roles||DATA.roles;
  renderRoles();
}
function renderRoles(){
  const roles=DATA.roles||[];
  let h='<div class="albums"><div class="abanner"><h2>🎭 角色库 (${roles.length})</h2>';
  h+=`<button class="btn" onclick="VIEW='albums';load()">← 返回相册</button></div></div>`;
  document.getElementById('grp').innerHTML=h;
  updateButtons();
}

// ── 人物合并 ──────────────────────────────────
let DRAG_PID=null;
async function mergeTo(srcId){
  // 右键"合并到..."：弹出人物列表
  const ps=(DATA.persons||[]).filter(p=>p.id!==srcId);
  if(!ps.length){alert('没有其他人物可合并');return}
  const src=(DATA.persons||[]).find(p=>p.id===srcId);
  const srcLabel=src&&src.name?src.name:('人物'+srcId);
  let opts=ps.map(p=>`${p.name||('人物'+p.id)} (${p.count}张)`).join('\n');
  const dstIdx=prompt(`把 "${srcLabel}" 合并到：\n\n${opts}\n\n输入目标序号(1-${ps.length})`);
  if(!dstIdx) return;
  const dst=ps[parseInt(dstIdx)-1];
  if(!dst) return;
  if(!confirm(`确认把 "${srcLabel}" 合并到 "${dst.name||('人物'+dst.id)}"？`)) return;
  await mergePerson(srcId, dst.id);
}
async function mergeDrop(dstId){
  // 拖拽合并：DRAG_PID → dstId
  const srcId=DRAG_PID; DRAG_PID=null;
  if(srcId===null||srcId===dstId) return;
  const src=(DATA.persons||[]).find(p=>p.id===srcId);
  const dst=(DATA.persons||[]).find(p=>p.id===dstId);
  const sLabel=src&&src.name?src.name:('人物'+srcId);
  const dLabel=dst&&dst.name?dst.name:('人物'+dstId);
  if(!confirm(`合并 "${sLabel}" → "${dLabel}"？`)) return;
  await mergePerson(srcId, dstId);
}
async function mergePerson(srcId,dstId){
  const r=await fetch('/api/reassign',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({action:'merge',id:srcId,target_id:dstId})});
  const d=await r.json().catch(()=>({ok:false,error:'服务器返回异常'}));
  if(!d.ok){alert('合并失败: '+(d.error||'未知错误'));return}
  await reloadData();
  await loadMergeSuggestions();
}
async function loadMergeSuggestions(){
  const d=await(await fetch('/api/merge_suggestions')).json();
  const bar=document.getElementById('mergeBar');
  if(!d.suggestions||!d.suggestions.length){bar.style.display='none';return}
  bar.style.display='flex';
  let h='<span style="color:#f1c40f;font-size:12px">⚡合并建议</span> ';
  d.suggestions.forEach(s=>{
    const sL=s.src_name||('人物'+s.src_id);
    const dL=s.dst_name||('人物'+s.dst_id);
    h+=`<span style="font-size:11px;color:#bbb;background:#2a2a2a;padding:2px 8px;border-radius:3px;margin-right:4px">${sL}(${s.src_count}) → ${dL}(${s.dst_count}) <b style="color:#f1c40f">${s.similarity}</b> <a style="color:#27ae60;cursor:pointer" onclick="mergePerson(${s.src_id},${s.dst_id})">合并</a></span>`;
  });
  bar.innerHTML=h;
}

// ── 人物/角色分类：统一在分类栏操作（筛选 / 改名 / 合并 / 批量指定）──
// 「✎ 指定」开启批量指定模式：点选照片（可多选），再点人物/角色 chip 完成分配。
function toggleAssignMode(){
  ASSIGN_MODE=!ASSIGN_MODE;
  if(!ASSIGN_MODE) ASSIGN_SEL.clear();
  render();
  if(ASSIGN_MODE) document.getElementById('st').textContent='指定模式：点选照片，再点人物/角色完成分配';
}
function toggleAssignSel(id){
  if(ASSIGN_SEL.has(id)) ASSIGN_SEL.delete(id); else ASSIGN_SEL.add(id);
  const card=document.querySelector('.card[data-id="'+id+'"]');
  if(card) card.classList.toggle('asel');
  document.getElementById('st').textContent=`指定模式 · 已选 ${ASSIGN_SEL.size} 张（点人物/角色完成分配）`;
}
async function assignToPerson(pid){
  if(ASSIGN_SEL.size===0){alert('请先在「✎ 指定」模式下点选照片');return}
  const ids=[...ASSIGN_SEL];
  const r=await fetch('/api/reassign',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({ids:ids,person_id:pid})});
  const d=await r.json().catch(()=>({ok:false,error:'服务器返回异常'}));
  if(!d.ok){alert('指定失败: '+(d.error||'未知错误'));return}
  ASSIGN_SEL.clear();await reloadData();
  document.getElementById('st').textContent=`已指定 ${d.count??ids.length} 张到该人物`;
}
async function assignToRole(rid){
  if(ASSIGN_SEL.size===0){alert('请先在「✎ 指定」模式下点选照片');return}
  const ids=[...ASSIGN_SEL];
  const r=await fetch('/api/assign_role',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({ids:ids,role_id:rid})});
  const d=await r.json().catch(()=>({ok:false,error:'服务器返回异常'}));
  if(!d.ok){alert('指定失败: '+(d.error||'未知错误'));return}
  ASSIGN_SEL.clear();await reloadData();
  document.getElementById('st').textContent=`已指定 ${d.count??ids.length} 张到该角色`;
}
async function createPerson(){
  if(!ASSIGN_MODE||ASSIGN_SEL.size===0){
    alert('新建人物：请先点「✎ 指定」并点选要归属的照片，再点「＋人物」新建并指定。');
    return;
  }
  const name=prompt('新建人物名称（留空则自动编号）');
  if(name===null) return;
  const ids=[...ASSIGN_SEL];
  // 新建人物并立即把所选照片指定给它（空人物不会出现在当前相册分类栏）
  const r=await fetch('/api/reassign',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action:'create_person',name:name||'',ids:ids})});
  const d=await r.json().catch(()=>({ok:false,error:'服务器返回异常'}));
  if(d.ok){ASSIGN_SEL.clear();ASSIGN_MODE=false;await reloadData();document.getElementById('st').textContent=`已新建人物并指定 ${d.count} 张`}
  else alert('新建失败: '+(d.error||'未知错误'))
}
async function createRole(){
  if(!ASSIGN_MODE||ASSIGN_SEL.size===0){
    alert('新建角色：请先点「✎ 指定」并点选要归属的照片，再点「＋角色」新建并指定。');
    return;
  }
  const name=prompt('新建角色名称（如：绝区零-妮可）');
  if(name===null) return;
  const ids=[...ASSIGN_SEL];
  const r=await fetch('/api/assign_role',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action:'create',name:name||'',ids:ids})});
  const d=await r.json().catch(()=>({ok:false,error:'服务器返回异常'}));
  if(d.ok){ASSIGN_SEL.clear();ASSIGN_MODE=false;await reloadData();document.getElementById('st').textContent=`已新建角色并指定 ${d.count} 张`}
  else alert('新建失败: '+(d.error||'未知错误'))
}
async function renamePerson(pid,currentName){
  const name=prompt('修改人物名称',currentName||('人物'+pid));
  if(name===null) return;
  await fetch('/api/reassign',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action:'rename',id:pid,name:name})});
  if(VIEW==='persons') await loadPersons(); else await reloadData();
}
async function renameRole(rid){
  const r=(DATA.roles||[]).find(x=>x.id===rid);
  const name=prompt('修改角色名称',r&&r.name?r.name:('角色'+rid));
  if(name===null) return;
  await fetch('/api/assign_role',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action:'rename',id:rid,name:name})});
  await reloadData();
}
async function reloadData(){
  const d=await(await fetch('/api/data')).json();DATA=d;render();
}

function toggleKeep(id){
  for(const g of GROUPS)for(const p of g){
    if(p.id!==id)continue;
    p.keep=!p.keep;
    const card=document.querySelector('.card[data-id="'+id+'"]');
    if(card)card.classList.toggle('sel');
    fetch('/api/toggle',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:p.id,keep:p.keep})}).catch(()=>{});
    upd();
    return
  }
}

function upd(){
  let k=0;GROUPS.forEach(g=>g.forEach(p=>{if(p.keep)k++}));TK=k;
  document.getElementById('st').textContent=`${TP}张 · ${GROUPS.length}组 · 已选${k}张保留`;
  updDelBtn()
}

async function openDir(){
  const inp=document.getElementById('dirInput'),btn=document.getElementById('openBtn');
  const dir=inp.value.trim();if(!dir)return;
  const myGen=++NAV_GEN; // 本请求导航代次：期间若用户回主页/开其他相册，结果作废
  btn.disabled=true;btn.textContent='扫描中…';
  document.getElementById('st').textContent='扫描目录中…';
  taskPend('扫描目录…');pollTask();
  try{
    const r=await fetch('/api/scan',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({directory:dir})});
    const d=await r.json();
    if(myGen!==NAV_GEN)return; // 已导航走（如回主页），丢弃过期扫描结果（后端已让路）
    if(!d.ok){alert('目录扫描失败: '+d.error);return}
    CACHE_BUST=Date.now();DATA=d;closePreview();
    if(d.view==='albums'){
      VIEW='albums';ALBUM_ROOT=d.dir;
      // 补充获取 persons/roles（scan 只返回了 albums）
      try{const d2=await(await fetch('/api/data')).json();if(myGen===NAV_GEN)DATA=d2}catch(e){}
    }else{VIEW='photos'}
    if(d.pregen_mode){window._pregenMode=d.pregen_mode}
    updatePregenBtn();
    render();
    updateButtons();
  }catch(e){if(myGen===NAV_GEN)alert('请求失败: '+e.message)}
  finally{
    if(myGen===NAV_GEN){btn.disabled=false;btn.textContent='打开'}
  }
}
function openAlbum(path){
  // 记住相册根目录（打开相册时，DATA.dir 是根目录）
  if(DATA.dir && DATA.view==='albums') ALBUM_ROOT=DATA.dir;
  document.getElementById('dirInput').value=path;
  openDir();
}
function backToAlbums(){
  // 回到相册首页（跨根聚合）；未配置根时后端返回引导页
  NAV_GEN++; // 使在途的扫描/加载请求作废（后端扫描也会随之让路）
  if(typeof taskHideNow==='function') taskHideNow();  // 立即隐藏进度条，不等后台任务收尾
  ALBUM_ROOT='';
  VIEW='albums';
  document.getElementById('st').textContent='';
  load('albums');
}
function updateButtons(){
  const inPhotos = VIEW==='photos';
  const atHome = VIEW==='albums'||VIEW==='setup';
  // 主界面按钮：进入相册/人物/角色后显示，首页隐藏
  const hb=document.getElementById('homeBtn');
  if(hb)hb.style.display=atHome?'none':'inline-block';
  const b=document.getElementById('backBtn');
  if(b)b.disabled=atHome;
  ['scoreBtn','classifyBtn','filterBtn','pregenRunBtn'].forEach(id=>{
    const el=document.getElementById(id);
    if(el)el.disabled=!inPhotos;
  });
}

// ── 质量评分面板 ──────────────────────────
function openScorePanel(){
  // 回显上次维度选择
  if(window._scoreDims){
    document.getElementById('dimSharp').checked=window._scoreDims.includes('sharp');
    document.getElementById('dimFace').checked=window._scoreDims.includes('face');
    document.getElementById('dimExp').checked=window._scoreDims.includes('exp');
    document.getElementById('dimContrast').checked=window._scoreDims.includes('contrast');
  }
  document.getElementById('scorePanel').classList.add('on');
}
function closeScorePanel(){document.getElementById('scorePanel').classList.remove('on')}
function updateScoreDims(){/* 占位，无需实时动作 */}
function getSelectedDims(){
  const d=[];
  if(document.getElementById('dimSharp').checked)d.push('sharp');
  if(document.getElementById('dimFace').checked)d.push('face');
  if(document.getElementById('dimExp').checked)d.push('exp');
  if(document.getElementById('dimContrast').checked)d.push('contrast');
  return d;
}
async function confirmScoring(){
  const dims=getSelectedDims();
  if(!dims.length){alert('请至少选择一个评分维度');return}
  window._scoreDims=dims;
  closeScorePanel();
  try{
    // 评分需要缩略图缓存（连拍帧签名），一并预热
    const r=await fetch('/api/score',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({dims:dims,tasks:['cache','score']})});
    const d=await r.json();
    if(!d.ok){alert('评分启动失败: '+d.error);return}
    taskPend(`质量评分… ${TP} 张`);pollTask();
    pollScores('score')
  }catch(e){alert('评分失败: '+e.message)}
}

// ── 人物识别面板（独立栏目）─────────────────
function openClassifyPanel(){
  document.getElementById('classifyPanel').classList.add('on');
}
function closeClassifyPanel(){document.getElementById('classifyPanel').classList.remove('on')}
async function confirmClassify(){
  const tasks=[];
  if(document.getElementById('taskPersons').checked)tasks.push('persons');
  if(document.getElementById('taskRoles').checked)tasks.push('roles');
  if(!tasks.length){alert('请至少选择一项（人物识别聚类 / 角色自动归类）');return}
  closeClassifyPanel();
  try{
    const r=await fetch('/api/score',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({tasks:tasks})});
    const d=await r.json();
    if(!d.ok){alert('识别启动失败: '+d.error);return}
    taskPend(`人物识别… ${TP} 张`);pollTask();
    pollScores('classify')
  }catch(e){alert('识别失败: '+e.message)}
}
async function cleanupPersons(){
  if(!confirm('清理人物库中被污染/空的条目？此操作会重修全局人物库，建议先在人物库确认。'))return;
  try{
    const d=await(await fetch('/api/cleanup')).json();
    const n=(d.cleaned!==undefined?d.cleaned:(d.removed!==undefined?d.removed:0));
    alert(n>0?('清理完成: 移除 '+n+' 个空条目（已命名的人物不会被清理）'):'清理完成: 没有需要清理的空条目（已命名的人物不会被清理）');
    if(VIEW==='persons') await loadPersons(); else await reloadData();
  }catch(e){alert('清理失败: '+e.message)}
}

// ── 筛选面板 ──────────────────────────
let FILTER_SCORE='', FILTER_TAGS=new Set();
function toggleFilterPanel(){
  const p=document.getElementById('filterPanel');
  p.classList.toggle('on');
}
function closeFilterPanel(){document.getElementById('filterPanel').classList.remove('on')}
function applyFilter(){
  FILTER_SCORE=document.getElementById('filterScore').value;
  FILTER_TAGS=new Set();
  document.querySelectorAll('#filterTags input:checked').forEach(c=>FILTER_TAGS.add(c.value));
  render();
}
function resetFilter(){
  FILTER_SCORE='';FILTER_TAGS=new Set();
  document.getElementById('filterScore').value='';
  document.querySelectorAll('#filterTags input').forEach(c=>c.checked=false);
  render();
}
function _passScoreFilter(p){
  if(!FILTER_SCORE) return true;
  const s=p.score;
  if(FILTER_SCORE==='80') return s>=80;
  if(FILTER_SCORE==='60-79') return s>=60&&s<=79;
  if(FILTER_SCORE==='40-59') return s>=40&&s<=59;
  if(FILTER_SCORE==='lt40') return s<40&&s>0;
  if(FILTER_SCORE==='0') return s===0;
  return true;
}
function _passTagFilter(p){
  if(FILTER_TAGS.size===0) return true;
  const tags=p.tags||[];
  for(const t of FILTER_TAGS){
    if(t==='待确认'&&p.merge_pending) return true;
    if(tags.includes(t)) return true;
  }
  return false;
}
async function startScoring(){openScorePanel()}

// ── 统一任务进度条（任务名 + 阶段说明 + 进度 + 实时说明 + trace）──
let _taskTimer=null, _taskPending=false, _taskPendTs=0, _taskPendBaseId=0, _taskLastId=0;
function _tb(id){return document.getElementById(id)}
function _taskShow(){const b=_tb('taskBar');if(b)b.classList.add('on')}
function _taskHide(){const b=_tb('taskBar');if(b)b.classList.remove('on')}
function _taskRender(t){
  _taskShow();
  const name=_tb('tbName'), phase=_tb('tbPhase'), cnt=_tb('tbCount'),
        head=_tb('tbHead'), detail=_tb('tbDetail'), fill=_tb('tbFill');
  if(name)name.textContent=t.name||'任务';
  if(phase)phase.textContent=t.phase?('· '+t.phase):'';
  let c='';
  if(t.total>0)c=`${t.cur}/${t.total}  ${t.pct}%`;
  else if(t.cur>0)c=`${t.cur}`;
  if(t.elapsed&&t.elapsed>0)c+=`  ${t.elapsed}s`;
  if(cnt)cnt.textContent=c;
  // 实时说明：当前在做什么 + 解码并发/排队（解释为什么慢）
  if(detail){
    let d=[];
    if(t.detail) d.push(t.detail);
    const dc=t.decoder||{};
    if(dc.preview||dc.thumb||dc.pregen||dc.waiting)
      d.push(`解码并发: 预览${dc.preview||0} 缩略图${dc.thumb||0} 预生成${dc.pregen||0} · 排队${dc.waiting||0}`);
    detail.textContent=d.join(' ｜ ');
  }
  // trace 首行 + 最新几条（过程/速度/让路情况）
  if(head){
    const tr=t.trace||[];
    const h=tr[0]||'';
    const tail=tr.length>1?tr.slice(-2).join(' ｜ '):'';
    head.textContent=tail?(h+' ｜ '+tail):h;
  }
  if(fill){
    if(t.total>0){fill.classList.remove('indet');fill.style.width=Math.max(2,t.pct)+'%'}
    else if(!t.done){fill.classList.add('indet');fill.style.width=''}
    else {fill.classList.remove('indet');fill.style.width='100%'}
  }
}
// 仅渲染"等待态"（不重置计时，供轮询时重复调用）
function _taskPendRender(label){
  _taskShow();
  if(_tb('tbName'))_tb('tbName').textContent=label||'加载中…';
  if(_tb('tbPhase'))_tb('tbPhase').textContent='';
  if(_tb('tbCount'))_tb('tbCount').textContent='';
  if(_tb('tbDetail'))_tb('tbDetail').textContent='';
  if(_tb('tbHead'))_tb('tbHead').textContent='';
  const f=_tb('tbFill');if(f){f.classList.add('indet');f.style.width=''}
}
// 立即隐藏并停止轮询（如点返回主界面时，不等后台任务收尾）
function taskHideNow(){
  if(_taskTimer){clearInterval(_taskTimer);_taskTimer=null}
  _taskPending=false;_taskHide();
}
// 本地"请求已发出、后端任务还没出现"的等待态（如扫描刚点击）。
// 注意：这里才重置计时与基线任务 id；轮询内部只能用 _taskPendRender。
function taskPend(label){
  _taskPending=true;_taskPendTs=Date.now();_taskPendBaseId=_taskLastId;
  _taskPendRender(label);
}
// 轮询后端任务状态；任务结束后 1.2s 自动隐藏
function pollTask(){
  if(_taskTimer){clearInterval(_taskTimer);_taskTimer=null}
  return new Promise(resolve=>{
    let idle=0;
    _taskTimer=setInterval(async()=>{
      let t;try{t=await(await fetch('/api/task')).json()}catch(e){return}
      const newTask = t.id !== _taskPendBaseId;  // 后端已开过新任务（或已完成）
      _taskLastId = t.id;
      if(!t.done){_taskPending=false;idle=0;taskRender(t);return}
      // 后端任务已结束：仅当"等待窗口内且后端仍是旧任务"才保持等待态，
      // 一旦后端任务 id 变化（新任务开始/结束）立即结束等待，避免一直卡"扫描目录…"
      if(_taskPending && !newTask && Date.now()-_taskPendTs<3000){
        idle=0;_taskPendRender(_tb('tbName')?_tb('tbName').textContent:'加载中…');return
      }
      _taskPending=false;
      taskRender(t);
      idle++;
      if(idle>=3){clearInterval(_taskTimer);_taskTimer=null;_taskHide();resolve(t)}
    },400);
  });
}

// mode: 'score' | 'classify' | 'pregen'（仅影响状态栏文案）
async function pollScores(mode){
  const label=mode==='classify'?'人物识别中':(mode==='pregen'?'缩略图生成中':'评分中');
  const myGen=NAV_GEN;   // 用户已切走（回主页/换相册）时停止刷新，避免把主页覆盖回照片视图
  for(let i=0;i<600;i++){
    if(myGen!==NAV_GEN) return;
    let s;try{s=await(await fetch('/api/status')).json()}catch(e){return}
    if(myGen!==NAV_GEN) return;
    if(s.scoring_busy){
      document.getElementById('st').textContent=`${TP}张 · ${GROUPS.length}组 · ${label}…(${i*3}s)`;
      await new Promise(r=>setTimeout(r,3000))
    }else{
      try{
        const d=await(await fetch('/api/data')).json();
        if(myGen!==NAV_GEN) return;
        DATA=d;render();updateButtons();
        document.getElementById('st').textContent=`${TP}张 · ${GROUPS.length}组 · ${label}完成`;
      }catch(e){}
      return
    }
  }
}

async function browseDir(){
  try{
    const r=await fetch('/api/browse',{method:'POST'});
    const d=await r.json();
    if(d.ok && d.path){
      document.getElementById('dirInput').value=d.path;
      openDir()
    }
  }catch(e){alert('浏览失败: '+e.message)}
}

async function exportARW(){
  const md=document.getElementById('md'),mb=document.getElementById('mb');
  md.classList.add('on');
  mb.innerHTML='<div class="spin"></div><p style="text-align:center;color:#999">正在统计待导出 ARW…</p>';
  try{
    const r=await fetch('/api/export',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({confirmed:false})});
    const d=await r.json();
    if(!d.ok){mb.innerHTML='<p>'+esc(d.error)+'</p><div class="ma"><button class="btn btn-cancel" onclick="md.classList.remove(\'on\')">关闭</button></div>';return}
    let fl=(d.files||[]).map(f=>'<div>'+esc(f)+'</div>').join('');
    if(d.files.length<d.count)fl+='<div style="color:#555">…还有'+(d.count-d.files.length)+'个</div>';
    const alreadyNote=(d.already_count>0)?`<p style="font-size:12px;color:#e67e22">⚠ ${d.already_count} 个已存在于历史挑选目录中，本次增量将跳过</p>`:'';
    const emptyNote=(d.count===0)?`<p style="font-size:12px;color:#e67e22">所有选中的 ARW 均已导出过，没有新增需要导出。</p>`:'';
    const actions=(d.count===0)
      ?`<button class="btn btn-cancel" onclick="md.classList.remove('on')">关闭</button>`
      :`<button class="btn btn-cancel" onclick="md.classList.remove('on')">取消</button>
        <button class="btn export" onclick="exportARWConfirm()">确认导出</button>`;
    mb.innerHTML=`<h2 style="color:#2980b9">导出 ARW</h2>
      <p>将新增复制 <b>${d.count}</b> 个 ARW 到:</p>
      <p style="font-size:12px;color:#888;word-break:break-all">${esc(d.dir)}</p>
      ${alreadyNote}
      ${emptyNote}
      <div class="flist">${fl}</div>
      <div class="ma">${actions}</div>`
  }catch(e){mb.innerHTML='<p>导出失败: '+esc(e.message)+'</p><div class="ma"><button class="btn btn-cancel" onclick="md.classList.remove(\'on\')">关闭</button></div>'}
}

async function exportARWConfirm(){
  const md=document.getElementById('md'),mb=document.getElementById('mb');
  mb.innerHTML='<div class="spin"></div><p style="text-align:center;color:#999">正在导出 ARW…</p>';
  taskPend('导出 ARW…');pollTask();
  try{
    const r=await fetch('/api/export',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({confirmed:true})});
    const d=await r.json();
    if(!d.ok){mb.innerHTML='<p>'+esc(d.error)+'</p><div class="ma"><button class="btn btn-cancel" onclick="md.classList.remove(\'on\')">关闭</button></div>';return}
    let summary;
    if(d.count===0){
      summary=`<p>没有新增的 ARW：选中的 ${d.already_count||0} 个此前均已导出过。</p>`;
    }else{
      summary=`<p>已新增复制 <b>${d.count}</b> 个 ARW${d.already_count?`，另有 ${d.already_count} 个此前已导出（未重复复制）`:''}到:</p>`;
    }
    mb.innerHTML=`<h2 style="color:#27ae60">导出完成</h2>
      ${summary}
      <p style="font-size:12px;color:#888;word-break:break-all">${esc(d.dir)}</p>
      <div class="ma"><button class="btn refresh" onclick="md.classList.remove('on')">关闭</button></div>`
  }catch(e){mb.innerHTML='<p>导出失败: '+esc(e.message)+'</p><div class="ma"><button class="btn btn-cancel" onclick="md.classList.remove(\'on\')">关闭</button></div>'}
}

function openPreviewById(id){
  var p=null;
  for(var gi=0;gi<GROUPS.length;gi++)for(var pi=0;pi<GROUPS[gi].length;pi++){
    if(GROUPS[gi][pi].id===id){p=GROUPS[gi][pi];break}
  }
  if(!p)return;
  document.getElementById('side').classList.remove('closed');
  document.getElementById('mainArea').classList.add('side-open');
  document.getElementById('pvHint').style.display='none';
  var wrap=document.getElementById('pvWrap');wrap.style.display='block';
  var img=document.getElementById('pvImg');
  var bar=document.getElementById('pvBar');
  var barInner=document.getElementById('pvBarInner');
  if(bar)bar.style.display='block';
  if(barInner)barInner.style.width='5%';
  img.style.display='none';
  img.setAttribute('data-photo-id', p.id);
  document.getElementById('pvName').textContent='loading... '+p.name;

  PV.scale=1;PV.tx=0;PV.ty=0;PV.wrap=wrap;PV.img=img;PV.el=document.getElementById('pvArea');
  wrap.style.transform='translate(0,0) scale(1)';
  document.getElementById('pvZoom').textContent='';

  // 第一步：加载快速预览（250px 缓存，秒出并立即显示）
  dlog('PV start id='+p.id+' name='+p.name);
  var areaEl=document.getElementById('pvArea');
  var rect=areaEl.getBoundingClientRect();
  dlog('pvArea rect: w='+rect.width+' h='+rect.height);
  img.onload=function(){
    dlog('quick onload: nw='+img.naturalWidth+' nh='+img.naturalHeight);
    if(barInner)barInner.style.width='50%';
    document.getElementById('pvName').textContent=p.name;
    fitPreview();
    img.style.display='block';
    dlog('quick shown, scale='+PV.scale.toFixed(3));
    if(DEBUG_MODE) drawDebug();
    // 第二步：后台加载高清图（独立 Image 对象，不打断低清显示）
    if(barInner)barInner.style.width='70%';
    var fullImg=new Image();
    fullImg.onload=function(){
      dlog('fullImg loaded: nw='+fullImg.naturalWidth+' nh='+fullImg.naturalHeight);
      var r=areaEl.getBoundingClientRect();
      var panelW=r.width, panelH=r.height;
      var newW=fullImg.naturalWidth, newH=fullImg.naturalHeight;
      var oldW=img.naturalWidth||1, oldH=img.naturalHeight||1;
      // 保持低清图的视觉缩放比例：新缩放 = 旧缩放 × (旧宽/新高)
      var s=PV.scale*oldW/newW;
      // 屏幕中心点在低清图上的相对坐标（0..1）
      var relX=((panelW/2-PV.tx)/PV.scale)/oldW;
      var relY=((panelH/2-PV.ty)/PV.scale)/oldH;
      // 高清图上同一位置
      var cx=relX*newW, cy=relY*newH;
      // 新平移：让高清图的 (cx,cy) 落在屏幕中心
      var tx=panelW/2-cx*s, ty=panelH/2-cy*s;
      dlog('seamless: oldW='+oldW+' newW='+newW+' oldScale='+PV.scale.toFixed(3)+' newScale='+s.toFixed(3)+' tx='+tx.toFixed(0)+' ty='+ty.toFixed(0));
      // 替换 img.onload 为高清处理器，再设 src（浏览器缓存命中，秒切）
      img.onload=function(){
        dlog('full swapped in: nw='+img.naturalWidth);
        if(barInner)barInner.style.width='100%';
        setTimeout(function(){if(bar)bar.style.display='none';},400);
        PV.scale=s;PV.tx=tx;PV.ty=ty;
        applyPV();
        img.style.display='block';
        if(DEBUG_MODE) drawDebug();
      };
      img.src=fullImg.src;
    };
    fullImg.onerror=function(){dlog('!! fullImg onerror')};
    var fullSrc='/preview?id='+p.id+'&t='+Date.now();
    dlog('loading fullImg: '+fullSrc.substring(0,50));
    fullImg.src=fullSrc;
  };
  img.onerror=function(){
    dlog('!! quick onerror');
    document.getElementById('pvName').textContent='failed: '+p.name;
    img.style.display='none'
  };
  var quickSrc='/preview_quick?id='+p.id+'&t='+Date.now();
  dlog('setting img.src to quick: '+quickSrc.substring(0,50));
  img.src=quickSrc;
}

function fitPreview(){
  const wrap=PV.wrap,el=PV.el;if(!wrap||!el)return;
  const r=el.getBoundingClientRect();
  const iw=PV.img.naturalWidth||PV.img.width,ih=PV.img.naturalHeight||PV.img.height;
  if(!iw||!ih)return;
  const sx=r.width/iw,sy=r.height/ih;
  PV.scale=Math.min(sx,sy);PV.tx=0;PV.ty=0;
  applyPV();PV.img.style.display='block'
}

var DEBUG_MODE = false;
var LOG_MODE = false;
function toggleLog(){
  LOG_MODE = !LOG_MODE;
  var lp=document.getElementById('logPanel');
  lp.classList.toggle('on',LOG_MODE);
  const chk=document.getElementById('logChk');
  if(chk)chk.textContent = LOG_MODE ? '✓' : '';
}
function dlog(msg){
  var ts=new Date().toLocaleTimeString('en-US',{hour12:false})+'.'+String(Date.now()%1000).padStart(3,'0');
  var line='['+ts+'] '+msg;
  if(typeof console!=='undefined') console.log(line);
  if(LOG_MODE){
    var lp=document.getElementById('logPanel');
    if(lp){var d=document.createElement('div');d.className='le';d.textContent=line;lp.appendChild(d);lp.scrollTop=lp.scrollHeight}
  }
  // 同步落盘到服务端 pv_debug.log（fire-and-forget）
  try{fetch('/api/log?msg='+encodeURIComponent(msg))}catch(e){}
}
function toggleDebug(){
  DEBUG_MODE = !DEBUG_MODE;
  const chk=document.getElementById('debugChk');
  if(chk)chk.textContent = DEBUG_MODE ? '✓' : '';
  document.getElementById('pvCanvas').style.display = DEBUG_MODE ? 'block' : 'none';
  if(DEBUG_MODE && PV.img) drawDebug();
}
async function drawDebug(){
  var id = PV.img.getAttribute('data-photo-id');
  if(!id) return;
  try{
    var r = await fetch('/api/debug_photo?id=' + id);
    var d = await r.json();
    if(!d.ok) return;
    var canvas = document.getElementById('pvCanvas');
    canvas.width = d.w; canvas.height = d.h;
    var ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    // 人脸框
    for(var fi = 0; fi < d.faces.length; fi++){
      var pts = d.faces[fi];
      ctx.strokeStyle = '#00ff00'; ctx.lineWidth = 2;
      // 找脸的范围
      var minX = 1, maxX = 0, minY = 1, maxY = 0;
      for(var pi = 0; pi < pts.length; pi++){
        if(pts[pi].x < minX) minX = pts[pi].x;
        if(pts[pi].x > maxX) maxX = pts[pi].x;
        if(pts[pi].y < minY) minY = pts[pi].y;
        if(pts[pi].y > maxY) maxY = pts[pi].y;
      }
      ctx.strokeRect(minX * d.w, minY * d.h, (maxX-minX) * d.w, (maxY-minY) * d.h);
      ctx.fillStyle = '#00ff00'; ctx.font = '12px sans-serif';
      ctx.fillText('Face ' + (fi+1), minX * d.w, minY * d.h - 4);
    }
    // 人体骨架 (PoseLandmarker 连接)
    var connections = [[0,1],[1,2],[2,3],[3,7],[0,4],[4,5],[5,6],[6,8],[9,10],[11,12],[11,23],[12,24],[11,13],[13,15],[15,17],[17,19],[19,21],[15,21],[12,14],[14,16],[16,18],[18,20],[16,20],[23,24],[23,25],[25,27],[27,29],[29,31],[27,31],[24,26],[26,28],[28,30],[30,32],[28,32]];
    for(var pi = 0; pi < d.poses.length; pi++){
      var pts = d.poses[pi];
      for(var ci = 0; ci < connections.length; ci++){
        var p1 = pts[connections[ci][0]], p2 = pts[connections[ci][1]];
        if(!p1 || !p2) continue;
        ctx.strokeStyle = '#ff4444'; ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(p1.x * d.w, p1.y * d.h);
        ctx.lineTo(p2.x * d.w, p2.y * d.h);
        ctx.stroke();
      }
      // 画关键点
      for(var pi2 = 0; pi2 < pts.length; pi2++){
        ctx.fillStyle = '#ff0'; ctx.beginPath();
        ctx.arc(pts[pi2].x * d.w, pts[pi2].y * d.h, 3, 0, Math.PI*2);
        ctx.fill();
      }
    }
  }catch(e){}
}

function closePreview(){
  document.getElementById('side').classList.add('closed');
  document.getElementById('mainArea').classList.remove('side-open');
  document.getElementById('pvHint').style.display='flex';
  document.getElementById('pvWrap').style.display='none';
  if(PV.img)PV.img.src=''
}

function applyPV(){
  PV.wrap.style.transform=`translate(${PV.tx}px,${PV.ty}px) scale(${PV.scale})`;
  document.getElementById('pvZoom').textContent=Math.round(PV.scale*100)+'%'
}

document.addEventListener('DOMContentLoaded',function(){
  const el=document.getElementById('pvArea');
  el.addEventListener('wheel',function(e){
    if(!PV.wrap||PV.wrap.style.display==='none')return;
    e.preventDefault();
    const r=el.getBoundingClientRect();
    const mx=e.clientX-r.left,my=e.clientY-r.top;
    const step=e.deltaY>0?0.88:1/0.88;
    const ns=Math.min(20,Math.max(0.15,PV.scale*step));
    const ix=(mx-PV.tx)/PV.scale,iy=(my-PV.ty)/PV.scale;
    PV.tx=mx-ix*ns;PV.ty=my-iy*ns;PV.scale=ns;
    applyPV()
  },{passive:false});
  el.addEventListener('mousedown',function(e){
    if(!PV.wrap||PV.wrap.style.display==='none')return;
    PV.drag=true;PV.dsx=e.clientX;PV.dsy=e.clientY;PV.dtx=PV.tx;PV.dty=PV.ty;
    el.style.cursor='grabbing'
  })
});
document.addEventListener('mousemove',function(e){
  if(!PV.drag)return;
  PV.tx=PV.dtx+(e.clientX-PV.dsx);PV.ty=PV.dty+(e.clientY-PV.dsy);
  applyPV()
});
document.addEventListener('mouseup',function(){
  PV.drag=false;
  if(PV.el)PV.el.style.cursor='grab'
});

let DEL_OPTS={};

function updDelBtn(){
  try{
    const mode=document.getElementById('delMode').value;
    let types=[];
    if(document.getElementById('tJPG').checked)types.push('JPG');
    if(document.getElementById('tHIF').checked)types.push('HIF');
    if(document.getElementById('tRAW').checked)types.push('ARW');
    let counts={JPG:0,HIF:0,ARW:0}, total=0;
    for(let g of GROUPS)for(let p of g){
      const match=(mode==='unselected'&&!p.keep)||(mode==='selected'&&p.keep);
      if(!match)continue;
      if(types.includes('ARW')&&p.has_raw){counts.ARW++;total++}
      if(types.includes(p.fmt)){counts[p.fmt]++;total++}
    }
    const btn=document.getElementById('delBtn');
    btn.disabled=(total===0);
    btn.textContent=total>0?'删除 '+total+' 个':'删除 (0)';
    let arwCount=0;
    for(let g of GROUPS)for(let p of g){if(p.keep && p.has_raw)arwCount++}
    const expBtn=document.getElementById('exportBtn');
    expBtn.disabled=(arwCount===0);
    expBtn.textContent=arwCount>0?`导出ARW · ${arwCount}`:'导出ARW';
    const expMi=document.getElementById('exportMi');
    if(expMi)expMi.disabled=(arwCount===0);
    const expMiCnt=document.getElementById('exportMiCnt');
    if(expMiCnt)expMiCnt.textContent=arwCount>0?String(arwCount):'';
    let parts=[];
    if(counts.JPG)parts.push('JPG '+counts.JPG);
    if(counts.HIF)parts.push('HIF '+counts.HIF);
    if(counts.ARW)parts.push('ARW '+counts.ARW);
    document.getElementById('delPreview').textContent=parts.length?'将删除: '+parts.join(' + '):'点击照片标记后执行删除';
  }catch(e){
    document.getElementById('delPreview').textContent='错误: '+e.message;
  }
}

async function execDel(){
  try{
    DEL_OPTS.mode=document.getElementById('delMode').value;
    DEL_OPTS.types=[];
    if(document.getElementById('tJPG').checked)DEL_OPTS.types.push('JPG');
    if(document.getElementById('tHIF').checked)DEL_OPTS.types.push('HIF');
    if(document.getElementById('tRAW').checked)DEL_OPTS.types.push('ARW');
  const md=document.getElementById('md'),mb=document.getElementById('mb');
  md.classList.add('on');
  mb.innerHTML='<div class="spin"></div><p style="text-align:center;color:#999">计算中…</p>';
  const r=await fetch('/api/delete',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({confirmed:false,mode:DEL_OPTS.mode,types:DEL_OPTS.types})});
  const d=await r.json().catch(()=>({ok:false,error:'服务器返回异常'}));
  if(d.ok===false){mb.innerHTML='<p>'+esc(d.error||'删除失败')+'</p><div class="ma"><button class="btn btn-cancel" onclick="md.classList.remove(\'on\')">关闭</button></div>';return}
  if(!d.to_delete_count){mb.innerHTML='<p>没有需要删除的文件。</p><div class="ma"><button class="btn btn-cancel" onclick="md.classList.remove(\'on\')">关闭</button></div>';return}
  let fl=d.to_delete.map(f=>'<div>'+esc(f)+'</div>').join('');
  if(d.to_delete.length<d.to_delete_count)fl+=`<div style="color:#555">…还有${d.to_delete_count-d.to_delete.length}个文件</div>`;
  mb.innerHTML=`<h2 style="color:#e74c3c">即将删除 ${d.to_delete_count} 个文件</h2>
    <p>保留 ${d.kept_count} 张: ${esc(d.kept.join(', '))}</p>
    <div class="flist">${fl}</div>
    <p style="font-size:12px;color:#e74c3c">⚠ 此操作不可撤销！</p>
    <div class="ma">
      <button class="btn btn-cancel" onclick="md.classList.remove('on')">取消</button>
      <button class="btn del" onclick="execDelConfirm()">确认删除</button>
    </div>`
  }catch(e){
    document.getElementById('delPreview').textContent='执行错误: '+e.message;
    document.getElementById('md').classList.remove('on');
  }
}

async function execDelConfirm(){
  const mb=document.getElementById('mb');
  mb.innerHTML='<div class="spin"></div><p style="text-align:center;color:#999">正在删除…</p>';
  taskPend('删除文件…');pollTask();
  const r=await fetch('/api/delete',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({confirmed:true,mode:DEL_OPTS.mode,types:DEL_OPTS.types})});
  const d=await r.json().catch(()=>({ok:false,error:'服务器返回异常'}));
  if(d.ok===false){mb.innerHTML='<h2 style="color:#e74c3c">删除失败</h2><p>'+esc(d.error||'未知错误')+'</p><div class="ma"><button class="btn btn-cancel" onclick="md.classList.remove(\'on\')">关闭</button></div>';return}
  mb.innerHTML=`<h2 style="color:#27ae60">完成</h2>
    <p>删除了 ${d.deleted} 个文件${d.errors?`，${d.errors}个失败`:''}</p>
    <div class="ma"><button class="btn refresh" onclick="location.reload()">刷新页面</button></div>`;
  document.getElementById('delBtn').disabled=true
}

function esc(s){const d=document.createElement('div');d.appendChild(document.createTextNode(s));return d.innerHTML}

async function hotReload(e){
  var btn=document.getElementById('reloadBtn');
  var shift=e&&e.shiftKey;
  btn.disabled=true;btn.textContent=shift?'🔄 重启中…':'🔄 重载中…';
  try{
    var r=await fetch('/api/reload'+(shift?'?restart=1':''));
    var d=await r.json();
    if(d.ok){
      if(d.restarting){
        btn.textContent='🔄 重启中…等待服务恢复';
        // 轮询等待服务恢复
        var tries=0;
        var iv=setInterval(function(){
          tries++;
          fetch('/api/status').then(function(r){return r.json()}).then(function(s){
            clearInterval(iv);btn.textContent='🔄 已重启!';btn.disabled=false;
            setTimeout(function(){location.reload()},300)
          }).catch(function(){
            if(tries>30){clearInterval(iv);btn.textContent='🔄 超时';btn.disabled=false}
          })
        },1000)
      }else{
        btn.textContent='🔄 已更新!';
        setTimeout(function(){location.reload()},300)
      }
    }else{
      btn.textContent='🔄 失败';btn.disabled=false;
      alert('热更新失败: '+(d.error||'未知错误'))
    }
  }catch(ex){
    btn.textContent='🔄 失败';btn.disabled=false;
    alert('热更新请求失败: '+ex.message)
  }
}

// ── 菜单栏交互 ──────────────────────────
function toggleMenu(titleEl){
  const menu=titleEl.closest('.menu');
  const wasOpen=menu.classList.contains('open');
  closeMenus();
  if(!wasOpen)menu.classList.add('open');
}
function closeMenus(){document.querySelectorAll('.menu.open').forEach(m=>m.classList.remove('open'))}
document.addEventListener('click',function(e){
  const menu=e.target.closest('.menu');
  if(menu && e.target.closest('.mi')){
    // 带 data-keep-open 的菜单项（如缩略图模式切换）点击后保持菜单展开
    if(!e.target.closest('[data-keep-open]')) menu.classList.remove('open');
  }else if(!menu){
    closeMenus();                    // 点击菜单外收起
  }
});
document.addEventListener('keydown',function(e){
  if((e.ctrlKey||e.metaKey)&&(e.key==='o'||e.key==='O')){e.preventDefault();focusDir()}
  if(e.key==='Escape')closeMenus();
});
function focusDir(){
  const inp=document.getElementById('dirInput');
  if(inp){inp.focus();inp.select()}
}
function aboutInfo(){
  const md=document.getElementById('md'),mb=document.getElementById('mb');
  md.classList.add('on');
  mb.innerHTML=`<h2>📷 连拍挑选</h2>
    <p style="font-size:13px">轻量级连拍照片挑选工具。</p>
    <p style="font-size:12px;color:#888">· 左键照片切换保留（绿框）<br>· 右键照片打开大图预览<br>· 顶部菜单栏分类管理 评分/筛选/标注 等设置<br>· 工具栏切换删除范围，执行删除 / 导出 ARW</p>
    <div class="ma"><button class="btn btn-cancel" onclick="md.classList.remove('on')">关闭</button></div>`
}

load()
