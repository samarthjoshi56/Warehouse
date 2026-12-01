"""Three.js playback view for recorded warehouse episodes."""
from __future__ import annotations

import json
from typing import Any, Mapping


def render_recording_html(recording: Mapping[str, Any], *, start_at_latest: bool = False) -> str:
    """Build a standalone browser playback view from a recorder document.

    Three.js and OrbitControls load from jsDelivr at runtime. The Python
    simulator remains authoritative; this document only reads recorded data.
    """
    snapshots = recording.get("snapshots", [])
    events = recording.get("events", [])
    if not snapshots:
        raise ValueError("recording must contain at least one snapshot")
    if len(snapshots) != len(events) + 1:
        raise ValueError("recording must contain one initial snapshot and one snapshot per event")

    payload = json.dumps(
        {"snapshots": snapshots, "events": events},
        separators=(",", ":"),
        ensure_ascii=True,
    ).replace("</", "<\\/")
    html = _HTML.replace("__RECORDING_DATA__", payload)
    initial_frame = "snapshots.length-1" if start_at_latest else "0"
    return html.replace("drawFrame(0); animate();", "drawFrame(" + initial_frame + "); animate();")


def render_viewer_shell(_value: Any = None) -> str:
    """Return a stable viewer document that accepts recording updates by message.

    Gradio HTML server functions pass the component value as their first argument.
    The shell does not need that value because the browser sends recordings later.
    """
    initial = {
        "snapshots": [{
            "sim_time": 0, "stacks": [], "temp_storage": [],
            "incoming_item": None, "retrieval_queue": [],
        }],
        "events": [],
    }
    return render_recording_html(initial)


_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
  * { box-sizing: border-box; }
  body { margin: 0; color: #172033; font: 14px system-ui, sans-serif; background: #f3f6fa; }
  .shell { padding: 12px; }
  .toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; padding: 10px 12px; background: white; border: 1px solid #d9e1ec; border-radius: 10px 10px 0 0; }
  button, select { border: 1px solid #cbd5e1; border-radius: 6px; background: #fff; padding: 7px 11px; color: #172033; cursor: pointer; }
  input[type=range] { flex: 1; min-width: 120px; }
  #scene { height: 480px; background: linear-gradient(#eaf1f8,#dce6f1); border: 1px solid #d9e1ec; border-top: 0; overflow: hidden; }
  #scene canvas { display: block; width: 100%; height: 100%; }
  .footer { display: flex; flex-wrap: wrap; gap: 12px; padding: 9px 12px; background: white; border: 1px solid #d9e1ec; border-top: 0; border-radius: 0 0 10px 10px; }
  #event { color: #475569; }
  .legend { margin-left: auto; color: #475569; }
  #workspace { display:grid; grid-template-columns:minmax(0,1fr) 260px; gap:10px; }
  #scene,#view2d { height:480px; min-width:0; background:#eaf1f8; border:1px solid #d9e1ec; overflow:hidden; }
  #view2d { display:none; overflow:auto; padding:12px; background:#f8fafc; }
  #sidepanel { background:white; border:1px solid #d9e1ec; padding:12px; overflow:auto; max-height:480px; }
  #sidepanel h3 { margin:4px 0 8px; font-size:14px; }
  #selected { min-height:92px; color:#475569; font-size:12px; white-space:pre-wrap; }
  #queue { padding-left:18px; font-size:12px; }
  .capacity { font-size:11px; color:#475569; margin:4px 0 10px; }
  .toolbar select { max-width:130px; }
  @media(max-width:760px) { #workspace { grid-template-columns:1fr; } #sidepanel { max-height:240px; } #scene,#view2d { height:400px; } }
</style>
</head>
<body>
<div class="shell">
  <div class="toolbar">
    <button id="play">Play</button>
    <button id="back">Step −</button>
    <button id="forward">Step +</button>
    <button id="resetCamera" title="Reset camera view">Reset camera</button>
    <input id="frame" type="range" min="0" max="0" value="0">
    <select id="speed" aria-label="Playback speed"><option value="1000">0.5×</option><option value="500" selected>1×</option><option value="200">2.5×</option><option value="100">5×</option></select>
    <span id="counter">Frame 0 / 0</span>
    <label>View <select id="viewMode" aria-label="Warehouse view"><option value="3d">3D</option><option value="2d">2D</option></select></label>
  </div>
  <div id="workspace">
    <div>
      <div id="scene" aria-label="Interactive 3D warehouse scene"></div>
      <div id="view2d" aria-label="2D warehouse view"></div>
    </div>
    <aside id="sidepanel">
      <h3>Selected item</h3><div id="selected">Select an item in the warehouse to inspect it.</div>
      <h3>Warehouse capacity</h3><div id="capacity" class="capacity"></div>
      <h3>Retrieval queue</h3><ol id="queue"></ol>
      <h3>Episode metrics</h3><div id="metrics" class="capacity"></div>
    </aside>
  </div>
  <div class="footer"><span id="time">Simulation time: 0</span><span id="event">Initial state</span><span class="legend">Drag to orbit · Scroll to zoom · Priority is shown by item colour</span></div>
</div>
<script type="importmap">
{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js"}}
</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/controls/OrbitControls.js';

let recording = __RECORDING_DATA__;
let snapshots = recording.snapshots;
let events = recording.events || [];
const root = document.getElementById('scene');
const slider = document.getElementById('frame');
const playButton = document.getElementById('play');
const speed = document.getElementById('speed');
const counter = document.getElementById('counter');
const timeLabel = document.getElementById('time');
const eventLabel = document.getElementById('event');

const scene = new THREE.Scene();
scene.background = new THREE.Color(0xeaf1f8);
const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 1000);
camera.position.set(11, 10, 15);
const renderer = new THREE.WebGLRenderer({antialias:true});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.shadowMap.enabled = true;
root.appendChild(renderer.domElement);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 1, 0);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x718096, 2.0));
const keyLight = new THREE.DirectionalLight(0xffffff, 2.0);
keyLight.position.set(8, 14, 10);
keyLight.castShadow = true;
scene.add(keyLight);

const floor = new THREE.Mesh(new THREE.PlaneGeometry(100,100), new THREE.MeshStandardMaterial({color:0xe2e8f0, roughness:0.9}));
floor.rotation.x = -Math.PI/2;
floor.position.y = -0.08;
floor.receiveShadow = true;
scene.add(floor);

const staticGroup = new THREE.Group();
const dynamicGroup = new THREE.Group();
scene.add(staticGroup, dynamicGroup);
let playing = false;
let timer = null;
let currentFrame = 0;

function textSprite(text, color='#172033') {
  const canvas = document.createElement('canvas');
  canvas.width = 512; canvas.height = 128;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0,0,512,128);
  ctx.fillStyle = color;
  ctx.font = 'bold 46px Arial';
  ctx.textAlign = 'center';
  ctx.fillText(String(text).slice(0,18),256,82);
  const texture = new THREE.CanvasTexture(canvas);
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({map:texture, transparent:true}));
  sprite.scale.set(1.5,0.38,1);
  return sprite;
}
function clearGroup(group) {
  while (group.children.length) {
    const child = group.children[0];
    group.remove(child);
    child.traverse?.(node => {
      node.geometry?.dispose?.();
      if (Array.isArray(node.material)) node.material.forEach(m=>{m.map?.dispose?.();m.dispose?.();});
      else {node.material?.map?.dispose?.();node.material?.dispose?.();}
    });
  }
}
function addRack(x,z,index,groupId) {
  const frameMaterial = new THREE.MeshStandardMaterial({color:0x475569, metalness:0.35, roughness:0.62});
  const shelfMaterial = new THREE.MeshStandardMaterial({color:0x94a3b8, metalness:0.18, roughness:0.72});
  const postGeometry = new THREE.BoxGeometry(0.09,3.55,0.09);
  const postY = 1.76;
  for (const dx of [-0.66,0.66]) {
    for (const dz of [-0.60,0.60]) {
      const post = new THREE.Mesh(postGeometry,frameMaterial);
      post.position.set(x+dx,postY,z+dz);
      post.castShadow=true;
      staticGroup.add(post);
    }
  }
  for (let level=0; level<5; level++) {
    const y=0.12+level*0.66;
    const shelf = new THREE.Mesh(new THREE.BoxGeometry(1.34,0.08,1.22),shelfMaterial);
    shelf.position.set(x,y,z);
    shelf.castShadow=true;
    shelf.receiveShadow=true;
    staticGroup.add(shelf);
    for (const dz of [-0.62,0.62]) {
      const beam = new THREE.Mesh(new THREE.BoxGeometry(1.36,0.09,0.08),frameMaterial);
      beam.position.set(x,y+0.08,z+dz);
      staticGroup.add(beam);
    }
  }
  const braceGeometry = new THREE.BoxGeometry(0.055,2.8,0.055);
  const braceA = new THREE.Mesh(braceGeometry,frameMaterial);
  braceA.position.set(x-0.66,1.72,z);
  braceA.rotation.z=0.35;
  staticGroup.add(braceA);
  const braceB = new THREE.Mesh(braceGeometry,frameMaterial);
  braceB.position.set(x+0.66,1.72,z);
  braceB.rotation.z=-0.35;
  staticGroup.add(braceB);
  const label = textSprite(String(index)==='Temp'?'Temporary':'Stack '+index);
  label.position.set(x,3.95,z+0.78);
  staticGroup.add(label);
}
function priorityColor(priority) {
  const colors = [0x60a5fa,0x34d399,0xfbbf24,0xfb923c,0xf87171];
  return colors[Math.max(1,Math.min(5,Number(priority)||1))-1];
}
let transitionToken = 0;
function itemPosition(state, itemId) {
  const stacks = state.stacks || [];
  const columns = Math.max(1,Math.ceil(Math.sqrt(stacks.length)));
  const rows = Math.ceil(stacks.length/columns);
  for (let stackIndex=0; stackIndex<stacks.length; stackIndex++) {
    const level = stacks[stackIndex].findIndex(item => String(item.id) === String(itemId));
    if (level >= 0) {
      return new THREE.Vector3(
        (stackIndex%columns-(columns-1)/2)*2.2,
        0.38+level*0.62,
        (Math.floor(stackIndex/columns)-(rows-1)/2)*2.2
      );
    }
  }
  const temp = state.temp_storage || [];
  const tempLevel = temp.findIndex(item => String(item.id) === String(itemId));
  if (tempLevel >= 0) {
    return new THREE.Vector3((columns/2+1.1)*2.2,0.38+tempLevel*0.62,0);
  }
  if (state.incoming_item && String(state.incoming_item.id) === String(itemId)) {
    return new THREE.Vector3(0,0.38,-(rows/2+1.1)*2.2);
  }
  return null;
}
function drawFrame(index, skipItemId=null, preserveTransition=false) {
  if (!preserveTransition) transitionToken++;
  currentFrame = Math.max(0,Math.min(snapshots.length-1,index));
  slider.value = String(currentFrame);
  const state = snapshots[currentFrame];
  clearGroup(dynamicGroup);
  const stacks = state.stacks || [];
  const count = stacks.length;
  const columns = Math.max(1,Math.ceil(Math.sqrt(count)));
  const rows = Math.ceil(count/columns);
  stacks.forEach((items,i) => {
    const x = (i%columns - (columns-1)/2)*2.2;
    const z = (Math.floor(i/columns) - (rows-1)/2)*2.2;
    items.forEach((item,level) => {
      if (skipItemId !== null && String(item.id) === String(skipItemId)) return;
      const mesh = new THREE.Mesh(
        new THREE.BoxGeometry(1.08,0.58,0.92),
        new THREE.MeshStandardMaterial({color:priorityColor(item.priority), roughness:0.62})
      );
      mesh.position.set(x,0.38+level*0.62,z);
      mesh.castShadow=true; mesh.receiveShadow=true;
      mesh.userData = {item, location:'Stack '+i, level, itemId:String(item.id)};
      dynamicGroup.add(mesh);
      const label = textSprite(item.id);
      label.position.set(x,0.38+level*0.62,z+0.48);
      dynamicGroup.add(label);
    });
  });
  const temp = state.temp_storage || [];
  const tempX = (columns/2+1.1)*2.2;
  temp.forEach((item,level) => {
    if (skipItemId !== null && String(item.id) === String(skipItemId)) return;
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(1.08,0.58,0.92),new THREE.MeshStandardMaterial({color:0xc084fc}));
    mesh.position.set(tempX,0.38+level*0.62,0);
    mesh.userData = {item, location:'Temporary storage', level, itemId:String(item.id)};
    mesh.castShadow=true; dynamicGroup.add(mesh);
    const label=textSprite(item.id);
    label.position.set(tempX,0.38+level*0.62,0.48);
    dynamicGroup.add(label);
  });
  const incoming = state.incoming_item;
  if (incoming && !(skipItemId !== null && String(incoming.id) === String(skipItemId))) {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(1.08,0.58,0.92),new THREE.MeshStandardMaterial({color:0x94a3b8,emissive:0x1e293b,emissiveIntensity:0.08}));
    mesh.position.set(0,0.38,-(rows/2+1.1)*2.2);
    mesh.userData = {item:incoming, location:'Incoming', level:0, itemId:String(incoming.id)};
    dynamicGroup.add(mesh);
    const label=textSprite('In: '+incoming.id);
    label.position.set(0,0.95,-(rows/2+1.1)*2.2);
    dynamicGroup.add(label);
  }
  timeLabel.textContent = 'Simulation time: '+(state.sim_time ?? 0);
  const stackCapacity = Number(state.stack_capacity || 5);
  const tempCapacity = Number(state.temp_capacity || 0);
  const occupied = stacks.reduce((sum, stack) => sum + stack.length, 0);
  document.getElementById('capacity').textContent =
    stacks.map((stack, i) => 'Stack '+i+': '+stack.length+'/'+stackCapacity).join(' · ') +
    ' | Temporary: '+temp.length+'/'+tempCapacity+' | Total: '+occupied;
  const queue = document.getElementById('queue');
  queue.replaceChildren();
  (state.retrieval_queue || []).forEach(entry => {
    const li = document.createElement('li');
    li.textContent = entry.item_id+' · due '+entry.due_time+' · priority '+entry.priority;
    queue.appendChild(li);
  });
  const metrics = state.metrics || {};
  document.getElementById('metrics').textContent =
    Object.entries(metrics).map(([key,value]) => key+': '+value).join(' | ') || 'No metrics recorded';
  counter.textContent = 'Frame '+currentFrame+' / '+(snapshots.length-1);
  const event = events[currentFrame-1];
  eventLabel.textContent = event ? (event.event_type+' · '+event.item_id+' · '+event.source+' → '+event.destination) : 'Initial state';
  if (document.getElementById('viewMode').value === '2d') render2D(state);
  document.getElementById('selected').textContent = 'Select an item in the warehouse to inspect it.';
}
function animateTransition(index, durationMs) {
  const event = events[index-1];
  if (!event) { drawFrame(index); return; }
  const before = snapshots[index-1];
  const after = snapshots[index];
  const from = itemPosition(before,event.item_id) || new THREE.Vector3(0,0.38,-4);
  const to = itemPosition(after,event.item_id) || new THREE.Vector3(0,0.38,5);
  const item = event.item || {id:event.item_id,priority:1};
  const token = ++transitionToken;
  drawFrame(index, event.item_id, true);
  const moving = new THREE.Mesh(
    new THREE.BoxGeometry(1.08,0.58,0.92),
    new THREE.MeshStandardMaterial({color:priorityColor(item.priority),roughness:0.62})
  );
  moving.position.copy(from);
  moving.castShadow=true;
  dynamicGroup.add(moving);
  const label=textSprite(event.item_id);
  label.position.set(from.x,from.y,from.z+0.48);
  dynamicGroup.add(label);
  const started=performance.now();
  function tick(now) {
    if (token !== transitionToken) return;
    const progress=Math.min(1,(now-started)/Math.max(1,durationMs));
    const eased=progress*progress*(3-2*progress);
    moving.position.lerpVectors(from,to,eased);
    label.position.set(moving.position.x,moving.position.y,moving.position.z+0.48);
    if (progress < 1) requestAnimationFrame(tick);
    else drawFrame(index);
  }
  requestAnimationFrame(tick);
}
function resize() {
  const width=root.clientWidth, height=root.clientHeight;
  camera.aspect=width/height;
  camera.updateProjectionMatrix();
  renderer.setSize(width,height,false);
}
function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene,camera);
}
function stop() {
  playing=false; playButton.textContent='Play';
  transitionToken++;
  if (timer) clearInterval(timer);
  timer=null;
  drawFrame(currentFrame);
}
function start() {
  if (playing) return;
  if (currentFrame >= snapshots.length-1) drawFrame(0);
  playing=true; playButton.textContent='Pause';
  timer=setInterval(() => {
    if (currentFrame >= snapshots.length-1) { stop(); return; }
    const nextFrame=currentFrame+1;
    animateTransition(nextFrame,Number(speed.value)*0.72);
  },Number(speed.value));
}
function fitCameraToLayout(stackCount) {
  const columns = Math.max(1,Math.ceil(Math.sqrt(stackCount)));
  const rows = Math.ceil(stackCount/columns);
  const tempX = (columns/2+1.1)*2.2;
  const centerX = tempX/2;
  const span = Math.max(columns*2.2+3,rows*2.2,10);
  const distance = span*1.35;
  controls.target.set(centerX,1.25,0);
  camera.position.set(centerX+distance*0.58,1.25+distance*0.55,distance*0.85);
  controls.update();
}
function buildRackLayout(state) {
  clearGroup(staticGroup);
  const stacks = state.stacks || [];
  root.dataset.rackCount = String(stacks.length + 1);
  root.dataset.rackStructure = 'shelved-frame';
  const columns = Math.max(1,Math.ceil(Math.sqrt(stacks.length)));
  const rows = Math.ceil(stacks.length/columns);
  stacks.forEach((stack,i) => {
    const x=(i%columns-(columns-1)/2)*2.2;
    const z=(Math.floor(i/columns)-(rows-1)/2)*2.2;
    addRack(x,z,i,0);
  });
  const tempRackX=(columns/2+1.1)*2.2;
  addRack(tempRackX,0,'Temp',0);
  fitCameraToLayout(stacks.length);
}
buildRackLayout(snapshots[0]);
slider.max=String(snapshots.length-1);
slider.addEventListener('input',()=>{stop();drawFrame(Number(slider.value));});
playButton.addEventListener('click',()=>playing?stop():start());
document.getElementById('back').addEventListener('click',()=>{stop();drawFrame(currentFrame-1);});
document.getElementById('forward').addEventListener('click',()=>{stop();drawFrame(currentFrame+1);});
document.getElementById('resetCamera').addEventListener('click',()=>fitCameraToLayout(snapshots[0].stacks?.length || 0));
speed.addEventListener('change',()=>{if(playing){stop();start();}});
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
renderer.domElement.addEventListener('click', event => {
  const bounds = renderer.domElement.getBoundingClientRect();
  pointer.x = ((event.clientX-bounds.left)/bounds.width)*2-1;
  pointer.y = -((event.clientY-bounds.top)/bounds.height)*2+1;
  raycaster.setFromCamera(pointer,camera);
  const hit = raycaster.intersectObjects(dynamicGroup.children,true).find(x => {
    let node=x.object;
    while(node && !node.userData.item) node=node.parent;
    return Boolean(node && node.userData.item);
  });
  if (!hit) { document.getElementById('selected').textContent='No item selected.'; return; }
  let selectedNode=hit.object;
  while(selectedNode && !selectedNode.userData.item) selectedNode=selectedNode.parent;
  const data = selectedNode.userData;
  showItemDetails(data.item, data.location, data.level);
});
function showItemDetails(item, location, level) {
  const panel = document.getElementById('selected');
  panel.textContent = [
    'ID: '+(item.id ?? 'unknown'),
    'Location: '+location,
    'Level: '+(level+1),
    'Priority: '+(item.priority ?? 'unknown'),
    'Expected retrieval: '+(item.expected_retrieval_time ?? 'hidden'),
    'Status: '+(item.status ?? 'stored'),
    'Compatible groups: '+(item.compatible_groups ?? 'not recorded')
  ].join('\n');
}
function render2D(state) {
  const target=document.getElementById('view2d');
  target.replaceChildren();
  const heading=document.createElement('h3');
  heading.textContent='Warehouse at time '+(state.sim_time ?? 0);
  target.appendChild(heading);
  const grid=document.createElement('div');
  grid.style.cssText='display:grid;grid-template-columns:repeat(auto-fit,minmax(110px,1fr));gap:8px;';
  (state.stacks || []).forEach((stack,index)=>{
    const card=document.createElement('section');
    card.style.cssText='border:1px solid #94a3b8;border-radius:6px;padding:8px;background:white;min-height:90px;';
    const title=document.createElement('strong');
    title.textContent='Stack '+index+' ('+stack.length+'/'+(state.stack_capacity || 5)+')';
    card.appendChild(title);
    stack.slice().reverse().forEach(item=>{
      const row=document.createElement('button');
      row.type='button';
      row.style.cssText='display:block;width:100%;margin-top:5px;padding:5px;background:#dbeafe;border:1px solid #bfdbfe;border-radius:4px;font-size:12px;text-align:left;';
      row.textContent=item.id+' · P'+item.priority;
      row.addEventListener('click',()=>showItemDetails(item,'Stack '+index,stack.indexOf(item)));
      card.appendChild(row);
    });
    grid.appendChild(card);
  });
  const temp=document.createElement('section');
  temp.style.cssText='border:1px solid #b45309;border-radius:6px;padding:8px;background:#fffbeb;';
  const tempTitle=document.createElement('strong');
  tempTitle.textContent='Temporary storage ('+(state.temp_storage || []).length+'/'+(state.temp_capacity || 0)+')';
  temp.appendChild(tempTitle);
  (state.temp_storage || []).forEach(item=>{
    const row=document.createElement('button');
    row.type='button';
    row.style.cssText='display:block;width:100%;margin-top:5px;padding:5px;background:#fef3c7;border:1px solid #fde68a;border-radius:4px;font-size:12px;text-align:left;';
    row.textContent=item.id+' · P'+item.priority;
    row.addEventListener('click',()=>showItemDetails(item,'Temporary storage',0));
    temp.appendChild(row);
  });
  grid.appendChild(temp);
  target.appendChild(grid);
}
document.getElementById('viewMode').addEventListener('change',event=>{
  const twoD=event.target.value==='2d';
  document.getElementById('scene').style.display=twoD?'none':'block';
  document.getElementById('view2d').style.display=twoD?'block':'none';
  if(twoD) render2D(snapshots[currentFrame]);
  else resize();
});
window.addEventListener('message', event => {
  if (event.source !== parent && event.source !== window) return;
  const message = event.data;
  if (!message || message.type !== 'warehouse-recording' || !message.recording) return;
  const next = message.recording;
  if (!Array.isArray(next.snapshots) || !next.snapshots.length) return;
  if (!Array.isArray(next.events) || next.snapshots.length !== next.events.length + 1) return;
  const previousLength = snapshots.length;
  const previousStackCount = snapshots[0]?.stacks?.length ?? 0;
  const nextStackCount = next.snapshots[0]?.stacks?.length ?? 0;
  const isSingleLiveStep = next.snapshots.length === previousLength + 1;
  recording = next;
  snapshots = next.snapshots;
  events = next.events;
  slider.max = String(snapshots.length - 1);
  if (nextStackCount !== previousStackCount) buildRackLayout(snapshots[0]);
  stop();
  if (isSingleLiveStep && currentFrame === previousLength - 1) {
    animateTransition(snapshots.length - 1, 180);
  } else {
    drawFrame(snapshots.length - 1);
  }
});
window.warehouseViewer = {
  getCurrentFrame: () => currentFrame,
  itemScreenPosition: itemId => {
    const mesh = dynamicGroup.children.find(node =>
      node.userData?.item && String(node.userData.item.id) === String(itemId)
    );
    if (!mesh) return null;
    camera.updateMatrixWorld();
    const point = mesh.position.clone().project(camera);
    return {
      x: (point.x + 1) * root.clientWidth / 2,
      y: (1 - point.y) * root.clientHeight / 2
    };
  }
};
window.addEventListener('resize',resize);
resize(); drawFrame(0); animate();
</script>
</body>
</html>
"""
