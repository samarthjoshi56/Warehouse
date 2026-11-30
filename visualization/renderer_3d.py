"""Three.js playback view for recorded warehouse episodes."""
from __future__ import annotations

import json
from typing import Any, Mapping


def render_recording_html(recording: Mapping[str, Any]) -> str:
    """Build a browser playback view from a recorder document.

    Three.js and OrbitControls load from jsDelivr at runtime. The Python
    simulator remains authoritative; this document only reads recorded data.
    """
    snapshots = recording.get("snapshots", [])
    events = recording.get("events", [])
    if not snapshots:
        raise ValueError("recording must contain at least one snapshot")

    payload = json.dumps(
        {"snapshots": snapshots, "events": events},
        separators=(",", ":"),
        ensure_ascii=True,
    ).replace("</", "<\\/")
    return _HTML.replace("__RECORDING_DATA__", payload)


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
</style>
</head>
<body>
<div class="shell">
  <div class="toolbar">
    <button id="play">Play</button>
    <button id="back">Step −</button>
    <button id="forward">Step +</button>
    <input id="frame" type="range" min="0" max="0" value="0">
    <select id="speed" aria-label="Playback speed"><option value="1000">0.5×</option><option value="500" selected>1×</option><option value="200">2.5×</option><option value="100">5×</option></select>
    <span id="counter">Frame 0 / 0</span>
  </div>
  <div id="scene" aria-label="Interactive 3D warehouse scene"></div>
  <div class="footer"><span id="time">Simulation time: 0</span><span id="event">Initial state</span><span class="legend">Drag to orbit · Scroll to zoom · Priority is shown by item colour</span></div>
</div>
<script type="module">
import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js';
import { OrbitControls } from 'https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/controls/OrbitControls.js';

const recording = __RECORDING_DATA__;
const snapshots = recording.snapshots;
const events = recording.events || [];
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
  const rack = new THREE.Mesh(new THREE.BoxGeometry(1.25,0.12,1.15), new THREE.MeshStandardMaterial({color:0x64748b, metalness:0.25, roughness:0.7}));
  rack.position.set(x,0.06,z); rack.castShadow=true; rack.receiveShadow=true;
  staticGroup.add(rack);
  const label = textSprite('Stack '+index);
  label.position.set(x,0.36,z+0.78);
  staticGroup.add(label);
}
function priorityColor(priority) {
  const colors = [0x60a5fa,0x34d399,0xfbbf24,0xfb923c,0xf87171];
  return colors[Math.max(1,Math.min(5,Number(priority)||1))-1];
}
function drawFrame(index) {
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
      const mesh = new THREE.Mesh(
        new THREE.BoxGeometry(1.08,0.58,0.92),
        new THREE.MeshStandardMaterial({color:priorityColor(item.priority), roughness:0.62})
      );
      mesh.position.set(x,0.38+level*0.62,z);
      mesh.castShadow=true; mesh.receiveShadow=true;
      dynamicGroup.add(mesh);
      const label = textSprite(item.id);
      label.position.set(x,0.38+level*0.62,z+0.48);
      dynamicGroup.add(label);
    });
  });
  const temp = state.temp_storage || [];
  const tempX = (columns/2+1.1)*2.2;
  temp.forEach((item,level) => {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(1.08,0.58,0.92),new THREE.MeshStandardMaterial({color:0xc084fc}));
    mesh.position.set(tempX,0.38+level*0.62,0);
    mesh.castShadow=true; dynamicGroup.add(mesh);
    const label=textSprite(item.id);
    label.position.set(tempX,0.38+level*0.62,0.48);
    dynamicGroup.add(label);
  });
  const incoming = state.incoming_item;
  if (incoming) {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(1.08,0.58,0.92),new THREE.MeshStandardMaterial({color:0x94a3b8,emissive:0x1e293b,emissiveIntensity:0.08}));
    mesh.position.set(0,0.38,-(rows/2+1.1)*2.2);
    dynamicGroup.add(mesh);
    const label=textSprite('In: '+incoming.id);
    label.position.set(0,0.95,-(rows/2+1.1)*2.2);
    dynamicGroup.add(label);
  }
  timeLabel.textContent = 'Simulation time: '+(state.sim_time ?? 0);
  counter.textContent = 'Frame '+currentFrame+' / '+(snapshots.length-1);
  const event = events[currentFrame-1];
  eventLabel.textContent = event ? (event.event_type+' · '+event.item_id+' · '+event.source+' → '+event.destination) : 'Initial state';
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
  if (timer) clearInterval(timer);
  timer=null;
}
function start() {
  if (playing) return;
  if (currentFrame >= snapshots.length-1) drawFrame(0);
  playing=true; playButton.textContent='Pause';
  timer=setInterval(() => {
    if (currentFrame >= snapshots.length-1) { stop(); return; }
    drawFrame(currentFrame+1);
  },Number(speed.value));
}
const initialStacks = snapshots[0].stacks || [];
const initialColumns = Math.max(1,Math.ceil(Math.sqrt(initialStacks.length)));
const initialRows = Math.ceil(initialStacks.length/initialColumns);
initialStacks.forEach((stack,i) => {
  const x=(i%initialColumns-(initialColumns-1)/2)*2.2;
  const z=(Math.floor(i/initialColumns)-(initialRows-1)/2)*2.2;
  addRack(x,z,i,0);
});
const tempRackX=(initialColumns/2+1.1)*2.2;
addRack(tempRackX,0,'Temp',0);
slider.max=String(snapshots.length-1);
slider.addEventListener('input',()=>{stop();drawFrame(Number(slider.value));});
playButton.addEventListener('click',()=>playing?stop():start());
document.getElementById('back').addEventListener('click',()=>{stop();drawFrame(currentFrame-1);});
document.getElementById('forward').addEventListener('click',()=>{stop();drawFrame(currentFrame+1);});
speed.addEventListener('change',()=>{if(playing){stop();start();}});
window.addEventListener('resize',resize);
resize(); drawFrame(0); animate();
</script>
</body>
</html>
"""
