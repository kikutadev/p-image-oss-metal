"use strict";

const $ = (selector) => document.querySelector(selector);
const state = {
  entries: [],
  byId: new Map(),
  selected: null,
  draft: { operation: "generate", input: null, refs: [] },
  job: { state: "idle", message: "" },
  submitting: false,
  submissionVersion: 0,
  importing: false,
  refreshing: null,
  signature: "",
  jobError: "",
  modelList: [],
  modelBusy: false,
  modelSignature: "",
  modelError: "",
  engine: "metal",
  modelSetup: true,
  latentRefine:false,
  benchmarkData:null,
};
const operationLabels = {
  generate: ["Create", "Generate"],
  edit: ["Edit image", "Edit"],
  refine: ["Upscale / Refine", "Refine"],
};
const findImage = (id) => state.byId.get(id);
const label = (entry) => entry.metadata?.prompt || entry.name;
const notify = (message) => {
  $("#notice").textContent = message;
};

async function api(url, options = {}) {
  if (window.PImagePreview) return window.PImagePreview(url, options);
  const response = await fetch(url, {
    ...options,
    headers: { "X-P-Image-Local": "1", ...(options.headers || {}) },
  });
  const data = await response.json();
  if (!response.ok) throw Error(data.error || response.statusText);
  return data;
}

function image(entry, detail = false) {
  const node = document.createElement("img");
  node.src = entry.url;
  node.alt = label(entry);
  node.loading = detail ? "eager" : "lazy";
  return node;
}

function tile(entry) {
  const button = document.createElement("button");
  button.className = "tile";
  button.dataset.id = entry.id;
  button.setAttribute("aria-label", label(entry));
  button.append(image(entry));
  button.onclick = () => show(findImage(entry.id));
  return button;
}

function render() {
  const visible = state.entries.filter(
    (e) =>
      !(
        e.metadata?.operation === "reference" &&
        state.byId.has(e.metadata?.parent)
      ),
  );
  $("#count").textContent =
    visible.length + (visible.length === 1 ? " image" : " images");
  $("#empty").hidden = visible.length !== 0;
  const gallery = $("#gallery");
  const existing = new Map(
    [...gallery.children].map((node) => [node.dataset.id, node]),
  );
  // Preserve loaded images when new outputs arrive.
  let cursor = gallery.firstElementChild;
  for (const entry of visible) {
    const node = existing.get(entry.id) || tile(entry);
    if (node !== cursor) gallery.insertBefore(node, cursor);
    cursor = node.nextElementSibling;
    existing.delete(entry.id);
  }
  for (const node of existing.values()) node.remove();
}

async function refresh() {
  if (state.refreshing) return state.refreshing;
  state.refreshing = (async () => {
    const next = await api("/api/gallery");
    const signature = JSON.stringify(next.map((e) => e.id));
    if (signature !== state.signature) {
      state.entries = next;
      state.byId = new Map(next.map((e) => [e.id, e]));
      state.signature = signature;
      render();
      renderRefs();
      if ($("#detail").open) {
        updateRecipeActions(state.selected);
        renderLineage(state.selected);
      }
    }
  })();
  try {
    await state.refreshing;
  } finally {
    state.refreshing = null;
  }
}

function metricsText(m) {
  if (!m) return "";
  const sec = (n, label) => Number.isFinite(n) ? label + " " + n.toFixed(2) + " s" : null;
  const gib = (n, label) => Number.isFinite(n) ? label + " " + (n / 1073741824).toFixed(3) + " GiB" : null;
  return [sec(m.request_seconds, "Total"), sec(m.denoise_seconds,"Denoise"), sec(m.decode_seconds,"VAE"),
    gib(m.peak_footprint_bytes, "Peak footprint"), gib(m.max_rss_bytes, "Max RSS"),
    Number.isFinite(m.vae_tiles) ? m.vae_tiles+" VAE tiles" : null,
    m.vae_precision ? "VAE "+m.vae_precision : null,
    m.resident_blocks ? m.resident_blocks+" resident blocks" : null,
    m.q4_cpu_mode===3 ? "Q4 fused CPU" : null,
    Number.isFinite(m.evaluated_layers) ? m.evaluated_layers + " layers" : null].filter(Boolean).join(" · ");
}
// Use actual measurements only. Each workload has its own axes and reference.
function currentNativeSettings() {
  return {
    model: $("#model").value, profile: $("#profile").value,
    attention_staging: $("#attention-staging").value,
    checked_attention: $("#checked-attention").checked,
    resident_blocks: Number($("#resident-blocks").value),
    q4_preparation: $("#q4-preparation").value,
    vae_overlap: Number($("#vae-overlap").value), vae_batch: Number($("#vae-batch").value),
    vae_precision: $("#vae-precision").value==="auto"?($("#profile").value==="fast"?"half8":"bf16"):$("#vae-precision").value,
    reuse_step: $("#reuse-step").value ? Number($("#reuse-step").value) : null,
    reuse_max_rel_l2: $("#reuse-step").value && $("#reuse-limit").value!=="" ? Number($("#reuse-limit").value) : null,
  };
}
function nativeSize(){
  const explicit=selectedSize();
  if(explicit) return explicit.split("x").map(Number);
  const m=state.draft.input?.metadata;
  if(state.draft.operation==="refine" && m?.width && m?.height){
    const scale=Number($("#scale").value);
    return [m.width,m.height].map(n=>Math.round(n*scale/32)*32);
  }
  return [1024,1024];
}
const sameSettings=(row,settings)=>Object.entries(row.settings).every(([key,value])=>settings[key]===value);
const measured=(r,key)=>Number.isFinite(r[key]);
function metricBar(row,key,max,unit,divisor=1,digits=2){
  const node=document.createElement("div");
  node.className="benchmark-metric";
  if(!measured(row,key)){node.textContent="—";return node;}
  const v=row[key]/divisor;
  const value=document.createElement("span");value.textContent=v.toFixed(digits)+unit;
  const meter=document.createElement("meter");
  meter.min=0;meter.max=Math.max(max/divisor,0.000001);meter.value=v;
  meter.setAttribute("aria-label",key+" "+value.textContent);
  node.append(value,meter);
  if(key==="seconds" && Number.isFinite(row.seconds_min) && Number.isFinite(row.seconds_max) && row.seconds_min!==row.seconds_max){
    const range=document.createElement("small");range.className="benchmark-range";
    range.textContent=row.seconds_min.toFixed(1)+"–"+row.seconds_max.toFixed(1)+" s";node.append(range);
  }
  return node;
}
const cacheOnly=group=>group.operation==="stack"&&group.rows.some(r=>measured(r,"additional_bytes"))&&!group.rows.some(r=>measured(r,"footprint_bytes"));
function appendMetrics(node,row,group,compact=false){
  const memoryKey=cacheOnly(group)?"additional_bytes":"footprint_bytes";
  const keys=[["seconds"," s",1,2],[memoryKey," GiB",1073741824,3],["rss_bytes"," GiB",1073741824,3],["ssim","",1,4]];
  for(const [key,unit,div,digits] of keys){
    const max=key==="ssim"?1:Math.max(0,...group.rows.map(r=>r[key]??0));
    const child=metricBar(row,key,max,unit,div,digits);
    if(compact){
      const label=document.createElement("small");label.textContent=key==="seconds"?(group.operation==="decode"?"VAE time":"Time"):key==="footprint_bytes"?"Peak footprint":key==="rss_bytes"?"Peak RSS":key==="ssim"?"SSIM":"Cache capacity";
      child.prepend(label);node.append(child);
    }else{
      const td=document.createElement("td");td.append(child);node.append(td);
    }
  }
}
function selectedPreset(){
  return (state.presets||[]).find(p=>p.id===$("#preset").value);
}
function setPerformance(s){
  for(const [key,id] of [["model","model"],["profile","profile"],["attention_staging","attention-staging"],["resident_blocks","resident-blocks"],["q4_preparation","q4-preparation"],["vae_precision","vae-precision"],["vae_overlap","vae-overlap"],["vae_batch","vae-batch"],["reuse_step","reuse-step"],["reuse_max_rel_l2","reuse-limit"]]){
    if(s[key]!==undefined)$("#"+id).value=s[key]??"";
  }
  if(s.checked_attention!==undefined)$("#checked-attention").checked=s.checked_attention;
}
function syncPresetOptions(preferred){
  const select=$("#preset");
  const allowed=(state.presets||[]).filter(p=>p.operations.includes(state.draft.operation));
  select.replaceChildren();
  for(const p of allowed.filter(p=>!p.experimental)){
    const opt=document.createElement("option");opt.value=p.id;opt.textContent=p.label;select.append(opt);
  }
  const experiments=allowed.filter(p=>p.experimental);
  if(experiments.length){
    const group=document.createElement("optgroup");group.label="Experimental";
    for(const p of experiments){
      const opt=document.createElement("option");opt.value=p.id;opt.textContent=p.label;group.append(opt);
    }
    select.append(group);
  }
  const custom=document.createElement("option");custom.value="custom";custom.textContent="Custom";select.append(custom);
  select.value=allowed.some(p=>p.id===preferred)?preferred:"custom";
}
function choosePreset(id){
  syncPresetOptions(id);
  const p=selectedPreset();
  if(p){setPerformance(p.settings);$("#advanced").open=false;}
  else $("#advanced").open=true;
  syncMetal();
}
function detectPreset(){
  const settings=currentNativeSettings();
  return (state.presets||[]).find(p=>p.operations.includes(state.draft.operation)&&sameSettings(p,settings));
}
function refreshConfiguration(){
  const panel=$("#configuration-summary");
  panel.hidden=state.engine!=="metal";
  $("#preset-panel").hidden=panel.hidden;
  if(panel.hidden)return;
  let preset=selectedPreset();
  if(preset&&!sameSettings(preset,currentNativeSettings())){
    $("#preset").value="custom";preset=undefined;
  }
  for(const n of document.querySelectorAll(".custom-performance"))n.hidden=Boolean(preset);
  $("#metal-settings").hidden=Boolean(preset);
  $("#preset-description").textContent=preset?preset.description+" · "+preset.checkpoint_gib.toFixed(1)+" GiB weights.":"Tune individual options.";
  $("#compare-config").textContent=preset?"Compare performance":"Compare measurements";
  const settings=currentNativeSettings(),[w,h]=nativeSize();
  const rows=$("#configuration-metrics");rows.replaceChildren();
  const groups=state.benchmarkData?.groups||[];
  const op=state.draft.operation;
  const group=groups.find(g=>g.operation===op && g.width===w && g.height===h && (op!=="refine" || g.steps===Number($("#steps").value)) && g.rows.some(r=>sameSettings(r,settings)&&measured(r,"seconds")));
  const full=group?.rows.find(r=>sameSettings(r,settings) && measured(r,"seconds"));
  const presetGroup=groups.find(g=>g.id==="presets");
  const example=preset&&presetGroup?.rows.find(r=>r.id===preset.id&&measured(r,"seconds"));
  const decodeGroup=groups.find(g=>g.operation==="decode" && g.width===w && g.height===h && g.rows.some(r=>sameSettings(r,settings)&&measured(r,"seconds")));
  const decode=decodeGroup?.rows.find(r=>sameSettings(r,settings)&&measured(r,"seconds"));
  if(full)appendMetrics(rows,full,group,true);
  else if(example)appendMetrics(rows,example,presetGroup,true);
  else if(decode)appendMetrics(rows,decode,decodeGroup,true);
  $("#configuration-note").textContent=full?group.title+" · Historical measurement, n="+full.samples+". "+full.note:
    example?"Reference "+presetGroup.width+" × "+presetGroup.height+" / 8-step generation, not a prediction for the current size or operation. "+example.note:
    decode?decodeGroup.title+" · Decoder only, n="+decode.samples+". Whole generation is unmeasured.":
    "No matching benchmark for "+w+" × "+h+" and these settings. No estimated rating.";
}
async function openBenchmarks(){
  if(!state.benchmarkData)state.benchmarkData=await api("/api/benchmarks");
  const select=$("#benchmark-group");select.replaceChildren();
  const research=document.createElement("optgroup");research.label="Research measurements";
  for(const group of state.benchmarkData.groups){
    const o=document.createElement("option");o.value=group.id;o.textContent=group.title;
    (group.diagnostic && group.operation!=="compare"?research:select).append(o);
  }
  if(research.children.length)select.append(research);
  const [w,h]=nativeSize(),op=state.draft.operation;
  const groups=state.benchmarkData.groups, settings=currentNativeSettings();
  const matching=g=>g.width===w && g.height===h && g.operation===op &&
    (op!=="refine"||g.steps===Number($("#steps").value));
  const exact=groups.find(g=>matching(g)&&g.rows.some(r=>sameSettings(r,settings)&&measured(r,"seconds")));
  select.value=($("#composer").hidden?"presets":null)||
    exact?.id||groups.find(matching)?.id||(op==="generate"&&selectedPreset()?"presets":null)||
    groups.find(g=>g.width===w&&g.height===h&&g.operation==="decode")?.id||"presets";
  $("#benchmark-machine").textContent=state.benchmarkData.machine;
  renderBenchmarks();$("#benchmarks-dialog").showModal();
}
function applyBenchmark(group,row){
  if(group.diagnostic)return;
  if($("#composer").hidden)compose("generate");
  if(group.id==="presets"){
    const preset=(state.presets||[]).find(p=>p.id===row.id);
    if(!preset?.operations.includes(state.draft.operation))return;
    choosePreset(preset.id);
    $("#benchmarks-dialog").close();
    return;
  }
  if(group.operation==="generate" && state.draft.operation!=="generate")return;
  if(group.operation==="refine" && state.draft.operation!=="refine")return;
  if(row.settings.model!==undefined || row.settings.profile!==undefined)$("#q4-preparation").value=row.settings.q4_preparation??"direct";
  setPerformance(row.settings);
  if(row.settings.resident_blocks>0){
    $("#reuse-step").value="";$("#reuse-limit").value="";
  }
  if(group.operation==="generate"&&group.id!=="presets")applySize(group.width,group.height);
  if(group.operation==="refine")$("#steps").value=group.steps;
  syncPresetOptions(detectPreset()?.id||"custom");
  $("#advanced").open=!selectedPreset();syncMetal();
  $("#benchmarks-dialog").close();
}
function renderBenchmarks(){
  const group=state.benchmarkData.groups.find(g=>g.id===$("#benchmark-group").value);
  if(!group)return;
  $("#benchmark-scope").textContent=group.scope;
  $("#benchmark-reference").textContent=group.reference;
  $("#benchmark-memory-heading").textContent=cacheOnly(group)?"Extra cache ↓":"Peak footprint ↓";
  $("#benchmark-sort option[value=footprint_bytes]").textContent=cacheOnly(group)?"Extra cache (lower)":"Peak footprint (lower)";
  const sort=$("#benchmark-sort").value==="footprint_bytes" && cacheOnly(group)?"additional_bytes":$("#benchmark-sort").value;
  const rows=[...group.rows];
  if(sort!=="settings")rows.sort((a,b)=>{
    if(!measured(a,sort))return measured(b,sort)?1:0;
    if(!measured(b,sort))return -1;
    return sort==="ssim"?b[sort]-a[sort]:a[sort]-b[sort];
  });
  const body=$("#benchmark-rows");body.replaceChildren();
  for(const row of rows){
    const tr=document.createElement("tr");
    const name=document.createElement("th");name.scope="row";
    const title=document.createElement("strong");title.textContent=row.label;
    const note=document.createElement("small");note.textContent=(Number.isFinite(row.checkpoint_gib)?row.checkpoint_gib.toFixed(1)+" GiB checkpoint · ":"")+row.note+(row.samples?" · n="+row.samples:"")+(Number.isFinite(row.setup_seconds)?" · setup "+row.setup_seconds.toFixed(3)+" s":"");
    if(row.source)note.title="Evidence: "+row.source+(row.quality_source?" / "+row.quality_source:"");
    name.append(title,note);
    if(Number.isFinite(row.checkpoint_gib)){
      const storage=metricBar(row,"checkpoint_gib",Math.max(...group.rows.map(r=>r.checkpoint_gib||0))," GiB",1,1);
      storage.classList.add("checkpoint-meter");
      storage.querySelector("meter").setAttribute("aria-label","Model weight storage");
      name.append(storage);
    }
    tr.append(name);
    appendMetrics(tr,row,group);
    const td=document.createElement("td"),button=document.createElement("button");
    button.type="button";button.className="benchmark-apply";
    button.textContent=group.id==="presets"?"Use preset":group.operation==="decode"?"Apply decoder settings":cacheOnly(group)?"Apply cache":"Apply settings";
    if(!row.samples)button.textContent="Try unmeasured";
    const active=!$("#composer").hidden;
    const op=state.draft.operation;
    button.disabled=group.id==="presets"?!(state.presets||[]).find(p=>p.id===row.id)?.operations.includes(active?op:"generate"):(group.operation==="refine" && (!active || op!=="refine")) ||
      (group.operation==="generate" && active && op!=="generate") ||
      (group.operation==="stack" && active && op==="refine");
    if(group.operation==="refine" && !button.disabled)button.title="Applies model and options; current size is retained.";
    if(group.operation==="decode")button.title="Applies decoder arithmetic, overlap and batch; current model, DiT profile and size are retained.";
    if(group.diagnostic){
      button.disabled=true;button.textContent=group.operation==="compare"?"Comparison only":"Diagnostic only";
      button.title=group.operation==="compare"?"Measured backend comparison; not a selectable renderer setting.":"Measured research kernel; not a selectable renderer setting.";
    }
    button.onclick=()=>applyBenchmark(group,row);td.append(button);tr.append(td);body.append(tr);
  }
}
function syncMetal() {
  const native=state.engine==="metal", bf16=$("#model").value==="bf16";
  $("#metal-settings").hidden=!native||Boolean(selectedPreset());
  $("#checked-attention").disabled=!native || !bf16;
  $("#q4-preparation").disabled=!native || $("#model").value!=="q4" || $("#profile").value!=="fast";
  if($("#q4-preparation").disabled)$("#q4-preparation").value="direct";
  const resident=Number($("#resident-blocks").value)||0;
  const singleRefine=state.draft.operation==="refine" && Number($("#steps").value)<=1;
  if(singleRefine)$("#resident-blocks").value=0;
  $("#reuse-step").disabled=!native || !bf16 || state.draft.operation!=="generate" || Number($("#resident-blocks").value)>0;
  $("#reuse-limit").disabled=$("#reuse-step").disabled || !$("#reuse-step").value;
  if(!bf16 || !native) $("#checked-attention").checked=false;
  if($("#reuse-step").disabled){
    $("#reuse-step").value="";
    $("#reuse-limit").value="";
  }
  $("#resident-blocks").disabled=!native || singleRefine || Boolean($("#reuse-step").value);
  $("#resident-cost").textContent=resident && !singleRefine ? "About "+(resident*770725376/1073741824).toFixed(2)+" GiB additional weight capacity; not a measured whole-request peak." : "Streaming weights (no resident cache).";
  refreshConfiguration();
}
async function initCapabilities(){
  const caps=await api("/api/capabilities");
  state.engine=caps.engine;
  state.modelSetup=caps.model_setup;
  state.latentRefine=Boolean(caps.latent_refine);
  $("#benchmarks-open").hidden=state.engine!=="metal";
  if(state.engine==="metal"){
    try{
      [state.benchmarkData,state.presets]=await Promise.all([api("/api/benchmarks"),api("/api/presets")]);
      const models=await api("/api/models").catch(()=>[]);
      state.defaultPreset=models.some(m=>m.model==="bf16"&&m.installed)?"bf16":models.some(m=>m.model==="q4"&&m.installed)?"q4-low-memory":"bf16";
      syncPresetOptions(state.defaultPreset);
      if(selectedPreset())setPerformance(selectedPreset().settings);
    }catch(e){notify("Benchmark data: "+e.message);}

  }
  $("#engine-label").textContent="Rust / Metal";
  $("#edit").hidden=$("#refine").hidden=!caps.image_edit;
  if(state.engine==="metal"){
    $("#model option[value='q4-g128']").remove();
    $("#model-setup-note").textContent="Install BF16 or convert G64 Q4 locally after accepting the model license. Q4 setup retains the original BF16 checkpoint.";

  }
  syncMetal();
}

function show(entry) {
  if (!entry) return;
  state.selected = entry;
  $("#detail-name").textContent = entry.name;
  $("#detail-media").replaceChildren(image(entry, true));
  const m = entry.metadata || {};
  $("#detail-prompt").textContent = m.prompt || "";
  if(state.engine==="metal"){
    $("#edit").hidden=true;
    $("#refine").hidden=!(state.latentRefine && m.engine==="metal" && m.has_latent);
    $("#refine").textContent="Upscale / Refine";
  }
  $("#detail-meta").textContent = [
    m.width && m.height ? m.width + " × " + m.height : null,
    m.model,
    m.preset || m.profile,
    m.engine,
    entry.source,
    new Date(entry.created * 1000).toLocaleString(),
    m.seed != null ? "Seed " + m.seed : null,
  ]
    .filter(Boolean)
    .join(" · ");
  $("#detail-metrics").textContent=metricsText(m.metrics);
  $("#detail-metrics").hidden=!$("#detail-metrics").textContent;
  $("#download").href = entry.url;
  $("#download").download = entry.name;
  $("#reuse").hidden = $("#copy-prompt").hidden = !m.prompt;
  $("#copy-prompt").textContent = "Copy prompt";
  $("#detail-feedback").textContent = "";
  $("#replay").hidden = !m.prompt;
  updateRecipeActions(entry);
  renderLineage(entry);
  if (!$("#detail").open) $("#detail").showModal();
}

function updateRecipeActions(entry) {
  const available = recipeAvailable(entry);
  $("#replay").disabled = !available;
  $("#replay").title = available
    ? "Restore the original operation and settings"
    : "Original inputs were not recorded or are missing";
}

function recipeAvailable(entry) {
  const m = entry.metadata || {};
  if (!m.prompt) return false;
  if(state.engine==="metal"){
    const op=m.recipe?.operation || m.operation || "generate";
    if(op!=="generate" && !(op==="refine" && state.latentRefine && findImage(m.recipe?.input)?.metadata?.has_latent)) return false;
  }
  if (m.engine && m.engine!==state.engine) return false;
  if (!m.recipe)
    return m.operation === "generate" || (!m.operation && !m.reference_count);
  const r = m.recipe;
  if (
    !["generate", "edit", "refine"].includes(r.operation) ||
    (r.operation !== "generate" && !r.input)
  )
    return false;
  return [r.input, ...(r.refs || [])]
    .filter(Boolean)
    .every((id) => state.byId.has(id));
}

function renderLineage(entry) {
  const m = entry.metadata || {},
    r = m.recipe || {};
  const logicalParent = (id) => {
    const ref = findImage(id);
    return state.byId.has(ref?.metadata?.parent) ? ref.metadata.parent : id;
  };
  const parents = [m.parent, r.input, ...(r.refs || [])].filter(Boolean);
  const children = state.entries.filter(
    (e) =>
      e.id !== entry.id &&
      [e.metadata?.recipe?.input, ...(e.metadata?.recipe?.refs || [])]
        .filter(Boolean)
        .some((id) => id === entry.id || logicalParent(id) === entry.id),
  );
  const links = new Map();
  for (const id of parents) links.set(logicalParent(id), "Input");
  for (const child of children)
    if (!links.has(child.id)) links.set(child.id, "Derived");
  const nodes = [];
  for (const [id, kind] of links) {
    const e = findImage(id);
    if (!e) continue;
    const b = document.createElement("button");
    b.append(image(e), document.createTextNode(kind));
    b.title = label(e);
    b.onclick = () => show(e);
    nodes.push(b);
  }
  $("#lineage").replaceChildren(...nodes);
  $("#lineage").hidden = !nodes.length;
}

function syncSize() {
  const custom = $("#size").value === "custom";
  $("#custom-size").hidden = !custom;
  $("#width").disabled = $("#height").disabled = !custom;
  $("#scale-label").hidden =
    state.draft.operation !== "refine" || Boolean($("#size").value);
  refreshConfiguration();
}
function selectedSize() {
  return $("#size").value === "custom"
    ? $("#width").value + "x" + $("#height").value
    : $("#size").value;
}
function applySize(w, h) {
  const size = w + "x" + h;
  if ([...$("#size").options].some((o) => o.value === size))
    $("#size").value = size;
  else {
    $("#size").value = "custom";
    $("#width").value = w;
    $("#height").value = h;
  }
  syncSize();
}
function applySettings(entry, { size = true, seed = true } = {}) {
  const m = entry.metadata || {};
  if (m.model && [...$("#model").options].some(o=>o.value===m.model)) $("#model").value = m.model;
  if (m.profile) $("#profile").value = m.profile;
  $("#attention-staging").value=m.attention_staging??"auto";
  $("#resident-blocks").value=m.resident_blocks??0;
  $("#q4-preparation").value=m.q4_preparation??"direct";
  $("#vae-precision").value=m.vae_precision??"auto";
  $("#vae-overlap").value=m.vae_overlap??64;
  $("#vae-batch").value=m.vae_batch??4;
  $("#checked-attention").checked=Boolean(m.checked_attention);
  $("#reuse-step").value=m.reuse_step??"";
  $("#reuse-limit").value=m.reuse_max_rel_l2??"";
  syncPresetOptions(detectPreset()?.id||"custom");
  syncMetal();
  if (size && m.width && m.height) applySize(m.width, m.height);
  if (seed && m.seed != null) $("#seed").value = String(m.seed);
}
function renderRefs() {
  const { draft } = state;
  const list = $("#ref-list"),
    picker = $("#ref-picker");
  list.replaceChildren(
    ...draft.refs.map((entry, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.title = "Remove reference";
      button.append(image(entry));
      const x = document.createElement("span");
      x.textContent = "×";
      button.append(x);
      button.onclick = () => {
        draft.refs = draft.refs.filter((_, i) => i !== index);
        renderRefs();
      };
      return button;
    }),
  );
  picker.replaceChildren(
    new Option("Select an image…", ""),
    ...state.entries
      .filter(
        (e) =>
          e.id !== draft.input?.id && !draft.refs.some((r) => r.id === e.id),
      )
      .map((e) => new Option(label(e).slice(0, 65), e.id)),
  );
  picker.disabled = draft.refs.length >= (draft.operation === "edit" ? 7 : 8);
}

function compose(operation = "generate", entry = null) {
  state.draft = {
    operation,
    input: operation === "generate" ? null : entry,
    refs: [],
  };
  state.jobError = "";
  $("#additional").hidden = operation === "generate" || state.engine==="metal";
  renderRefs();
  $("#composer").hidden = false;
  $("#composer-title").textContent = operationLabels[operation][0];
  $("#submit").textContent = operationLabels[operation][1];
  $("#reference").hidden = !state.draft.input;
  $("#reference").replaceChildren(...(state.draft.input ? [image(entry)] : []));
  $("#steps-label").hidden = operation !== "refine";
  document
    .querySelectorAll(".reference-setting")
    .forEach((n) => (n.hidden = operation === "generate" || state.engine==="metal"));
  $("#attention-staging").value="auto";
  $("#resident-blocks").value=0;
  $("#q4-preparation").value="direct";
  $("#vae-precision").value="auto";
  $("#vae-overlap").value=64;
  $("#vae-batch").value=4;
  $("#checked-attention").checked=false;
  $("#reuse-step").value="";
  $("#reuse-limit").value="";
  syncMetal();
  $("#steps").value = 1;
  $("#reference-area").value = "";
  $("#vision-area").value = "";
  $("#experimental").checked = false;
  $("#advanced").open = false;
  $("#size").value = "";
  $("#scale").value = state.engine==="metal"?"1":"2";
  $("#seed").value = "";
  syncSize();
  $("#prompt").value =
    operation === "edit" ? "" : entry?.metadata?.prompt || "";
  if (entry) applySettings(entry, { size: false, seed: false });
  else if(state.engine==="metal")choosePreset(state.defaultPreset||"bf16");
  $("#detail").close();
  syncMetal();
  updateJob();
  $("#prompt").focus();
}

function reuse(entry) {
  compose("generate", entry);
  applySettings(entry);
  $("#experimental").checked = Boolean(
    entry.metadata?.recipe?.experimental_16mp ||
      entry.metadata?.width * entry.metadata?.height > 2912 * 2912,
  );
}
function replay(entry) {
  if (!recipeAvailable(entry)) return;
  const m = entry.metadata || {},
    r = m.recipe || { operation: "generate", refs: [] };
  const input = findImage(r.input) || null;
  compose(r.operation, input);
  $("#prompt").value = m.prompt;
  state.draft.refs = (r.refs || []).map((id) => findImage(id));
  renderRefs();
  applySettings(entry);
  $("#steps").value = r.steps || 1;
  $("#reference-area").value = r.reference_area ?? "";
  $("#vision-area").value = r.vision_area ?? "";
  $("#experimental").checked = Boolean(
    r.experimental_16mp || (!m.recipe && m.width * m.height > 2912 * 2912),
  );
  $("#advanced").open = Boolean(
    r.reference_area ||
      r.vision_area ||
      r.experimental_16mp ||
      (r.steps > 1 && r.operation === "refine"),
  );
}

async function copyPrompt() {
  const prompt = state.selected?.metadata?.prompt;
  if (!prompt) return;
  try {
    await navigator.clipboard.writeText(prompt);
    $("#copy-prompt").textContent = "Copied";
    $("#detail-feedback").textContent = "Prompt copied.";
  } catch {
    const range = document.createRange();
    range.selectNodeContents($("#detail-prompt"));
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    $("#detail-feedback").textContent =
      "Prompt selected. Press ⌘C or Ctrl+C to copy.";
  }
}
async function refreshModels() {
  state.modelList = await api("/api/models");
  renderModels();
}
function renderModels() {
  const signature = JSON.stringify([
    state.modelList,
    state.modelBusy,
    state.job.state === "running",
    state.submitting,
    $("#accept-license").checked,
  ]);
  if (signature === state.modelSignature) return;
  state.modelSignature = signature;
  $("#model-list").replaceChildren(
    ...state.modelList.map((model) => {
      const row = document.createElement("div");
      row.className = "model-row";
      const info = document.createElement("div"),
        title = document.createElement("strong"),
        status = document.createElement("small");
      title.textContent =
        { q4: "Q4", bf16: "BF16", "q4-g128": "Q4 G128" }[model.model] ||
        model.model;
      status.textContent = model.installed ? "Installed" : "Not installed";
      info.append(title, status);
      row.append(info);
      const b = document.createElement("button");
      b.textContent = model.installed ? "Verify" : "Install";
      b.hidden=!state.modelSetup;
      b.disabled =
        state.modelBusy ||
        state.job.state === "running" ||
        state.submitting ||
        (!model.installed && !$("#accept-license").checked);
      b.onclick = () => modelAction(model);
      row.append(b);
      return row;
    }),
  );
}
async function modelAction(model) {
  if (state.modelBusy || state.job.state === "running" || state.submitting)
    return;
  state.modelBusy = true;
  state.submitting = true;
  state.submissionVersion++;
  renderModels();
  state.modelError = "";
  $("#model-job").textContent = "Starting…";
  try {
    await api("/api/setup", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: model.model,
        verify: model.installed,
        accept_license: $("#accept-license").checked,
      }),
    });
    state.job = {
      state: "running",
      kind: "model",
      message: "Preparing model…",
    };
  } catch (error) {
    state.modelError = error.message;
    $("#model-job").textContent = error.message;
  } finally {
    state.modelBusy = false;
    state.submitting = false;
    updateJob();
    renderModels();
  }
}

function updateJob() {
  const running = state.job.state === "running";
  $("#submit").disabled = running || state.submitting;
  $("#cancel").hidden = !running || state.job.kind === "model";
  $("#job").textContent =
    state.jobError ||
    (state.submitting ? "Starting…" : state.job.message || "");
  $("#job-metrics").textContent=metricsText(state.job.result);
  $("#job-metrics").hidden=!$("#job-metrics").textContent;
  // The user can close the composer without losing feedback about the job.
  $("#create").textContent = running
    ? state.job.kind === "model"
      ? "Preparing…"
      : "Creating…"
    : "＋ Create";
  if (
    !state.modelError &&
    state.job.kind === "model" &&
    state.job.state !== "idle"
  )
    $("#model-job").textContent = state.job.message || "";
  if ($("#models-dialog").open) renderModels();
}
async function submit(event) {
  event.preventDefault();
  if (state.submitting || state.job.state === "running") return;
  state.submitting = true;
  state.submissionVersion++;
  state.jobError = "";
  updateJob();
  try {
    const { operation, input, refs } = state.draft;
    const preset=state.engine==="metal"?selectedPreset()?.id:undefined;
    const customMetal=state.engine==="metal"&&!preset;
    await api("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        operation,
        input: input?.id,
        refs: refs.map((e) => e.id),
        prompt: $("#prompt").value,
        model: $("#model").value,
        profile: $("#profile").value,
        preset,
        attention_staging:customMetal?$("#attention-staging").value:undefined,
        resident_blocks:customMetal?Number($("#resident-blocks").value):undefined,
        q4_preparation:customMetal?$("#q4-preparation").value:undefined,
        vae_precision:customMetal?$("#vae-precision").value:undefined,
        vae_overlap: customMetal?Number($("#vae-overlap").value):undefined,
        vae_batch: customMetal?Number($("#vae-batch").value):undefined,
        checked_attention: customMetal && $("#checked-attention").checked,
        reuse_step: customMetal && $("#reuse-step").value ? Number($("#reuse-step").value) : undefined,
        reuse_max_rel_l2: customMetal && $("#reuse-step").value && $("#reuse-limit").value!=="" ? Number($("#reuse-limit").value) : undefined,
        size: selectedSize(),
        steps: operation === "refine" ? Number($("#steps").value) : undefined,
        reference_area:
          state.engine!=="metal" && operation !== "generate" && $("#reference-area").value
            ? Number($("#reference-area").value)
            : undefined,
        vision_area:
          state.engine!=="metal" && operation !== "generate" && $("#vision-area").value
            ? Number($("#vision-area").value)
            : undefined,
        experimental_16mp: $("#experimental").checked,
        seed: $("#seed").value,
        scale: Number($("#scale").value),
      }),
    });
    state.job = {
      state: "running",
      kind: "render",
      message: "Starting generation…",
    };
    state.jobError = "";
    notify("");
  } catch (error) {
    state.jobError = error.message;
  } finally {
    state.submitting = false;
    updateJob();
  }
}

async function importFiles(event) {
  const files = [...event.target.files];
  event.target.value = "";
  if (state.importing) return;
  state.importing = true;
  $("#import").disabled = true;
  const errors = [];
  try {
    for (const file of files) {
      notify("Importing " + file.name);
      const ext = file.name.split(".").pop().toLowerCase();
      try {
        await api("/api/import/" + encodeURIComponent(ext), {
          method: "POST",
          headers: { "X-P-Image-Name": encodeURIComponent(file.name) },
          body: file,
        });
      } catch (error) {
        errors.push(file.name + ": " + error.message);
      }
    }
    await refresh();
    notify(errors.join("\n"));
  } catch (error) {
    notify(error.message);
  } finally {
    state.importing = false;
    $("#import").disabled = false;
  }
}

// One non-overlapping polling cycle; a slow response cannot overwrite a newer
// submission or start another request before the previous one settles.
async function poll() {
  try {
    const previous = state.job.state;
    if (!state.submitting) {
      const version = state.submissionVersion;
      const job = await api("/api/job");
      if (!state.submitting && version === state.submissionVersion) {
        state.job = job;
        updateJob();
        if (
          job.state !== previous &&
          ["done", "error", "cancelled"].includes(job.state)
        ) {
          notify(
            job.state === "done" && job.kind !== "model"
              ? "Image saved to gallery."
              : job.message,
          );
          if (job.kind === "model") await refreshModels();
        }
      }
    }
    await refresh();
  } catch (error) {
    notify(error.message);
  } finally {
    setTimeout(poll, 1800);
  }
}

$("#ref-picker").onchange = (event) => {
  const entry = findImage(event.target.value);
  if (entry) {
    state.draft.refs.push(entry);
    renderRefs();
  }
};
$("#create").onclick = $("#empty-create").onclick = () => {
  if (state.job.state === "running" || state.submitting) {
    if (state.job.kind === "model") {
      $("#models-dialog").showModal();
      return;
    }
    $("#composer").hidden = false;
    return;
  }
  compose();
};
$("#close-composer").onclick = () => {
  $("#composer").hidden = true;
};
$("#close-detail").onclick = () => $("#detail").close();
$("#detail").addEventListener("close", () =>
  $("#detail-media").replaceChildren(),
);
$("#edit").onclick = () => compose("edit", state.selected);
$("#refine").onclick = () => compose("refine", state.selected);
$("#reuse").onclick = () => reuse(state.selected);
$("#replay").onclick = () => replay(state.selected);
$("#copy-prompt").onclick = copyPrompt;
$("#models-open").onclick = async () => {
  $("#models-dialog").showModal();
  state.modelError = "";
  $("#model-job").textContent = "";
  try {
    await refreshModels();
  } catch (e) {
    $("#model-job").textContent = e.message;
  }
};
$("#models-close").onclick = () => $("#models-dialog").close();
$("#accept-license").onchange = renderModels;
$("#form").onsubmit = submit;
$("#import").onchange = importFiles;
$("#size").onchange = syncSize;
$("#cancel").onclick = async () => {
  try {
    await api("/api/cancel", { method: "POST" });
  } catch (error) {
    state.jobError = error.message;
    updateJob();
  }
};
$("#preset").onchange=()=>choosePreset($("#preset").value);
$("#benchmarks-open").onclick=()=>openBenchmarks().catch(e=>notify(e.message));
$("#compare-config").onclick=()=>openBenchmarks().catch(e=>notify(e.message));
$("#benchmarks-close").onclick=()=>$("#benchmarks-dialog").close();
$("#benchmark-group").onchange=renderBenchmarks;
$("#benchmark-sort").onchange=renderBenchmarks;
$("#form").addEventListener("input",e=>{if(!["prompt","seed","preset"].includes(e.target.id))refreshConfiguration();});
$("#model").onchange=syncMetal;
$("#profile").onchange=syncMetal;
$("#resident-blocks").onchange=syncMetal;
$("#steps").onchange=syncMetal;
$("#reuse-step").onchange=syncMetal;
initCapabilities().catch(e=>notify(e.message)).finally(poll);
