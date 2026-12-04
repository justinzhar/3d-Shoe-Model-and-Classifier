
const get = id => document.getElementById(id);
const stage = get("stage");
const context = stage.getContext("2d");
const photos = new Map();
const shoes = new Map();
let image = null;
let points = [];

function draw() {
  if (!image) return;
  context.drawImage(image, 0, 0, stage.width, stage.height);
  context.strokeStyle = "#24ff94";
  context.fillStyle = "#24ff94";
  context.lineWidth = 3;
  context.beginPath();
  points.forEach(([x, y], index) => index ? context.lineTo(x, y) : context.moveTo(x, y));
  context.stroke();
  for (const [x, y] of points) context.fillRect(x - 3, y - 3, 6, 6);
}

async function selectPhoto() {
  const filename = get("camera").value;
  const file = photos.get(filename);
  if (!file) return;
  image = null;
  const preview = new Image();
  const url = URL.createObjectURL(file);
  try {
    preview.src = url;
    await preview.decode();
    if (get("camera").value !== filename || photos.get(filename) !== file) return;
    image = preview;
    stage.width = Math.min(image.naturalWidth, 1500);
    stage.height = Math.round(stage.width * image.naturalHeight / image.naturalWidth);
    stage.hidden = false;
    points = [];
    draw();
  } catch (error) {
    stage.hidden = true;
    get("status").textContent = error.message;
  } finally {
    URL.revokeObjectURL(url);
  }
}

get("photos").onchange = () => {
  const files = Array.from(get("photos").files);
  if (!files.length) return;
  if (shoes.size && !confirm("Start a new batch and discard the current labels?")) return;
  shoes.clear();
  photos.clear();
  for (const file of files) photos.set(file.name, file);
  get("camera").replaceChildren(...Array.from(photos.keys(), name => new Option(name, name)));
  renderSaved();
  selectPhoto();
};
get("camera").onchange = selectPhoto;
stage.onclick = event => {
  if (!image) return;
  const rect = stage.getBoundingClientRect();
  points.push([(event.clientX - rect.left) * stage.width / rect.width,
    (event.clientY - rect.top) * stage.height / rect.height]);
  draw();
};
get("undo").onclick = () => { points.pop(); draw(); };

function crop() {
  const polygon = points.map(([x, y]) => [x * image.naturalWidth / stage.width,
    y * image.naturalHeight / stage.height]);
  const xs = polygon.map(point => point[0]);
  const ys = polygon.map(point => point[1]);
  const x = Math.floor(Math.min(...xs));
  const y = Math.floor(Math.min(...ys));
  const width = Math.ceil(Math.max(...xs)) - x;
  const height = Math.ceil(Math.max(...ys)) - y;
  const side = Math.max(width, height);
  if (Math.min(width, height) < 4) throw Error("Trace a larger silhouette.");
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 768;
  const ctx = canvas.getContext("2d");
  ctx.translate(384, 384);
  ctx.scale(640 / side, 640 / side);
  ctx.translate(-x - width / 2, -y - height / 2);
  ctx.beginPath();
  polygon.forEach(([px, py], index) => index ? ctx.lineTo(px, py) : ctx.moveTo(px, py));
  ctx.closePath();
  ctx.clip();
  ctx.drawImage(image, 0, 0);
  return canvas.toDataURL("image/png").split(",")[1];
}

function renderSaved() {
  const rows = [];
  for (const [id, views] of shoes) {
    for (const [role, record] of views) {
      const row = document.createElement("li");
      const remove = document.createElement("button");
      remove.textContent = "Remove";
      remove.onclick = () => {
        views.delete(role);
        if (!views.size) shoes.delete(id);
        renderSaved();
      };
      row.append(document.createTextNode(id + " / " + role + " / " + record.source + " "), remove);
      rows.push(row);
    }
  }
  get("saved").replaceChildren(...rows);
}

get("save").onclick = () => {
  const id = get("shoe").value.trim().toLowerCase();
  const source = get("camera").value;
  const view = get("view").value;
  const role = view === "reference" ? "reference:" + source : view;
  const views = shoes.get(id) || new Map();
  try {
    if (!/^[a-z0-9][a-z0-9_-]{0,63}$/.test(id)) throw Error("Use a shoe ID with letters, digits, hyphens or underscores.");
    if (!image || points.length < 3) throw Error("Trace at least three points.");
    if (view !== "reference" && Array.from(views).some(([key, record]) => key !== role && !key.startsWith("reference:") && record.source === source)) throw Error("Use each camera for only one model view per shoe.");
    if (views.has(role) && !confirm("Replace the saved " + role + " view for " + id + "?")) return;
    views.set(role, {source, png: crop()});
    shoes.set(id, views);
    points = [];
    draw();
    renderSaved();
    get("status").textContent = "Saved " + id + " / " + role;
  } catch (error) {
    get("status").textContent = error.message;
  }
};

get("export").onclick = () => {
  const roles = ["front", "left", "back", "right"];
  const minimum = get("single").checked ? 1 : 2;
  const incomplete = Array.from(shoes).filter(([, views]) =>
    !views.has("front") || new Set(roles.filter(role => views.has(role))
      .map(role => views.get(role).source)).size < minimum);
  if (!shoes.size || incomplete.length) {
    get("status").textContent = incomplete.length ?
      "Provide a front image and at least " + minimum + " distinct view(s) total for " + incomplete.map(([id]) => id).join(", ") :
      "Save at least one shoe first.";
    return;
  }
  const batch = {version: 1, shoes: Array.from(shoes, ([id, views]) => ({
    id, views: Object.fromEntries(views)
  }))};
  const link = document.createElement("a");
  const url = URL.createObjectURL(new Blob([JSON.stringify(batch)], {type: "application/json"}));
  link.href = url;
  link.download = "footwear-batch.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};

