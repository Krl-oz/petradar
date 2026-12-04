// PetRadar: lógica de la página. Habla con la API de app.py.
"use strict";

const $ = (sel, raiz = document) => raiz.querySelector(sel);
const estado = { umbral: 0.5, vi: { archivo: null, caja: null, resultado: null, elegido: null }, perdi: [] };
const NOMBRES_DESC = { color: "Color", paleta: "Colores dominantes", textura: "Textura del pelaje", forma: "Forma", marcas: "Marcas y manchas" };
const NOMBRES_RASGO = { color_principal: "Color principal", colores_secundarios: "Otros colores", patron_pelaje: "Patrón", textura_pelaje: "Textura" };
const COLORES = { negro: "#2a2a2a", gris: "#8c8f8e", blanco: "#f2f2ee", crema: "#e9d8b4", dorado: "#c99a4a", cafe: "#6e4a2f", rojizo: "#9c4f2c", naranja: "#d98a3a" };

// ---------- utilidades ----------
function esc(texto) {
  return String(texto ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function toast(texto) {
  const t = $("#toast"); t.textContent = texto; t.hidden = false;
  clearTimeout(toast.t); toast.t = setTimeout(() => (t.hidden = true), 4000);
}
async function api(url, opciones = {}) {
  const r = await fetch(url, opciones);
  const datos = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(datos.detail || "No pudimos completar la acción. Intenta de nuevo.");
  return datos;
}
function cargando(boton, activo) { boton.disabled = activo; boton.classList.toggle("cargando", activo); }
function ahoraLocal() {
  const d = new Date(); d.setMinutes(d.getMinutes() - d.getTimezoneOffset());
  return d.toISOString().slice(0, 16);
}
// datetime-local entrega "2026-11-28T18:30"; el servidor espera "2026-11-28 18:30".
const fechaServidor = valor => (valor || "").replace("T", " ");
function pct(x) { return Math.round(x * 100); }
const ACENTOS = { cafe: "café", "sólido": "sólido" };
const bonito = v => (v ? String(v).split(", ").map(x => ACENTOS[x] || x).join(", ") : v);

function afiche(m, { enlace = true } = {}) {
  const tiras = Array.from({ length: 5 }, () => `<span>${esc(m.contacto || "PetRadar")}</span>`).join("");
  const etiqueta = m.n_avistamientos ? `<span class="etiqueta-avist">${m.n_avistamientos} avistamiento${m.n_avistamientos > 1 ? "s" : ""}</span>` : "";
  const contenido = `
    <div class="afiche-titulo">Se busca</div>
    <div class="afiche-foto"><img src="${esc(m.foto)}" alt="Foto de ${esc(m.nombre)}" loading="lazy"></div>
    <div class="afiche-cuerpo">
      <span class="afiche-nombre">${esc(m.nombre)}</span>
      <span class="afiche-dato">${m.especie === "gato" ? "Gato" : "Perro"} perdido en ${esc(m.comuna)}</span>
      <span class="afiche-dato">Desde ${esc(m.fecha)}</span>
      ${etiqueta}
    </div>
    <div class="afiche-tiras" aria-hidden="true">${tiras}</div>`;
  return enlace ? `<a class="afiche" href="#m-${esc(m.id)}">${contenido}</a>` : `<div class="afiche">${contenido}</div>`;
}

// ---------- navegación ----------
const VISTAS = ["inicio", "vi", "perdi", "ficha"];
function mostrar() {
  const hash = location.hash.slice(1) || "inicio";
  const vista = hash.startsWith("m-") ? "ficha" : (VISTAS.includes(hash) ? hash : "inicio");
  document.querySelectorAll(".vista").forEach(v => (v.hidden = v.dataset.vista !== vista));
  document.querySelectorAll(".nav a").forEach(a => (a.dataset.ruta === vista ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
  if (vista === "inicio") cargarInicio();
  if (vista === "ficha") cargarFicha(hash.slice(2));
  if (vista === "perdi") prepararPerdi();
  window.scrollTo({ top: 0 });
}
window.addEventListener("hashchange", mostrar);

// ---------- inicio ----------
async function cargarInicio() {
  try {
    const perdidas = await api("/api/mascotas?tipo=perdido");
    const grilla = $("#grilla-perdidos");
    $("#resumen-catalogo").textContent = perdidas.length
      ? `${perdidas.length} mascota${perdidas.length > 1 ? "s" : ""} que sus familias están buscando`
      : "";
    grilla.innerHTML = perdidas.length
      ? perdidas.map(m => afiche(m)).join("")
      : `<div class="vacio">Todavía no hay mascotas publicadas. <a href="#perdi">Publica la tuya</a>.</div>`;
    $("#poste").innerHTML = perdidas.slice(0, 3).map(m => afiche(m, { enlace: false })).join("");
  } catch (e) { toast(e.message); }
}

// ---------- recortador ----------
// Devuelve una promesa con la caja [x0, y0, x1, y1] en proporciones (0 a 1), null (foto completa) o undefined (cancelar).
function recortar(archivo, cajaPrevia) {
  return new Promise(resolve => {
    const dialogo = $("#recortador"), lienzo = $("#lienzo"), ctx = lienzo.getContext("2d");
    const img = new Image();
    let caja = cajaPrevia ? [...cajaPrevia] : null, inicio = null;
    img.onload = () => {
      const escala = Math.min(1, 900 / Math.max(img.naturalWidth, img.naturalHeight));
      lienzo.width = Math.round(img.naturalWidth * escala);
      lienzo.height = Math.round(img.naturalHeight * escala);
      dibujar();
      dialogo.showModal();
    };
    img.src = URL.createObjectURL(archivo);

    function dibujar() {
      ctx.drawImage(img, 0, 0, lienzo.width, lienzo.height);
      if (!caja) return;
      const [x0, y0, x1, y1] = caja.map((v, i) => v * (i % 2 ? lienzo.height : lienzo.width));
      ctx.fillStyle = "rgba(20,27,30,.55)";
      ctx.fillRect(0, 0, lienzo.width, y0);
      ctx.fillRect(0, y1, lienzo.width, lienzo.height - y1);
      ctx.fillRect(0, y0, x0, y1 - y0);
      ctx.fillRect(x1, y0, lienzo.width - x1, y1 - y0);
      ctx.strokeStyle = "#f2c230"; ctx.lineWidth = 3; ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    }
    function punto(ev) {
      const r = lienzo.getBoundingClientRect();
      return [Math.min(1, Math.max(0, (ev.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (ev.clientY - r.top) / r.height))];
    }
    lienzo.onpointerdown = ev => { inicio = punto(ev); lienzo.setPointerCapture(ev.pointerId); };
    lienzo.onpointermove = ev => {
      if (!inicio) return;
      const p = punto(ev);
      caja = [Math.min(inicio[0], p[0]), Math.min(inicio[1], p[1]), Math.max(inicio[0], p[0]), Math.max(inicio[1], p[1])];
      dibujar();
    };
    lienzo.onpointerup = () => { inicio = null; };

    function cerrar(valor) {
      dialogo.close(); URL.revokeObjectURL(img.src);
      $("#usar-recorte").onclick = $("#sin-recorte").onclick = $("#cancelar-recorte").onclick = dialogo.oncancel = null;
      resolve(valor);
    }
    $("#usar-recorte").onclick = () => {
      if (!caja || caja[2] - caja[0] < 0.05 || caja[3] - caja[1] < 0.05) { toast("Arrastra sobre la foto para encerrar al animal."); return; }
      cerrar(caja);
    };
    $("#sin-recorte").onclick = () => cerrar(null);
    $("#cancelar-recorte").onclick = () => cerrar(undefined);
    dialogo.oncancel = ev => { ev.preventDefault(); cerrar(undefined); };
  });
}

// ---------- vi un animal ----------
function pasoVi(n) {
  [1, 2, 3].forEach(i => ($(`#vi-paso${i}`).hidden = i !== n));
  document.querySelectorAll("#pasos-vi li").forEach((li, i) => {
    li.classList.toggle("activo", i === n - 1);
    li.classList.toggle("hecho", i < n - 1);
  });
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function elegirFotoVi(archivo) {
  if (!archivo || !archivo.type.startsWith("image/")) { toast("Elige un archivo de imagen."); return; }
  estado.vi.archivo = archivo; estado.vi.caja = null;
  const vista = $("#vista-vi");
  vista.src = URL.createObjectURL(archivo); vista.hidden = false;
  $(".soltar-vacio", $("#soltar-vi")).hidden = true;
  $("#soltar-vi").classList.add("con-foto");
  $("#herramientas-vi").hidden = false;
  $("#aviso-recorte-vi").hidden = true;
  $("#buscar-vi").disabled = false;
}

function configurarVi() {
  const zona = $("#soltar-vi"), entrada = $("#archivo-vi");
  entrada.addEventListener("change", () => elegirFotoVi(entrada.files[0]));
  zona.addEventListener("keydown", ev => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); entrada.click(); } });
  zona.addEventListener("dragover", ev => { ev.preventDefault(); zona.classList.add("arrastrando"); });
  zona.addEventListener("dragleave", () => zona.classList.remove("arrastrando"));
  zona.addEventListener("drop", ev => { ev.preventDefault(); zona.classList.remove("arrastrando"); elegirFotoVi(ev.dataTransfer.files[0]); });
  $("#cambiar-vi").addEventListener("click", () => entrada.click());
  $("#recortar-vi").addEventListener("click", async () => {
    const caja = await recortar(estado.vi.archivo, estado.vi.caja);
    if (caja === undefined) return;
    estado.vi.caja = caja;
    $("#aviso-recorte-vi").hidden = !caja;
    $("#recortar-vi").textContent = caja ? "Cambiar recorte" : "Marcar al animal";
  });
  $("#buscar-vi").addEventListener("click", buscarVi);
  $("#nueva-busqueda").addEventListener("click", () => pasoVi(1));
  $("#ninguna").addEventListener("click", () => abrirFormulario(null));
  $("#volver-candidatos").addEventListener("click", () => pasoVi(2));
  $("#form-avistamiento").addEventListener("submit", enviarAvistamiento);
}

async function buscarVi() {
  const boton = $("#buscar-vi");
  const datos = new FormData();
  datos.append("foto", estado.vi.archivo);
  datos.append("especie", document.querySelector("input[name=especie-vi]:checked").value);
  if (estado.vi.caja) datos.append("caja", JSON.stringify(estado.vi.caja));
  cargando(boton, true);
  try {
    const r = await api("/api/buscar", { method: "POST", body: datos });
    estado.vi.resultado = r; estado.umbral = r.umbral;
    pintarResultados(r);
    pasoVi(2);
  } catch (e) { toast(e.message); }
  finally { cargando(boton, false); }
}

function medidor(puntaje, nivel) {
  return `<div class="medidor ${nivel}" role="img" aria-label="Parecido ${pct(puntaje)} de 100">
      <div class="medidor-relleno" style="width:${pct(puntaje)}%"></div>
      <div class="medidor-umbral" style="left:${pct(estado.umbral)}%" title="Umbral de parecido alto"></div>
    </div>`;
}

function pintarResultados(r) {
  const altos = r.candidatos.filter(c => c.nivel === "alto").length;
  $("#estado-vi").textContent = !r.candidatos.length
    ? "Todavía no hay mascotas perdidas de esta especie. Puedes publicar el avistamiento para cuando alguien la busque."
    : altos
      ? `${altos} mascota${altos > 1 ? "s" : ""} con parecido alto. Compara las fotos antes de registrar el avistamiento.`
      : "Ninguna tiene parecido alto, pero estas son las más cercanas. Compáralas: la luz y la postura bajan el puntaje.";

  $("#analisis-img").src = r.analisis.imagen;
  $("#analisis-paleta").innerHTML = r.analisis.paleta
    .map(([nombre, p]) => `<span style="flex:${p};background:${COLORES[nombre] || "#999"}" title="${esc(bonito(nombre))} ${pct(p)} %"></span>`).join("");
  $("#analisis-rasgos").innerHTML = Object.entries(NOMBRES_RASGO)
    .map(([k, etiqueta]) => `<dt>${etiqueta}</dt><dd>${esc(bonito(r.analisis.rasgos[k]) || "No determinable")}</dd>`).join("");

  $("#lista-candidatos").innerHTML = r.candidatos.map((c, i) => `
    <button class="candidato" type="button" data-i="${i}">
      <span class="candidato-foto"><img src="${esc(c.foto_coincidente)}" alt="Foto de ${esc(c.nombre)}"></span>
      <span class="candidato-info">
        <span class="candidato-cabeza">
          <span class="candidato-nombre">${esc(c.nombre)}</span>
          <span class="insignia ${c.nivel}">Parecido ${c.nivel}</span>
        </span>
        <span class="tenue">Perdido en ${esc(c.comuna)}, ${esc(c.lugar)}. Desde ${esc(c.fecha)}.</span>
        ${medidor(c.puntaje, c.nivel)}
        <span class="medidor-texto">${estado.modelo ? `Probabilidad ${pct(c.puntaje)} %` : `Parecido ${pct(c.puntaje)} de 100`}${c.n_fotos > 1 ? `, comparado con sus ${c.n_fotos} fotos` : ""}</span>
        <span class="candidato-cta">Comparar y registrar</span>
      </span>
    </button>`).join("") || `<div class="vacio">No hay mascotas perdidas de esta especie en el catálogo.</div>`;
  document.querySelectorAll(".candidato").forEach(b => b.addEventListener("click", () => abrirFormulario(r.candidatos[+b.dataset.i])));
}

function abrirFormulario(candidato) {
  estado.vi.elegido = candidato;
  const r = estado.vi.resultado;
  const comp = $("#comparacion");
  if (candidato) {
    comp.hidden = false;
    comp.innerHTML = `
      <h2>Compara antes de registrar</h2>
      <div class="lado-a-lado">
        <figure><div class="marco"><img src="${esc(r.analisis.imagen)}" alt="Tu foto"></div><figcaption>Tu foto</figcaption></figure>
        <figure><div class="marco"><img src="${esc(candidato.foto_coincidente)}" alt="Foto de ${esc(candidato.nombre)}"></div>
          <figcaption>${esc(candidato.nombre)}, la foto de su familia más parecida a la tuya</figcaption></figure>
      </div>
      <div class="datos-familia">
        <strong>${esc(candidato.nombre)}, ${candidato.especie === "gato" ? "gato" : "perro"}</strong>
        <span class="tenue">Se perdió en ${esc(candidato.comuna)}, ${esc(candidato.lugar)}, el ${esc(candidato.fecha)}.</span>
        <span class="tenue">Contacto de la familia: ${esc(candidato.contacto || "no indicado")}</span>
      </div>
      <div class="desglose" aria-label="Parecido por característica">
        ${Object.entries(NOMBRES_DESC).map(([k, n]) => `
          <div class="barra-desc"><span>${n}</span><span class="pista"><span style="width:${pct(candidato.desglose[k])}%"></span></span><span>${pct(candidato.desglose[k])}</span></div>`).join("")}
      </div>`;
    $("#titulo-form-av").textContent = `¿Dónde y cuándo viste a ${candidato.nombre}?`;
    $("#enviar-av").textContent = "Registrar avistamiento";
    $("#campo-contacto-av").hidden = true;
  } else {
    comp.hidden = true;
    $("#titulo-form-av").textContent = "Publicar el avistamiento";
    $("#enviar-av").textContent = "Publicar avistamiento";
    $("#campo-contacto-av").hidden = false;
  }
  const form = $("#form-avistamiento");
  form.hidden = false; $("#confirmacion-av").hidden = true; $("#error-av").hidden = true;
  if (!form.fecha.value) form.fecha.value = ahoraLocal();
  pasoVi(3);
}

async function enviarAvistamiento(ev) {
  ev.preventDefault();
  const form = ev.target, error = $("#error-av"), boton = $("#enviar-av");
  if (!form.comuna.value.trim() || !form.lugar.value.trim() || !form.fecha.value) {
    error.textContent = "Completa la comuna, el lugar y la fecha."; error.hidden = false; return;
  }
  const candidato = estado.vi.elegido;
  cargando(boton, true);
  try {
    const r = await api("/api/avistamientos", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        consulta_id: estado.vi.resultado.consulta_id, mascota_id: candidato ? candidato.id : null,
        comuna: form.comuna.value, lugar: form.lugar.value, fecha: fechaServidor(form.fecha.value), contacto: form.contacto.value,
      }),
    });
    form.hidden = true; $("#comparacion").hidden = true;
    const conf = $("#confirmacion-av");
    conf.innerHTML = candidato
      ? `<h2>Avistamiento registrado</h2>
         <p>La familia de ${esc(candidato.nombre)} verá el lugar y la hora en su ficha. Ellos confirman si es su mascota.</p>
         <div class="fila-botones"><a class="boton primario" href="#m-${esc(candidato.id)}">Ver la ficha de ${esc(candidato.nombre)}</a>
         <a class="boton enlace" href="#inicio">Volver al inicio</a></div>`
      : `<h2>Avistamiento publicado</h2>
         <p>Si una familia publica a su mascota y se parece a este animal, verá tu avistamiento. Código: ${esc(r.codigo)}.</p>
         <div class="fila-botones"><a class="boton primario" href="#inicio">Volver al inicio</a></div>`;
    conf.hidden = false;
    document.querySelectorAll("#pasos-vi li").forEach(li => { li.classList.remove("activo"); li.classList.add("hecho"); });
  } catch (e) { error.textContent = e.message; error.hidden = false; }
  finally { cargando(boton, false); }
}

// ---------- perdí a mi mascota ----------
function prepararPerdi() {
  const form = $("#form-perdida");
  if (form.hidden) { form.reset(); form.hidden = false; $("#resultado-perdida").hidden = true; form.fecha.value = ""; }
  if (!form.fecha.value) form.fecha.value = ahoraLocal();
  pintarRanuras();
}

function pintarRanuras() {
  const cont = $("#fotos-perdida");
  const ranuras = estado.perdi.map((f, i) => `
    <div class="ranura">
      <img src="${f.url}" alt="Foto ${i + 1} de tu mascota">
      ${f.caja ? `<span class="marca-recorte">Recortada</span>` : ""}
      <div class="ranura-acciones">
        <button type="button" data-recortar="${i}">${f.caja ? "Cambiar recorte" : "Marcar"}</button>
        <button type="button" data-quitar="${i}">Quitar</button>
      </div>
    </div>`);
  if (estado.perdi.length < 4) {
    ranuras.push(`<button class="ranura" type="button" id="agregar-foto">
      <span><strong>${estado.perdi.length ? "Agregar otra foto" : "Agregar fotos"}</strong><br><span class="tenue">${estado.perdi.length}/4</span></span></button>`);
  }
  cont.innerHTML = ranuras.join("");
  const agregar = $("#agregar-foto");
  if (agregar) agregar.addEventListener("click", () => $("#archivo-perdi").click());
  cont.querySelectorAll("[data-quitar]").forEach(b => b.addEventListener("click", () => {
    const [f] = estado.perdi.splice(+b.dataset.quitar, 1); URL.revokeObjectURL(f.url); pintarRanuras();
  }));
  cont.querySelectorAll("[data-recortar]").forEach(b => b.addEventListener("click", async () => {
    const f = estado.perdi[+b.dataset.recortar];
    const caja = await recortar(f.archivo, f.caja);
    if (caja !== undefined) { f.caja = caja; pintarRanuras(); }
  }));
}

function configurarPerdi() {
  $("#archivo-perdi").addEventListener("change", ev => {
    for (const archivo of ev.target.files) {
      if (estado.perdi.length >= 4) { toast("Puedes subir hasta 4 fotos."); break; }
      if (archivo.type.startsWith("image/")) estado.perdi.push({ archivo, url: URL.createObjectURL(archivo), caja: null });
    }
    ev.target.value = "";
    pintarRanuras();
  });
  $("#form-perdida").addEventListener("submit", enviarPerdida);
}

async function enviarPerdida(ev) {
  ev.preventDefault();
  const form = ev.target, error = $("#error-perdida"), boton = $("#enviar-perdida");
  error.hidden = true;
  if (!estado.perdi.length) { error.textContent = "Agrega al menos una foto de tu mascota."; error.hidden = false; return; }
  if (!form.comuna.value.trim() || !form.lugar.value.trim() || !form.fecha.value) {
    error.textContent = "Completa la comuna, el lugar y la fecha."; error.hidden = false; return;
  }
  const datos = new FormData();
  estado.perdi.forEach(f => datos.append("fotos", f.archivo));
  datos.append("cajas", JSON.stringify(estado.perdi.map(f => f.caja)));
  datos.append("especie", form.especie.value);
  ["nombre", "comuna", "lugar", "contacto"].forEach(k => datos.append(k, form[k].value));
  datos.append("fecha", fechaServidor(form.fecha.value));
  cargando(boton, true);
  try {
    const r = await api("/api/mascotas", { method: "POST", body: datos });
    const nombre = form.nombre.value.trim() || "tu mascota";
    const vistos = r.avistamientos.map(c => `
      <li><img src="${esc(c.foto)}" alt=""><span><strong>${esc(c.comuna)}</strong>, ${esc(c.lugar)}<br>
      <span class="tenue">${esc(c.fecha)}. Parecido ${pct(c.puntaje)} de 100 (${c.nivel})</span></span></li>`).join("");
    $("#resultado-perdida").innerHTML = `
      <div class="panel confirmacion">
        <h2>Publicamos a ${esc(nombre)}</h2>
        <p>Cuando alguien suba la foto de un animal parecido, verá a ${esc(nombre)} entre las coincidencias.</p>
        ${vistos ? `<h3>Avistamientos ya registrados que se parecen</h3><ul class="linea-tiempo">${vistos}</ul>`
                 : `<p class="tenue">Todavía no hay avistamientos parecidos.</p>`}
        <div class="fila-botones"><a class="boton primario" href="#m-${esc(r.id)}">Ver la ficha</a></div>
      </div>`;
    $("#resultado-perdida").hidden = false; form.hidden = true;
    estado.perdi.forEach(f => URL.revokeObjectURL(f.url)); estado.perdi = [];
  } catch (e) { error.textContent = e.message; error.hidden = false; }
  finally { cargando(boton, false); }
}

// ---------- ficha ----------
async function cargarFicha(id) {
  const cont = $("#ficha");
  cont.innerHTML = "";
  try {
    const m = await api(`/api/mascotas/${encodeURIComponent(id)}`);
    const avist = m.avistamientos.map(a => `
      <li><img src="${esc(a.foto)}" alt="Foto del avistamiento"><span><strong>${esc(a.comuna)}</strong>, ${esc(a.lugar)}<br>
      <span class="tenue">${esc(a.fecha)}. Parecido ${pct(a.puntaje)} de 100. ${esc(a.estado)}.</span></span></li>`).join("");
    const rasgos = Object.entries(NOMBRES_RASGO)
      .map(([k, n]) => `<dt>${n}</dt><dd>${esc(bonito(m.rasgos[k]) || "No determinable")}</dd>`).join("");
    cont.innerHTML = `
      <div class="ficha">
        <div class="ficha-galeria">
          <div class="principal"><img id="foto-principal" src="${esc(m.fotos[0])}" alt="Foto de ${esc(m.nombre)}"></div>
          ${m.fotos.length > 1 ? `<div class="miniaturas">${m.fotos.map((f, i) =>
            `<button type="button" aria-pressed="${i === 0}" data-foto="${esc(f)}"><img src="${esc(f)}" alt="Foto ${i + 1}"></button>`).join("")}</div>` : ""}
        </div>
        <div class="ficha-datos">
          <span class="afiche-titulo">${m.tipo === "perdido" ? "Se busca" : "Animal visto"}</span>
          <h1>${esc(m.nombre)}</h1>
          <p class="bajada">${m.especie === "gato" ? "Gato" : "Perro"} ${m.tipo === "perdido" ? "perdido" : "visto"} en ${esc(m.comuna)}, ${esc(m.lugar)}, el ${esc(m.fecha)}.</p>
          ${m.contacto ? `<p><strong>Contacto:</strong> ${esc(m.contacto)}</p>` : ""}
          <dl class="rasgos">${rasgos}</dl>
          <h2>Avistamientos</h2>
          ${avist ? `<ul class="linea-tiempo">${avist}</ul>` : `<p class="tenue">Nadie ha registrado avistamientos todavía.</p>`}
          <a class="boton secundario" href="#vi">¿La viste? Sube una foto</a>
        </div>
      </div>`;
    cont.querySelectorAll("[data-foto]").forEach(b => b.addEventListener("click", () => {
      $("#foto-principal").src = b.dataset.foto;
      cont.querySelectorAll("[data-foto]").forEach(x => x.setAttribute("aria-pressed", x === b));
    }));
  } catch (e) {
    cont.innerHTML = `<div class="vacio" style="margin-top:36px">${esc(e.message)} <a href="#inicio">Volver al inicio</a></div>`;
  }
}

// ---------- arranque ----------
configurarVi();
configurarPerdi();
api("/api/config").then(c => {
  estado.umbral = c.umbral;
  estado.modelo = Boolean(c.modelo);
  if (estado.modelo) {
    $("#nota-escala").textContent = "El puntaje es la probabilidad, según el modelo entrenado, de que sea el mismo animal. "
      + "Es una estimación: compara siempre las fotos.";
  }
}).catch(() => {});
mostrar();
